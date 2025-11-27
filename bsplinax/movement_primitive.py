from typing import override
import jax
import jax.numpy as jnp
from flax import struct

from bsplinax.bspline import BsplineBasisClamped
from bsplinax.phase_time import PhaseTime, PhaseTimeLinear

from jaxlie import SO3, SE3

from bsplinax.utils import rot6d_to_rotmat, rotmat_to_rot6d, validate_rotation_singularities


def maybe_index(x, idx):
    return None if x is None else x[idx]


@struct.dataclass
class TrajectoryRn:
    q: jnp.ndarray | None = None
    dq: jnp.ndarray | None = None
    ddq: jnp.ndarray | None = None
    dddq: jnp.ndarray | None = None

    def __getitem__(self, idx) -> "TrajectoryRn":
        return TrajectoryRn(
            q=maybe_index(self.q, idx),
            dq=maybe_index(self.dq, idx),
            ddq=maybe_index(self.ddq, idx),
            dddq=maybe_index(self.dddq, idx),
        )


@struct.dataclass
class TrajectorySE3:
    frame: str = "world"  # Reference frame where poses, velocities, etc. are expressed
    H: SE3 | None = None  # Batched SE3 poses
    dH: jnp.ndarray | None = None  # Twist (6D: angular + linear velocity)
    ddH: jnp.ndarray | None = None  # Acceleration
    dddH: jnp.ndarray | None = None  # Jerk

    def __getitem__(self, idx) -> "TrajectorySE3":
        return TrajectorySE3(
            H=None if self.H is None else SE3.from_matrix(self.H.as_matrix()[idx]),
            dH=maybe_index(self.dH, idx),
            ddH=maybe_index(self.ddH, idx),
            dddH=maybe_index(self.dddH, idx),
        )


def create_trajectory_se3(positions: jnp.ndarray, euler_angles: jnp.ndarray) -> TrajectorySE3:
    """
    Helper to create a TrajectorySE3 from positions and Euler angles (roll, pitch, yaw).

    Args:
        positions: (N, 3) array of positions (x, y, z).
        euler_angles: (N, 3) array of Euler angles (roll, pitch, yaw) in radians.

    Returns:
        TrajectorySE3 with batched SE3 poses.
    """
    # Ensure inputs are JAX arrays
    positions = jnp.asarray(positions)
    euler_angles = jnp.asarray(euler_angles)

    # Create batched SO3 from Euler angles
    # jaxlie.SO3.from_rpy_radians supports broadcasting/batching if inputs are arrays
    rotations = SO3.from_rpy_radians(roll=euler_angles[..., 0], pitch=euler_angles[..., 1], yaw=euler_angles[..., 2])

    # Create batched SE3
    poses = SE3.from_rotation_and_translation(rotation=rotations, translation=positions)

    return TrajectorySE3(H=poses)


def create_trajectory_rn(positions: jnp.ndarray) -> TrajectoryRn:
    """
    Helper to create a TrajectoryRn from positions.

    Args:
        positions: (N, D) array of positions.

    Returns:
        TrajectoryRn.
    """
    positions = jnp.asarray(positions)
    return TrajectoryRn(q=positions)


class BsplineMP:
    """Base class for B-spline movement primitives."""

    def __init__(
        self,
        control_points: jnp.ndarray | SE3 = None,
        phase_time: PhaseTime = None,
        phase_time_cls: type[PhaseTime] = PhaseTimeLinear,
        phase_time_kwargs: dict = {},
        *args,
        **kwargs,
    ):
        self.bspline_basis = BsplineBasisClamped(*args, **kwargs)
        self.control_points = control_points
        if phase_time is not None:
            self.phase_time = phase_time
        else:
            self.phase_time = phase_time_cls(
                *args, **kwargs, **phase_time_kwargs, num_time_points=self.bspline_basis.num_phase_points
            )
        self.pad_size = 0

        self.boundary_derivatives_set = False

    @property
    def degree(self) -> int:
        return self.bspline_basis.degree

    @property
    def num_control_points(self) -> int:
        return self.bspline_basis.num_control_points

    def set_control_points(self, control_points: jnp.ndarray | SE3 = None):
        self.control_points = control_points
        self.boundary_derivatives_set = False

    def set_boundary_derivatives_to_zero(self, up_to_order: int = 2):
        # Repeat control points to set the initial and final derivatives up to given order to zero
        # By default, this sets initial and final velocities/accelerations/... to zero
        assert self.control_points is not None

        # Assert that up_to_order is valid
        if up_to_order is None:
            up_to_order = self.degree
        assert 1 <= up_to_order <= self.degree, f"up_to_order={up_to_order} must be in [1, {self.degree}]"

        if not self.boundary_derivatives_set:
            self.pad_size = up_to_order

            def pad_array(cp):
                head = cp[:1]
                tail = cp[-1:]
                front_pad = jnp.repeat(head, self.pad_size, axis=0)
                back_pad = jnp.repeat(tail, self.pad_size, axis=0)
                middle = cp[1:-1]
                return jnp.concatenate([head, front_pad, middle, back_pad, tail], axis=0)

            if isinstance(self.control_points, SE3):
                self.control_points = jax.tree_util.tree_map(pad_array, self.control_points)
                num_control_points = self.control_points.translation().shape[0]
            else:
                self.control_points = pad_array(self.control_points)
                num_control_points = self.control_points.shape[0]

            self.bspline_basis.get_basis_functions(num_control_points)
            self.boundary_derivatives_set = True

    def _get_closest_time_index(self, t: float) -> int:
        """Get the index of the closest time point in the phase time to the given time t."""
        assert 0.0 <= t <= self.phase_time.total_duration, f"t={t} outside [0, {self.phase_time.total_duration}]"
        idx = jnp.argmin(jnp.abs(self.phase_time.tt - t))
        return idx

    def _apply_boundary_derivatives_vector(
        self,
        control_points: jnp.ndarray,
        vel_initial: jnp.ndarray | None,
        vel_final: jnp.ndarray | None,
        acc_initial: jnp.ndarray | None,
        acc_final: jnp.ndarray | None,
    ) -> jnp.ndarray:
        """
        Enforce boundary velocity and acceleration conditions on vector-valued control points.

        - values: [num_ctrl, dim]
        - vel_*: [dim] in time units
        - acc_*: [dim] in time units
        """
        assert control_points is not None
        dim = control_points.shape[-1]

        # Defaults to zeros if not provided
        if vel_initial is None:
            vel_initial = jnp.zeros(dim)
        if vel_final is None:
            vel_final = jnp.zeros(dim)
        if acc_initial is None:
            acc_initial = jnp.zeros(dim)
        if acc_final is None:
            acc_final = jnp.zeros(dim)

        # Phase/time scalars
        r0 = self.phase_time.r[0]
        rT = self.phase_time.r[-1]
        dr0 = self.phase_time.dr_ds[0]
        drT = self.phase_time.dr_ds[-1]

        # Basis values at boundaries
        dB0 = self.bspline_basis.dB_ds[0, 0]
        dBT = self.bspline_basis.dB_ds[-1, -1]

        d2B00 = self.bspline_basis.d2B_ds2[0, 0]
        d2B01 = self.bspline_basis.d2B_ds2[0, 1]
        d2B02 = self.bspline_basis.d2B_ds2[0, 2]

        d2BTT = self.bspline_basis.d2B_ds2[-1, -1]
        d2BTm1 = self.bspline_basis.d2B_ds2[-1, -2]
        d2BTm2 = self.bspline_basis.d2B_ds2[-1, -3]

        # Velocities in phase
        dp_ds_initial = vel_initial / r0
        dp_ds_final = vel_final / rT

        # Set first derivative constraints (indices 1 and -2)
        control_points = control_points.at[1].set(control_points[0] - dp_ds_initial / dB0)
        control_points = control_points.at[-2].set(control_points[-1] - dp_ds_final / dBT)

        # Accelerations in phase
        d2p_ds2_initial = (acc_initial - dp_ds_initial * dr0 * r0) / (r0**2)
        d2p_ds2_final = (acc_final - dp_ds_final * drT * rT) / (rT**2)

        # Set second derivative constraints (indices 2 and -3)
        control_points = control_points.at[2].set(
            (d2p_ds2_initial - d2B00 * control_points[0] - d2B01 * control_points[1]) / d2B02
        )
        control_points = control_points.at[-3].set(
            (d2p_ds2_final - d2BTT * control_points[-1] - d2BTm1 * control_points[-2]) / d2BTm2
        )

        return control_points


class BsplineMPRn(BsplineMP):
    """B-spline movement primitive in Euclidean space."""

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

    @property
    def num_dof(self) -> int:
        assert self.control_points is not None
        return self.control_points.shape[-1]

    def set_boundary_conditions(
        self,
        q_initial: jnp.ndarray = None,
        q_final: jnp.ndarray = None,
        dq_dt_initial: jnp.ndarray = None,
        dq_dt_final: jnp.ndarray = None,
        d2q_dt2_initial: jnp.ndarray = None,
        d2q_dt2_final: jnp.ndarray = None,
    ):
        """Sets boundary conditions for the B-spline movement primitive.
        Defaults derivatives to zero if not specified.
        """
        assert self.control_points is not None

        # Set initial and final positions
        if q_initial is not None:
            self.control_points = self.control_points.at[0].set(q_initial)
        if q_final is not None:
            self.control_points = self.control_points.at[-1].set(q_final)

        # Shared helper for velocity and acceleration boundary conditions
        updated = self._apply_boundary_derivatives_vector(
            self.control_points, dq_dt_initial, dq_dt_final, d2q_dt2_initial, d2q_dt2_final
        )
        self.control_points = self.control_points.at[:].set(updated)

    def fit_to_trajectory(
        self,
        trajectory: TrajectoryRn,
        q_initial: jnp.ndarray = None,
        q_final: jnp.ndarray = None,
        dq_dt_initial: jnp.ndarray = None,
        dq_dt_final: jnp.ndarray = None,
        d2q_dt2_initial: jnp.ndarray = None,
        d2q_dt2_final: jnp.ndarray = None,
    ) -> jnp.ndarray:
        """
        Fit control points to the provided trajectory data while enforcing optional boundary constraints.
        min_w ||B_data w - p_data||^2
        s.t. A w = c
        where:
        - w: control points to optimize
        - B_data: basis functions evaluated at data points (positions, velocities, accelerations)
        - p_data: trajectory data (positions, velocities, accelerations)
        - A: basis functions evaluated at boundary points
        - c: boundary constraint values (positions, velocities, accelerations) in phase space

        We solve this using a constrained least squares approach with the method of null space projection.
        """
        data_rows = []
        data_rhs = []

        if trajectory.q is not None:
            data_rows.append(self.bspline_basis.B)
            data_rhs.append(trajectory.q)

        if trajectory.dq is not None:
            dq_ds = trajectory.dq / self.phase_time.r[:, None]
            data_rows.append(self.bspline_basis.dB_ds)
            data_rhs.append(dq_ds)

        if trajectory.ddq is not None:
            if trajectory.dq is None:
                raise ValueError("trajectory.dq must be provided when supplying trajectory.ddq.")
            dq_ds = trajectory.dq / self.phase_time.r[:, None]
            d2q_ds2 = (trajectory.ddq - dq_ds * self.phase_time.dr_ds[:, None] * self.phase_time.r[:, None]) / (
                self.phase_time.r[:, None] ** 2
            )
            data_rows.append(self.bspline_basis.d2B_ds2)
            data_rhs.append(d2q_ds2)

        if not data_rows:
            raise ValueError("At least one of trajectory.q, trajectory.dq, or trajectory.ddq must be provided.")

        B_data = jnp.concatenate(data_rows, axis=0)
        p_data = jnp.concatenate(data_rhs, axis=0)

        constraint_rows = []
        constraint_targets = []

        # Constraints are defined in phase space
        def add_constraint(row, target):
            constraint_rows.append(row)
            constraint_targets.append(target)

        r0 = self.phase_time.r[0]
        rT = self.phase_time.r[-1]
        dr0 = self.phase_time.dr_ds[0]
        drT = self.phase_time.dr_ds[-1]

        if q_initial is not None:
            add_constraint(self.bspline_basis.B[0], q_initial)
        if q_final is not None:
            add_constraint(self.bspline_basis.B[-1], q_final)

        if dq_dt_initial is not None:
            add_constraint(self.bspline_basis.dB_ds[0], dq_dt_initial / r0)
        if dq_dt_final is not None:
            add_constraint(self.bspline_basis.dB_ds[-1], dq_dt_final / rT)

        if d2q_dt2_initial is not None:
            assert dq_dt_initial is not None, "dq_dt_initial is required when specifying d2q_dt2_initial."
            dq_ds_initial = dq_dt_initial / r0
            d2q_ds2_initial = (d2q_dt2_initial - dq_ds_initial * dr0 * r0) / (r0**2)
            add_constraint(self.bspline_basis.d2B_ds2[0], d2q_ds2_initial)

        if d2q_dt2_final is not None:
            assert dq_dt_final is not None, "dq_dt_final is required when specifying d2q_dt2_final."
            dq_ds_final = dq_dt_final / rT
            d2q_ds2_final = (d2q_dt2_final - dq_ds_final * drT * rT) / (rT**2)
            add_constraint(self.bspline_basis.d2B_ds2[-1], d2q_ds2_final)

        if not constraint_rows:
            control_points = jnp.linalg.lstsq(B_data, p_data, rcond=None)[0]
        else:
            constraint_matrix = jnp.stack(constraint_rows, axis=0)
            constraint_targets_matrix = jnp.stack(constraint_targets, axis=0)
            control_points_constraints = jnp.linalg.lstsq(constraint_matrix, constraint_targets_matrix, rcond=None)[0]
            residual = p_data - B_data @ control_points_constraints
            q_full, _ = jnp.linalg.qr(constraint_matrix.T, mode="complete")
            null_basis = q_full[
                :, constraint_matrix.shape[-2] :
            ]  # The columns [rank(A):] of Q form the null space of the constraint_matrix A
            if null_basis.shape[-1] == 0:
                control_points = control_points_constraints
            else:
                correction = jnp.linalg.lstsq(B_data @ null_basis, residual, rcond=None)[0]
                control_points = control_points_constraints + null_basis @ correction

        self.set_control_points(control_points)
        return control_points

    def fit(
        self,
        trajectory: TrajectoryRn,
        adaptive: bool = False,
        max_num_control_points: int = 20,
        mse_threshold: float = 1e-4,
        use_velocity: bool = False,
        q_initial: jnp.ndarray = None,
        q_final: jnp.ndarray = None,
        dq_dt_initial: jnp.ndarray = None,
        dq_dt_final: jnp.ndarray = None,
        d2q_dt2_initial: jnp.ndarray = None,
        d2q_dt2_final: jnp.ndarray = None,
    ) -> jnp.ndarray:
        """
        Fit control points to the provided trajectory.

        Args:
            trajectory: Target trajectory.
            adaptive: If True, finds the minimum number of control points (up to max_num_control_points)
                      that satisfies the mse_threshold.
            max_num_control_points: Maximum number of control points to try in adaptive mode.
            mse_threshold: MSE threshold for adaptive mode.
            use_velocity: If True, uses velocity data from trajectory for fitting.
            q_initial: Initial position constraint.
            q_final: Final position constraint.
            dq_dt_initial: Initial velocity constraint.
            dq_dt_final: Final velocity constraint.
            d2q_dt2_initial: Initial acceleration constraint.
            d2q_dt2_final: Final acceleration constraint.

        Returns:
            Fitted control points.
        """
        # Prepare trajectory subset based on use_velocity
        traj_to_fit = trajectory
        if not use_velocity:
            traj_to_fit = TrajectoryRn(q=trajectory.q, dq=None, ddq=None)

        if not adaptive:
            return self.fit_to_trajectory(
                traj_to_fit,
                q_initial,
                q_final,
                dq_dt_initial,
                dq_dt_final,
                d2q_dt2_initial,
                d2q_dt2_final,
            )

        # Adaptive mode
        best_cps = None
        best_n = self.num_control_points
        min_mse = float("inf")

        # Start from degree + 1
        start_n = self.degree + 1
        original_degree = self.degree
        original_num_phase = self.bspline_basis.num_phase_points

        for n in range(start_n, max_num_control_points + 1):
            # Update basis
            self.bspline_basis = BsplineBasisClamped(
                degree=original_degree,
                num_control_points=n,
                num_phase_points=original_num_phase,
            )

            # Reset control points (shape changes)
            self.control_points = None
            self.boundary_derivatives_set = False

            # Fit
            try:
                cps = self.fit_to_trajectory(
                    traj_to_fit,
                    q_initial,
                    q_final,
                    dq_dt_initial,
                    dq_dt_final,
                    d2q_dt2_initial,
                    d2q_dt2_final,
                )
            except Exception:
                continue

            # Evaluate
            traj_pred = self.get_trajectory()

            # Compute MSE (Position only)
            if trajectory.q is not None:
                mse = jnp.mean((trajectory.q - traj_pred.q) ** 2)
            else:
                mse = float("inf")

            if mse < min_mse:
                min_mse = mse
                best_cps = cps
                best_n = n

            if mse < mse_threshold:
                break

        # Ensure we end up with the best configuration
        if self.num_control_points != best_n:
            self.bspline_basis = BsplineBasisClamped(
                degree=original_degree,
                num_control_points=best_n,
                num_phase_points=original_num_phase,
            )
            self.set_control_points(best_cps)

        return self.control_points

    def set_constraint_at_time(
        self,
        t: float,
        q: jnp.ndarray,
        dq_dt: jnp.ndarray = None,
        d2q_dt2: jnp.ndarray = None,
        control_points: jnp.ndarray = None,
    ) -> jnp.ndarray:
        """
        Find the closest (in L2-norm) control points such that the B-spline
        trajectory satisfies position/velocity/acceleration constraints at time t.

        min_w ||w - w0||^2
        s.t. A w = c
        w0: current control points
        A: basis functions evaluated at phase s(t)
        c: constraint values (position/velocity/acceleration)
        """
        if control_points is None:
            control_points = self.control_points
        assert control_points is not None

        idx = self._get_closest_time_index(t)

        rows = []
        rhs = []
        # Position constraint
        if q is not None:
            rows.append(self.bspline_basis.B[idx])
            rhs.append(q)

        # Velocity constraint
        if dq_dt is not None:
            rows.append(self.bspline_basis.dB_ds[idx])
            dq_ds = dq_dt / self.phase_time.r[idx]
            rhs.append(dq_ds)

        # Acceleration constraint
        if d2q_dt2 is not None:
            assert dq_dt is not None, "Velocity dq_dt must be provided if acceleration constraint is specified."
            rows.append(self.bspline_basis.d2B_ds2[idx])
            dq_ds = dq_dt / self.phase_time.r[idx]
            d2q_ds2 = (d2q_dt2 - dq_ds * self.phase_time.dr_ds[idx] * self.phase_time.r[idx]) / (
                self.phase_time.r[idx] ** 2
            )
            rhs.append(d2q_ds2)

        # Basis matrix A and constraints vector c
        A = jnp.stack(rows, axis=0)
        c = jnp.stack(rhs, axis=0)

        # Compute correction
        clamped_size = self.pad_size + 1
        Aw0 = (
            A[:, clamped_size:-clamped_size] @ control_points[clamped_size:-clamped_size]
        )  # Exclude clamped control points
        delta = c - Aw0
        # Minimal-norm solution of A * correction = delta
        correction = jnp.linalg.lstsq(A[:, clamped_size:-clamped_size], delta, rcond=None)[0]

        # Update control points
        control_points_new = control_points.at[clamped_size:-clamped_size].set(
            control_points[clamped_size:-clamped_size] + correction
        )
        self.control_points = self.control_points.at[:].set(control_points_new)

    def get_trajectory(self, control_points: jnp.ndarray = None, in_phase: bool = False) -> TrajectoryRn:
        if control_points is None:
            control_points = self.control_points
        p = self.bspline_basis.B @ control_points
        dp_ds = self.bspline_basis.dB_ds @ control_points
        d2p_ds2 = self.bspline_basis.d2B_ds2 @ control_points
        d3p_ds3 = self.bspline_basis.d3B_ds3 @ control_points
        if in_phase:
            # Trajectory in phase
            return TrajectoryRn(q=p, dq=dp_ds, ddq=d2p_ds2, dddq=d3p_ds3)
        else:
            # Trajectory in time
            r_s = self.phase_time.r[..., None]
            dr_ds = self.phase_time.dr_ds[..., None]
            d2r_ds2 = self.phase_time.d2r_ds2[..., None]
            return TrajectoryRn(
                q=p,
                dq=dp_ds * r_s,
                ddq=d2p_ds2 * r_s**2 + dp_ds * dr_ds * r_s,
                dddq=d3p_ds3 * r_s**3
                + d2p_ds2 * 2 * dr_ds * r_s**2
                + d2p_ds2 * dr_ds * r_s**2
                + dp_ds * d2r_ds2 * r_s**2
                + dp_ds * dr_ds**2 * r_s**2,
            )


class BsplineMPSO3R3(BsplineMP):
    """B-spline movement primitive over SO3xR3.

    Control points are stored as batched SE3 objects.
    We assume the SE3 poses are represented in the world frame, as well as the velocities and accelerations.

    There are different modes to represent rotations internally (rotation_representation):
    - "log": logarithm map (3D tangent space)
        Even though the control points are in SE3, the Bspline and the interpolation is defined over a single the tangent space SO3xR3.
        This tangent space is centered at the identity rotation.
        Note that this implementation is different from the cumulative Bspline defined in SO3.
    - "6d": 6D continuous representation (default)
        Rotations are mapped to the 6D representation.
        The Bspline and interpolation is defined over R6xR3.

    See the following references for motivations to separate SE3 into SO3xR3:
    - https://journals.sagepub.com/doi/full/10.1177/0278364919839765 (see Fig. 6)
    - https://openaccess.thecvf.com/content_CVPR_2020/papers/Sommer_Efficient_Derivative_Computation_for_Cumulative_B-Splines_on_Lie_Groups_CVPR_2020_paper.pdf
    - https://arxiv.org/pdf/2405.17278
    """

    def __init__(
        self,
        *args,
        rotation_representation: str = "log",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        assert rotation_representation in ["log", "6d"], (
            f"rotation_representation must be 'log' or '6d', but got {rotation_representation}."
        )
        self.rotation_representation = rotation_representation

    @property
    def num_dof_rotation(self) -> int:
        if self.rotation_representation == "log":
            return 3  # SO3 rotation tangent space
        elif self.rotation_representation == "6d":
            return 6  # 6D continuous representation

    @property
    def num_dof_translation(self) -> int:
        return 3  # R3 translation

    @property
    def num_dof(self) -> int:
        return self.num_dof_rotation + self.num_dof_translation

    @override
    def set_control_points(self, control_points: SE3 | jnp.ndarray = None):
        if self.rotation_representation == "log":
            self.control_points = control_points
        elif self.rotation_representation == "6d":
            if isinstance(control_points, jnp.ndarray):
                self.control_points = control_points
            else:
                control_points_rotation = rotmat_to_rot6d(control_points.rotation().as_matrix())
                self.control_points = jnp.concatenate([control_points_rotation, control_points.translation()], axis=-1)

        self.boundary_derivatives_set = False

    def set_boundary_conditions(
        self,
        H_initial: SE3 = None,  # in WORLD frame
        H_final: SE3 = None,  # in WORLD frame
        dH_dt_initial: jnp.ndarray = None,  # [angular_vel, linear_vel] in WORLD frame
        dH_dt_final: jnp.ndarray = None,  # [angular_vel, linear_vel] in WORLD frame
        d2H_dt2_initial: jnp.ndarray = None,  # [angular_accel, linear_accel] in WORLD frame
        d2H_dt2_final: jnp.ndarray = None,  # [angular_accel, linear_accel] in WORLD frame
    ):
        """
        Sets boundary conditions for the B-spline movement primitive.
        Defaults derivatives to zero if not specified.
        """
        assert self.control_points is not None

        if self.rotation_representation == "log":
            # Set initial and final poses on SE3 control points
            if H_initial is not None:
                self.control_points = jax.tree_util.tree_map(
                    lambda cp, hi: cp.at[0].set(hi), self.control_points, H_initial
                )
            if H_final is not None:
                self.control_points = jax.tree_util.tree_map(
                    lambda cp, hf: cp.at[-1].set(hf), self.control_points, H_final
                )

            # Build in so3 x R3
            log_rotations = self.control_points.rotation().log()
            translations = self.control_points.translation()

            # Validate no singularities
            validate_rotation_singularities(log_rotations)

            log_rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)

            log_rot_trans = self._apply_boundary_derivatives_vector(
                log_rot_trans, dH_dt_initial, dH_dt_final, d2H_dt2_initial, d2H_dt2_final
            )

            # Validate updated rotations
            validate_rotation_singularities(log_rot_trans[..., :3])

            # Reconstruct batched SE3 objects
            self.control_points = SE3.from_rotation_and_translation(
                rotation=SO3.exp(log_rot_trans[..., :3]), translation=log_rot_trans[..., 3:]
            )
        elif self.rotation_representation == "6d":
            if H_initial is not None:
                H_6dr3_initial = jnp.concatenate(
                    [rotmat_to_rot6d(H_initial.rotation().as_matrix()), H_initial.translation()], axis=-1
                )
                self.control_points = self.control_points.at[0].set(H_6dr3_initial)
            if H_final is not None:
                H_6dr3_final = jnp.concatenate(
                    [rotmat_to_rot6d(H_final.rotation().as_matrix()), H_final.translation()], axis=-1
                )
                self.control_points = self.control_points.at[-1].set(H_6dr3_final)

            self.control_points = self._apply_boundary_derivatives_vector(
                self.control_points, dH_dt_initial, dH_dt_final, d2H_dt2_initial, d2H_dt2_final
            )

    def set_constraint_at_time(
        self,
        t: float,
        H: SE3 = None,  # in WORLD frame
        dH_dt: jnp.ndarray = None,  # [angular_vel, linear_vel] in WORLD frame
        d2H_dt2: jnp.ndarray = None,  # [angular_accel, linear_accel] in WORLD frame
        control_points: SE3 = None,  # in WORLD frame
    ) -> None:
        """Find the closest (in L2-norm) control points such that the B-spline
        trajectory satisfies pose/velocity/acceleration constraints at time t.

        Constraints are specified in SO3 x R3 tangent space.

        min_w ||w - w0||^2
        s.t. A w = c
        w0: current control points (in SO3 x R3)
        A: basis functions evaluated at phase s(t)
        c: constraint values (pose/velocity/acceleration in tangent space)
        """
        if control_points is None:
            control_points = self.control_points
        assert control_points is not None

        idx = self._get_closest_time_index(t)

        if self.rotation_representation == "log":
            # Convert control points to so3 x R3
            log_rotations = control_points.rotation().log()
            translations = control_points.translation()

            # Validate no singularities
            validate_rotation_singularities(log_rotations)

            rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)
        elif self.rotation_representation == "6d":
            rot_trans = control_points

        rows = []
        rhs = []

        # Pose constraint (in so3 x R3)
        if H is not None:
            rows.append(self.bspline_basis.B[idx])
            if self.rotation_representation == "log":
                h_constraint = jnp.concatenate([H.rotation().log(), H.translation()], axis=-1)
            elif self.rotation_representation == "6d":
                h_constraint = jnp.concatenate([rotmat_to_rot6d(H.rotation().as_matrix()), H.translation()], axis=-1)
            rhs.append(h_constraint)

        # Velocity constraint
        if dH_dt is not None:
            rows.append(self.bspline_basis.dB_ds[idx])
            dH_ds = dH_dt / self.phase_time.r[idx]
            rhs.append(dH_ds)

        # Acceleration constraint
        if d2H_dt2 is not None:
            rows.append(self.bspline_basis.d2B_ds2[idx])
            dH_ds = dH_dt / self.phase_time.r[idx]
            d2H_ds2 = (d2H_dt2 - dH_ds * self.phase_time.dr_ds[idx] * self.phase_time.r[idx]) / (
                self.phase_time.r[idx] ** 2
            )
            rhs.append(d2H_ds2)

        # Basis matrix A and constraints vector c
        A = jnp.stack(rows)
        c = jnp.vstack(rhs)

        # Compute correction
        log_rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)
        clamped_size = self.pad_size + 1
        Aw0 = (
            A[:, clamped_size:-clamped_size] @ log_rot_trans[clamped_size:-clamped_size]
        )  # Exclude clamped control points
        Aw0 = A @ rot_trans
        delta = c - Aw0
        # Minimal-norm solution of A * correction = delta
        correction = jnp.linalg.lstsq(A[:, clamped_size:-clamped_size], delta, rcond=None)[0]

        # Update control points in so3 x R3
        # log_rot_trans_new = log_rot_trans.at[clamped_size:-clamped_size].set(
        #     log_rot_trans[clamped_size:-clamped_size] + correction
        # )
        # Update control points
        rot_trans_new = rot_trans + correction

        if self.rotation_representation == "log":
            # Validate updated rotations
            validate_rotation_singularities(rot_trans_new[..., :3])

            # Convert back to SE3
            self.control_points = SE3.from_rotation_and_translation(
                rotation=SO3.exp(rot_trans_new[..., :3]), translation=rot_trans_new[..., 3:]
            )
        elif self.rotation_representation == "6d":
            self.control_points = self.control_points.at[:].set(rot_trans_new)

    def get_trajectory(self, control_points: SE3 = None, in_phase: bool = False) -> TrajectorySE3:
        # The interpolation is done in so3 x R3
        if control_points is None:
            control_points = self.control_points

        if self.rotation_representation == "log":
            log_rotations = self.control_points.rotation().log()
            translations = self.control_points.translation()

            # Validate no singularities
            validate_rotation_singularities(log_rotations)

            rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)
        elif self.rotation_representation == "6d":
            rot_trans = control_points

        h = self.bspline_basis.B @ rot_trans
        dh_ds = self.bspline_basis.dB_ds @ rot_trans
        d2h_ds2 = self.bspline_basis.d2B_ds2 @ rot_trans
        d3h_ds3 = self.bspline_basis.d3B_ds3 @ rot_trans

        if self.rotation_representation == "log":
            rot_mats = SO3.exp(h[..., :3])
            translations = h[..., 3:]
        elif self.rotation_representation == "6d":
            rot_mats = SO3.from_matrix(rot6d_to_rotmat(h[..., :6]))
            translations = h[..., 6:]

        H = SE3.from_rotation_and_translation(
            rotation=rot_mats,
            translation=translations,
        )

        if in_phase:
            return TrajectorySE3(H=H, dH=dh_ds, ddH=d2h_ds2, dddH=d3h_ds3)

        r_s = self.phase_time.r[..., None]
        dr_ds = self.phase_time.dr_ds[..., None]
        d2r_ds2 = self.phase_time.d2r_ds2[..., None]

        return TrajectorySE3(
            H=H,
            dH=dh_ds * r_s,
            ddH=d2h_ds2 * r_s**2 + dh_ds * dr_ds * r_s,
            dddH=d3h_ds3 * r_s**3 + 3 * d2h_ds2 * dr_ds * r_s**2 + dh_ds * d2r_ds2 * r_s**2 + dh_ds * dr_ds**2 * r_s,
        )

    def fit_to_trajectory(
        self,
        trajectory: TrajectorySE3,
        H_initial: SE3 = None,
        H_final: SE3 = None,
    ) -> jnp.ndarray:
        """
        Fit control points to the provided trajectory data while enforcing optional boundary constraints.
        min_w ||B_data w - p_data||^2
        s.t. A w = c
        where:
        - w: control points to optimize
        - B_data: basis functions evaluated at data points (positions, velocities, accelerations)
        - p_data: trajectory data (positions, velocities, accelerations)
        - A: basis functions evaluated at boundary points
        - c: boundary constraint values (positions, velocities, accelerations) in phase space

        We solve this using a constrained least squares approach with the method of null space projection.
        """
        data_rows = []
        data_rhs = []

        if trajectory.H is not None:
            data_rows.append(self.bspline_basis.B)
            if self.rotation_representation == "log":
                h_data = jnp.concatenate([trajectory.H.rotation().log(), trajectory.H.translation()], axis=-1)
            elif self.rotation_representation == "6d":
                h_data = jnp.concatenate(
                    [rotmat_to_rot6d(trajectory.H.rotation().as_matrix()), trajectory.H.translation()], axis=-1
                )
            data_rhs.append(h_data)

        if not data_rows:
            raise ValueError("trajectory.H must be provided.")

        B_data = jnp.concatenate(data_rows, axis=0)
        p_data = jnp.concatenate(data_rhs, axis=0)

        constraint_rows = []
        constraint_targets = []

        # Constraints are defined in phase space
        def add_constraint(row, target):
            constraint_rows.append(row)
            constraint_targets.append(target)

        if H_initial is not None:
            h_initial = None
            if self.rotation_representation == "log":
                h_initial = jnp.concatenate([H_initial.rotation().log(), H_initial.translation()], axis=-1)
            elif self.rotation_representation == "6d":
                h_initial = jnp.concatenate(
                    [rotmat_to_rot6d(H_initial.rotation().as_matrix()), H_initial.translation()], axis=-1
                )
            add_constraint(self.bspline_basis.B[0], h_initial)
        if H_final is not None:
            h_final = None
            if self.rotation_representation == "log":
                h_final = jnp.concatenate([H_final.rotation().log(), H_final.translation()], axis=-1)
            elif self.rotation_representation == "6d":
                h_final = jnp.concatenate(
                    [rotmat_to_rot6d(H_final.rotation().as_matrix()), H_final.translation()], axis=-1
                )

            add_constraint(self.bspline_basis.B[-1], h_final)

        if not constraint_rows:
            control_points = jnp.linalg.lstsq(B_data, p_data, rcond=None)[0]
        else:
            constraint_matrix = jnp.stack(constraint_rows, axis=0)
            constraint_targets_matrix = jnp.stack(constraint_targets, axis=0)
            control_points_constraints = jnp.linalg.lstsq(constraint_matrix, constraint_targets_matrix, rcond=None)[0]
            residual = p_data - B_data @ control_points_constraints
            q_full, _ = jnp.linalg.qr(constraint_matrix.T, mode="complete")
            null_basis = q_full[
                :, constraint_matrix.shape[-2] :
            ]  # The columns [rank(A):] of Q form the null space of the constraint_matrix A
            if null_basis.shape[-1] == 0:
                control_points = control_points_constraints
            else:
                correction = jnp.linalg.lstsq(B_data @ null_basis, residual, rcond=None)[0]
                control_points = control_points_constraints + null_basis @ correction

        if self.rotation_representation == "log":
            # Validate updated rotations
            validate_rotation_singularities(control_points[..., :3])

            # Reconstruct batched SE3 objects
            control_points = SE3.from_rotation_and_translation(
                rotation=SO3.exp(control_points[..., :3]), translation=control_points[..., 3:]
            )
        elif self.rotation_representation == "6d":
            pass  # control_points are already in the correct format

        self.set_control_points(control_points)
        return control_points

    def fit(
        self,
        trajectory: TrajectorySE3,
        adaptive: bool = False,
        max_num_control_points: int = 20,
        mse_threshold: float = 1e-4,
        use_velocity: bool = False,
        H_initial: SE3 = None,
        H_final: SE3 = None,
        dH_dt_initial: jnp.ndarray = None,
        dH_dt_final: jnp.ndarray = None,
        d2H_dt2_initial: jnp.ndarray = None,
        d2H_dt2_final: jnp.ndarray = None,
    ) -> jnp.ndarray:
        """
        Fit control points to the provided trajectory.

        Args:
            trajectory: Target trajectory.
            adaptive: If True, finds the minimum number of control points (up to max_num_control_points)
                      that satisfies the mse_threshold.
            max_num_control_points: Maximum number of control points to try in adaptive mode.
            mse_threshold: MSE threshold for adaptive mode.
            use_velocity: If True, uses velocity data from trajectory for fitting.
            H_initial: Initial pose constraint.
            H_final: Final pose constraint.
            dH_dt_initial: Initial velocity constraint.
            dH_dt_final: Final velocity constraint.
            d2H_dt2_initial: Initial acceleration constraint.
            d2H_dt2_final: Final acceleration constraint.

        Returns:
            Fitted control points.
        """
        # Prepare trajectory subset based on use_velocity
        traj_to_fit = trajectory
        if not use_velocity:
            traj_to_fit = TrajectorySE3(H=trajectory.H, dH=None, ddH=None, dddH=None)

        if not adaptive:
            return self.fit_to_trajectory(
                traj_to_fit,
                H_initial,
                H_final,
                dH_dt_initial,
                dH_dt_final,
                d2H_dt2_initial,
                d2H_dt2_final,
            )

        # Adaptive mode
        best_cps = None
        best_n = self.num_control_points
        min_mse = float("inf")

        # Start from degree + 1
        start_n = self.degree + 1
        original_degree = self.degree
        original_num_phase = self.bspline_basis.num_phase_points

        for n in range(start_n, max_num_control_points + 1):
            # Update basis
            self.bspline_basis = BsplineBasisClamped(
                degree=original_degree,
                num_control_points=n,
                num_phase_points=original_num_phase,
            )

            # Reset control points (shape changes)
            self.control_points = None
            self.boundary_derivatives_set = False

            # Fit
            try:
                cps = self.fit_to_trajectory(
                    traj_to_fit,
                    H_initial,
                    H_final,
                    dH_dt_initial,
                    dH_dt_final,
                    d2H_dt2_initial,
                    d2H_dt2_final,
                )
            except Exception:
                continue

            # Evaluate
            traj_pred = self.get_trajectory()

            # Compute MSE
            if trajectory.H is not None:
                mse_trans = jnp.mean((trajectory.H.translation() - traj_pred.H.translation()) ** 2)
                # Rotation error (geodesic distance squared)
                rel_rot = trajectory.H.rotation().inverse().multiply(traj_pred.H.rotation())
                mse_rot = jnp.mean(rel_rot.log() ** 2)
                mse = mse_trans + mse_rot
            else:
                mse = float("inf")

            if mse < min_mse:
                min_mse = mse
                best_cps = cps
                best_n = n

            if mse < mse_threshold:
                break

        # Ensure we end up with the best configuration
        if self.num_control_points != best_n:
            self.bspline_basis = BsplineBasisClamped(
                degree=original_degree,
                num_control_points=best_n,
                num_phase_points=original_num_phase,
            )
            self.set_control_points(best_cps)

        return self.control_points


if __name__ == "__main__":
    bmp = BsplineMPRn(degree=4, num_control_points=12, num_phase_points=512, total_duration=7.0)
    control_points = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], 2, axis=-1)
    key = jax.random.PRNGKey(0)
    # add some noise
    control_points = control_points.at[1:-1].add(0.025 * jax.random.normal(key, shape=control_points[1:-1].shape))
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    bmp.set_boundary_conditions(q_initial=control_points[0], q_final=control_points[-1])
    trajectory = bmp.get_trajectory()
