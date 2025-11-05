import jax
import jax.numpy as jnp
from flax import struct

from bsplinax.bspline import BsplineBasisClamped
from bsplinax.phase_time import PhaseTime, PhaseTimeLinear

from jaxlie import SO3, SE3

from bsplinax.utils import validate_rotation_singularities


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

    @property
    def degree(self) -> int:
        return self.bspline_basis.degree

    @property
    def num_control_points(self) -> int:
        return self.bspline_basis.num_control_points

    def set_control_points(self, control_points: jnp.ndarray | SE3 = None):
        self.control_points = control_points

    def set_boundary_derivatives_to_zero(self, up_to_order: int = 2):
        # Repeat control points to set the initial and final derivatives up to given order to zero
        # By default, this sets initial and final velocities/accelerations/... to zero
        assert self.control_points is not None

        # Assert that up_to_order is valid
        assert 1 <= up_to_order <= self.degree, f"up_to_order={up_to_order} must be in [1, {self.degree}]"

        # Generate indices: [1, 2, ..., up_to_order]
        indices = jnp.arange(1, up_to_order + 1)

        if isinstance(self.control_points, SE3):
            # Handle SE3 control points
            # Build update function that pads control points
            def pad_control_points(cp):
                result = cp.at[indices].set(cp[0])
                result = result.at[-(indices + 1)].set(cp[-1])
                return result

            self.control_points = jax.tree_util.tree_map(pad_control_points, self.control_points)
        else:
            # Handle regular jnp.ndarray control points
            self.control_points = self.control_points.at[indices].set(self.control_points[0])
            self.control_points = self.control_points.at[-(indices + 1)].set(self.control_points[-1])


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

        # Set initial and final velocities
        if dq_dt_initial is None:
            dq_dt_initial = jnp.zeros(self.num_dof)
        dp_ds_initial = dq_dt_initial / self.phase_time.r[0]
        self.control_points = self.control_points.at[1].set(
            self.control_points[0] - dp_ds_initial / self.bspline_basis.dB_ds[0, 0]
        )
        if dq_dt_final is None:
            dq_dt_final = jnp.zeros(self.num_dof)
        dp_ds_final = dq_dt_final / self.phase_time.r[-1]
        self.control_points = self.control_points.at[-2].set(
            self.control_points[-1] - dp_ds_final / self.bspline_basis.dB_ds[-1, -1]
        )

        # Set initial and final accelerations
        if d2q_dt2_initial is None:
            d2q_dt2_initial = jnp.zeros(self.num_dof)
        d2p_ds2_initial = (d2q_dt2_initial - dp_ds_initial * self.phase_time.dr_ds[0] * self.phase_time.r[0]) / (
            self.phase_time.r[0] ** 2
        )
        self.control_points = self.control_points.at[2].set(
            (
                d2p_ds2_initial
                - self.bspline_basis.d2B_ds2[0, 0] * self.control_points[0]
                - self.bspline_basis.d2B_ds2[0, 1] * self.control_points[1]
            )
            / self.bspline_basis.d2B_ds2[0, 2]
        )
        if d2q_dt2_final is None:
            d2q_dt2_final = jnp.zeros(self.num_dof)
        d2p_ds2_final = (d2q_dt2_final - dp_ds_final * self.phase_time.dr_ds[-1] * self.phase_time.r[-1]) / (
            self.phase_time.r[-1] ** 2
        )
        self.control_points = self.control_points.at[-3].set(
            (
                d2p_ds2_final
                - self.bspline_basis.d2B_ds2[-1, -1] * self.control_points[-1]
                - self.bspline_basis.d2B_ds2[-1, -2] * self.control_points[-2]
            )
            / self.bspline_basis.d2B_ds2[-1, -3]
        )

    def set_constraint_at_time(
        self,
        t: float,
        q: jnp.ndarray,
        dq_dt: jnp.ndarray = None,
        d2q_dt2: jnp.ndarray = None,
        control_points: jnp.ndarray = None,
    ) -> jnp.ndarray:
        """Find the closest (in L2-norm) control points such that the B-spline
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

        # Index of closest time
        assert 0.0 <= t <= self.phase_time.total_duration, f"t={t} outside [0, {self.phase_time.total_duration}]"
        idx = jnp.argmin(jnp.abs(self.phase_time.tt - t))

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
        Aw0 = A @ control_points
        delta = c - Aw0
        # Minimal-norm solution of A * correction = delta
        correction = jnp.linalg.lstsq(A, delta, rcond=None)[0]

        # Update control points
        control_points_new = control_points + correction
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
    """B-spline movement primitive over SO(3)xR3.

    Control points are stored as batched SE3 objects.

    Even though the control points are in SE3, the Bspline and the interpolation is defined over a single the tangent space so(3)xR3.
    The interpolation in so(3) is done on the tangent space of the first control point rotation.
    Note that this implementation is different from the cumulative Bspline defined in SO(3).

    See the following references for motivations to separate SE(3) into SO(3)xR3:
    - https://journals.sagepub.com/doi/full/10.1177/0278364919839765
    - https://openaccess.thecvf.com/content_CVPR_2020/papers/Sommer_Efficient_Derivative_Computation_for_Cumulative_B-Splines_on_Lie_Groups_CVPR_2020_paper.pdf
    - https://arxiv.org/pdf/2405.17278
    """

    def __init__(
        self,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

    @property
    def num_dof_rotation(self) -> int:
        return 3  # so(3) rotation

    @property
    def num_dof_translation(self) -> int:
        return 3  # R3 translation

    @property
    def num_dof(self) -> int:
        return 6  # 3 for rotation (so(3)) + 3 for translation

    def set_boundary_conditions(
        self,
        H_initial: SE3 = None,
        H_final: SE3 = None,
        dH_dt_initial: jnp.ndarray = None,  # [angular_vel, linear_vel]
        dH_dt_final: jnp.ndarray = None,  # [angular_vel, linear_vel]
        d2H_dt2_initial: jnp.ndarray = None,  # [angular_accel, linear_accel]
        d2H_dt2_final: jnp.ndarray = None,  # [angular_accel, linear_accel]
    ):
        """
        Sets boundary conditions for the B-spline movement primitive.
        Defaults derivatives to zero if not specified.

        We assume that the inputs dH_dt and d2H_dt2 are given in the tangent space so(3)xR3, centered at the rotation of the first control point.
        """
        assert self.control_points is not None

        # Set initial and final poses
        if H_initial is not None:
            # Update control_points at index 0
            self.control_points = jax.tree_util.tree_map(
                lambda cp, hi: cp.at[0].set(hi), self.control_points, H_initial
            )

        if H_final is not None:
            # Update control_points at index -1
            self.control_points = jax.tree_util.tree_map(lambda cp, hf: cp.at[-1].set(hf), self.control_points, H_final)

        # Build in so(3) x R3
        rotation_base = SO3(self.control_points.rotation().wxyz[0])
        log_rotations = rotation_base.inverse().multiply(self.control_points.rotation()).log()
        translations = self.control_points.translation()

        # Validate no singularities
        validate_rotation_singularities(log_rotations)

        if dH_dt_initial is None:
            dH_dt_initial = jnp.zeros(6)
        dH_ds_angular_vel_initial = dH_dt_initial[:3] / self.phase_time.r[0]
        dH_ds_linear_vel_initial = dH_dt_initial[3:] / self.phase_time.r[0]

        log_rotations = log_rotations.at[1].set(
            log_rotations[0] - dH_ds_angular_vel_initial / self.bspline_basis.dB_ds[0, 0]
        )

        translations = translations.at[1].set(
            translations[0] - dH_ds_linear_vel_initial / self.bspline_basis.dB_ds[0, 0]
        )

        if dH_dt_final is None:
            dH_dt_final = jnp.zeros(6)
        dH_ds_angular_vel_final = dH_dt_final[:3] / self.phase_time.r[-1]
        dH_ds_linear_vel_final = dH_dt_final[3:] / self.phase_time.r[-1]

        log_rotations = log_rotations.at[-2].set(
            log_rotations[-1] - dH_ds_angular_vel_final / self.bspline_basis.dB_ds[-1, -1]
        )
        translations = translations.at[-2].set(
            translations[-1] - dH_ds_linear_vel_final / self.bspline_basis.dB_ds[-1, -1]
        )

        # Set accelerations
        if d2H_dt2_initial is None:
            d2H_dt2_initial = jnp.zeros(6)
        d2H_ds_angular_accel_initial = (
            d2H_dt2_initial[:3] - dH_ds_angular_vel_initial * self.phase_time.dr_ds[0] * self.phase_time.r[0]
        ) / (self.phase_time.r[0] ** 2)
        d2H_ds_linear_accel_initial = (
            d2H_dt2_initial[3:] - dH_ds_linear_vel_initial * self.phase_time.dr_ds[0] * self.phase_time.r[0]
        ) / (self.phase_time.r[0] ** 2)

        log_rotations = log_rotations.at[2].set(
            (
                d2H_ds_angular_accel_initial
                - self.bspline_basis.d2B_ds2[0, 0] * log_rotations[0]
                - self.bspline_basis.d2B_ds2[0, 1] * log_rotations[1]
            )
            / self.bspline_basis.d2B_ds2[0, 2]
        )
        translations = translations.at[2].set(
            (
                d2H_ds_linear_accel_initial
                - self.bspline_basis.d2B_ds2[0, 0] * translations[0]
                - self.bspline_basis.d2B_ds2[0, 1] * translations[1]
            )
            / self.bspline_basis.d2B_ds2[0, 2]
        )

        if d2H_dt2_final is None:
            d2H_dt2_final = jnp.zeros(6)
        d2H_ds_angular_accel_final = (
            d2H_dt2_final[:3] - dH_ds_angular_vel_final * self.phase_time.dr_ds[-1] * self.phase_time.r[-1]
        ) / (self.phase_time.r[-1] ** 2)
        d2H_ds_linear_accel_final = (
            d2H_dt2_final[3:] - dH_ds_linear_vel_final * self.phase_time.dr_ds[-1] * self.phase_time.r[-1]
        ) / (self.phase_time.r[-1] ** 2)

        log_rotations = log_rotations.at[-3].set(
            (
                d2H_ds_angular_accel_final
                - self.bspline_basis.d2B_ds2[-1, -1] * log_rotations[-1]
                - self.bspline_basis.d2B_ds2[-1, -2] * log_rotations[-2]
            )
            / self.bspline_basis.d2B_ds2[-1, -3]
        )
        translations = translations.at[-3].set(
            (
                d2H_ds_linear_accel_final
                - self.bspline_basis.d2B_ds2[-1, -1] * translations[-1]
                - self.bspline_basis.d2B_ds2[-1, -2] * translations[-2]
            )
            / self.bspline_basis.d2B_ds2[-1, -3]
        )

        # Validate updated rotations
        validate_rotation_singularities(log_rotations)

        # Reconstruct batched SE3 objects
        self.control_points = SE3.from_rotation_and_translation(
            rotation=rotation_base.multiply(SO3.exp(log_rotations)), translation=translations
        )

    def set_constraint_at_time(
        self,
        t: float,
        H: SE3 = None,
        dH_dt: jnp.ndarray = None,  # [angular_vel, linear_vel]
        d2H_dt2: jnp.ndarray = None,  # [angular_accel, linear_accel]
        control_points: SE3 = None,
    ) -> None:
        """Find the closest (in L2-norm) control points such that the B-spline
        trajectory satisfies pose/velocity/acceleration constraints at time t.

        Constraints are specified in so(3) x R3 tangent space.

        min_w ||w - w0||^2
        s.t. A w = c
        w0: current control points (in so(3) x R3)
        A: basis functions evaluated at phase s(t)
        c: constraint values (pose/velocity/acceleration in tangent space)
        """
        if control_points is None:
            control_points = self.control_points
        assert control_points is not None

        # Index of closest time
        assert 0.0 <= t <= self.phase_time.total_duration, f"t={t} outside [0, {self.phase_time.total_duration}]"
        idx = jnp.argmin(jnp.abs(self.phase_time.tt - t))

        # Convert control points to so(3) x R3
        rotation_base = SO3(control_points.rotation().wxyz[0])
        log_rotations = rotation_base.inverse().multiply(control_points.rotation()).log()
        translations = control_points.translation()

        # Validate no singularities
        validate_rotation_singularities(log_rotations)

        log_rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)

        rows = []
        rhs = []

        # Pose constraint (in so(3) x R3)
        if H is not None:
            rows.append(self.bspline_basis.B[idx])
            h_constraint = jnp.concatenate(
                [rotation_base.inverse().multiply(H.rotation()).log(), H.translation()], axis=-1
            )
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
        Aw0 = A @ log_rot_trans
        delta = c - Aw0
        # Minimal-norm solution of A * correction = delta
        correction = jnp.linalg.lstsq(A, delta, rcond=None)[0]

        # Update control points in so(3) x R3
        log_rot_trans_new = log_rot_trans + correction

        # Validate updated rotations
        validate_rotation_singularities(log_rot_trans_new[..., :3])

        # Convert back to SE3
        self.control_points = SE3.from_rotation_and_translation(
            rotation=rotation_base.multiply(SO3.exp(log_rot_trans_new[..., :3])), translation=log_rot_trans_new[..., 3:]
        )

    def get_trajectory(self, control_points: SE3 = None, in_phase: bool = False) -> TrajectorySE3:
        # The interpolation is done in so(3) x R3
        # We use the first control rotation as reference for the tangent space
        if control_points is None:
            control_points = self.control_points

        rotation_base = SO3(control_points.rotation().wxyz[0])  # Reference rotation for tangent space
        log_rotations = rotation_base.inverse().multiply(self.control_points.rotation()).log()
        translations = self.control_points.translation()

        # Validate no singularities
        validate_rotation_singularities(log_rotations)

        log_rot_trans = jnp.concatenate([log_rotations, translations], axis=-1)

        h = self.bspline_basis.B @ log_rot_trans
        dh_ds = self.bspline_basis.dB_ds @ log_rot_trans
        d2h_ds2 = self.bspline_basis.d2B_ds2 @ log_rot_trans
        d3h_ds3 = self.bspline_basis.d3B_ds3 @ log_rot_trans

        # Map from so(3)xR3 to SE(3)
        H = SE3.from_rotation_and_translation(
            rotation=rotation_base.multiply(SO3.exp(h[..., :3])),
            translation=h[..., 3:],
        )

        if in_phase:
            return TrajectorySE3(H=H, dH=dh_ds, ddH=d2h_ds2, dddH=d3h_ds3)

        r_s = self.phase_time.r[..., None]
        dr_ds = self.phase_time.dr_ds[..., None]
        d2r_ds2 = self.phase_time.d2r_ds2[..., None]

        # Use left Jacobian for proper angular velocity transformation
        # For each timestep, compute J_left @ dh_ds[angular]
        omega_tangent = dh_ds[..., :3]  # Angular velocity in tangent space
        v_linear = dh_ds[..., 3:]  # Linear velocity (unchanged)

        # Compute left Jacobian for each rotation along trajectory
        # J_left maps tangent space velocities to body frame angular velocities
        def compute_left_jacobian(theta_vec):
            """Left Jacobian of SO(3) exponential map."""
            theta = jnp.linalg.norm(theta_vec)

            # Handle small angles with Taylor expansion
            theta_small = theta < 1e-6

            # For small angles: J ≈ I + 0.5 * [theta]_x
            J_small = jnp.eye(3) + 0.5 * SO3.hat(theta_vec)

            # For regular angles: J = I + ((1-cos(theta))/theta^2) * [theta]_x + ((theta-sin(theta))/theta^3) * [theta]_x^2
            k = theta_vec / theta
            K = SO3.hat(k)
            J_regular = jnp.eye(3) + ((1 - jnp.cos(theta)) / theta) * K + ((theta - jnp.sin(theta)) / theta) * (K @ K)

            return jnp.where(theta_small, J_small, J_regular)

        # Vectorized Jacobian computation for all trajectory points
        J_left = jax.vmap(compute_left_jacobian)(h[..., :3])

        # Transform angular velocities: omega_body = J_left @ omega_tangent
        omega_body = jnp.einsum("...ij,...j->...i", J_left, omega_tangent)

        # Combine angular and linear velocities
        dH_corrected = jnp.concatenate([omega_body, v_linear], axis=-1)

        return TrajectorySE3(
            H=H,
            dH=dH_corrected * r_s,
            ddH=d2h_ds2 * r_s**2 + dh_ds * dr_ds * r_s,
            dddH=d3h_ds3 * r_s**3 + 3 * d2h_ds2 * dr_ds * r_s**2 + dh_ds * d2r_ds2 * r_s**2 + dh_ds * dr_ds**2 * r_s,
        )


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
