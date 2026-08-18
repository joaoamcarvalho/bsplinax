from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from bsplinax.bspline import BsplineBasisClamped
from bsplinax.phase_time import PhaseTime, PhaseTimeLinear
from .utils import assert_batch_shape, linear_regression


def maybe_index(x, idx):
    return None if x is None else x[idx]


@dataclass
class TrajectoryRn:
    """A sampled Euclidean trajectory with an explicit derivative domain.

    ``q`` is independent of the parameterization. The derivative fields are
    interpreted according to ``domain``: ``"phase"`` means
    derivatives with respect to ``s`` and ``"time"`` means derivatives with
    respect to ``t``.
    """

    q: Optional[torch.Tensor] = None
    dq: Optional[torch.Tensor] = None
    ddq: Optional[torch.Tensor] = None
    dddq: Optional[torch.Tensor] = None
    domain: Literal["phase", "time"] = "time"

    def __post_init__(self) -> None:
        if self.domain not in ("phase", "time"):
            raise ValueError("domain must be 'phase' or 'time'")

    def __getitem__(self, idx) -> "TrajectoryRn":
        return TrajectoryRn(
            q=maybe_index(self.q, idx),
            dq=maybe_index(self.dq, idx),
            ddq=maybe_index(self.ddq, idx),
            dddq=maybe_index(self.dddq, idx),
            domain=self.domain,
        )


def create_trajectory_rn(positions: torch.Tensor) -> TrajectoryRn:
    """
    Helper to create a TrajectoryRn from positions.

    Args:
        positions: (*add_dims, Timesteps, D) array of positions.

    Returns:
        TrajectoryRn.
    """
    positions = torch.as_tensor(positions)
    return TrajectoryRn(q=positions)


class BsplineMP:
    """Base class for B-spline movement primitives."""

    def __init__(
        self,
        control_points: Optional[torch.Tensor] = None,
        phase_time: Optional["PhaseTime"] = None,
        phase_time_cls: type["PhaseTime"] = PhaseTimeLinear,
        phase_time_kwargs: Optional[dict] = {},
        *args,
        **kwargs,
    ):
        """
        Args:
            control_points :  Optional (*add_dim, number of control points, degree of freedom)
            phase_time: Optinal Phase Time object
            phase_time_cls:  Default cls: PhaseTimeLinear -> will be ignored if phase_time initaliation already provided
            phase_time_kwargs: kwargs for phase_time_cls

        """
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
        self.batch_shape = None

    @property
    def degree(self) -> int:
        return self.bspline_basis.degree

    @property
    def num_control_points(self) -> int:
        return self.bspline_basis.num_control_points

    def set_control_points(self, control_points: torch.Tensor):
        """
        Args:
          control_points: [*add_dim, number of control points, degree of freedom]
        """
        self.control_points = control_points
        self.batch_shape = control_points.shape[:-2]  # Now we expect everything to have this batch shape
        assert len(self.batch_shape) > 0, f"Expected non-empty batch dimensions, got shape {control_points.shape}"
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

            def pad_array(cp: torch.Tensor) -> torch.Tensor:
                # cp shape: (*add_dim, num_ctrl, dim)
                head = cp[..., :1, :]
                tail = cp[..., -1:, :]
                front_pad = head.repeat_interleave(self.pad_size, dim=-2)
                back_pad = tail.repeat_interleave(self.pad_size, dim=-2)
                middle = cp[..., 1:-1, :].clone()
                return torch.cat([head, front_pad, middle, back_pad, tail], dim=-2)

            self.control_points = pad_array(self.control_points)
            num_control_points = self.control_points.shape[-2]

            # Don't compute basis again if it is already set for num_control_points
            if num_control_points != self.num_control_points:
                self.bspline_basis.get_basis_functions(num_control_points)

            self.boundary_derivatives_set = True

    def _get_closest_time_index(self, t: torch.Tensor) -> torch.LongTensor:
        """
        Get the index of the closest time point in the phase time to each value in t.
        t: tensor of shape [*add_dim]
        returns: LongTensor of shape [*add_dim] with the closest indices
        """
        assert ((t >= 0.0) & (t <= self.phase_time.total_duration)).all(), (
            f"t values outside [0, {self.phase_time.total_duration}]"
        )

        # phase_time.tt has shape [T] (time grid)
        tt = self.phase_time.tt  # [T]

        # Add extra dims at the end of t so broadcast works
        # t shape: [...], tt shape: [T] → expands to [..., T]
        diffs = torch.abs(tt - t.unsqueeze(-1))

        # get indices of the minimum distance along the time axis
        idx = torch.argmin(diffs, dim=-1)  # shape: same as t

        return idx.long()

    def _apply_boundary_derivatives_vector(
        self,
        control_points: torch.Tensor,
        dq_dt_initial: Optional[torch.Tensor],
        dq_dt_final: Optional[torch.Tensor],
        d2q_dt2_initial: Optional[torch.Tensor],
        d2q_dt2_final: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """
        Enforce boundary velocity and acceleration conditions on vector-valued control points.

        - control_points: [*add_dim, num_ctrl, dof]
        - dq_dt_*:        [*add_dim, dof]
        - d2q_dt2_*:      [*add_dim, dof]
        """
        assert control_points is not None
        dim = control_points.shape[-1]
        batch_shape = self.batch_shape

        def default_like(x):
            if x is None:
                return torch.zeros(batch_shape + (dim,), dtype=control_points.dtype, device=control_points.device)
            return x

        # Defaults to zeros if not provided
        dq_dt_initial = default_like(dq_dt_initial)
        dq_dt_final = default_like(dq_dt_final)
        d2q_dt2_initial = default_like(d2q_dt2_initial)
        d2q_dt2_final = default_like(d2q_dt2_final)

        # Phase rate r(s) = ds/dt and its phase derivative.
        ds_dt_initial = self.phase_time.r[0]
        ds_dt_final = self.phase_time.r[-1]
        dr_ds_initial = self.phase_time.dr_ds[0]
        dr_ds_final = self.phase_time.dr_ds[-1]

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
        dq_ds_initial = dq_dt_initial / ds_dt_initial
        dq_ds_final = dq_dt_final / ds_dt_final

        # We must not do in-place ops that break autograd; create a copy
        cp = control_points.clone()

        # Set first derivative constraints (indices 1 and -2)
        cp[..., 1, :] = cp[..., 0, :] - dq_ds_initial / dB0
        cp[..., -2, :] = cp[..., -1, :] - dq_ds_final / dBT

        # Convert d2q/dt2 to d2q/ds2 using d2s/dt2 = dr/ds * ds/dt.
        d2q_ds2_initial = (d2q_dt2_initial - dq_ds_initial * dr_ds_initial * ds_dt_initial) / ds_dt_initial**2
        d2q_ds2_final = (d2q_dt2_final - dq_ds_final * dr_ds_final * ds_dt_final) / ds_dt_final**2

        # Set second derivative constraints (indices 2 and -3)
        cp[..., 2, :] = (d2q_ds2_initial - d2B00 * cp[..., 0, :] - d2B01 * cp[..., 1, :]) / d2B02
        cp[..., -3, :] = (d2q_ds2_final - d2BTT * cp[..., -1, :] - d2BTm1 * cp[..., -2, :]) / d2BTm2

        return cp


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
        # [*add_dim, num_ctrl, dof]
        return self.control_points.shape[-1]

    def set_boundary_conditions(
        self,
        q_initial: Optional[torch.Tensor] = None,
        q_final: Optional[torch.Tensor] = None,
        dq_dt_initial: Optional[torch.Tensor] = None,
        dq_dt_final: Optional[torch.Tensor] = None,
        d2q_dt2_initial: Optional[torch.Tensor] = None,
        d2q_dt2_final: Optional[torch.Tensor] = None,
    ):
        """Sets boundary conditions for the B-spline movement primitive.
        Defaults derivatives to zero if not specified.
        - q_*:        [*add_dim, dof] in time units
        - dq_dt_*:    [*add_dim, dof] in time units
        - d2q_dt2_*:  [*add_dim, dof] in time units

        """
        assert self.control_points is not None

        # Set initial and final positions
        if q_initial is not None:
            cp = self.control_points.clone()
            cp[..., 0, :] = q_initial
            self.control_points = cp
        if q_final is not None:
            cp = self.control_points.clone()
            cp[..., -1, :] = q_final
            self.control_points = cp

        # Shared helper for velocity and acceleration boundary conditions
        updated = self._apply_boundary_derivatives_vector(
            self.control_points, dq_dt_initial, dq_dt_final, d2q_dt2_initial, d2q_dt2_final
        )
        self.control_points = updated

    def fit_to_trajectory(
        self,
        trajectory: TrajectoryRn,
        q_initial: Optional[torch.Tensor] = None,
        q_final: Optional[torch.Tensor] = None,
        dq_dt_initial: Optional[torch.Tensor] = None,
        dq_dt_final: Optional[torch.Tensor] = None,
        d2q_dt2_initial: Optional[torch.Tensor] = None,
        d2q_dt2_final: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Fit control points to time-parameterized trajectory data.

        The ``dq`` and ``ddq`` fields must be derivatives with respect to
        time. They are converted to phase derivatives before fitting the
        B-spline path. Position-only data is independent of the derivative
        domain.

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
        has_derivatives = any(value is not None for value in (trajectory.dq, trajectory.ddq, trajectory.dddq))
        if trajectory.domain != "time" and has_derivatives:
            raise ValueError("fit_to_trajectory expects trajectory derivatives with respect to time")
        if trajectory.dddq is not None:
            raise ValueError("fit_to_trajectory does not support third-derivative observations")

        data_rows = []
        data_rhs = []

        if self.batch_shape is None:
            self.batch_shape = trajectory.q.shape[:-2]  # [*add_dim, timesteps, dof]
        batch_shape = self.batch_shape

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

        B_data = torch.cat(data_rows, dim=0)  # shape (M, n_ctrl)
        p_data = torch.cat(
            data_rhs, dim=-2
        )  # shape (*add_dim, M,  dof) Concatenate along timestep dimension , i.e [*add_dim, timesteps, dof]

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
            # unconstrained least-squares: minimize ||B_data w - p_data||^2
            # linear_regression returns an object; x solution in .solution in PyTorch 2.x
            sol = linear_regression(B_data[(None,) * len(self.batch_shape) + (...,)], p_data, rcond=None, driver="gels")
            control_points = sol  # [*add_dim, n_ctrl, dof]
        else:
            constraint_matrix = torch.stack(constraint_rows, dim=0)  # (k, n_ctrl) k: constraints
            constraint_targets_matrix = torch.stack(constraint_targets, dim=0)  # (k, *add_dim, dof)
            constraint_targets_matrix = constraint_targets_matrix.permute(
                *torch.arange(1, len(batch_shape) + 1), 0, -1
            )  # shape (*add_dim, k, dof)

            control_points_constraints = linear_regression(
                constraint_matrix[(None,) * len(self.batch_shape) + (...,)],
                constraint_targets_matrix,
                rcond=None,
                driver="gels",
            )

            residual = p_data - B_data @ control_points_constraints

            q_full, _ = torch.linalg.qr(constraint_matrix.T, mode="complete")
            null_basis = q_full[
                :, constraint_matrix.shape[-2] :
            ]  # The columns [rank(A):] of Q form the null space of the constraint_matrix A
            if null_basis.shape[-1] == 0:
                control_points = control_points_constraints
            else:
                correction = linear_regression(
                    (B_data @ null_basis)[(None,) * len(self.batch_shape) + (...,)],
                    residual,
                    rcond=None,
                    driver="gels",
                )
                control_points = control_points_constraints + null_basis @ (correction)

        self.set_control_points(control_points)  # [*add_dim, n_ctrl, dof]
        return control_points

    def fit(
        self,
        trajectory: TrajectoryRn,
        adaptive: bool = False,
        max_num_control_points: int = 20,
        mse_threshold: float = 1e-4,
        use_velocity: bool = False,
        q_initial: Optional[torch.Tensor] = None,
        q_final: Optional[torch.Tensor] = None,
        dq_dt_initial: Optional[torch.Tensor] = None,
        dq_dt_final: Optional[torch.Tensor] = None,
        d2q_dt2_initial: Optional[torch.Tensor] = None,
        d2q_dt2_final: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
            traj_to_fit = TrajectoryRn(q=trajectory.q, domain=trajectory.domain)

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
            traj_pred = self.get_time_trajectory()

            # Compute MSE (Position only)
            if trajectory.q is not None:
                mse = torch.mean((trajectory.q - traj_pred.q) ** 2).item()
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
        t: torch.Tensor,
        q: Optional[torch.Tensor],
        dq_dt: Optional[torch.Tensor] = None,
        d2q_dt2: Optional[torch.Tensor] = None,
        control_points: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Find the closest (in L2-norm) control points such that the B-spline
        trajectory satisfies position/velocity/acceleration constraints at time t.

        min_w ||w - w0||^2
        s.t. A w = c
        w0: current control points
        A: basis functions evaluated at phase s(t)
        c: constraint values (position/velocity/acceleration -> [*add_dim, dof])
        """
        if control_points is None:
            control_points = self.control_points
        assert control_points is not None

        idx: torch.LongTensor = self._get_closest_time_index(t)  # shape [*add_dim]
        batch_shape = self.batch_shape if self.batch_shape is not None else tuple(idx.shape)

        rows = []
        rhs = []

        # for allowing correct broadcasting
        r = self.phase_time.r[idx].unsqueeze(-1)  # [*add_dim, 1]
        dr_ds = self.phase_time.dr_ds[idx].unsqueeze(-1)  # [*add_dim, 1]

        # Position constraint
        if q is not None:
            assert_batch_shape("q", q, batch_shape)
            rows.append(self.bspline_basis.B[idx])
            rhs.append(q)

        # Velocity constraint
        if dq_dt is not None:
            assert_batch_shape("dq_dt", dq_dt, batch_shape)
            rows.append(self.bspline_basis.dB_ds[idx])
            dq_ds = dq_dt / r
            rhs.append(dq_ds)

        # Acceleration constraint
        if d2q_dt2 is not None:
            assert dq_dt is not None, "Velocity dq_dt must be provided if acceleration constraint is specified."
            assert_batch_shape("d2q_dt2", d2q_dt2, batch_shape)
            rows.append(self.bspline_basis.d2B_ds2[idx])
            dq_ds = dq_dt / r
            d2q_ds2 = (d2q_dt2 - dq_ds * dr_ds * r) / (r**2)
            rhs.append(d2q_ds2)

        # Basis matrix A and constraints vector c
        A = torch.stack(rows, dim=0)  # [ k, *add_dim, n_ctrl] k contraints
        c = torch.stack(rhs, dim=0)  # [k, *add_dim, dof]

        perm = list(range(1, 1 + len(batch_shape))) + [0, -1]
        A = A.permute(*perm)  # shape (*add_dim, k, n_ctrl)
        c = c.permute(*perm)  # shape (*add_dim, k, dof)

        # Compute correction
        clamped_size = self.pad_size + 1
        A_sub = A[..., :, clamped_size:-clamped_size]  # (*batch_shape, k, n_ctrl_unclamped)
        cp_sub = control_points[..., clamped_size:-clamped_size, :]  # (*batch_shape, n_ctrl_unclamped, dof)

        Aw0 = A_sub @ cp_sub  # Exclude clamped control points: shape [*add_dim, k, dof]
        delta = c - Aw0

        # Minimal-norm solution of A * correction = delta
        correction = linear_regression(A_sub, delta, driver="gels")  # [*add_dim, n_ctrl_unclamped, dof]

        # Update control points safely
        cp_new = control_points.clone()
        cp_new[..., clamped_size:-clamped_size, :] = cp_new[..., clamped_size:-clamped_size, :] + correction
        self.control_points = cp_new
        return self.control_points

    def get_phase_trajectory(self, control_points: Optional[torch.Tensor] = None) -> TrajectoryRn:
        """Evaluate position and its derivatives with respect to phase ``s``."""
        if control_points is None:
            control_points = self.control_points
        return TrajectoryRn(
            q=self.bspline_basis.evaluate(control_points),
            dq=self.bspline_basis.evaluate(control_points, derivative_order=1),
            ddq=self.bspline_basis.evaluate(control_points, derivative_order=2),
            dddq=self.bspline_basis.evaluate(control_points, derivative_order=3),
            domain="phase",
        )

    def get_time_trajectory(self, control_points: Optional[torch.Tensor] = None) -> TrajectoryRn:
        r"""Evaluate position and its derivatives with respect to time ``t``.

        The phase rate is ``r(s) = ds/dt``. The conversion uses the chain
        rule, including all terms through the third time derivative.
        """
        phase = self.get_phase_trajectory(control_points)
        ds_dt = self.phase_time.r[..., None]
        d2s_dt2 = self.phase_time.dr_ds[..., None] * ds_dt
        d3s_dt3 = self.phase_time.d2r_ds2[..., None] * ds_dt**2 + self.phase_time.dr_ds[..., None] ** 2 * ds_dt

        return TrajectoryRn(
            q=phase.q,
            dq=phase.dq * ds_dt,
            ddq=phase.ddq * ds_dt**2 + phase.dq * d2s_dt2,
            dddq=phase.dddq * ds_dt**3 + 3.0 * phase.ddq * ds_dt * d2s_dt2 + phase.dq * d3s_dt3,
            domain="time",
        )

    def get_trajectory(self, control_points: Optional[torch.Tensor] = None, in_phase: bool = False) -> TrajectoryRn:
        """Evaluate a trajectory.

        This compatibility method defaults to time derivatives. Prefer
        :meth:`get_time_trajectory` or :meth:`get_phase_trajectory` in new
        code so the derivative domain is explicit at the call site.
        """
        if in_phase:
            return self.get_phase_trajectory(control_points)
        return self.get_time_trajectory(control_points)


if __name__ == "__main__":
    bmp = BsplineMPRn(degree=4, num_control_points=12, num_phase_points=512, total_duration=7.0)
    control_points = torch.repeat_interleave(torch.linspace(0, 1, bmp.num_control_points)[:, None], repeats=2, dim=-1)
    # small noise
    control_points = control_points.clone()
    control_points[1:-1] = control_points[1:-1] + 0.025 * torch.randn_like(control_points[1:-1])
    control_points = control_points[None, ...]  # Now, BsplineMP always expects at least one batch dimension
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    bmp.set_boundary_conditions(q_initial=control_points[..., 0, :], q_final=control_points[..., -1, :])
    trajectory = bmp.get_time_trajectory()
    print("Trajectory q shape:", trajectory.q.shape)
