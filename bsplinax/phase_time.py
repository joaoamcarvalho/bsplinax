import abc
from typing import Optional

import torch


def convert_r_to_t(r: torch.Tensor) -> torch.Tensor:
    """
    Trapezoidal integration of dt(s) = 1/r(s) * ds, with r(s)=ds/dt(s) and ds = 1/N.
    Produces t[0]=0 and cumulative times at each sample.
    """
    n = r.shape[0]
    if n == 1:
        return torch.zeros_like(r)

    # ensure float math
    n_f = float(n)
    dt = 1.0 / r / n_f  # dt_k at each sample
    # Increments between consecutive samples using central (trapezoidal) rule
    increments = 0.5 * (dt[:-1] + dt[1:])  # length n-1
    t = torch.cat([torch.zeros_like(dt[:1]), torch.cumsum(increments, dim=-1)], dim=-1)  # length n
    return t


class PhaseTime(abc.ABC):
    def __init__(
        self,
        total_duration: float = 5.0,
        num_time_points: int = 248,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
        **kwargs,
    ):
        """
        total_duration: desired trajectory time T
        num_time_points: number of phase/time samples N
        device, dtype: torch device/dtype for tensors
        """
        self.total_duration = float(total_duration)
        self.num_time_points = int(num_time_points)
        self.device = device or torch.device("cpu")
        self.dtype = dtype

        # phase variable
        self.ss = torch.linspace(0.0, 1.0, self.num_time_points, device=self.device, dtype=self.dtype)
        self.ds = 1.0 / float(self.num_time_points)

        self.ratio = 1.0
        # scale r(s) so integrated time matches total_duration
        # Given r(s)=ds/dt(s), we want t_1 = T (trajectory duration)
        # But t_1 = \int_{0}^{1} dt/ds(s) ds = \int_{0}^{1} 1/r(s) ds = T_tmp
        # Adjust r(s) such that T_tmp = T
        rs_tmp = self.r_fn(self.ss)
        T_tmp = convert_r_to_t(rs_tmp)[-1].item()
        self.ratio = T_tmp / float(self.total_duration)

        # r(s)
        self.r = self._r_fn(self.ss)
        # r(s)^-1 = dt/ds(s)
        self.r_inv = 1.0 / self.r

        # derivatives wrt s, computed pointwise (like vmap(jacrev(...)) )
        # dr_ds and d2r_ds2 are torch tensors of same length as ss
        self.dr_ds = self._compute_first_derivative_over_ss()
        self.d2r_ds2 = self._compute_second_derivative_over_ss()

        # time variable
        self.tt = convert_r_to_t(self.r)

    def _r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """Implements r(s) = ds/dt as a function of s, and corrects it to match the desired duration."""
        return (self.ratio * self.r_fn(s)).to(device=self.device, dtype=self.dtype)

    @abc.abstractmethod
    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        """Implements r(s) = ds/dt as a function of s. Accepts tensor s (vector or scalar)."""
        raise NotImplementedError

    def phi_s(self, s: torch.Tensor) -> torch.Tensor:
        r"""t = \phi(s)"""
        raise NotImplementedError

    def phi_inv_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""s = \phi^{-1}(t)"""
        raise NotImplementedError

    def _compute_first_derivative_over_ss(self) -> torch.Tensor:
        """Compute dr/ds at each scalar s in self.ss using autograd (pointwise)."""
        grads = []
        for s in self.ss:
            # s is 0-dim tensor; enable grad
            s0 = s.clone().detach().to(device=self.device, dtype=self.dtype).requires_grad_(True)
            y = self._r_fn(s0)  # should be 0-dim tensor
            # y might be 0-dim; ensure grad_outputs shape matches
            # autograd.grad returns a tuple; when y scalar, this returns single scalar grad
            grad = torch.autograd.grad(outputs=y, inputs=s0, grad_outputs=torch.ones_like(y), create_graph=True)[0]
            grads.append(grad)
        return torch.stack(grads, dim=0)

    def _compute_second_derivative_over_ss(self) -> torch.Tensor:
        """Compute d2r/ds2 at each scalar s in self.ss using autograd (pointwise)."""
        grads2 = []
        for s in self.ss:
            s0 = s.clone().detach().to(device=self.device, dtype=self.dtype).requires_grad_(True)
            y = self._r_fn(s0)
            dy_ds = torch.autograd.grad(outputs=y, inputs=s0, grad_outputs=torch.ones_like(y), create_graph=True)[0]
            # second derivative
            d2y_ds2 = torch.autograd.grad(
                outputs=dy_ds, inputs=s0, grad_outputs=torch.ones_like(dy_ds), create_graph=True
            )[0]
            grads2.append(d2y_ds2)
        return torch.stack(grads2, dim=0)


class PhaseTimeLinear(PhaseTime):
    r"""Linear phase-time mapping.
    Phase and time evolving linearly with t = phi(s) = s * T, with T being the total duration.
    """

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        # r(s) = ds/dt = 1 / T  (works for scalar or vector s)
        return torch.ones_like(s, device=self.device, dtype=self.dtype) / float(self.total_duration)

    def phi_s(self, s: torch.Tensor) -> torch.Tensor:
        return s * float(self.total_duration)

    def phi_inv_t(self, t: torch.Tensor) -> torch.Tensor:
        return t / float(self.total_duration)


class PhaseTimeParabola(PhaseTime):
    r"""Parabola phase-time mapping.
    Prevents the velocity and acceleration changing abruptly at the start and end of the trajectory.
    """

    def __init__(self, c1: float = -5.0, c2: float = 1.0, **kwargs):
        assert c1 < 0, "c1 must be less than 0"
        assert 0 < c2 <= 1.0, "c2 must be between 0 and 1"
        self.c1 = float(c1)
        self.c2 = float(c2)
        super().__init__(**kwargs)

    def r_fn(self, s: torch.Tensor) -> torch.Tensor:
        # c1 * s * (s - 1) + 1/(c2*T)
        # works for vector or scalar s
        return (self.c1 * s * (s - 1.0) + 1.0 / (self.c2 * float(self.total_duration))).to(
            device=self.device, dtype=self.dtype
        )

    # Optionally implement phi_s and phi_inv_t; they require integrating/inverting phi(s).
    # For now, leave them unimplemented if not needed.


if __name__ == "__main__":
    # simple smoke tests
    rs = torch.ones(248, dtype=torch.float32) / 5.0
    t = convert_r_to_t(rs)
    print("t.shape:", t.shape, "t[-1]:", float(t[-1].item()))

    phase_time_linear = PhaseTimeLinear(total_duration=5.0, num_time_points=1024)
    print("Linear: r[0:5]:", phase_time_linear.r[:5].cpu().numpy(), "tt[-1]:", float(phase_time_linear.tt[-1].item()))

    phase_time_parabola = PhaseTimeParabola(trajectory_duration=5.0, num_time_points=1024)
    print(
        "Parabola: r[0:5]:",
        phase_time_parabola.r[:5].cpu().numpy(),
        "tt[-1]:",
        float(phase_time_parabola.tt[-1].item()),
    )
