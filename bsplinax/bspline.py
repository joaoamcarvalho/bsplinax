import abc
from functools import partial

import torch
from typing import Optional

torch.set_float32_matmul_precision("high")


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Safe division: return (num/den) but zero where den == 0 (like your JAX _safe_div)."""
    denom_safe = torch.where(den == 0.0, torch.ones_like(den), den)
    return (num / denom_safe) * (den != 0.0).to(num.dtype)


def bspline_basis_at_s(s: torch.Tensor, knots: torch.Tensor, degree: int) -> torch.Tensor:
    """Compute the B-spline basis function values at a given phase s.

    Args:
        s (float): The phase parameter.
        knots (torch.Tensor): The knot vector.
        degree (int): The degree of the B-spline.
        is_clamped (bool): Whether the B-spline is clamped at the boundaries.

    Returns:
        torch.Tensor: The B-spline basis function values at s.

    """
    # ensure s is a 0-dim tensor with the same dtype/device as knots
    if not torch.is_tensor(s):
        s = torch.tensor(float(s), dtype=knots.dtype, device=knots.device)
    else:
        s = s.to(dtype=knots.dtype, device=knots.device)
    s = s.clone().detach()  # keep it independent

    num_knots = knots.shape[0]
    num_control_points = num_knots - degree - 1
    last_row_len = num_knots - 1

    dtype = knots.dtype
    device = knots.device

    B = torch.zeros((degree + 1, last_row_len), dtype=dtype, device=device)

    # degree-0
    u_left = knots[:-1]
    u_right = knots[1:]
    # Note: keep same half-open interval [u_i, u_{i+1})
    B0 = ((s >= u_left) & (s < u_right)).to(dtype)
    B[0] = B0

    idx = torch.arange(last_row_len, device=device)

    # loop like lax.fori_loop step_k
    for k in range(1, degree + 1):
        L = last_row_len - k
        # safe index gathers via clamp
        idx_i = torch.clamp(idx, 0, num_knots - 1)
        idx_ik = torch.clamp(idx + k, 0, num_knots - 1)
        idx_i1 = torch.clamp(idx + 1, 0, num_knots - 1)
        idx_ik1 = torch.clamp(idx + k + 1, 0, num_knots - 1)

        u_i = knots[idx_i]
        u_i_k = knots[idx_ik]
        u_i1 = knots[idx_i1]
        u_i_k1 = knots[idx_ik1]

        Bprev_i = B[k - 1][torch.clamp(idx, 0, last_row_len - 1)]
        Bprev_ip = B[k - 1][torch.clamp(idx + 1, 0, last_row_len - 1)]

        a = _safe_div((s - u_i) * Bprev_i, (u_i_k - u_i))
        b = _safe_div((u_i_k1 - s) * Bprev_ip, (u_i_k1 - u_i1))

        Bk_full = a + b
        mask = (idx < L).to(dtype)
        Bk = Bk_full * mask
        B[k] = Bk

    return B[degree, :num_control_points].clone()


class BsplineBasis(abc.ABC):
    r"""Abstract base class for B-spline basis function matrices (position, velocity, acceleration, jerk).
    We use an uniformly spaced knot vector u \in [0, 1], adapted if a clamped B-spline is used.
    Given a vector of control points w \in R^{n_b}, the B-spline basis matrices allow for computing paths
    and derivatives for a point in phase space s \in [0, 1].
        p(s) = \sum_{i=0}^{n_b-1} B_i(s) w_i
        dp/ds(s) = \sum_{i=0}^{n_b-1} dB_ds_i(s) w_i
        ...
    Note that in this form dB_ds is not a ``true" B-spline basis, because it does not satisfy the
    partition of unity property, since \sum_{i=0}^{n_b-1} dB_ds_i(s) != 0.
    """

    class BsplineBasis(abc.ABC):
        def __init__(
            self,
            degree: int = 5,
            num_control_points: int = 16,
            is_clamped: bool = False,
            num_phase_points: int = 1024,
            device: Optional[torch.device] = None,
            dtype: torch.dtype = torch.float32,
            **kwargs,
        ):
            self.degree = degree
            self.is_clamped = is_clamped
            self.type_bspline = "clamped" if is_clamped else "standard"
            self.num_phase_points = num_phase_points
            self.device = device or torch.device("cpu")
            self.dtype = dtype

            # This is the exact same pattern as your JAX code
            self.get_basis_functions(num_control_points)

        def get_basis_functions(self, num_control_points: int):
            if self.is_clamped:
                assert num_control_points >= 2

            self.num_control_points = num_control_points
            self.num_knots_intervals = num_control_points + self.degree
            self.num_knots = self.num_knots_intervals + 1

            if self.is_clamped:
                # same as JAX logic
                if num_control_points >= self.degree:
                    inner = torch.linspace(
                        0, 1, num_control_points - self.degree + 1, device=self.device, dtype=self.dtype
                    )
                else:
                    inner = torch.linspace(0, 1, 1, device=self.device, dtype=self.dtype)

                left = inner[0].repeat(self.degree)
                right = inner[-1].repeat(self.degree)
                self.knots = torch.cat([left, inner, right])

            else:
                self.knots = torch.linspace(0, 1, self.num_knots, device=self.device, dtype=self.dtype)

            # Phase evaluation points
            self.ss = torch.linspace(0, 1, self.num_phase_points, device=self.device, dtype=self.dtype)

            # -------------------------
            # use partial EXACTLY LIKE JAX
            # -------------------------
            f_aux = partial(bspline_basis_at_s, knots=self.knots, degree=self.degree)

            # Evaluate basis for all s
            self.B = torch.stack([f_aux(s) for s in self.ss], dim=0)

            # -------------------------
            # Derivatives via autograd
            # -------------------------
            def d1f(s):
                s = s.clone().detach().requires_grad_(True)
                y = f_aux(s)
                (grad,) = torch.autograd.grad(y, s, torch.ones_like(y), create_graph=True)
                return grad

            def d2f(s):
                s = s.clone().detach().requires_grad_(True)
                grad = d1f(s)
                (grad2,) = torch.autograd.grad(grad, s, torch.ones_like(grad), create_graph=True)
                return grad2

            def d3f(s):
                s = s.clone().detach().requires_grad_(True)
                grad2 = d2f(s)
                (grad3,) = torch.autograd.grad(grad2, s, torch.ones_like(grad2), create_graph=True)
                return grad3

            self.dB_ds = torch.stack([d1f(s) for s in self.ss], dim=0)
            self.d2B_ds2 = torch.stack([d2f(s) for s in self.ss], dim=0)
            self.d3B_ds3 = torch.stack([d3f(s) for s in self.ss], dim=0)

            # -------------------------
            # Boundary fix (same as JAX)
            # -------------------------
            if self.is_clamped:
                M = self.num_knots_intervals - 2 * self.degree

                self.B[-1, -1] = 1.0

                if self.degree >= 1:
                    coeff1 = M * self.degree
                    self.dB_ds[-1, -2] = -coeff1
                    self.dB_ds[-1, -1] = +coeff1

                if self.degree >= 2:
                    coeff2 = (M**2) * self.degree * (self.degree - 1)
                    self.d2B_ds2[-1, -3] = 0.5 * coeff2
                    self.d2B_ds2[-1, -2] = -1.5 * coeff2
                    self.d2B_ds2[-1, -1] = +coeff2

                if self.degree >= 3:
                    coeff3 = (M**3) * self.degree * (self.degree - 2)
                    self.d3B_ds3[-1, -4] = -1.0 * coeff3
                    self.d3B_ds3[-1, -3] = +5.5 * coeff3
                    self.d3B_ds3[-1, -2] = -10.5 * coeff3
                    self.d3B_ds3[-1, -1] = +6.0 * coeff3


class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    bspline = BsplineBasis(degree=5, num_control_points=12, num_phase_points=1024)
    bspline = BsplineBasisClamped(degree=3, num_control_points=9, num_phase_points=248)
