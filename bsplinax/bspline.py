import abc

import torch
import torch.func as tf
from typing import Optional

torch.set_float32_matmul_precision("high")


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Safe division: return (num/den) but zero where den == 0 (like your JAX _safe_div)."""
    denom_safe = torch.where(den == 0.0, torch.ones_like(den), den)
    return (num / denom_safe) * (den != 0.0).to(num.dtype)


def bspline_basis_at_s(
    s: torch.Tensor, knots: torch.Tensor, degree: int, *, _extend_right_endpoint: bool = False
) -> torch.Tensor:
    """Compute B-spline basis values on the half-open knot domain.

    Args:
        s (float): The phase parameter.
        knots (torch.Tensor): The knot vector.
        degree (int): The degree of the B-spline.

    Returns:
        torch.Tensor: The B-spline basis values at ``s``. At the final knot,
            the result is zero because knot spans are half-open.

    """
    num_knots = knots.shape[0]
    num_control_points = num_knots - degree - 1
    last_row_len = num_knots - 1

    dtype = knots.dtype
    device = knots.device

    # Degree-zero bases are defined on half-open knot spans. For a sampled
    # trajectory's final row only, select the final non-empty span so the
    # recursion evaluates the polynomial's unique left limit at the last knot.
    u_left = knots[:-1]
    u_right = knots[1:]
    active_spans = (s >= u_left) & (s < u_right)
    if _extend_right_endpoint:
        active_spans = active_spans | ((s == knots[-1]) & (u_right == knots[-1]) & (u_left < u_right))
    B0 = active_spans.to(dtype)

    B_levels = [B0]

    idx = torch.arange(last_row_len, device=device)

    # Cox–de Boor recursion
    for k in range(1, degree + 1):
        L = last_row_len - k

        # Safe indexing
        idx_i = torch.clamp(idx, 0, num_knots - 1)
        idx_ik = torch.clamp(idx + k, 0, num_knots - 1)
        idx_i1 = torch.clamp(idx + 1, 0, num_knots - 1)
        idx_ik1 = torch.clamp(idx + k + 1, 0, num_knots - 1)

        u_i = knots[idx_i]
        u_i_k = knots[idx_ik]
        u_i1 = knots[idx_i1]
        u_i_k1 = knots[idx_ik1]

        B_prev = B_levels[-1]
        Bprev_i = B_prev[torch.clamp(idx, 0, B_prev.shape[0] - 1)]
        Bprev_ip = B_prev[torch.clamp(idx + 1, 0, B_prev.shape[0] - 1)]

        a = _safe_div((s - u_i) * Bprev_i, (u_i_k - u_i))
        b = _safe_div((u_i_k1 - s) * Bprev_ip, (u_i_k1 - u_i1))

        Bk_full = a + b
        Bk = Bk_full * (idx < L)

        B_levels.append(Bk)

    return B_levels[-1][:num_control_points].clone()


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

        self.get_basis_functions(num_control_points)

    def get_basis_functions(self, num_control_points: int):
        if num_control_points < self.degree + 1:
            raise ValueError(
                f"Got degree={self.degree} and num_control_points={num_control_points}; "
                f"at least {self.degree + 1} control points are required."
            )
        self.num_control_points = num_control_points

        # u = [u_0, ..., u_m], num_knots_intervals := m
        self.num_knots_intervals = self.num_control_points + self.degree
        self.num_knots = self.num_knots_intervals + 1

        # Build knots vector
        if self.is_clamped:
            inner = torch.linspace(0.0, 1.0, num_control_points - self.degree + 1, device=self.device, dtype=self.dtype)
            # For setting boundary conditions, the first and last knot points should be repeated degree+1 times.
            left = inner[0].repeat(self.degree)
            right = inner[-1].repeat(self.degree)
            self.knots = torch.cat([left, inner, right])

        else:
            self.knots = torch.linspace(0, 1, self.num_knots, device=self.device, dtype=self.dtype)

        # The basis itself is defined on [0, 1). We nevertheless include phase 1
        # in the sampled trajectory grid so it aligns with the final time sample;
        # the clamped final row is filled with the polynomial's left limit below.
        self.ss = torch.linspace(0, 1, self.num_phase_points, device=self.device, dtype=self.dtype)

        # Store basis and derivatives matrices evaluated at all phase points
        def f_aux(s: torch.Tensor) -> torch.Tensor:
            return bspline_basis_at_s(s, self.knots, self.degree)

        self.B = tf.vmap(f_aux)(self.ss)

        # For derivatives above the polynomial degree, torch.func can return an
        # expanded zero tensor whose columns share storage (that is, stride 0).
        # Materialize the results because clamped splines overwrite their endpoint
        # rows below.
        self.dB_ds = tf.vmap(tf.jacrev(f_aux))(self.ss).clone()
        self.d2B_ds2 = tf.vmap(tf.jacrev(tf.jacrev(f_aux)))(self.ss).clone()
        self.d3B_ds3 = tf.vmap(tf.jacrev(tf.jacrev(tf.jacrev(f_aux))))(self.ss).clone()

        if self.is_clamped:

            def f_right_limit(s: torch.Tensor) -> torch.Tensor:
                return bspline_basis_at_s(s, self.knots, self.degree, _extend_right_endpoint=True)

            # Do not evaluate the half-open basis at phase 1. Instead, evaluate
            # the polynomial selected by the final non-empty knot span and let
            # autograd derive its exact one-sided value and derivatives. This
            # works for arbitrary knot spacing and avoids uniform-knot stencils.
            right_endpoint = self.knots[-1]
            self.B[-1] = f_right_limit(right_endpoint)
            self.dB_ds[-1] = tf.jacrev(f_right_limit)(right_endpoint)
            self.d2B_ds2[-1] = tf.jacrev(tf.jacrev(f_right_limit))(right_endpoint)
            self.d3B_ds3[-1] = tf.jacrev(tf.jacrev(tf.jacrev(f_right_limit)))(right_endpoint)


class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    bspline = BsplineBasis(degree=5, num_control_points=12, num_phase_points=1024)
    bspline = BsplineBasisClamped(degree=3, num_control_points=9, num_phase_points=248)
