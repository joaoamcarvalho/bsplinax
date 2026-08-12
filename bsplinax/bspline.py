import abc

import torch
import torch.func as tf
from typing import Optional

torch.set_float32_matmul_precision("high")


def _safe_div(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    """Safe division: return (num/den) but zero where den == 0 (like your JAX _safe_div)."""
    denom_safe = torch.where(den == 0.0, torch.ones_like(den), den)
    return (num / denom_safe) * (den != 0.0).to(num.dtype)


def bspline_basis_at_s(s: torch.Tensor.float, knots: torch.Tensor, degree: int) -> torch.Tensor:
    """Compute the B-spline basis function values at a given phase s.

    Args:
        s (float): The phase parameter.
        knots (torch.Tensor): The knot vector.
        degree (int): The degree of the B-spline.
        is_clamped (bool): Whether the B-spline is clamped at the boundaries.

    Returns:
        torch.Tensor: The B-spline basis function values at s.

    """

    num_knots = knots.shape[0]
    num_control_points = num_knots - degree - 1
    last_row_len = num_knots - 1

    dtype = knots.dtype
    device = knots.device

    # ---- degree 0 basis ----
    u_left = knots[:-1]
    u_right = knots[1:]
    B0 = ((s >= u_left) & (s < u_right)).to(dtype)

    B_levels = [B0]  # store each degree level as a separate tensor

    idx = torch.arange(last_row_len, device=device)

    # ---- Cox–de Boor recursion ----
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

    # Last level → truncate to number of control points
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
        if self.is_clamped:
            assert num_control_points >= 2, f"Got num_control_points={num_control_points}, minimum required: 2."
        self.num_control_points = num_control_points

        # u = [u_0, ..., u_m], num_knots_intervals := m
        self.num_knots_intervals = self.num_control_points + self.degree
        self.num_knots = self.num_knots_intervals + 1

        # Build knots vector
        if self.is_clamped:
            if self.num_control_points >= self.degree:
                inner = torch.linspace(
                    0.0, 1.0, num_control_points - self.degree + 1, device=self.device, dtype=self.dtype
                )
            else:
                inner = torch.linspace(0.0, 1.0, 1, device=self.device, dtype=self.dtype)
            # For setting boundary conditions, the first and last knot points should be repeated degree+1 times.
            left = inner[0].repeat(self.degree)
            right = inner[-1].repeat(self.degree)
            self.knots = torch.cat([left, inner, right])

        else:
            self.knots = torch.linspace(0, 1, self.num_knots, device=self.device, dtype=self.dtype)

        # Evaluate B-spline bases and derivatives at all phase points
        self.ss = torch.linspace(0, 1, self.num_phase_points, device=self.device, dtype=self.dtype)

        # Store basis and derivatives matrices evaluated at all phase points
        def f_aux(s: torch.Tensor.float) -> torch.Tensor:
            return bspline_basis_at_s(s, self.knots, self.degree)

        self.B = tf.vmap(f_aux)(self.ss)

        # For derivatives above the polynomial degree, torch.func can return an
        # expanded zero tensor whose columns share storage (that is, stride 0).
        # Materialize the results because clamped splines overwrite their endpoint
        # rows below.
        self.dB_ds = tf.vmap(tf.jacrev(f_aux))(self.ss).clone()
        self.d2B_ds2 = tf.vmap(tf.jacrev(tf.jacrev(f_aux)))(self.ss).clone()
        self.d3B_ds3 = tf.vmap(tf.jacrev(tf.jacrev(tf.jacrev(f_aux))))(self.ss).clone()

        # There is a discontinuity at the last knot point (s=1), so derivatives from
        # automatic differentiation are not well defined. We set them manually.
        # https://github.com/pkicki/cnp-b/blob/dd96d2c2e036613f52d170e6a876e9771b593bff/utils/bspline.py
        # TODO - review this part of the code
        if self.is_clamped:
            M = self.num_knots_intervals - 2 * self.degree

            # zero the first and last rows entirely to avoid leftover autodiff noise
            self.B[0, :] = 0.0
            self.B[-1, :] = 0.0
            self.dB_ds[0, :] = 0.0
            self.dB_ds[-1, :] = 0.0
            self.d2B_ds2[0, :] = 0.0
            self.d2B_ds2[-1, :] = 0.0
            self.d3B_ds3[0, :] = 0.0
            self.d3B_ds3[-1, :] = 0.0

            # B (last row)
            self.B[0, 0] = 1.0
            self.B[-1, -1] = 1.0

            # dB_ds (last 2 cols): [ -d, +d ] * M
            if self.degree >= 1:
                # TODO - check coefficients...
                coeff1 = M * self.degree

                # At s=0
                self.dB_ds[0, 0] = -coeff1
                self.dB_ds[0, 1] = +coeff1

                # At  s=1
                self.dB_ds[-1, -2] = -coeff1
                self.dB_ds[-1, -1] = +coeff1

            # d2B_ds2 (last 3 cols): [ +1, -2, +1 ] * d(d-1) * M^2
            if self.degree >= 2:
                # TODO - check coefficients...
                coeff2 = (M**2) * self.degree * (self.degree - 1)

                # At s=0
                self.d2B_ds2[0, 0] = +coeff2
                self.d2B_ds2[0, 1] = -2 * coeff2
                self.d2B_ds2[0, 2] = +coeff2

                # At s=1
                self.d2B_ds2[-1, -3] = +coeff2
                self.d2B_ds2[-1, -2] = -2 * coeff2
                self.d2B_ds2[-1, -1] = +coeff2

            # d3B_ds3 (last 4 cols): [ -1, +3, -3, +1 ] * d(d-1)(d-2) * M^3
            if self.degree >= 3:
                # TODO - is missing (self.degree - 1)? Check coefficients...
                coeff3 = (M**3) * self.degree * (self.degree - 2)

                # At s=0
                self.d3B_ds3[0, 0] = -1 * coeff3
                self.d3B_ds3[0, 1] = +3 * coeff3
                self.d3B_ds3[0, 2] = -3 * coeff3
                self.d3B_ds3[0, 3] = +1 * coeff3

                # At s=1
                self.d3B_ds3[-1, -4] = -1 * coeff3
                self.d3B_ds3[-1, -3] = +3 * coeff3
                self.d3B_ds3[-1, -2] = -3 * coeff3
                self.d3B_ds3[-1, -1] = +1 * coeff3


class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    bspline = BsplineBasis(degree=5, num_control_points=12, num_phase_points=1024)
    bspline = BsplineBasisClamped(degree=3, num_control_points=9, num_phase_points=248)
