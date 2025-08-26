import jax.numpy as jnp
import pytest
from bsplinax.bspline import bspline_basis


def finite_diff(B_func, degree, knots, s, eps=1e-5):
    """
    Compute numerical derivative using central differences.
    """
    B_plus, _, _, _ = B_func(degree, knots, s + eps)
    B_minus, _, _, _ = B_func(degree, knots, s - eps)
    return (B_plus - B_minus) / (2 * eps)


def bspline_basis_raw(
    degree: int,
    knots: jnp.ndarray,
    s: float,
    type_bspline: str = "standard"
):
    """
    Compute B-spline basis and derivatives at a single phase s.
    """
    assert type_bspline in ["standard", "clamped"], f"Invalid B-spline type {type_bspline}"

    m = len(knots)
    num_control_points = m - degree - 1  # n
    # Row k should have length: n + degree - k
    row_len = lambda k: num_control_points + degree - k

    # ----- degree-0 basis (one per knot interval) -----
    B_rows = [None] * (degree + 1)
    B0 = jnp.where(
        (s >= knots[:-1]) & (s < knots[1:]),
        1.0, 0.0
    )
    B_rows[0] = B0  # length m-1 = n + degree

    # ----- Cox–de Boor recursion -----
    for k in range(1, degree + 1):
        L = row_len(k)               # number of functions on this row
        Bk = jnp.zeros(L)
        for i in range(L):
            # left term
            denom1 = knots[i + k] - knots[i]
            a = jnp.where(denom1 != 0, (s - knots[i]) / denom1 * B_rows[k - 1][i], 0.0)
            # right term
            denom2 = knots[i + k + 1] - knots[i + 1]
            b = jnp.where(denom2 != 0, (knots[i + k + 1] - s) / denom2 * B_rows[k - 1][i + 1], 0.0)
            Bk = Bk.at[i].set(a + b)
        B_rows[k] = Bk               # length shrinks by 1 each row

    # Top row has exactly num_control_points entries
    B_s = B_rows[degree]

    # Optional endpoint fix for clamped case so last basis hits 1 at s == knots[-1]
    if type_bspline == "clamped":
        B_s = B_s.at[-1].set(jnp.where(s == knots[-1], 1.0, B_s[-1]))

    # ----- Derivatives (using the same triangular rows) -----
    def dB(k: int, i: int):
        if k == 0:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        term1 = jnp.where(m1 != 0, B_rows[k - 1][i] / m1, 0.0)
        term2 = jnp.where(m2 != 0, B_rows[k - 1][i + 1] / m2, 0.0)
        return k * (term1 - term2)

    def ddB(k: int, i: int):
        if k <= 1:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, dB(k - 1, i) / m1, 0.0)
            - jnp.where(m2 != 0, dB(k - 1, i + 1) / m2, 0.0)
        )

    def dddB(k: int, i: int):
        if k <= 2:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, ddB(k - 1, i) / m1, 0.0)
            - jnp.where(m2 != 0, ddB(k - 1, i + 1) / m2, 0.0)
        )

    dB_ds   = jnp.array([dB(degree, i)   for i in range(num_control_points)])
    d2B_ds2 = jnp.array([ddB(degree, i)  for i in range(num_control_points)])
    d3B_ds3 = jnp.array([dddB(degree, i) for i in range(num_control_points)])

    return B_s, dB_ds, d2B_ds2, d3B_ds3


@pytest.mark.parametrize("type_bspline", ["standard", "clamped"])
def test_bspline_partition_of_unity_param(type_bspline: str):
    degree = 3
    num_control_points = 6
    m = degree + num_control_points + 1  # number of knots

    # create knot vector depending on type
    if type_bspline == "standard":
        knots = jnp.linspace(0.0, 3.0, m)
    elif type_bspline == "clamped":
        # pad endpoints with repeated knots for clamped B-spline    
        knots = jnp.pad(
            jnp.linspace(0.0, 3.0, m - 2 * degree),
            (degree, degree),
            mode="edge"
        )
    else:
        raise ValueError(f"Unknown B-spline type: {type_bspline}")

    # safe sampling inside valid domain (avoid endpoints and repeated knots)
    margin = 1e-6
    s_values = jnp.linspace(knots[degree] + margin, knots[-degree-1] - margin, 17)

    for s in s_values:
        B_s, _, _, _ = bspline_basis_raw(degree, knots, s)
        total = jnp.sum(B_s)
        assert jnp.isclose(total, 1.0, atol=1e-6), f"type={type_bspline}, s={s}, sum={total}"


@pytest.mark.parametrize("type_bspline", ["standard", "clamped"])
def test_bspline_derivative_consistency_param(type_bspline):
    degree = 3
    num_control_points = 6
    m = degree + num_control_points + 1  # number of knots

    # create knot vector depending on type
    if type_bspline == "standard":
        knots = jnp.linspace(0.0, 3.0, m)
    elif type_bspline == "clamped":
        knots = jnp.pad(
            jnp.linspace(0.0, 3.0, m - 2 * degree),
            (degree, degree),
            mode="edge"
        )
    else:
        raise ValueError(f"Unknown B-spline type: {type_bspline}")

    # safe sampling inside valid domain (avoid endpoints and repeated knots)
    margin = 1e-3
    s_values = jnp.linspace(knots[degree] + margin, knots[-degree-1] - margin, 13)

    # adaptive tolerance
    if type_bspline == "standard":
        rtol, atol = 1e-2, 1e-3
    else:  # clamped
        rtol, atol = 1e-2, 1e-3
    
    for s in s_values:
        _, dB_ds, _, _ = bspline_basis_raw(degree, knots, s)
        dB_num = finite_diff(bspline_basis_raw, degree, knots, s, eps=1e-5)

        assert jnp.allclose(dB_ds, dB_num, rtol=rtol, atol=atol), (
            f"type={type_bspline}\n, s={s}\n, dB_ds={dB_ds}\n, dB_num={dB_num}"
        )


if __name__ == "__main__":
    pytest.main([__file__])
    # test_bspline_partition_of_unity_param("standard")
    # test_bspline_partition_of_unity_param("clamped")
    # test_bspline_derivative_consistency_param("standard")
    # test_bspline_derivative_consistency_param("clamped")
