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
