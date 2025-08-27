import jax.numpy as jnp
import pytest
from bsplinax.bspline import bspline_basis


@pytest.mark.parametrize("is_clamped", [False, True])
def test_bspline_partition_of_unity_param(is_clamped: bool):
    degree = 3
    num_control_points = 6
    num_knots = degree + num_control_points + 1

    if not is_clamped:
        knots = jnp.linspace(0.0, 3.0, num_knots)
    else:
        # pad endpoints with repeated knots for clamped B-spline    
        knots = jnp.pad(
            jnp.linspace(0.0, 3.0, num_knots - 2 * degree),
            (degree, degree),
            mode="edge"
        )

    # evaluate B-spline basis functions inside valid domain (avoid endpoints and repeated knots)
    margin = 1e-6
    ss = jnp.linspace(knots[degree] + margin, knots[-degree-1] - margin, 17)

    for s in ss:
        B_s = bspline_basis(s, knots, degree, is_clamped)
        total = jnp.sum(B_s)
        # Check partition of unity
        assert jnp.isclose(total, 1.0, atol=1e-6), f"is_clamped={is_clamped}, s={s}, sum={total}"


if __name__ == "__main__":
    pytest.main([__file__])
