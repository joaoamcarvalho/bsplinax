import jax.numpy as jnp
import pytest
from bsplinax.bspline import bspline_basis_at_s


@pytest.mark.parametrize("is_clamped", [False, True])
def test_bspline_partition_of_unity_param(is_clamped: bool):
    degree = 3
    num_control_points = 6
    num_knots = num_control_points + degree + 1

    if not is_clamped:
        knots = jnp.linspace(0.0, 1.0, num_knots)
    else:
        # pad endpoints with repeated knots for clamped B-spline
        knots = jnp.pad(jnp.linspace(0.0, 1.0, num_control_points - degree + 1), (degree, degree), mode="edge")

    if not is_clamped:
        # evaluate B-spline basis functions inside valid domain (avoid endpoints)
        ss = jnp.linspace(knots[degree], knots[-degree - 1], 17)
    else:
        ss = jnp.linspace(0.0, knots[-1], 17, endpoint=False)

    for s in ss:
        B_s = bspline_basis_at_s(s, knots, degree)
        partition_sum = jnp.sum(B_s)
        # Check partition of unity
        assert jnp.isclose(partition_sum, 1.0, atol=1e-6), f"is_clamped={is_clamped}, s={s}, sum={partition_sum}"


if __name__ == "__main__":
    pytest.main([__file__])
