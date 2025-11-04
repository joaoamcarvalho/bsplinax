import jax
import jax.numpy as jnp
import jaxlie as jl
import numpy as np
import pytest

from bsplinax.bspline import bspline_basis_at_s
from bsplinax.movement_primitive import BsplineMPRn
from bsplinax.phase_time import PhaseTime, PhaseTimeLinear, PhaseTimeParabola

from scipy.spatial import ConvexHull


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


@pytest.mark.parametrize("phase_time_cls", [PhaseTimeLinear, PhaseTimeParabola])
def test_phase_time(phase_time_cls: type[PhaseTime]):
    phase_time = phase_time_cls(num_time_points=512, total_duration=7.0)
    assert jnp.isclose(phase_time.tt[0], 0.0)
    assert jnp.isclose(phase_time.tt[-1], 7.0)


def test_bspline_movement_primitive():
    bmp = BsplineMPRn(degree=4, num_control_points=12, num_phase_points=512, total_duration=7.0)
    control_points = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], 2, axis=-1)
    key = jax.random.PRNGKey(0)
    # add some noise
    control_points = control_points.at[1:-1].add(0.025 * jax.random.normal(key, shape=control_points[1:-1].shape))
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    bmp.set_boundary_conditions(q_initial=control_points[0], q_final=control_points[-1])
    trajectory = bmp.get_trajectory()
    assert jnp.allclose(trajectory.q[0], control_points[0])
    assert jnp.allclose(trajectory.q[-1], control_points[-1])
    assert jnp.allclose(trajectory.dq[0], jnp.zeros_like(control_points[0]))
    assert jnp.allclose(trajectory.dq[-1], jnp.zeros_like(control_points[-1]))
    assert jnp.allclose(trajectory.ddq[0], jnp.zeros_like(control_points[0]))
    assert jnp.allclose(trajectory.ddq[-1], jnp.zeros_like(control_points[-1]))

    # set some arbitrary velocity and acceleration boundary conditions
    dq_dt_initial = jnp.array([-0.1, 0.7])
    dq_dt_final = jnp.array([0.2, 0.3])
    d2q_dt2_initial = jnp.array([0.1, 0.2])
    d2q_dt2_final = jnp.array([-0.3, 0.6])
    bmp.set_boundary_conditions(
        dq_dt_initial=dq_dt_initial,
        dq_dt_final=dq_dt_final,
        d2q_dt2_initial=d2q_dt2_initial,
        d2q_dt2_final=d2q_dt2_final,
    )
    trajectory = bmp.get_trajectory()
    assert jnp.allclose(trajectory.dq[0], dq_dt_initial)
    assert jnp.allclose(trajectory.dq[-1], dq_dt_final)
    assert jnp.allclose(trajectory.ddq[0], d2q_dt2_initial)
    assert jnp.allclose(trajectory.ddq[-1], d2q_dt2_final)


def inside_convex_hull(points: jnp.ndarray, hull: ConvexHull, tol: float = 1e-6) -> bool:
    """
    Check if all points lie inside (or on) a convex hull in any dimension.

    Args:
        points: (M, D) array of points to test.
        hull: scipy.spatial.ConvexHull object (built from control points).
        tol: numerical tolerance for inclusion.
    Returns:
        True if all points lie inside or on the hull.
    """
    # Hull equation is A x + b <= 0 for interior points.
    A = jnp.asarray(hull.equations[:, :-1])  # shape (F, D)
    b = jnp.asarray(hull.equations[:, -1])  # shape (F,)
    vals = jnp.dot(points, A.T) + b  # shape (M, F)
    return jnp.all(vals <= tol)


def curve_inside_convex_hull(curve: jnp.ndarray, control_points: jnp.ndarray, tol: float = 1e-6) -> bool:
    """
    Verify if all curve points lie inside convex hull of control points.
    Works in arbitrary dimension.
    """
    hull = ConvexHull(np.asarray(control_points))
    return inside_convex_hull(curve, hull, tol)


@pytest.mark.parametrize("dof", [2, 3, 4])
def test_convex_hull_property_Rn(dof, degree=3):
    bmp = BsplineMPRn(degree=degree, num_control_points=2 * (degree + 1) + 2, num_phase_points=512, total_duration=5.0)
    control_points = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], dof, axis=-1)
    # add some noise to avoid collinear points
    key = jax.random.PRNGKey(0)
    control_points = control_points.at[1:-1].add(0.05 * jax.random.normal(key, shape=control_points[1:-1].shape))
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    trajectory = bmp.get_trajectory(in_phase=True)
    assert curve_inside_convex_hull(trajectory.q, control_points), f"Convex hull property failed for dof={dof}"


def test_convex_hull_property_SO3R3(degree=3):
    from bsplinax.movement_primitive import BsplineMPSO3R3

    bmp = BsplineMPSO3R3(
        degree=degree, num_control_points=2 * (degree + 1) + 2, num_phase_points=512, total_duration=5.0
    )
    control_points_trans = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], 3, axis=-1)
    # add some noise to avoid collinear points
    key_trans = jax.random.PRNGKey(0)
    control_points_trans = control_points_trans.at[1:-1].add(
        0.05 * jax.random.normal(key_trans, shape=control_points_trans[1:-1].shape)
    )
    key_rot = jax.random.PRNGKey(1)
    axis_angles = jnp.zeros((bmp.num_control_points, 3))
    axis_angles = axis_angles.at[1:-1].set(0.1 * jax.random.normal(key_rot, shape=axis_angles[1:-1].shape))
    control_points_rot = jl.SO3.exp(axis_angles)
    control_points = jl.SE3.from_rotation_and_translation(rotation=control_points_rot, translation=control_points_trans)
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()
    trajectory = bmp.get_trajectory(in_phase=True)

    # Test translation part inside convex hull of control points
    trajectory_pos = trajectory.H.translation()
    assert curve_inside_convex_hull(trajectory_pos, control_points.translation()), (
        "Convex hull property failed for SE3 translation"
    )

    # Test rotation part inside convex hull in so(3)
    # Use as reference the first rotation
    trajectory_rot = trajectory.H.rotation().multiply(jl.SO3(trajectory.H.rotation().wxyz[0]).inverse()).log()
    control_points_rot_logs = control_points.rotation().multiply(jl.SO3(control_points_rot.wxyz[0]).inverse()).log()
    assert curve_inside_convex_hull(trajectory_rot, control_points_rot_logs), (
        "Convex hull property failed for SE3 rotation"
    )


if __name__ == "__main__":
    pytest.main([__file__])
