import jax
import jax.numpy as jnp
from matplotlib import pyplot as plt

from bsplinax.movement_primitive import BsplineMP, Trajectory

if __name__ == "__main__":
    num_phase_points = 512
    q_t_data = jnp.repeat(jnp.linspace(0, 1, 16)[:, None], 2, axis=-1)
    key = jax.random.PRNGKey(0)
    q_t_data = q_t_data.at[:].add(0.03 * jax.random.normal(key, shape=q_t_data.shape))
    q_t_data = jax.image.resize(q_t_data, (num_phase_points, 2), method="linear")
    traj_data = Trajectory(q=q_t_data)

    # Fit control points to data
    bmp = BsplineMP(degree=4, num_control_points=16, num_phase_points=num_phase_points, total_duration=1.0)
    control_points = jnp.linalg.lstsq(bmp.bspline_basis.B, traj_data.q, rcond=None)[0]
    bmp.set_control_points(control_points)
    bmp.set_boundary_conditions(q_initial=traj_data.q[0], q_final=traj_data.q[-1])
    traj_pred = bmp.get_trajectory()

    # Plot data and fitted B-spline
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(traj_data.q[:, 0], traj_data.q[:, 1], label="Trajectory", s=1)
    ax.scatter(bmp.control_points[:, 0], bmp.control_points[:, 1], color="green", label="Control Points")
    ax.plot(traj_pred.q[:, 0], traj_pred.q[:, 1], color="red", label="Fitted B-spline")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("2D Trajectory with Noise")
    ax.legend()
    plt.show()
