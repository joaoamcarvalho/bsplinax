import jax
import jax.numpy as jnp
import scipy
from matplotlib import pyplot as plt
import jaxlie as jl

from bsplinax.movement_primitive import BsplineMPSO3R3, TrajectorySE3
from examples.plot_bspline_SO3R3 import make_noisy_pointing_rotations

if __name__ == "__main__":
    """
    Fit a B-spline to a synthetic trajectory of positions and velocities.
    """
    # Generate synthetic trajectory data
    total_duration = 3.0  # seconds
    freq_sampling = 10  # Hz
    num_sampled_points = int(total_duration * freq_sampling)
    tt_sampling = jnp.linspace(0, total_duration, num_sampled_points)

    translation_data_raw = jnp.linspace(jnp.zeros(3), jnp.ones(3), num_sampled_points)

    rot_init = jl.SO3.identity()
    rot_target_v = jnp.array([0.0, 0.0, 5 / 6 * jnp.pi])
    rot_target = jl.SO3.exp(rot_target_v)
    key = jax.random.PRNGKey(0)
    rotation_data_raw = make_noisy_pointing_rotations(
        key, rot_init=rot_init, rot_target=rot_target, n=num_sampled_points, noise_rad=0.5
    )
    # Smooth with a savgol filter
    rotation_data_aa = scipy.signal.savgol_filter(rotation_data_raw.log(), window_length=5, polyorder=2, axis=0)

    # Interpolate to desired number of points
    num_phase_points = 512
    ss_raw = jnp.linspace(0.0, 1.0, rotation_data_aa.shape[0])
    ss_interp = jnp.linspace(0.0, 1.0, num_phase_points)
    vmap_jnp_interp = jax.vmap(lambda col: jnp.interp(ss_interp, ss_raw, col))
    translation_data = vmap_jnp_interp(translation_data_raw.T).T
    rotation_data_aa = vmap_jnp_interp(rotation_data_aa.T).T
    rotation_data = jl.SO3.exp(rotation_data_aa)

    H_data = jl.SE3.from_rotation_and_translation(rotation_data, translation_data)
    traj_data = TrajectorySE3(H=H_data)

    H_initial = jax.tree_util.tree_map(lambda x: x[0], H_data)
    H_final = jax.tree_util.tree_map(lambda x: x[-1], H_data)

    # Fit control points to data (position and velocity) in phase space
    # Note that the velocities were estimated via finite differences, and not measured directly.
    # Therefore, using velocities for fitting is mainly acting as a regularizer to get smoother results.
    bmp = BsplineMPSO3R3(
        degree=3,
        num_control_points=16,
        num_phase_points=num_phase_points,
        total_duration=total_duration,
        rotation_representation="6d",
    )
    control_points = bmp.fit_to_trajectory(
        trajectory=traj_data,
        H_initial=H_initial,
        H_final=H_final,
    )

    # Reconstruction error
    traj_pred = bmp.get_trajectory()
    mse_translation = jnp.mean((traj_data.H.translation() - traj_pred.H.translation()) ** 2)
    mse_orientation = jnp.mean((traj_data.H.rotation().inverse().multiply(traj_pred.H.rotation()).log()) ** 2)

    print(f"Reconstruction MSE - translation: {mse_translation:.6f}, orientation: {mse_orientation:.6f}")

    exit()

    # Plot data and fitted B-spline
    # In 2D space
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(traj_data.q[:, 0], traj_data.q[:, 1], label="Trajectory", s=1)
    ax.scatter(bmp.control_points[:, 0], bmp.control_points[:, 1], color="green", label="Control Points")
    ax.plot(traj_pred.q[:, 0], traj_pred.q[:, 1], color="orange", label="Fitted B-spline")
    ax.quiver(
        q_initial[0],
        q_initial[1],
        dq_dt_initial[0],
        dq_dt_initial[1],
        color="red",
        label="dq_dt initial desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        traj_pred.q[0, 0],
        traj_pred.q[0, 1],
        traj_pred.dq[0, 0],
        traj_pred.dq[0, 1],
        color="blue",
        label="dq_dt initial",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_final[0],
        q_final[1],
        dq_dt_final[0],
        dq_dt_final[1],
        color="red",
        label="dq_dt final desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        traj_pred.q[-1, 0],
        traj_pred.q[-1, 1],
        traj_pred.dq[-1, 0],
        traj_pred.dq[-1, 1],
        color="blue",
        label="dq_dt final",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_title("2D Trajectory")
    ax.legend()

    # In time
    fig, axs = plt.subplots(figsize=(8, 6), nrows=traj_pred.q.shape[-1], ncols=2)
    tt = bmp.phase_time.tt
    for i, ax in enumerate(axs):
        ax[0].scatter(tt[0], q_initial[i], color="red", s=10, label="initial")
        ax[0].scatter(tt[-1], q_final[i], color="red", s=10, label="final")
        ax[0].plot(tt, traj_data.q[:, i], label="data")
        ax[0].plot(tt, traj_pred.q[:, i], label="prediction")
        ax[1].scatter(tt[0], dq_dt_initial[i], color="red", s=10, label="initial")
        ax[1].scatter(tt[-1], dq_dt_final[i], color="red", s=10, label="final")
        ax[1].plot(tt, traj_data.dq[:, i], label="data")
        ax[1].plot(tt, traj_pred.dq[:, i], label="prediction")

        ax[0].set_ylabel(f"d_{i}")

    axs[0, 0].set_title("Position")
    axs[0, 1].set_title("Velocity")
    axs[-1, 0].set_xlabel("t")
    axs[-1, 1].set_xlabel("t")

    plt.show()
