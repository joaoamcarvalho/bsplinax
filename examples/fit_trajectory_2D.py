import jax
import jax.numpy as jnp
import scipy
from matplotlib import pyplot as plt

import numpy as np
import torch

from bsplinax.movement_primitive import BsplineMPRn, TrajectoryRn


# helpers (minimal)
def to_torch(x):
    # convert jax/numpy array to torch tensor (float32)
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def to_jax(tensor):
    # convert torch tensor to jax array
    # ensure tensor is on CPU and converted to numpy first
    return jnp.array(tensor.detach().cpu().numpy())


if __name__ == "__main__":
    """
    Fit a B-spline to a synthetic trajectory of positions and velocities.
    """
    # Generate synthetic trajectory data
    total_duration = 3.0  # seconds
    freq_sampling = 10  # Hz
    num_sampled_points = int(total_duration * freq_sampling)
    tt_sampling = jnp.linspace(0, total_duration, num_sampled_points)
    q_t_data_raw = jnp.repeat(jnp.linspace(0, 1, num_sampled_points)[:, None], 2, axis=-1)
    q_t_data_raw = q_t_data_raw.at[:, 1].set(jnp.sin(q_t_data_raw[:, 0] * 2 * jnp.pi) * 0.5 + 0.5)
    # add some noise to dof
    q_t_data_raw = q_t_data_raw.at[:, 0].set(
        q_t_data_raw[:, 0] + 0.01 * jax.random.normal(jax.random.PRNGKey(0), q_t_data_raw[:, 0].shape)
    )
    q_t_data_raw = q_t_data_raw.at[:, 1].set(
        q_t_data_raw[:, 1] + 0.05 * jax.random.normal(jax.random.PRNGKey(0), q_t_data_raw[:, 1].shape)
    )
    # Smooth with a savgol filter
    q_t_data_raw = scipy.signal.savgol_filter(q_t_data_raw, window_length=5, polyorder=2, axis=0)
    # Get finite difference velocities
    dq_dt_data_raw = jnp.gradient(q_t_data_raw, tt_sampling, axis=0)

    # Interpolate to desired number of points
    num_phase_points = 512
    ss_raw = jnp.linspace(0.0, 1.0, q_t_data_raw.shape[0])
    ss_interp = jnp.linspace(0.0, 1.0, num_phase_points)
    vmap_jnp_interp = jax.vmap(lambda col: jnp.interp(ss_interp, ss_raw, col))
    q_t_data = vmap_jnp_interp(q_t_data_raw.T).T
    dq_dt_data = vmap_jnp_interp(dq_dt_data_raw.T).T

    # *** PASS TORCH TENSORS INTO TrajectoryRn (minimal change) ***
    traj_data = TrajectoryRn(
        q=to_torch(q_t_data)[None, ...], dq=to_torch(dq_dt_data)[None, ...]
    )  # None introduces a batch dimension

    # Fit control points to data (position and velocity) in phase space
    # Note that the velocities were estimated via finite differences, and not measured directly.
    # Therefore, using velocities for fitting is mainly acting as a regularizer to get smoother results.
    bmp = BsplineMPRn(degree=5, num_control_points=20, num_phase_points=num_phase_points, total_duration=total_duration)
    # q_initial, q_final, dq_dt_initial, dq_dt_final should be torch tensors (they come from traj_data)
    q_initial = traj_data.q[..., 0, :]
    q_final = traj_data.q[..., -1, :]
    dq_dt_initial = traj_data.dq[..., 0, :]
    dq_dt_final = traj_data.dq[..., -1, :]
    control_points = bmp.fit_to_trajectory(
        trajectory=traj_data,
        q_initial=q_initial,
        q_final=q_final,
        dq_dt_initial=dq_dt_initial,
        dq_dt_final=dq_dt_final,
    )

    # Reconstruction (get_trajectory likely returns tensors inside a TrajectoryRn-like object)
    traj_pred = bmp.get_trajectory()

    # Convert needed tensors back to JAX arrays for metrics and plotting
    q_data_j = to_jax(traj_data.q[0])  # get the value from the auxilary batch dim
    dq_data_j = to_jax(traj_data.dq[0])
    q_pred_j = to_jax(traj_pred.q[0])
    dq_pred_j = to_jax(traj_pred.dq[0])
    control_points_j = to_jax(bmp.control_points[0])
    # phase time (convert if it's a tensor/array)
    try:
        tt = to_jax(bmp.phase_time.tt)
    except Exception:
        # fallback if it's already numpy/jax
        tt = jnp.array(np.asarray(getattr(bmp.phase_time, "tt")))

    mse_position = jnp.mean((q_data_j - q_pred_j) ** 2)
    mse_velocity = jnp.mean((dq_data_j - dq_pred_j) ** 2)
    print(f"Reconstruction MSE - Position: {mse_position:.6f}, Velocity: {mse_velocity:.6f}")

    # For plotting/quiver initial/final vectors convert those as well
    q_initial_j = to_jax(q_initial[0])  # get the value from the auxilary batch dim
    q_final_j = to_jax(q_final[0])
    dq_dt_initial_j = to_jax(dq_dt_initial[0])
    dq_dt_final_j = to_jax(dq_dt_final[0])

    # Plot data and fitted B-spline
    # In 2D space
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(q_data_j[:, 0], q_data_j[:, 1], label="Trajectory", s=1)
    ax.scatter(control_points_j[:, 0], control_points_j[:, 1], color="green", label="Control Points")
    ax.plot(q_pred_j[:, 0], q_pred_j[:, 1], color="orange", label="Fitted B-spline")
    ax.quiver(
        q_initial_j[0],
        q_initial_j[1],
        dq_dt_initial_j[0],
        dq_dt_initial_j[1],
        color="red",
        label="dq_dt initial desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_pred_j[0, 0],
        q_pred_j[0, 1],
        dq_pred_j[0, 0],
        dq_pred_j[0, 1],
        color="blue",
        label="dq_dt initial",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_final_j[0],
        q_final_j[1],
        dq_dt_final_j[0],
        dq_dt_final_j[1],
        color="red",
        label="dq_dt final desired",
        angles="xy",
        scale_units="xy",
        scale=5,
    )
    ax.quiver(
        q_pred_j[-1, 0],
        q_pred_j[-1, 1],
        dq_pred_j[-1, 0],
        dq_pred_j[-1, 1],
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
    fig, axs = plt.subplots(figsize=(8, 6), nrows=q_pred_j.shape[-1], ncols=2)
    for i, ax in enumerate(axs):
        ax[0].scatter(tt[0], q_initial_j[i], color="red", s=10, label="initial")
        ax[0].scatter(tt[-1], q_final_j[i], color="red", s=10, label="final")
        ax[0].plot(tt, q_data_j[:, i], label="data")
        ax[0].plot(tt, q_pred_j[:, i], label="prediction")
        ax[1].scatter(tt[0], dq_dt_initial_j[i], color="red", s=10, label="initial")
        ax[1].scatter(tt[-1], dq_dt_final_j[i], color="red", s=10, label="final")
        ax[1].plot(tt, dq_data_j[:, i], label="data")
        ax[1].plot(tt, dq_pred_j[:, i], label="prediction")

        ax[0].set_ylabel(f"d_{i}")

    axs[0, 0].set_title("Position")
    axs[0, 1].set_title("Velocity")
    axs[-1, 0].set_xlabel("t")
    axs[-1, 1].set_xlabel("t")

    plt.show()
