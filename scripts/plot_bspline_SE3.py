import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import jaxlie as jl

from jax import vmap

from bsplinax.movement_primitive import SE3BsplineMP, SE3Trajectory
from bsplinax.phase_time import PhaseTimeLinear


def plot_tf_frame(rot: jnp.ndarray, trans: jnp.ndarray, ax, alpha: float = 1.0, colors: int = 0):
    """
    Plot a 3D coordinate frame given:
      rot: (3,3) rotation matrix
      trans: (3,) translation vector
    """
    # Ensure shapes
    trans = trans.reshape(
        3,
    )

    if colors == 0:
        c = ["red", "green", "blue"]
    else:
        c = ["pink", "olive", "cyan"]

    for i in range(3):
        # Axis direction (column of R)
        axis_vec = 0.2 * rot[:, i] + trans  # scaled axis endpoint
        line = jnp.stack([trans, axis_vec])  # (2,3)

        # Convert to numpy for Matplotlib
        line_np = jnp.asarray(line)
        ax.plot(line_np[:, 0], line_np[:, 1], line_np[:, 2], color=c[i], linewidth=4.0, alpha=alpha)


def rot_align_a_to_b(a: jnp.ndarray, b: jnp.ndarray) -> jl.SO3:
    """
    Minimal-rotation that maps unit vector `a` onto unit vector `b`.
    Returns an SO3 element using the axis-angle (Lie algebra) exponential.
    """
    a = a / jnp.linalg.norm(a)
    b = b / jnp.linalg.norm(b)
    v = jnp.cross(a, b)  # Rotation axis
    s = jnp.linalg.norm(v)
    c = jnp.dot(a, b)

    angle = jnp.arctan2(s, c)
    axis = jnp.where(s < 1e-12, jnp.array([1.0, 0.0, 0.0]), v / s)
    tangent = axis * angle
    return jl.SO3.exp(tangent)


def make_noisy_pointing_rotations(
    key: jax.Array,
    target: jnp.ndarray = jnp.array([1.0, 1.0, 1.0]),
    base_axis: jnp.ndarray = jnp.array([0.0, 0.0, 1.0]),
    n: int = 12,
    noise_std_rad: float = 0.5,
) -> jnp.ndarray:
    """
    Returns (n, 3, 3) rotation matrices.
    Each rotation roughly points +z to `target`, with small left-multiplied noise.
    """
    # Base rotation: align +z to target
    R_base = rot_align_a_to_b(base_axis, target)

    # Sample small axis-angle noise vectors and left-multiply
    keys = jax.random.split(key, n)
    noise_vecs = vmap(lambda k: noise_std_rad * jax.random.normal(k, (3,)))(keys)
    R_noises = vmap(jl.SO3.exp)(noise_vecs)

    # Compose as matrices and return
    R_base_mat = R_base.as_matrix()
    R_mats = vmap(lambda Rn: Rn.as_matrix() @ R_base_mat)(R_noises)  # (n,3,3)
    return R_mats


def plot_se3_path(
    ax, traj: SE3Trajectory, control_rot_mats: jnp.ndarray, control_points_p: jnp.ndarray, frame_stride: int = 32
):
    translations = np.asarray(traj.pose["translation"])
    ax.plot3D(translations[:, 0], translations[:, 1], translations[:, 2], label="Spline translation")
    for i in range(control_rot_mats.shape[0]):
        plot_tf_frame(control_rot_mats[i], control_points_p[i], ax=ax, alpha=0.9)
    for idx in range(0, translations.shape[0], frame_stride):
        plot_tf_frame(traj.pose["rotation_matrix"][idx], translations[idx], ax=ax, alpha=0.5, colors=1)
    mins = translations.min(axis=0)
    maxs = translations.max(axis=0)
    spans = np.maximum(maxs - mins, 1e-6)
    ax.set_box_aspect(spans)


def plot_rotation_spline_on_sphere(rot_mats: jnp.ndarray, control_rot_mats: jnp.ndarray, ax=None):
    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
    u = np.linspace(0.0, 2.0 * np.pi, 80)
    v = np.linspace(0.0, np.pi, 40)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="lightgray", alpha=0.15, linewidth=0)
    ez = np.array([0.0, 0.0, 1.0])
    dirs = np.einsum("nij,j->ni", np.asarray(rot_mats), ez)
    ax.plot(dirs[:, 0], dirs[:, 1], dirs[:, 2], color="navy", label="Spline z-axis")
    ctrl_dirs = np.einsum("nij,j->ni", np.asarray(control_rot_mats), ez)
    ax.scatter(ctrl_dirs[:, 0], ctrl_dirs[:, 1], ctrl_dirs[:, 2], color="crimson", marker="x", label="Control z-axis")
    ax.set_xlim([-1.0, 1.0])
    ax.set_ylim([-1.0, 1.0])
    ax.set_zlim([-1.0, 1.0])
    ax.set_box_aspect([1.0, 1.0, 1.0])
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.legend()
    return ax


if __name__ == "__main__":
    bmp = SE3BsplineMP(
        degree=5, num_control_points=12, num_phase_points=512, total_duration=3.0, phase_time_cls=PhaseTimeLinear
    )

    control_points_p = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], 3, axis=-1)
    key = jax.random.PRNGKey(0)
    control_point_rot_mats = make_noisy_pointing_rotations(key, n=bmp.num_control_points)
    control_points_r = jax.vmap(lambda R: jl.SO3.from_matrix(R).log())(control_point_rot_mats)
    control_points_p = control_points_p.at[1:-1].add(0.025 * jax.random.normal(key, shape=control_points_p[1:-1].shape))
    bmp.set_control_points(control_points_r, control_points_p)
    bmp.set_boundary_derivatives_to_zero()

    q_initial = control_points_p[0]
    q_final = control_points_p[-1]
    dq_dt_initial = jnp.array([0.1, 0.2, 0.0])
    dq_dt_final = jnp.array([0.1, -0.1, 0.0])
    d2q_dt2_initial = jnp.zeros(3)
    d2q_dt2_final = jnp.zeros(3)
    bmp.set_boundary_conditions(
        p_initial=q_initial,
        p_final=q_final,
        dp_dt_initial=dq_dt_initial,
        dp_dt_final=dq_dt_final,
        d2p_dt2_initial=d2q_dt2_initial,
        d2p_dt2_final=d2q_dt2_final,
    )

    t_des = bmp.phase_time.total_duration / 2
    q_des = jnp.array([0.7, 0.6, 0.2])
    dq_dt_des = jnp.array([0.1, 0.4, 0.0])
    d2q_dt2_des = jnp.array([-1.0, -0.5, 0.0])
    bmp.set_constraint_at_time(t_des, q=q_des, dq_dt=dq_dt_des, d2q_dt2=d2q_dt2_des)

    traj_t = bmp.get_trajectory()
    traj_s = bmp.get_trajectory(in_phase=True)

    translations = np.asarray(traj_t.pose["translation"])
    linear_vel = np.asarray(traj_t.twist[:, 3:])
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    plot_se3_path(ax, traj_t, control_point_rot_mats, control_points_p)

    arrow_len = 1.0
    head_ratio = 0.2
    ax.quiver(
        q_initial[0],
        q_initial[1],
        q_initial[2],
        dq_dt_initial[0],
        dq_dt_initial[1],
        dq_dt_initial[2],
        color="red",
        label="Desired initial velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        control_points_p[0, 0],
        control_points_p[0, 1],
        control_points_p[0, 2],
        linear_vel[0, 0],
        linear_vel[0, 1],
        linear_vel[0, 2],
        color="blue",
        label="Spline initial velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        q_final[0],
        q_final[1],
        q_final[2],
        dq_dt_final[0],
        dq_dt_final[1],
        dq_dt_final[2],
        color="darkred",
        label="Desired final velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        control_points_p[-1, 0],
        control_points_p[-1, 1],
        control_points_p[-1, 2],
        linear_vel[-1, 0],
        linear_vel[-1, 1],
        linear_vel[-1, 2],
        color="navy",
        label="Spline final velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.legend()
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.tight_layout()

    fig_rot = plt.figure(figsize=(6, 6))
    ax_rot = fig_rot.add_subplot(111, projection="3d")
    plot_rotation_spline_on_sphere(traj_t.pose["rotation_matrix"], control_point_rot_mats, ax=ax_rot)

    # Plot trajectories in phase space
    linear_dim = bmp.control_points_p.shape[-1]
    fig, axs = plt.subplots(linear_dim, 4, figsize=(8, 4))
    ss = np.asarray(bmp.bspline_basis.ss)
    p_phase = np.asarray(traj_s.pose["translation"])
    dp_ds_phase = np.asarray(traj_s.twist[:, 3:])
    d2p_ds2_phase = np.asarray(traj_s.accel[:, 3:])
    d3p_ds3_phase = np.asarray(traj_s.jerk[:, 3:])
    for i in range(linear_dim):
        axs[i, 0].plot(ss, p_phase[:, i], label=f"p_{i}(s)")
        axs[i, 1].plot(ss, dp_ds_phase[:, i], label=f"dp_{i}/ds(s)")
        axs[i, 2].plot(ss, d2p_ds2_phase[:, i], label=f"d2p_{i}/ds2(s)")
        axs[i, 3].plot(ss, d3p_ds3_phase[:, i], label=f"d3p_{i}/ds3(s)")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}p/ds^{col}(s)")
        axs[-1, col].set_xlabel("s")
    for i in range(linear_dim):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    # Plot trajectories in time
    fig, axs = plt.subplots(linear_dim, 4, figsize=(8, 4))
    tt = np.asarray(bmp.phase_time.tt)
    p_time = np.asarray(traj_t.pose["translation"])
    dp_dt_time = np.asarray(traj_t.twist[:, 3:])
    d2p_dt2_time = np.asarray(traj_t.accel[:, 3:])
    d3p_dt3_time = np.asarray(traj_t.jerk[:, 3:])
    for i in range(linear_dim):
        axs[i, 0].plot(tt, p_time[:, i], label=f"q_{i}(t)")
        axs[i, 1].plot(tt, dp_dt_time[:, i], label=f"dq_{i}/dt(t)")
        axs[i, 2].plot(tt, d2p_dt2_time[:, i], label=f"d2q_{i}/dt2(t)")
        axs[i, 3].plot(tt, d3p_dt3_time[:, i], label=f"d3q_{i}/dt3(t)")
        axs[i, 0].scatter([tt[0], tt[-1]], [q_initial[i], q_final[i]], color="red", marker="o")
        axs[i, 1].scatter([tt[0], tt[-1]], [dq_dt_initial[i], dq_dt_final[i]], color="red", marker="o")
        axs[i, 2].scatter([tt[0], tt[-1]], [d2q_dt2_initial[i], d2q_dt2_final[i]], color="red", marker="o")
        axs[i, 0].scatter(t_des, q_des[i], color="red", marker="x")
        axs[i, 1].scatter(t_des, dq_dt_des[i], color="red", marker="x")
        axs[i, 2].scatter(t_des, d2q_dt2_des[i], color="red", marker="x")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}q/dt^{col}(t)")
        axs[-1, col].set_xlabel("t")
    for i in range(linear_dim):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    plt.show()
