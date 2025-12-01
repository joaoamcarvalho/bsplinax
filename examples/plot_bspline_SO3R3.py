import jax
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt
import jaxlie as jl
from pathlib import Path

from jax import vmap

from bsplinax.movement_primitive import BsplineMPSO3R3, TrajectorySE3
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
    elif colors == 1:
        c = ["pink", "olive", "cyan"]
    else:
        c = ["orange", "purple", "brown"]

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
    rot_init: jnp.ndarray | jl.SO3,
    rot_target: jnp.ndarray | jl.SO3,
    n: int = 12,
    noise_rad: float = 0.05,
) -> jl.SO3:
    """
    Returns SO(3) elements that interpolate between `rot_init` and `rot_target`
    along the geodesic, with small left-multiplied noise in the Lie algebra.

    Args:
        key: PRNG key.
        rot_init: Initial rotation (3x3 matrix or SO3).
        rot_target: Target rotation (3x3 matrix or SO3).
        n: Number of samples (>= 2).
        noise_rad: Uniform noise limits (radians).

    Returns:
        Batched jl.SO3 of shape (n,) representing noisy interpolation poses.
    """
    if n < 2:
        raise ValueError("n must be at least 2 for interpolation.")

    def _to_so3(rot) -> jl.SO3:
        return rot if isinstance(rot, jl.SO3) else jl.SO3.from_matrix(rot)

    R_init = _to_so3(rot_init)
    R_target = _to_so3(rot_target)

    delta = (R_init.inverse() @ R_target).log()
    ts = jnp.linspace(0.0, 1.0, n)

    def interp_so3(t):
        return R_init @ jl.SO3.exp(t * delta)

    base_rots = vmap(interp_so3)(ts)
    unif_noise = jax.random.uniform(key, shape=(n, 3), minval=-noise_rad, maxval=noise_rad)
    noise_rots = jl.SO3.exp(unif_noise)
    noisy_rots = vmap(lambda noise_r, base_r: noise_r @ base_r)(noise_rots, base_rots)
    return noisy_rots


def plot_SE3_path(
    ax, traj: TrajectorySE3, control_rot_mats: jnp.ndarray, control_points_p: jnp.ndarray, frame_stride: int = 32
):
    translations = traj.H.translation()
    ax.plot3D(translations[:, 0], translations[:, 1], translations[:, 2], label="Spline translation")
    for i in range(control_rot_mats.shape[0]):
        plot_tf_frame(control_rot_mats[i], control_points_p[i], ax=ax, alpha=0.9)
    for idx in range(0, translations.shape[0], frame_stride):
        plot_tf_frame(traj.H.rotation().as_matrix()[idx], translations[idx], ax=ax, alpha=0.5, colors=1)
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
    ez = np.array([1.0, 0.0, 0.0])
    dirs = np.einsum("...ij,j->...i", rot_mats, ez)
    ax.plot(dirs[:, 0], dirs[:, 1], dirs[:, 2], color="navy", label="Spline z-axis")
    ctrl_dirs = np.einsum("...ij,j->...i", control_rot_mats, ez)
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
    save_path = Path("~/results/bsplinax").expanduser()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    bmp = BsplineMPSO3R3(
        degree=3,
        num_control_points=4,
        num_phase_points=512,
        total_duration=3.0,
        phase_time_cls=PhaseTimeLinear,
        rotation_representation="log",
    )

    control_points_trans = jnp.repeat(jnp.linspace(0, 1, bmp.num_control_points)[:, None], 3, axis=-1)
    key = jax.random.PRNGKey(0)
    rot_init = jl.SO3.identity()
    rot_target_v = jnp.array([0.0, 0.0, 5 / 6 * jnp.pi])
    rot_target = jl.SO3.exp(rot_target_v)
    control_point_rot = make_noisy_pointing_rotations(
        key, rot_init=rot_init, rot_target=rot_target, n=bmp.num_control_points, noise_rad=0.4
    )
    control_points_trans = control_points_trans.at[1:-1].add(
        0.4 * jax.random.normal(key, shape=control_points_trans[1:-1].shape)
    )
    control_points = jl.SE3.from_rotation_and_translation(rotation=control_point_rot, translation=control_points_trans)
    bmp.set_control_points(control_points)
    bmp.set_boundary_derivatives_to_zero()

    dH_dt_initial = jnp.array([0.5, 0.0, 0.0, 0.1, 0.2, 0.0])  # angular, linear velocities
    dH_dt_final = jnp.array([0.0, 0.0, 0.0, 0.1, -0.1, 0.0])
    dH_dt_initial = jnp.zeros(6)
    dH_dt_final = jnp.zeros(6)
    d2H_dt2_initial = jnp.zeros(6)
    d2H_dt2_final = jnp.zeros(6)
    bmp.set_boundary_conditions(
        H_initial=jax.tree_util.tree_map(lambda x: x[0], control_points),
        H_final=jax.tree_util.tree_map(lambda x: x[-1], control_points),
        # dH_dt_initial=dH_dt_initial,
        # dH_dt_final=dH_dt_final,
        # d2H_dt2_initial=d2H_dt2_initial,
        # d2H_dt2_final=d2H_dt2_final,
    )

    t_des = bmp.phase_time.total_duration / 2
    H_des = jl.SE3.from_rotation_and_translation(
        rotation=jl.SO3.exp(rot_target_v / 2), translation=jnp.array([0.5, 0.5, 0.5])
    )
    dH_dt_des = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    d2H_dt2_des = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # bmp.set_constraint_at_time(
    #     t_des,
    #     H=H_des,
    #     # dH_dt=dH_dt_des,
    #     # d2H_dt2=d2H_dt2_des
    # )

    SE3_traj = bmp.get_trajectory()
    H_trans_initial = SE3_traj.H.translation()[0]
    H_trans_final = SE3_traj.H.translation()[-1]
    H_rot_initial = SE3_traj.H.rotation().as_quaternion_xyzw()[0]
    H_rot_final = SE3_traj.H.rotation().as_quaternion_xyzw()[-1]
    dH_dt_linear_vel = SE3_traj.dH[:, 3:]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    control_point_rot_mats = control_point_rot.as_matrix()
    plot_SE3_path(ax, SE3_traj, control_point_rot_mats, control_points_trans)
    plot_tf_frame(H_des.rotation().as_matrix(), H_des.translation(), ax=ax, alpha=1.0, colors=2)

    arrow_len = 1.0
    head_ratio = 0.2
    ax.quiver(
        H_trans_initial[0],
        H_trans_initial[1],
        H_trans_initial[2],
        dH_dt_initial[3],
        dH_dt_initial[4],
        dH_dt_initial[5],
        color="red",
        label="Desired initial velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        control_points_trans[0, 0],
        control_points_trans[0, 1],
        control_points_trans[0, 2],
        dH_dt_linear_vel[0, 0],
        dH_dt_linear_vel[0, 1],
        dH_dt_linear_vel[0, 2],
        color="blue",
        label="Spline initial velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        H_trans_final[0],
        H_trans_final[1],
        H_trans_final[2],
        dH_dt_final[3],
        dH_dt_final[4],
        dH_dt_final[5],
        color="darkred",
        label="Desired final velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.quiver(
        control_points_trans[-1, 0],
        control_points_trans[-1, 1],
        control_points_trans[-1, 2],
        dH_dt_linear_vel[-1, 0],
        dH_dt_linear_vel[-1, 1],
        dH_dt_linear_vel[-1, 2],
        color="navy",
        label="Spline final velocity",
        length=arrow_len,
        normalize=False,
        arrow_length_ratio=head_ratio,
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    fig.tight_layout()
    # Save the 3D SE3 path figure as PNG (ensure directory exists and expand ~)
    file_name = save_path / "bspline_SE3_path.png"
    fig.savefig(file_name, dpi=300, bbox_inches="tight")
    # fig.savefig("~/results/bsplinax/bspline_SE3_path.png", dpi=300, bbox_inches="tight")

    fig_rot = plt.figure(figsize=(6, 6))
    ax_rot = fig_rot.add_subplot(111, projection="3d")
    plot_rotation_spline_on_sphere(SE3_traj.H.rotation().as_matrix(), control_point_rot_mats, ax=ax_rot)
    file_name = save_path / "bspline_SO3_path.png"
    fig_rot.savefig(file_name, dpi=300, bbox_inches="tight")

    ## Translation plots
    # Plot trajectories in phase space
    SE3_traj_s = bmp.get_trajectory(in_phase=True)
    linear_dim = bmp.num_dof_translation
    fig, axs = plt.subplots(linear_dim, 4, figsize=(8, 4))
    ss = bmp.bspline_basis.ss
    H_s_trans = SE3_traj_s.H.translation()
    dH_ds_trans = SE3_traj_s.dH[:, 3:]
    d2H_ds2_trans = SE3_traj_s.ddH[:, 3:]
    d3H_ds3_trans = SE3_traj_s.dddH[:, 3:]
    for i in range(linear_dim):
        axs[i, 0].plot(ss, H_s_trans[:, i], label=f"H_trans_{i}(s)")
        axs[i, 1].plot(ss, dH_ds_trans[:, i], label=f"dH_trans_{i}/ds(s)")
        axs[i, 2].plot(ss, d2H_ds2_trans[:, i], label=f"d2H_trans_{i}/ds2(s)")
        axs[i, 3].plot(ss, d3H_ds3_trans[:, i], label=f"d3H_trans_{i}/ds3(s)")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}H_trans/ds^{col}(s)")
        axs[-1, col].set_xlabel("s")
    for i in range(linear_dim):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    # Plot trajectories in time
    fig, axs = plt.subplots(linear_dim, 4, figsize=(8, 4))
    tt = bmp.phase_time.tt
    H_t_trans = SE3_traj.H.translation()
    dH_dt_trans = SE3_traj.dH[:, 3:]
    d2H_dt2_trans = SE3_traj.ddH[:, 3:]
    d3H_dt3_trans = SE3_traj.dddH[:, 3:]
    for i in range(linear_dim):
        axs[i, 0].plot(tt, H_t_trans[:, i], label=f"H_trans_{i}(t)")
        axs[i, 1].plot(tt, dH_dt_trans[:, i], label=f"dH_trans_{i}/dt(t)")
        axs[i, 2].plot(tt, d2H_dt2_trans[:, i], label=f"d2H_trans_{i}/dt2(t)")
        axs[i, 3].plot(tt, d3H_dt3_trans[:, i], label=f"d3H_trans_{i}/dt3(t)")
        axs[i, 0].scatter([tt[0], tt[-1]], [H_trans_initial[i], H_trans_final[i]], color="red", marker="o")
        axs[i, 1].scatter([tt[0], tt[-1]], [dH_dt_initial[3 + i], dH_dt_final[3 + i]], color="red", marker="o")
        axs[i, 2].scatter([tt[0], tt[-1]], [d2H_dt2_initial[3 + i], d2H_dt2_final[3 + i]], color="red", marker="o")
        axs[i, 0].scatter(t_des, H_des.translation()[i], color="red", marker="x")
        axs[i, 1].scatter(t_des, dH_dt_des[3 + i], color="red", marker="x")
        axs[i, 2].scatter(t_des, d2H_dt2_des[3 + i], color="red", marker="x")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}H_trans/dt^{col}(t)")
        axs[-1, col].set_xlabel("t")
    for i in range(linear_dim):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()
    file_name = save_path / "bspline_time_path.png"
    fig.savefig(file_name, dpi=300, bbox_inches="tight")

    ## Rotation plots
    # Plot trajectories in phase space
    SE3_traj_s = bmp.get_trajectory(in_phase=True)
    linear_dim = bmp.num_dof_rotation
    fig, axs = plt.subplots(linear_dim + 1, 4, figsize=(8, 4))
    ss = bmp.bspline_basis.ss
    H_s_rot = SE3_traj_s.H.rotation().as_quaternion_xyzw()
    # H_s_rot = jnp.stack(SE3_traj_s.H.rotation().as_rpy_radians(), axis=-1)
    dH_ds_rot = SE3_traj_s.dH[:, :3]
    d2H_ds2_rot = SE3_traj_s.ddH[:, :3]
    d3H_ds3_rot = SE3_traj_s.dddH[:, :3]
    for i in range(linear_dim + 1):
        axs[i, 0].plot(ss, H_s_rot[:, i], label=f"H_rot_{i}(s)")
        if i < linear_dim:
            axs[i, 1].plot(ss, dH_ds_rot[:, i], label=f"dH_rot_{i}/ds(s)")
            axs[i, 2].plot(ss, d2H_ds2_rot[:, i], label=f"d2H_rot_{i}/ds2(s)")
            axs[i, 3].plot(ss, d3H_ds3_rot[:, i], label=f"d3H_rot_{i}/ds3(s)")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}H_rot/ds^{col}(s)")
        axs[-1, col].set_xlabel("s")
    for i in range(linear_dim + 1):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    # Plot trajectories in time
    fig, axs = plt.subplots(linear_dim + 1, 4, figsize=(8, 4))
    tt = bmp.phase_time.tt
    H_t_rot = SE3_traj.H.rotation().as_quaternion_xyzw()
    # H_t_rot = jnp.stack(SE3_traj.H.rotation().as_rpy_radians, axis=-1)
    dH_dt_rot = SE3_traj.dH[:, :3]
    d2H_dt2_rot = SE3_traj.ddH[:, :3]
    d3H_dt3_rot = SE3_traj.dddH[:, :3]
    for i in range(linear_dim + 1):
        axs[i, 0].plot(tt, H_t_rot[:, i], label=f"H_rot_{i}(t)")
        axs[i, 0].scatter([tt[0], tt[-1]], [H_rot_initial[i], H_rot_final[i]], color="red", marker="o")
        axs[i, 0].scatter(t_des, H_des.rotation().as_quaternion_xyzw()[i], color="red", marker="x")
        if i < linear_dim:
            axs[i, 1].plot(tt, dH_dt_rot[:, i], label=f"dH_rot_{i}/dt(t)")
            axs[i, 2].plot(tt, d2H_dt2_rot[:, i], label=f"d2H_rot_{i}/dt2(t)")
            axs[i, 3].plot(tt, d3H_dt3_rot[:, i], label=f"d3H_rot_{i}/dt3(t)")
            axs[i, 1].scatter([tt[0], tt[-1]], [dH_dt_initial[3 + i], dH_dt_final[3 + i]], color="red", marker="o")
            axs[i, 2].scatter([tt[0], tt[-1]], [d2H_dt2_initial[3 + i], d2H_dt2_final[3 + i]], color="red", marker="o")
            axs[i, 1].scatter(t_des, dH_dt_des[3 + i], color="red", marker="x")
            axs[i, 2].scatter(t_des, d2H_dt2_des[3 + i], color="red", marker="x")
    for col in range(axs.shape[-1]):
        axs[0, col].set_title(f"d^{col}H_rot/dt^{col}(t)")
        axs[-1, col].set_xlabel("t")
    for i in range(linear_dim + 1):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()
    file_name = save_path / "bspline_time_rot.png"
    fig.savefig(file_name, dpi=300, bbox_inches="tight")

    plt.show()
