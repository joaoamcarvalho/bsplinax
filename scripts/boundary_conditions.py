if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt

    from bsplinax.bspline import BsplineBasisClamped, bspline_basis_at_s

    bspline = BsplineBasisClamped(degree=4, num_control_points=12, num_phase_points=248)
    control_points = jnp.repeat(
        jnp.linspace(0, 1, bspline.num_control_points - 2 * (bspline.degree - 1))[:, None], 2, axis=-1
    )
    key = jax.random.PRNGKey(0)
    # add some noise
    control_points = control_points + 0.025 * jax.random.normal(key, shape=control_points.shape)

    # Repeat control points to set the initial and final velocities and accelerations to zero (default)
    control_points = jnp.pad(control_points, ((bspline.degree - 1, bspline.degree - 1), (0, 0)), mode="edge")
    assert control_points.shape[0] == bspline.num_control_points

    # r(s) = ds/dt (s)
    trajectory_duration = 7.0
    r_s = jnp.ones_like(bspline.ss) * 1 / trajectory_duration
    dr_ds = jnp.zeros_like(r_s)
    d2r_ds2 = jnp.zeros_like(r_s)
    tt = jnp.linspace(0.0, trajectory_duration, r_s.shape[0])

    # Set the initial and final positions
    q_initial = jnp.array([0.0, 0.0])
    control_points = control_points.at[0].set(q_initial)
    q_final = jnp.array([1.0, 1.0])
    control_points = control_points.at[-1].set(q_final)

    # Set the initial velocity
    dq_dt_initial = jnp.array([0.9, 0.9]) * 0.1
    dp_ds_initial = dq_dt_initial / r_s[0]
    control_points = control_points.at[1].set(control_points[0] - dp_ds_initial / bspline.dB_ds[0, 0])
    # Set the final velocity
    dq_dt_final = jnp.array([0.8, 0.8]) * 0.1
    dp_ds_final = dq_dt_final / r_s[-1]
    control_points = control_points.at[-2].set(control_points[-1] - dp_ds_final / bspline.dB_ds[-1, -1])

    # Set the initial acceleration
    d2q_dt2_initial = jnp.array([1.0, 2.0]) * 0
    d2p_ds2_initial = (d2q_dt2_initial - dp_ds_initial * dr_ds[0] * r_s[0]) / (r_s[0] ** 2)
    control_points = control_points.at[2].set(
        (d2p_ds2_initial - bspline.d2B_ds2[0, 0] * control_points[0] - bspline.d2B_ds2[0, 1] * control_points[1])
        / bspline.d2B_ds2[0, 2]
    )
    # Set the final acceleration
    d2q_dt2_final = jnp.array([1.0, 3.0]) * 0
    d2p_ds2_final = (d2q_dt2_final - dp_ds_final * dr_ds[-1] * r_s[-1]) / (r_s[-1] ** 2)
    control_points = control_points.at[-3].set(
        (d2p_ds2_final - bspline.d2B_ds2[-1, -1] * control_points[-1] - bspline.d2B_ds2[-1, -2] * control_points[-2])
        / bspline.d2B_ds2[-1, -3]
    )

    # Compute position, velocity and acceleration in phase and time
    p = bspline.B @ control_points
    dp_ds = bspline.dB_ds @ control_points
    d2p_ds2 = bspline.d2B_ds2 @ control_points
    d3p_ds3 = bspline.d3B_ds3 @ control_points

    q = p
    dq_dt = dp_ds * r_s[..., None]
    d2q_dt2 = d2p_ds2 * r_s[..., None] ** 2 + dp_ds * dr_ds[..., None] * r_s[..., None]
    d3q_dt3 = (
        d3p_ds3 * r_s[..., None] ** 3
        + d2p_ds2 * 2 * dr_ds[..., None] * r_s[..., None] ** 2
        + d2p_ds2 * dr_ds[..., None] * r_s[..., None] ** 2
        + dp_ds * d2r_ds2[..., None] * r_s[..., None] ** 2
        + dp_ds * dr_ds[..., None] ** 2 * r_s[..., None]
    )

    # Plot trajectories in 2D
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(p[:, 0], p[:, 1], label="B-spline curve")
    ax.plot(control_points[:, 0], control_points[:, 1], "x", color="red", label="Control points")
    for i in range(control_points.shape[0]):
        ax.text(control_points[i, 0], control_points[i, 1], str(i), fontsize=12, ha="right")
    ax.quiver(
        control_points[0, 0],
        control_points[0, 1],
        dq_dt[0, 0],
        dq_dt[0, 1],
        color="blue",
        label="Initial velocity",
        angles="xy",
        scale_units="xy",
        scale=1,
    )
    ax.quiver(
        control_points[-1, 0],
        control_points[-1, 1],
        dq_dt[-1, 0],
        dq_dt[-1, 1],
        color="green",
        label="Final velocity",
        angles="xy",
        scale_units="xy",
        scale=1,
    )
    ax.legend()
    ax.set_title(f"B-spline ({bspline.type_bspline}) curve")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # plot trajectories in phase space
    fig, axs = plt.subplots(control_points.shape[-1], 4, figsize=(8, 4))
    ss = jnp.linspace(0.0, 1.0, bspline.num_phase_points)
    for i in range(p.shape[-1]):
        axs[i, 0].plot(ss, p[:, i], label=f"p_{i}(s)")
        axs[i, 1].plot(ss, dp_ds[:, i], label=f"dp_{i}/ds(s)")
        axs[i, 2].plot(ss, d2p_ds2[:, i], label=f"d2p_{i}/ds2(s)")
        axs[i, 3].plot(ss, d3p_ds3[:, i], label=f"d3p_{i}/ds3(s)")
    for i in range(axs.shape[-1]):
        axs[0, i].set_title(f"d^{i}p/ds^{i}(s)")
        axs[-1, i].set_xlabel("s")
    for i in range(p.shape[-1]):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    # plot trajectories in time
    fig, axs = plt.subplots(control_points.shape[-1], 4, figsize=(8, 4))
    for i in range(q.shape[-1]):
        axs[i, 0].plot(tt, q[:, i], label=f"q_{i}(t)")
        axs[i, 1].plot(tt, dq_dt[:, i], label=f"dq_{i}/dt(t)")
        axs[i, 2].plot(tt, d2q_dt2[:, i], label=f"d2q_{i}/dt2(t)")
        axs[i, 3].plot(tt, d3q_dt3[:, i], label=f"d3q_{i}/dt3(t)")
    # plot desired boundaries marker
    for i in range(q.shape[-1]):
        axs[i, 0].scatter([tt[0], tt[-1]], [q_initial[i], q_final[i]], color="red", marker="o")
        axs[i, 1].scatter([tt[0], tt[-1]], [dq_dt_initial[i], dq_dt_final[i]], color="red", marker="o")
        axs[i, 2].scatter([tt[0], tt[-1]], [d2q_dt2_initial[i], d2q_dt2_final[i]], color="red", marker="o")
    for i in range(axs.shape[-1]):
        axs[0, i].set_title(f"d^{i}q/dt^{i}(t)")
        axs[-1, i].set_xlabel("t")
    for i in range(q.shape[-1]):
        axs[i, 0].set_ylabel(f"d_{i}")
    fig.tight_layout()

    plt.show()
