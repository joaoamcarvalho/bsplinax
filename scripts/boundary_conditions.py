import jax
from bsplinax.bspline import BsplineBasisClamped, bspline_basis_at_s
import jax.numpy as jnp
import matplotlib.pyplot as plt


if __name__ == "__main__":
    bspline = BsplineBasisClamped(degree=3, num_control_points=10, num_phase_points=1024)
    control_points = jnp.array([[0.0, 0.0], [0.2, 0.3], [0.5, 0.6], [0.4, 0.7], [0.7, 0.75], [1.0, 1.0]])

    # Repeat control points to set the start and end velocities and accelerations to zero
    control_points = jnp.concatenate(
        [jnp.repeat(control_points[:1], 2, axis=0), control_points, jnp.repeat(control_points[-1:], 2, axis=0)]
    )
    assert control_points.shape[0] == bspline.num_control_points

    # Set the start velocity
    dq_dt_start = jnp.array([1.0, 1.0])
    ds_dt_at_0 = 1.0
    dp_dt_at_basis_0_at_s_0 = bspline.dB_ds[0, 0] * ds_dt_at_0
    control_points = control_points.at[1].set(
        # control_points[0] - dq_dt_start / dp_dt_at_basis_0_at_s_0
        control_points[0]
        + dq_dt_start / (bspline.degree * (bspline.num_control_points - bspline.degree))
    )

    # Set the start acceleration
    d2q_dt2_start = jnp.array([0.0, 0.0])
    d2s_dt2_at_0 = 1.0
    d2p_dt2_at_basis_0_at_s_0 = bspline.d2B_ds2[0, 0] * d2s_dt2_at_0
    h = 1 / (bspline.num_control_points - bspline.degree)
    control_points = control_points.at[2].set(
        # 2 * control_points[1] - control_points[0] + d2q_dt2_start / d2p_dt2_at_basis_0_at_s_0
        control_points[0]
        + 2 * h / bspline.degree
    )

    # Set the end velocity
    dq_dt_end = jnp.array([1.0, 1.0])
    ds_dt_at_1 = 1.0
    dp_dt_at_basis_nM1_at_s_1 = bspline.dB_ds[-1, -1] * ds_dt_at_1
    control_points = control_points.at[-2].set(control_points[-1] - dq_dt_end / dp_dt_at_basis_nM1_at_s_1)

    # Compute position and velocity
    p = bspline.B @ control_points
    dp_ds = bspline.dB_ds @ control_points
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(p[:, 0], p[:, 1], label="B-spline curve")
    ax.plot(control_points[:, 0], control_points[:, 1], "x", color="red", label="Control points")
    ax.quiver(
        control_points[0, 0],
        control_points[0, 1],
        dp_ds[0, 0],
        dp_ds[0, 1],
        color="blue",
        label="Initial velocity",
        angles="xy",
        scale_units="xy",
        scale=15,
    )
    ax.quiver(
        control_points[-1, 0],
        control_points[-1, 1],
        dp_ds[-1, 0],
        dp_ds[-1, 1],
        color="green",
        label="Final velocity",
        angles="xy",
        scale_units="xy",
        scale=15,
    )
    ax.legend()
    ax.set_title(f"B-spline ({bspline.type_bspline}) curve")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # plot in phase space
    p_fn = lambda s: bspline_basis_at_s(s, bspline.knots, bspline.degree, bspline.is_clamped) @ control_points
    p = jax.vmap(p_fn)(bspline.ss)
    dp_ds = jax.vmap(jax.jacrev(p_fn))(bspline.ss)
    d2p_ds2 = jax.vmap(jax.jacrev(jax.jacrev(p_fn)))(bspline.ss)
    d3p_ds3 = jax.vmap(jax.jacrev(jax.jacrev(jax.jacrev(p_fn)))(bspline.ss))

    # p = bspline.B @ control_points
    # dp_ds = bspline.dB_ds @ control_points
    # d2p_ds2 = bspline.d2B_ds2 @ control_points
    # d3p_ds3 = bspline.d3B_ds3 @ control_points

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
    plt.show()


# m = p + n + 1
# delta = 1/(m-2p) = 1/(n-p+1)

# c1  = delta/p * dy0 +c0 =
#     = 1/(p * (n-p+1)) * dy0 + c0


# h = 1/(n-p)

# c1  = c0 + h/p dy0
#     = c0 + 1/(p * (n-p)) * dy0
