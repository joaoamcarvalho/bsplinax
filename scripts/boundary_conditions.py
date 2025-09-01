import jax
from bsplinax.bspline import BsplineBasisClamped, bspline_basis_at_s
import jax.numpy as jnp
import matplotlib.pyplot as plt


if __name__ == "__main__":
    bspline = BsplineBasisClamped(degree=4, num_control_points=12, num_phase_points=248)
    control_points = jnp.repeat(
        jnp.linspace(0, 1, bspline.num_control_points - 2 * (bspline.degree - 1))[:, None], 2, axis=-1
    )
    key = jax.random.PRNGKey(0)
    control_points = control_points.at[1:-1].add(0.05 * jax.random.normal(key, shape=control_points[1:-1].shape))

    # Repeat control points to set the initial and final velocities and accelerations to zero (default)
    control_points = jnp.pad(control_points, ((bspline.degree - 1, bspline.degree - 1), (0, 0)), mode="edge")
    assert control_points.shape[0] == bspline.num_control_points

    # Set the initial velocity
    dq_ds_initial = jnp.array([1.0, 0.5])
    control_points = control_points.at[1].set(control_points[0] - dq_ds_initial / bspline.dB_ds[0, 0])
    # Set the final velocity
    dq_ds_final = jnp.array([1.0, 0.5])
    control_points = control_points.at[-2].set(control_points[-1] - dq_ds_final / bspline.dB_ds[-1, -1])

    # Set the initial acceleration
    d2q_ds2_initial = jnp.array([5.0, 10.0])
    control_points = control_points.at[2].set(
        (d2q_ds2_initial - bspline.d2B_ds2[0, 0] * control_points[0] - bspline.d2B_ds2[0, 1] * control_points[1])
        / bspline.d2B_ds2[0, 2]
    )
    # Set the final acceleration
    d2q_ds2_final = jnp.array([15.0, -5.0])
    control_points = control_points.at[-3].set(
        (d2q_ds2_final - bspline.d2B_ds2[-1, -1] * control_points[-1] - bspline.d2B_ds2[-1, -2] * control_points[-2])
        / bspline.d2B_ds2[-1, -3]
    )

    # Compute position and velocity
    p = bspline.B @ control_points
    dp_ds = bspline.dB_ds @ control_points
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(p[:, 0], p[:, 1], label="B-spline curve")
    ax.plot(control_points[:, 0], control_points[:, 1], "x", color="red", label="Control points")
    for i in range(control_points.shape[0]):
        ax.text(control_points[i, 0], control_points[i, 1], str(i), fontsize=12, ha="right")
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
    p = bspline.B @ control_points
    dp_ds = bspline.dB_ds @ control_points
    d2p_ds2 = bspline.d2B_ds2 @ control_points
    d3p_ds3 = bspline.d3B_ds3 @ control_points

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
