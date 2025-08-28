import abc
from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "high")


@jax.jit
def _safe_div(num: jnp.ndarray, den: jnp.ndarray):
    den_safe = jnp.where(den == 0.0, 1.0, den)
    return (num / den_safe) * (den != 0.0)


@partial(jax.jit, static_argnames=("degree", "is_clamped"))
def bspline_basis_at_s(s: float, knots: jnp.ndarray, degree: int, is_clamped: bool):
    """
    Compute the B-spline basis function values at a given phase s.

    Args:
        s (float): The phase parameter.
        knots (jnp.ndarray): The knot vector.
        degree (int): The degree of the B-spline.
        is_clamped (bool): Whether the B-spline is clamped at the boundaries.

    Returns:
        jnp.ndarray: The B-spline basis function values at s.
    """

    num_knots = knots.shape[0]
    num_control_points = num_knots - degree - 1
    last_row_len = num_knots - 1

    B = jnp.zeros((degree + 1, last_row_len), dtype=knots.dtype)

    # degree-0
    t_left, t_right = knots[:-1], knots[1:]
    B0 = ((s >= t_left) & (s < t_right)).astype(knots.dtype)
    B = B.at[0].set(B0)

    idx = jnp.arange(last_row_len)

    def step_k(k, B_acc):
        L = last_row_len - k
        # safe gathers (no OOB even though we later mask tail)
        t_i = jnp.take(knots, idx, mode="clip")
        t_i_k = jnp.take(knots, idx + k, mode="clip")
        t_i1 = jnp.take(knots, idx + 1, mode="clip")
        t_i_k1 = jnp.take(knots, idx + k + 1, mode="clip")

        Bprev_i = jnp.take(B_acc[k - 1], idx, mode="clip")
        Bprev_ip = jnp.take(B_acc[k - 1], idx + 1, mode="clip")

        a = _safe_div((s - t_i) * Bprev_i, (t_i_k - t_i))
        b = _safe_div((t_i_k1 - s) * Bprev_ip, (t_i_k1 - t_i1))

        Bk_full = a + b
        Bk = jnp.where(idx < L, Bk_full, 0.0)  # mask invalid tail
        return B_acc.at[k].set(Bk)

    B = jax.lax.fori_loop(1, degree + 1, step_k, B)
    B_s = B[degree, :num_control_points]

    # endpoint tweak for clamped B-spline
    B_s = jax.lax.cond(
        is_clamped,
        lambda v: v.at[-1].set(jnp.where(s == knots[-1], 1.0, v[-1])),
        lambda v: v,
        B_s,
    )
    return B_s


class BsplineBasis(abc.ABC):
    r"""
    Abstract base class for B-spline basis function matrices.
    We use the uniformly spaced knot vector u \in [0, 1], adapted if a clamped form is used.
    Given a vector w \in R^{n_b} of control points, the B-spline basis matrices allow for computing paths and derivatives
    for a point in phase space s \in [0, 1].
        p(s) = \sum_{i=0}^{n_b-1} B_i(s) w_i
        dp/ds(s) = \sum_{i=0}^{n_b-1} dB_ds_i(s) w_i
        ...
    Note that in this form dB_ds is not a "true" B-spline basis, because it does not satisfy the
    partition of unity property, since \sum_{i=0}^{n_b-1} dB_ds_i(s) != 0.
    """

    def __init__(
        self, degree: int = 5, num_control_points: int = 16, num_phase_points: int = 2048, is_clamped: bool = False
    ):
        self.degree = degree
        self.num_control_points = num_control_points
        self.num_phase_points = num_phase_points
        self.num_knots = self.degree + self.num_control_points + 1

        if is_clamped:
            # Repeat degree+1 times the first and last knot points, to ensure the resulting B-spline path curve
            # starts and ends at the first and last control points, respectively.
            self.knots = jnp.pad(jnp.linspace(0.0, 1.0, self.num_knots - 2 * self.degree), (self.degree,), mode="edge")
        else:
            self.knots = jnp.linspace(0.0, 1.0, self.num_knots)
        self.is_clamped = is_clamped
        self.type_bspline = "clamped" if is_clamped else "standard"

        # Evaluate B-spline bases and derivatives at all phase points
        self.ss = jnp.linspace(0.0, 1.0, self.num_phase_points)

        # Store basis and derivatives matrices evaluated at all phase points
        f = lambda s: bspline_basis_at_s(s, self.knots, self.degree, self.is_clamped)
        self.B = jax.vmap(f)(self.ss)
        self.dB_ds = jax.vmap(jax.jacrev(f))(self.ss)
        self.d2B_ds2 = jax.vmap(jax.jacrev(jax.jacrev(f)))(self.ss)
        self.d3B_ds3 = jax.vmap(jax.jacrev(jax.jacrev(jax.jacrev(f))))(self.ss)


class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # plot bspline basis
    for bspline_class in [BsplineBasis, BsplineBasisClamped]:
        for degree, num_control_points in [
            (0, 5),
            (1, 5),
            (2, 5),
            (3, 5),
            (4, 5),
            # (0, 1), (0, 3),
            # (1, 3),
            # (2, 4),
            # (3, 5),
            # (3, 7), (4, 8),
            # (5, 10)
        ]:
            fig, axs = plt.subplots(1, 4, figsize=(16, 4))
            bspline = bspline_class(degree=degree, num_control_points=num_control_points, num_phase_points=248)
            ss = jnp.linspace(0.0, 1.0, bspline.num_phase_points)
            for j, (ax, B) in enumerate(
                zip(axs.flatten(), [bspline.B, bspline.dB_ds, bspline.d2B_ds2, bspline.d3B_ds3])
            ):
                # plot basis functions
                for i in range(B.shape[1]):
                    ax.plot(ss, B[:, i], label=f"$B_{i}(s)$")
                # plot knots
                ax.plot(bspline.knots, jnp.zeros_like(bspline.knots), "x", color="red")
                for knot in bspline.knots:
                    ax.axvline(knot, color="red", linestyle="--", alpha=0.3)
                ax.set_title(f"d^{j}B/ds^{j}\n", fontsize=10)
                ax.set_xlabel("s")
            fig.legend(loc="lower center", bbox_to_anchor=(0.5, -0.4), ncol=min(B.shape[1], 5), fontsize=8)
            fig.suptitle(
                f"B-spline ({bspline.type_bspline}) basis functions"
                f" degree: {bspline.degree},"
                f" num_control_points: {bspline.num_control_points},"
                f" num_knots: {len(bspline.knots)}",
                fontsize=10,
            )
            fig.tight_layout()

    # plot 2D curve
    bspline = BsplineBasisClamped(degree=5, num_control_points=12, num_phase_points=1024)
    control_points = jnp.array([[0.0, 0.0], [0.2, 0.3], [0.5, 0.6], [0.4, 0.7], [0.7, 0.75], [1.0, 1.0]])
    # repeat control points to set the initial and final velocities and accelerations to zero
    control_points = jnp.concatenate(
        [jnp.repeat(control_points[:1], 3, axis=0), control_points, jnp.repeat(control_points[-1:], 3, axis=0)]
    )
    assert control_points.shape[0] == bspline.num_control_points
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
        scale=1,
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
        scale=1,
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
