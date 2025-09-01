import abc
from functools import partial
import jax
import jax.numpy as jnp

jax.config.update("jax_default_matmul_precision", "high")


@jax.jit
def _safe_div(num: jnp.ndarray, den: jnp.ndarray):
    den_safe = jnp.where(den == 0.0, 1.0, den)
    return (num / den_safe) * (den != 0.0)


@partial(jax.jit, static_argnames=("degree"))
def bspline_basis_at_s(s: float, knots: jnp.ndarray, degree: int):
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
    u_left, u_right = knots[:-1], knots[1:]
    B0 = ((s >= u_left) & (s < u_right)).astype(knots.dtype)
    B = B.at[0].set(B0)

    idx = jnp.arange(last_row_len)

    def step_k(k, B_acc):
        L = last_row_len - k
        # safe gathers (no OOB even though we later mask tail)
        u_i = jnp.take(knots, idx, mode="clip")
        u_i_k = jnp.take(knots, idx + k, mode="clip")
        u_i1 = jnp.take(knots, idx + 1, mode="clip")
        u_i_k1 = jnp.take(knots, idx + k + 1, mode="clip")

        Bprev_i = jnp.take(B_acc[k - 1], idx, mode="clip")
        Bprev_ip = jnp.take(B_acc[k - 1], idx + 1, mode="clip")

        a = _safe_div((s - u_i) * Bprev_i, (u_i_k - u_i))
        b = _safe_div((u_i_k1 - s) * Bprev_ip, (u_i_k1 - u_i1))

        Bk_full = a + b
        Bk = jnp.where(idx < L, Bk_full, 0.0)  # mask invalid tail
        return B_acc.at[k].set(Bk)

    B = jax.lax.fori_loop(1, degree + 1, step_k, B)
    B_s = B[degree, :num_control_points]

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
        self,
        degree: int = 5,
        num_control_points: int = 16,
        is_clamped: bool = False,
        num_phase_points: int = 2048,
    ):
        self.degree = degree
        self.num_control_points = num_control_points
        self.is_clamped = is_clamped
        self.type_bspline = "clamped" if is_clamped else "standard"
        self.num_knots_intervals = (
            self.num_control_points + self.degree
        )  # u = [u_0, ..., u_m], num_knots_intervals := m
        self.num_knots = self.num_knots_intervals + 1
        self.num_phase_points = num_phase_points

        # Build knots vector
        if is_clamped:
            # Repeat degree times the first and last knot points, for setting boundary conditions.
            self.knots = jnp.pad(
                jnp.linspace(0.0, 1.0, self.num_control_points - self.degree + 1),
                (self.degree, self.degree),
                mode="edge",
            )
        else:
            self.knots = jnp.linspace(0.0, 1.0, self.num_knots)

        # Evaluate B-spline bases and derivatives at all phase points
        self.ss = jnp.linspace(0.0, 1.0, self.num_phase_points)

        # Store basis and derivatives matrices evaluated at all phase points
        f_aux = lambda s: bspline_basis_at_s(s, self.knots, self.degree)
        self.B = jax.vmap(f_aux)(self.ss)
        self.dB_ds = jax.vmap(jax.jacrev(f_aux))(self.ss)
        self.d2B_ds2 = jax.vmap(jax.jacrev(jax.jacrev(f_aux)))(self.ss)
        self.d3B_ds3 = jax.vmap(jax.jacrev(jax.jacrev(jax.jacrev(f_aux))))(self.ss)

        # There is a discontinuity at the last knot point (s=1), so derivatives from
        # automatic differentiation are not well defined. We set them manually.
        # https://github.com/pkicki/cnp-b/blob/dd96d2c2e036613f52d170e6a876e9771b593bff/utils/bspline.py
        if is_clamped:
            # B
            self.B = self.B.at[-1, -1].set(1.0)
            # dB_ds
            self.dB_ds = self.dB_ds.at[-1, -1].set((self.num_knots_intervals - 2 * self.degree) * self.degree)
            self.dB_ds = self.dB_ds.at[-1, -2].set(-1.0 * (self.num_knots_intervals - 2 * self.degree) * self.degree)
            # d2B_ds2
            self.d2B_ds2 = self.d2B_ds2.at[-1, -1].set(
                2 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 2 * (self.degree - 1) / 2
            )
            self.d2B_ds2 = self.d2B_ds2.at[-1, -2].set(
                -3 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 2 * (self.degree - 1) / 2
            )
            self.d2B_ds2 = self.d2B_ds2.at[-1, -3].set(
                self.degree * (self.num_knots_intervals - 2 * self.degree) ** 2 * (self.degree - 1) / 2
            )
            # d3B_ds3
            self.d3B_ds3 = self.d3B_ds3.at[-1, -1].set(
                6 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 3 * (self.degree - 2)
            )
            self.d3B_ds3 = self.d3B_ds3.at[-1, -2].set(
                -10.5 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 3 * (self.degree - 2)
            )
            self.d3B_ds3 = self.d3B_ds3.at[-1, -3].set(
                5.5 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 3 * (self.degree - 2)
            )
            self.d3B_ds3 = self.d3B_ds3.at[-1, -4].set(
                -1.0 * self.degree * (self.num_knots_intervals - 2 * self.degree) ** 3 * (self.degree - 2)
            )


class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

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
