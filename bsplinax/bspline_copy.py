import abc
from functools import partial
import jax
import jax.numpy as jnp


def bspline_basis_raw(
    s: float,
    knots: jnp.ndarray,
    degree: int,
    is_clamped: bool = False
):
    """
    Compute B-spline basis and derivatives at a single phase s.
    """
    num_knots = len(knots)
    num_control_points = num_knots - degree - 1  # n
    # Row k should have length: n + degree - k
    row_len = lambda k: num_control_points + degree - k

    # ----- degree-0 basis (one per knot interval) -----
    B_rows = [None] * (degree + 1)
    B0 = jnp.where(
        (s >= knots[:-1]) & (s < knots[1:]),
        1.0, 0.0
    )
    B_rows[0] = B0  # length m-1 = n + degree

    # ----- Cox–de Boor recursion -----
    for k in range(1, degree + 1):
        L = row_len(k)               # number of functions on this row
        Bk = jnp.zeros(L)
        for i in range(L):
            # left term
            denom1 = knots[i + k] - knots[i]
            a = jnp.where(denom1 != 0, (s - knots[i]) / denom1 * B_rows[k - 1][i], 0.0)
            # right term
            denom2 = knots[i + k + 1] - knots[i + 1]
            b = jnp.where(denom2 != 0, (knots[i + k + 1] - s) / denom2 * B_rows[k - 1][i + 1], 0.0)
            Bk = Bk.at[i].set(a + b)
        B_rows[k] = Bk               # length shrinks by 1 each row

    # Top row has exactly num_control_points entries
    B_s = B_rows[degree]

    # Optional endpoint fix for clamped case so last basis hits 1 at s == knots[-1]
    if is_clamped:
        B_s = B_s.at[-1].set(jnp.where(s == knots[-1], 1.0, B_s[-1]))

    # ----- Derivatives (using the same triangular rows) -----
    def dB(k: int, i: int):
        if k == 0:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        term1 = jnp.where(m1 != 0, B_rows[k - 1][i] / m1, 0.0)
        term2 = jnp.where(m2 != 0, B_rows[k - 1][i + 1] / m2, 0.0)
        return k * (term1 - term2)

    def ddB(k: int, i: int):
        if k <= 1:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, dB(k - 1, i) / m1, 0.0)
            - jnp.where(m2 != 0, dB(k - 1, i + 1) / m2, 0.0)
        )

    def dddB(k: int, i: int):
        if k <= 2:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, ddB(k - 1, i) / m1, 0.0)
            - jnp.where(m2 != 0, ddB(k - 1, i + 1) / m2, 0.0)
        )

    dB_ds   = jnp.array([dB(degree, i)   for i in range(num_control_points)])
    d2B_ds2 = jnp.array([ddB(degree, i)  for i in range(num_control_points)])
    d3B_ds3 = jnp.array([dddB(degree, i) for i in range(num_control_points)])

    return B_s, dB_ds, d2B_ds2, d3B_ds3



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
        num_phase_points: int = 1024,
        is_clamped: bool = False
    ):
        self.degree = degree
        self.num_control_points = num_control_points
        self.num_phase_points = num_phase_points
        self.num_knots = self.degree + self.num_control_points + 1
        
        if is_clamped:
            self.knots = jnp.pad(jnp.linspace(0.0, 1.0, self.num_knots - 2 * self.degree), (self.degree,), mode="edge")
        else:
            self.knots = jnp.linspace(0.0, 1.0, self.num_knots)
        self.is_clamped = is_clamped
        self.type_bspline = "clamped" if is_clamped else "standard"

        # Evaluate B-spline bases and derivatives at all phase points
        self.ss = jnp.linspace(0.0, 1.0, self.num_phase_points, endpoint=False)
        
        # basis and derivatives
        f = lambda s: bspline_basis_raw(s, self.knots, self.degree, is_clamped=self.is_clamped)
        B_all = jax.vmap(f)(self.ss)

        self.B = B_all[0]
        self.dB_ds = B_all[1]
        self.d2B_ds2 = B_all[2]
        self.d3B_ds3 = B_all[3]
        

class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, is_clamped=True)


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # plot bspline basis
    # for bspline_class in [BsplineBasis, BsplineBasisClamped]:
    #     for degree, num_control_points in [
    #         # (0, 1), (0, 3),
    #         # (1, 3),
    #         # (2, 4), 
    #         (3, 5),
    #         # (3, 7), (4, 8),
    #         # (5, 10)
    #         ]:
    #         fig, axs = plt.subplots(1, 4, figsize=(16, 4))
    #         bspline = bspline_class(degree=degree, num_control_points=num_control_points, num_phase_points=248)
    #         for j, (ax, B) in enumerate(zip(
    #             axs.flatten(),
    #             [bspline.B, bspline.dB_ds, bspline.d2B_ds2, bspline.d3B_ds3])
    #         ):  
    #             # plot basis functions
    #             for i in range(B.shape[1]):
    #                 ax.plot(bspline.ss, B[:, i], label=f'$B_{i}(s)$')
    #             # plot knots
    #             ax.plot(bspline.knots, jnp.zeros_like(bspline.knots), 'x', color='red')
    #             for knot in bspline.knots:
    #                 ax.axvline(knot, color='red', linestyle='--', alpha=0.3)
    #             ax.set_title(
    #                 f"d^{j}B/ds^{j}\n",
    #                 fontsize=10
    #             )
    #             ax.set_xlabel('s')
    #         fig.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=min(B.shape[1], 5), fontsize=8)
    #         fig.suptitle(
    #             f"B-spline ({bspline.type_bspline}) basis functions"
    #             f" degree: {bspline.degree},"
    #             f" num_control_points: {bspline.num_control_points},"
    #             f" num_knots: {len(bspline.knots)}",
    #             fontsize=10
    #         )
    #         fig.tight_layout()
    
    # plot 2D curve
    bspline = BsplineBasisClamped(degree=5, num_control_points=12, num_phase_points=1024)
    control_points = jnp.array([[0.0, 0.0], [0.2, 0.2], [0.4, 0.4], [0.6, 0.6], [0.8, 0.8], [1.0, 1.0]])
    # repeat control points for initial and final velocity and acceleration
    control_points = jnp.concatenate([
        control_points[:1], control_points[:1], control_points[:1],
        control_points,
        control_points[-1:], control_points[-1:], control_points[-1:]
    ])
    p = bspline.B @ control_points
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(p[:, 0], p[:, 1], label='B-spline curve')
    ax.plot(control_points[:, 0], control_points[:, 1], 'x', color='red', label='Control points')
    ax.legend()
    ax.set_title(f"B-spline ({bspline.type_bspline}) curve")
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    
    # plot in phase space
    p = bspline.B @ control_points
    dp_ds = bspline.dB_ds @ control_points
    d2p_ds2 = bspline.d2B_ds2 @ control_points
    d3p_ds3 = bspline.d3B_ds3 @ control_points
    fig, axs = plt.subplots(control_points.shape[-1], 4, figsize=(8, 4))
    ss = bspline.ss
    for i in range(p.shape[-1]):
        axs[i, 0].plot(ss, p[:, i], label=f'p_{i}(s)')
        axs[i, 1].plot(ss, dp_ds[:, i], label=f'dp_{i}/ds(s)')
        axs[i, 2].plot(ss, d2p_ds2[:, i], label=f'd2p_{i}/ds2(s)')
        axs[i, 3].plot(ss, d3p_ds3[:, i], label=f'd3p_{i}/ds3(s)')
    for i in range(axs.shape[-1]):
        axs[0, i].set_ylabel(f'd^{i}p/ds^{i}(s)')
        axs[-1, i].set_xlabel('s')
    for i in range(p.shape[-1]):
        axs[i, 0].set_ylabel(f'd_{i}')
    fig.tight_layout()
    plt.show()
