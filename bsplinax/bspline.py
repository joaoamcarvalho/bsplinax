import abc
import jax
import jax.numpy as jnp


def bspline_basis(
    degree: int,
    knots: jnp.ndarray,
    s: float,
    type_bspline: str = "standard"
):
    """
    Compute B-spline basis and derivatives at a single phase s.
    """
    assert type_bspline in ["standard", "clamped"], f"Invalid B-spline type {type_bspline}"

    m = len(knots)
    num_control_points = m - degree - 1  # n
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
    if type_bspline == "clamped":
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
    Given a vector w \in R^{n_b} of control points, the Bspline basis matrices allow for computing paths and derivatives 
    for a point in phase space s \in [0, 1].
        p(s) = \sum_{i=0}^{n_b-1} w_i B_i(s)
        dp/ds(s) = \sum_{i=0}^{n_b-1} w_i dB_ds_i(s)
        ...
    Note that in this form dB_ds is not a "true" Bspline basis, because it does not satisfy the
    partition of unity property, since \sum_{i=0}^{n_b-1} dB_ds_i(s) != 0.
    """
    def __init__(
        self,
        degree: int = 5,
        num_control_points: int = 16,
        num_phase_points: int = 1024,
        type_bspline: str = "standard"
    ):
        self.degree = degree
        self.num_control_points = num_control_points
        self.num_phase_points = num_phase_points
        self.m = self.degree + self.num_control_points + 1  # number of knots

        if type_bspline == "standard":
            self.knots = jnp.linspace(0.0, 1.0, self.m)
        elif type_bspline == "clamped":
            self.knots = jnp.pad(jnp.linspace(0.0, 1.0, self.m - 2 * self.degree), (self.degree,), mode="edge")
        else:
            raise ValueError(f"Unknown B-spline type: {type_bspline}")
        self.type_bspline = type_bspline

        # Evaluate B-spline bases and derivatives at all phase points
        ss = jnp.linspace(0.0, 1.0, self.num_phase_points)
        
        # Vectorized version over multiple values of phases s
        # Each basis matrix has dimensions (num_phase_points, num_control_points)
        _basis = jax.vmap(lambda s: bspline_basis(self.degree, self.knots, s, type_bspline=self.type_bspline))(ss)
        self.B = _basis[0]
        self.dB_ds = _basis[1]
        self.d2B_ds2 = _basis[2]
        self.d3B_ds3 = _basis[3]
        

class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, type_bspline="clamped")


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    # plot bspline basis
    for bspline_class in [BsplineBasis, BsplineBasisClamped]:
        for degree, num_control_points in [
            (0, 1), (0, 3),
            (1, 3),
            (2, 4), (3, 5), (3, 7), (4, 8), (5, 10)
            ]:
            fig, ax = plt.subplots(1, 1, figsize=(8, 6))
            bspline = bspline_class(degree=degree, num_control_points=num_control_points, num_phase_points=248)
            ss = jnp.linspace(0.0, 1.0, bspline.num_phase_points)
            B = bspline.B
            # plot basis functions
            for i in range(B.shape[1]):
                ax.plot(ss, B[:, i], label=f'B_{i}(s)')
            # plot knots
            ax.plot(bspline.knots, jnp.zeros_like(bspline.knots), 'x', color='red')
            for knot in bspline.knots:
                ax.axvline(knot, color='red', linestyle='--', alpha=0.3)
            ax.set_title(
                f"B-spline ({bspline.type_bspline}) basis functions\n"
                f" degree: {bspline.degree},"
                f" num_control_points: {bspline.num_control_points},"
                f" num_knots: {len(bspline.knots)}",
                fontsize=10
            )
            ax.set_xlabel('s')
            ax.set_ylabel('B_i(s)')
            ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.4), ncol=min(B.shape[1], 5), fontsize=8)
            fig.tight_layout()
            plt.show()

