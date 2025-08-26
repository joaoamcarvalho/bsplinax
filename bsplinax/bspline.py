import abc
import jax
import jax.numpy as jnp


def bspline_basis(
    degree: int,
    knots: jnp.ndarray,
    s: float
):
    """
    Compute B-spline basis and derivatives at a single phase s.
    """
    num_control_points = len(knots) - degree - 1
    B = jnp.zeros((degree + 1, num_control_points))  # rows: degree 0..k, cols: control points

    # Degree 0 basis
    B = B.at[0].set(
        jnp.where(
            (s >= knots[:num_control_points]) & (s < knots[1:num_control_points+1]),
            1.0, 0.0
        )
    )
    
    # Build basis functions recursively (Cox–de Boor)
    for k in range(1, degree + 1):
        Bk = jnp.zeros(num_control_points)
        for i in range(num_control_points):
            denom1 = knots[i + k] - knots[i]
            a = jnp.where(denom1 != 0, (s - knots[i]) / denom1 * B[k - 1, i], 0.0)

            denom2 = knots[i + k + 1] - knots[i + 1]
            b = jnp.where(
                (denom2 != 0) & (i + 1 < num_control_points),
                (knots[i + k + 1] - s) / denom2 * B[k - 1, i + 1],
                0.0
            )
            Bk = Bk.at[i].set(a + b)
        B = B.at[k].set(Bk)
    
    # Derivative functions (recursively)
    def dB(k, i):
        if k == 0:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        term1 = jnp.where(m1 != 0, B[k - 1, i] / m1, 0.0)
        term2 = jnp.where((i + 1 < num_control_points) & (m2 != 0), B[k - 1, i + 1] / m2, 0.0)
        return k * (term1 - term2)

    def ddB(k, i):
        if k <= 1:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, dB(k - 1, i) / m1, 0.0)
            - jnp.where((i + 1 < num_control_points) & (m2 != 0), dB(k - 1, i + 1) / m2, 0.0)
        )

    def dddB(k, i):
        if k <= 2:
            return 0.0
        m1 = knots[i + k] - knots[i]
        m2 = knots[i + k + 1] - knots[i + 1]
        return k * (
            jnp.where(m1 != 0, ddB(k - 1, i) / m1, 0.0)
            - jnp.where((i + 1 < num_control_points) & (m2 != 0), ddB(k - 1, i + 1) / m2, 0.0)
        )

    # Collect results
    B_s     = B[degree]
    B_s     = B_s.at[-1].set(jnp.where(s == knots[-1], 1.0, B_s[-1]))
    dB_ds   = jnp.array([dB(degree, i)   for i in range(num_control_points)])
    d2B_ds2 = jnp.array([ddB(degree, i)  for i in range(num_control_points)])
    d3B_ds3 = jnp.array([dddB(degree, i) for i in range(num_control_points)])

    return B_s, dB_ds, d2B_ds2, d3B_ds3



def bspline_basis_vectorized(
    degree: int,
    knots: jnp.ndarray,
    ss: jnp.ndarray
):
    """
    Vectorized version over multiple values of phases s
    """
    return jax.vmap(lambda s: bspline_basis(degree, knots, s))(ss)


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

        # Evaluate B-spline bases and derivatives at all phase points
        ss = jnp.linspace(0.0, 1.0, self.num_phase_points)
        basis_all = bspline_basis_vectorized(self.degree, self.knots, ss)
        self.B = basis_all[0]
        self.dB_ds = basis_all[1]
        self.d2B_ds2 = basis_all[2]
        self.d3B_ds3 = basis_all[3]
        

class BsplineBasisClamped(BsplineBasis):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, type_bspline="clamped")


if __name__ == "__main__":
    # plot bspline basis
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    bspline = BsplineBasis(degree=3, num_control_points=6, num_phase_points=100)
    ss = jnp.linspace(0.0, 1.0, bspline.num_phase_points)
    B = bspline.B
    for i in range(B.shape[1]):
        ax.plot(ss, B[:, i], label=f'B_{i}(s)')
    # plot knots with cross
    ax.plot(bspline.knots, jnp.zeros_like(bspline.knots), 'x', color='red')
    ax.set_title(f'B-spline Basis Functions, degree: {bspline.degree}')
    ax.set_xlabel('s')
    ax.set_ylabel('B_i(s)')
    ax.legend()
    plt.show()

