import abc

import jax
import jax.numpy as jnp


@jax.jit
def convert_r_to_t(r: jnp.ndarray) -> jnp.ndarray:
    """
    Trapezoidal integration of dt(s) = 1/r(s) * ds, with r(s)=ds/dt(s) and ds = 1/N.
    Produces t[0]=0 and cumulative times at each sample.
    """
    n = r.shape[0]
    if n == 1:
        return jnp.zeros_like(r)

    dt = 1.0 / r / n  # dt_k at each sample
    # Increments between consecutive samples using central (trapezoidal) rule
    increments = 0.5 * (dt[:-1] + dt[1:])  # length n-1
    t = jnp.concatenate([jnp.zeros_like(dt[:1]), jnp.cumsum(increments)], axis=-1)  # length n
    return t


class PhaseTime(abc.ABC):
    def __init__(self, trajectory_duration: float = 5.0, num_time_points: int = 248, **kwargs):  # seconds
        self.trajectory_duration = trajectory_duration
        self.num_time_points = num_time_points

        # phase variable
        self.ss = jnp.linspace(0.0, 1.0, num_time_points)
        self.ds = 1.0 / num_time_points

        # adjust r(s) to match the desired trajectory duration
        rs_tmp = self.r_fn(self.ss)
        tt_tmp = convert_r_to_t(rs_tmp)
        ratio = tt_tmp[-1] / self.trajectory_duration

        # r(s) = ds/dt(s)
        # TODO - check ratio
        self.r = rs_tmp * ratio
        # r(s)^-1 = dt/ds
        self.r_inv = 1.0 / self.r

        # derivatives
        # TODO - check ratio
        self.dr_ds = self.dr_ds_fn(self.ss) * ratio
        self.d2r_ds2 = self.d2r_ds2_fn(self.ss) * ratio

        # time variable
        self.tt = convert_r_to_t(self.r)

    @abc.abstractmethod
    def r_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        """Implements r(s) = ds/dt as a function of s."""
        raise NotImplementedError

    @abc.abstractmethod
    def dr_ds_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        """Implements dr(s)/ds as a function of s."""
        raise NotImplementedError

    @abc.abstractmethod
    def d2r_ds2_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        """Implements d^2r(s)/ds^2 as a function of s."""
        raise NotImplementedError

    def phi_s(self, s: jnp.ndarray) -> jnp.ndarray:
        r"""t = \phi(s)"""
        raise NotImplementedError

    def phi_inv_t(self, t: jnp.ndarray) -> jnp.ndarray:
        r"""s = \phi^{-1}(t)"""
        raise NotImplementedError


class PhaseTimeLinear(PhaseTime):
    r"""
    Linear phase-time mapping.
    Phase and time evolving linearly with t = phi(s) = s * T, with T being the trajectory duration.
    """

    def r_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        return jnp.ones_like(s) / self.trajectory_duration

    def dr_ds_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(s)

    def d2r_ds2_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(s)

    def phi_s(self, s: jnp.ndarray) -> jnp.ndarray:
        return s * self.trajectory_duration

    def phi_inv_t(self, t: jnp.ndarray) -> jnp.ndarray:
        return t / self.trajectory_duration


class PhaseTimeSigmoid(PhaseTime):
    r"""
    ``Sigmoid"" phase-time mapping.
    Prevents the velocity and acceleration to abruptly change at the start and end of the trajectory.
    """

    def __init__(self, alpha: float = 2.1, **kwargs):
        assert alpha > 2, "alpha must be greater than 2"
        self.alpha = alpha
        self.eps = 1.0
        super().__init__(**kwargs)

    def r_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        a = self.alpha
        return (4**a) * (s ** (a - 1)) * ((1 - s) ** (a - 1)) + self.eps

    def dr_ds_fn(self, s: jnp.ndarray) -> jnp.ndarray:
        a = self.alpha
        return (4**a) * (a - 1) * (s ** (a - 2) * (1 - s) ** (a - 1) - s ** (a - 1) * (1 - s) ** (a - 2))


if __name__ == "__main__":
    rs = jnp.ones(248) / 5.0
    t = convert_r_to_t(rs)
    phase_time_linear = PhaseTimeLinear(trajectory_duration=5.0, num_time_points=1024)
