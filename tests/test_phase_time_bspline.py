import pytest
import torch

from bsplinax.phase_time import PhaseTimeBspline, convert_r_to_t


def test_convert_constant_phase_rate_to_time():
    rate = torch.full((101,), 0.5, dtype=torch.float64)

    time = convert_r_to_t(rate)

    torch.testing.assert_close(time, torch.linspace(0.0, 2.0, 101, dtype=torch.float64))


def test_bspline_phase_time_is_positive_and_invertible():
    phase_time = PhaseTimeBspline(
        torch.tensor([0.5, 0.75, 0.75, 0.5], dtype=torch.float64),
        degree=3,
        num_time_points=201,
    )

    assert torch.all(phase_time.r > 0.0)
    assert phase_time.r[0] == phase_time.control_points[0]
    assert phase_time.r[-1] == phase_time.control_points[-1]

    samples = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    recovered = phase_time.phi_inv_t(phase_time.phi_s(samples))
    torch.testing.assert_close(recovered, samples, atol=1e-12, rtol=1e-12)


def test_bspline_phase_time_rejects_nonpositive_control_points():
    with pytest.raises(ValueError, match="control points must be finite and at least"):
        PhaseTimeBspline(torch.tensor([0.5, 0.5, 0.0, 0.5]), min_rate=1e-5)


def test_shortest_time_optimization_respects_velocity_limit():
    # q(s) = s: q_s = 1 and q_ss = 0. The exact optimum under
    # |dq/dt| <= 0.5 is r(s) = 0.5 and T = 2 seconds.
    num_phase_points = 101
    dq_ds = torch.ones((num_phase_points, 1), dtype=torch.float64)
    d2q_ds2 = torch.zeros_like(dq_ds)

    result = PhaseTimeBspline.optimize_for_path(
        dq_ds,
        d2q_ds2,
        velocity_limits=0.5,
        acceleration_limits=10.0,
        degree=3,
        num_control_points=4,
    )

    assert result.success, result.message
    assert result.phase_time.total_duration == pytest.approx(2.0, abs=1e-6)
    assert torch.max(dq_ds[:, 0] * result.phase_time.r) <= 0.5 + 1e-6
    assert result.max_velocity_violation <= 1e-6
    assert result.max_acceleration_violation <= 1e-6


def test_shortest_time_optimization_respects_acceleration_limit():
    # q(s) = s^2 with constant r has d2q/dt2 = 2 r^2. For an
    # acceleration limit of 1, the optimum is r = 1/sqrt(2).
    s = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    dq_ds = (2.0 * s)[:, None]
    d2q_ds2 = torch.full_like(dq_ds, 2.0)

    result = PhaseTimeBspline.optimize_for_path(
        dq_ds,
        d2q_ds2,
        velocity_limits=10.0,
        acceleration_limits=1.0,
        degree=3,
        num_control_points=6,
    )

    assert result.success, result.message
    assert result.phase_time.total_duration == pytest.approx(2.0**0.5, abs=1e-6)
    assert result.max_acceleration_violation <= 1e-6
