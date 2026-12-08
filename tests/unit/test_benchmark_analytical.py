"""The analytical solutions of the verification benchmarks
(``tests/integration/analytical.py``) against each other and known values.

Fast: no IWFM run. The benchmarks themselves are in
``tests/integration/test_benchmarks.py``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from tests.integration.analytical import (
    bessel_k0,
    campbell_drainage,
    campbell_drainage_steps,
    dupuit_discharge,
    dupuit_head,
    ferris_from_rest,
    ferris_periodic,
    hantush_drawdown,
    lake_aquifer_steps,
    lake_steps,
    recharge_mound_rise,
    stehfest_inverse,
    stream_step_loss,
    stream_step_rise,
    theis_drawdown,
    thiem_drawdown,
    two_aquifer_drawdown,
    two_aquifer_drawdown_volume,
)

Q, T, S = 10_000.0, 1_000.0, 1.0e-3
RADII = np.array([100.0, 500.0, 1000.0, 2000.0])


@pytest.mark.parametrize(("x", "k0"), [(0.1, 2.4270690247020166), (1.0, 0.42102443824070834)])
def test_bessel_k0(x: float, k0: float) -> None:
    assert bessel_k0(x) == pytest.approx(k0, rel=1e-13)


def test_bessel_k0_small_argument() -> None:
    """K0(x) = -(ln(x/2) + gamma) I0(x) + x^2/4 + O(x^4)."""
    x = 1.0e-4
    series = -(math.log(x / 2.0) + 0.5772156649015329) * (1.0 + x * x / 4.0) + x * x / 4.0
    assert bessel_k0(x) == pytest.approx(series, rel=1e-14)


def test_bessel_k0_large_argument() -> None:
    assert bessel_k0(5.0) == pytest.approx(0.0036910983340425942, rel=1e-12)


@pytest.mark.parametrize("t", [0.5, 1.0, 5.0])
def test_stehfest_inverts_theis(t: float) -> None:
    """The Laplace transform of Theis is q / (2 pi T p) K0(r sqrt(p S / T))."""
    exact = theis_drawdown(Q, T, S, RADII, t)
    for r, e in zip(RADII, exact, strict=True):
        s = stehfest_inverse(
            lambda p, rr=r: Q / (2.0 * math.pi * T * p) * bessel_k0(rr * math.sqrt(p * S / T)), t
        )
        assert s == pytest.approx(e, rel=1e-4)


@pytest.mark.parametrize("t", [0.5, 1.0, 5.0])
def test_two_aquifers_without_leakage_is_theis(t: float) -> None:
    s1, s2 = two_aquifer_drawdown(Q, 500.0, 5e-4, T, S, 1e-12, RADII, t, pumped=2)
    np.testing.assert_allclose(s2, theis_drawdown(Q, T, S, RADII, t), rtol=1e-4)
    assert np.max(np.abs(s1)) < 1e-6


@pytest.mark.parametrize("pumped", [1, 2])
@pytest.mark.parametrize("t", [0.5, 1.0, 5.0])
def test_two_aquifers_with_a_source_bed_is_hantush(t: float, pumped: int) -> None:
    """An unpumped aquifer with huge storage keeps its head: Hantush-Jacob."""
    leakage_factor = 1000.0
    c = T / leakage_factor**2
    if pumped == 1:
        s_pumped, s_other = two_aquifer_drawdown(Q, T, S, 1000.0, 1e6, c, RADII, t, pumped=1)
    else:
        s_other, s_pumped = two_aquifer_drawdown(Q, 1000.0, 1e6, T, S, c, RADII, t, pumped=2)
    exact = hantush_drawdown(Q, T, S, leakage_factor, RADII, t)
    np.testing.assert_allclose(s_pumped, exact, rtol=1e-4)
    assert np.max(np.abs(s_other)) < 1e-6


def test_two_aquifers_symmetric() -> None:
    """Swapping the aquifers (and which one is pumped) swaps the drawdowns."""
    a1, b1 = two_aquifer_drawdown(Q, 800.0, 2e-3, 500.0, 5e-4, 1e-3, RADII, 1.0, pumped=1)
    b2, a2 = two_aquifer_drawdown(Q, 500.0, 5e-4, 800.0, 2e-3, 1e-3, RADII, 1.0, pumped=2)
    np.testing.assert_allclose(a1, a2, rtol=1e-10)
    np.testing.assert_allclose(b1, b2, rtol=1e-10)


def test_two_aquifers_late_time_drawdown_difference() -> None:
    """With equal diffusivities S/T, the difference d = s_p - s_o obeys
    lap(d) = (S/T) dd/dt + d / B^2 - (well) / T_p, 1 / B^2 = c (1/T_p + 1/T_o),
    so it becomes steady: d = q / (2 pi T_p) K0(r / B)."""
    tp, to, c, sp_ = 500.0, 800.0, 1e-3, 1e-4
    so_ = sp_ * to / tp  # same diffusivity
    s_o, s_p = two_aquifer_drawdown(Q, to, so_, tp, sp_, c, RADII, 20.0, pumped=2)
    b = 1.0 / math.sqrt(c * (1.0 / tp + 1.0 / to))
    k0 = np.array([bessel_k0(r / b) for r in RADII])
    np.testing.assert_allclose(s_p - s_o, Q / (2.0 * math.pi * tp) * k0, rtol=1e-4)


@pytest.mark.parametrize("pumped", [1, 2])
@pytest.mark.parametrize("t", [0.1, 1.0, 5.0])
def test_two_aquifer_volumes_balance_the_well(t: float, pumped: int) -> None:
    """Everything pumped comes out of storage: S1 V1 + S2 V2 = q t."""
    s1, s2 = 1e-3, 5e-4
    v1, v2 = two_aquifer_drawdown_volume(Q, 1000.0, s1, 500.0, s2, 1e-3, t, pumped=pumped)
    assert s1 * v1 + s2 * v2 == pytest.approx(Q * t, rel=1e-6)
    assert min(v1, v2) > 0.0


MOUND = {"w": 0.01, "transmissivity": 1000.0, "storativity": 1e-3, "half_x": 500.0, "half_y": 300.0}


def test_recharge_mound_starts_at_w_t_over_s() -> None:
    """Early on, inside the area, the head rises at w / S."""
    rise = recharge_mound_rise(**MOUND, x=[0.0, 200.0], y=[0.0, 100.0], t=1e-4)
    np.testing.assert_allclose(rise, 0.01 * 1e-4 / 1e-3, rtol=1e-9)


def test_recharge_mound_far_field_is_a_point_source() -> None:
    """Far away the area acts as a point source of rate w A (Theis)."""
    q = MOUND["w"] * 4.0 * MOUND["half_x"] * MOUND["half_y"]
    rise = recharge_mound_rise(**MOUND, x=[8000.0], y=[0.0], t=50.0)
    assert rise[0] == pytest.approx(theis_drawdown(q, 1000.0, 1e-3, [8000.0], 50.0)[0], rel=2e-3)


def test_recharge_mound_symmetric() -> None:
    rise = recharge_mound_rise(
        **MOUND, x=[400.0, -400.0, 400.0, -400.0], y=[250.0, 250.0, -250.0, -250.0], t=2.0
    )
    np.testing.assert_allclose(rise, rise[0], rtol=1e-12)


def test_ferris_from_rest_becomes_periodic() -> None:
    """The start-up transient dies away (as t^-1/2): Ferris's damped wave."""
    for x in (200.0, 500.0, 1000.0):
        for t in (100.25, 100.5):
            exact = float(ferris_periodic(1.0, 1.0, 1000.0, 1e-3, x, t))
            assert ferris_from_rest(1.0, 1.0, 1000.0, 1e-3, x, t) == pytest.approx(exact, abs=2e-4)


def test_ferris_boundary_and_damping() -> None:
    """At x -> 0 the head follows the boundary; the amplitude falls as
    exp(-a x) with the lag a x P / (2 pi), a = sqrt(pi S / (P T))."""
    assert ferris_from_rest(1.0, 1.0, 1000.0, 1e-3, 1e-3, 3.25) == pytest.approx(1.0, abs=1e-3)
    a = math.sqrt(math.pi * 1e-3 / 1000.0)
    x = 600.0
    t_peak = 0.25 + a * x / (2.0 * math.pi)  # boundary peaks at t = 0.25
    assert float(ferris_periodic(1.0, 1.0, 1000.0, 1e-3, x, t_peak)) == pytest.approx(
        math.exp(-a * x), rel=1e-12
    )


STEP = {"rise": 1.0, "transmissivity": 1000.0, "storativity": 1e-3}


def test_stream_step_perfect_bed_is_erfc() -> None:
    xs = np.array([0.0, 500.0, 2000.0])
    u = xs / (2.0 * math.sqrt(1e6 * 2.0))
    exact = np.array([math.erfc(v) for v in u])
    np.testing.assert_allclose(
        stream_step_rise(**STEP, conductance=1e9, x=xs, t=2.0), exact, atol=1e-6
    )


def test_stream_step_loss_is_the_flux_at_the_bank() -> None:
    """C (H - s(0)) = -T ds/dx at x = 0."""
    c, t, dx = 1.0, 2.0, 1e-3
    s0, s1 = stream_step_rise(**STEP, conductance=c, x=[0.0, dx], t=t)
    assert stream_step_loss(**STEP, conductance=c, t=t) == pytest.approx(c * (1.0 - s0), rel=1e-12)
    assert stream_step_loss(**STEP, conductance=c, t=t) == pytest.approx(
        -1000.0 * (s1 - s0) / dx, rel=1e-4
    )


def test_stream_step_volume() -> None:
    """What the stream loses is stored: integral of the loss over time =
    S integral of the rise over x."""
    c, t = 1.0, 3.0
    ts = np.linspace(0.0, t, 3001)
    loss = np.array([stream_step_loss(**STEP, conductance=c, t=max(v, 1e-12)) for v in ts])
    lost = float(np.sum(0.5 * (loss[1:] + loss[:-1]) * np.diff(ts)))
    xs = np.linspace(0.0, 40_000.0, 8001)
    rise = stream_step_rise(**STEP, conductance=c, x=xs, t=t)
    stored = 1e-3 * float(np.sum(0.5 * (rise[1:] + rise[:-1]) * np.diff(xs)))
    assert stored == pytest.approx(lost, rel=1e-4)


def test_thiem_is_the_late_theis_difference() -> None:
    """Thiem drawdown difference between two radii = Theis at late time."""
    q, t_, s_ = 5e4, 1000.0, 1e-3
    r1, r2 = 100.0, 1000.0
    late = theis_drawdown(q, t_, s_, [r1, r2], 1e4)
    steady = thiem_drawdown(q, t_, [r1, r2], radius=3000.0)
    assert late[0] - late[1] == pytest.approx(steady[0] - steady[1], rel=1e-4)
    assert thiem_drawdown(q, t_, 3000.0, radius=3000.0) == pytest.approx(0.0)


def test_dupuit_ends_and_mass_balance() -> None:
    h = dupuit_head([0.0, 2000.0], 100.0, 50.0, 2000.0, k=10.0, recharge=0.005)
    np.testing.assert_allclose(h, [100.0, 50.0])
    # q = -K h dh/dx matches dupuit_discharge
    x, dx = 700.0, 1e-3
    h0, h1 = dupuit_head([x, x + dx], 100.0, 50.0, 2000.0, k=10.0, recharge=0.005)
    flux = -10.0 * h0 * (h1 - h0) / dx
    assert flux == pytest.approx(
        float(dupuit_discharge(x, 100.0, 50.0, 2000.0, 10.0, 0.005)), rel=1e-4
    )
    # outflow at the right minus inflow at the left = recharge
    ends = dupuit_discharge([0.0, 2000.0], 100.0, 50.0, 2000.0, 10.0, 0.005)
    assert ends[1] - ends[0] == pytest.approx(0.005 * 2000.0)


def test_lake_aquifer_steps_conserve_water_and_converge() -> None:
    lake, head = lake_aquifer_steps(1008.0, 1002.0, 0.25, 0.25, 1.0, 20)
    np.testing.assert_allclose(lake + 0.25 * head, 1008.0 + 0.25 * 1002.0)
    assert lake[-1] == pytest.approx((1008.0 + 0.25 * 1002.0) / 1.25, abs=1e-6)
    # small steps approach the exponential
    lake, _ = lake_aquifer_steps(1008.0, 1002.0, 0.25, 0.25, 1e-4, 10_000)
    rate = 0.25 * (1.0 + 1.0 / 0.25)
    final = (1008.0 + 0.25 * 1002.0) / 1.25
    assert lake[-1] - final == pytest.approx(6.0 * 0.2 * math.exp(-rate), rel=1e-3)


def test_lake_steps_balance() -> None:
    """Each step: rain - ET - drainage - outflow = change in depth."""
    k, g, dt = 0.05, 1000.0, 1.0
    rain = np.array([1.0, 1.0, 0.2, 0.0])
    elev, out = lake_steps(1002.0, g, k, dt, rain, 0.1, outflow_coeff=0.5, outflow_elev=1002.5)
    prev = np.concatenate([[1002.0], elev[:-1]])
    drain = k * dt * (elev - g)
    np.testing.assert_allclose(prev + rain - 0.1 - drain - out, elev, atol=1e-12)
    np.testing.assert_allclose(out, np.maximum(0.5 * (elev - 1002.5), 0.0), atol=1e-12)
    # a maximum elevation caps the lake and lets the rest out
    elev, out = lake_steps(1002.0, g, k, dt, rain, 0.0, max_elev=1002.5)
    assert elev.max() == 1002.5 and out[0] > 0.0
    # a dry lake stays at its bed
    elev, _ = lake_steps(1000.1, g, k, dt, [0.0] * 3, 0.3)
    np.testing.assert_allclose(elev, g)


def test_campbell_drainage_steps_converge_to_the_closed_form() -> None:
    args = (0.40, 0.1, 0.45, 0.6, 3.0)
    exact = campbell_drainage(10.0, *args)
    coarse = campbell_drainage_steps(*args, 1.0, 10)[-1]
    fine = campbell_drainage_steps(*args, 0.01, 1000)[-1]
    assert abs(fine - exact) < abs(coarse - exact) / 50.0
    assert fine == pytest.approx(exact, abs=5e-5)  # first order in the step
    # the closed form solves d theta / dt = -(K / D) (theta / n)^c
    c = 3.0 + 2.0 / 0.6
    t, h = 5.0, 1e-5
    rate = (campbell_drainage(t + h, *args) - campbell_drainage(t - h, *args)) / (2 * h)
    assert rate == pytest.approx(-0.1 / 3.0 * (campbell_drainage(t, *args) / 0.45) ** c, rel=1e-6)
