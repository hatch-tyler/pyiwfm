"""Verification benchmarks: IWFM results against analytical solutions.

Each benchmark model is built with pyiwfm's API (not read from files),
written with pyiwfm's writers, run with the official IWFM executables, and
read back with pyiwfm's output readers. The comparison with the analytical
solution checks all three, and IWFM itself.

* Theis (1935): constant-rate pumping from a confined aquifer.
* Hantush & Jacob (1955): the same, from a leaky confined aquifer under an
  aquitard fed by a source bed at constant head.
* Hunt (1999): stream depletion by a well near a stream connected to the
  aquifer through a streambed of finite conductance.
"""

from __future__ import annotations

import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.io.budget.reader import BudgetReader
from pyiwfm.io.hydrograph_reader import IWFMHydrographReader
from pyiwfm.io.model_writer import write_model
from pyiwfm.io.timeseries.lazy import LazyNodalLoader, TimeSeriesCache
from tests.integration.analytical import hantush_drawdown, hunt_depletion, theis_drawdown
from tests.integration.benchmark_models import (
    HantushCase,
    StreamDepletionCase,
    TheisCase,
    build_hantush_model,
    build_stream_depletion_model,
    build_theis_model,
    read_vertical_flow,
    run_model,
    set_benchmark_gw_outputs,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.verification]

# The well is a point sink at one node; drawdown one cell away carries the
# largest discretisation error (~5% on the 100 ft mesh), beyond that ~1.5%.
THEIS_REL_TOL_FIRST_CELL = 0.06
THEIS_REL_TOL = 0.025
CHECK_DAYS = (1, 2, 5)


@pytest.fixture(scope="module")
def theis_run(tmp_path_factory, iwfm_executables):  # noqa: ANN001, ANN201
    case = TheisCase()
    model, ray = build_theis_model(case)
    model_dir = tmp_path_factory.mktemp("theis") / "Theis"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, iwfm_executables)
    return case, model, ray, model_dir


def _heads(model_dir: Path, n_layers: int = 1) -> LazyNodalLoader:
    hdf = TimeSeriesCache.from_iwfm_headall_text(
        model_dir / "Results" / "GWHeadAll.out", n_layers=n_layers
    )
    return LazyNodalLoader(hdf)


def test_theis_drawdown(theis_run) -> None:  # noqa: ANN001
    case, model, ray, model_dir = theis_run
    heads = _heads(model_dir)
    h0 = float(model.groundwater.heads[0, 0])
    locs = model.groundwater.hydrograph_locations
    radii = np.array([loc.x for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        simulated = np.array([h0 - frame[loc.node_id - 1, 0] for loc in locs])
        exact = theis_drawdown(case.q, case.transmissivity, case.storativity, radii, day)
        rel = (simulated - exact) / exact
        tol = np.where(radii <= ray[1] + 1e-6, THEIS_REL_TOL_FIRST_CELL, THEIS_REL_TOL)
        for r, s, e, err, tl in zip(radii, simulated, exact, rel, tol, strict=True):
            if abs(err) > tl:
                failures.append(f"t={day} d r={r:g} ft: IWFM {s:.4f} ft, Theis {e:.4f} ft")
    assert not failures, "drawdown off Theis:\n" + "\n".join(failures)


def test_theis_hydrographs_match_head_output(theis_run) -> None:  # noqa: ANN001
    """GWHYDOUTFL (written from pyiwfm's hydrograph specs) repeats GWALLOUTFL."""
    case, model, _ray, model_dir = theis_run
    heads = _heads(model_dir)
    hyd = IWFMHydrographReader(model_dir / "Results" / "GWHyd.out")
    locs = model.groundwater.hydrograph_locations
    assert hyd.n_columns == len(locs)
    assert hyd.n_timesteps == case.days * 24 + 1  # initial heads + one row per hour
    final = heads.get_frame(heads.n_frames - 1)
    for col, loc in enumerate(locs):
        _times, values = hyd.get_time_series(col)
        assert values[-1] == pytest.approx(final[loc.node_id - 1, 0], abs=1e-3)


def test_theis_budget(theis_run) -> None:  # noqa: ANN001
    """The pumped volume comes out of storage; the budget is hourly."""
    case, _model, _ray, model_dir = theis_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert len(df) == case.days * 24
    assert df.index[0] == case.start + timedelta(hours=1)
    pumped = -df["BOUNDARY_INFLOW"].sum()
    released = (df["BEGIN_STORAGE"] - df["END_STORAGE"]).sum()
    assert pumped > 0
    assert released == pytest.approx(pumped, rel=1e-4)
    assert np.max(np.abs(df["DISCREPANCY"])) < 1e-4 * pumped


# Hantush-Jacob: after the first day ~1% off, ~2.7% at 2000 ft on day 1
# where the drawdown is small; one cell from the well ~5%, as for Theis.
HANTUSH_REL_TOL_FIRST_CELL = 0.06
HANTUSH_REL_TOL = 0.03


@pytest.fixture(scope="module")
def hantush_run(tmp_path_factory, iwfm_executables):  # noqa: ANN001, ANN201
    case = HantushCase()
    model, ray = build_hantush_model(case)
    model_dir = tmp_path_factory.mktemp("hantush") / "Hantush"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, iwfm_executables)
    return case, model, ray, model_dir


def test_hantush_drawdown(hantush_run) -> None:  # noqa: ANN001
    case, model, ray, model_dir = hantush_run
    heads = _heads(model_dir, n_layers=2)
    h0 = float(model.groundwater.heads[0, 1])
    locs = model.groundwater.hydrograph_locations
    radii = np.array([loc.x for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        # The source bed (huge Sy) keeps its head
        assert np.max(np.abs(frame[:, 0] - h0)) < 1e-3
        simulated = np.array([h0 - frame[loc.node_id - 1, 1] for loc in locs])
        exact = hantush_drawdown(
            case.q, case.transmissivity, case.storativity, case.leakage_factor, radii, day
        )
        rel = (simulated - exact) / exact
        tol = np.where(radii <= ray[1] + 1e-6, HANTUSH_REL_TOL_FIRST_CELL, HANTUSH_REL_TOL)
        for r, s, e, err, tl in zip(radii, simulated, exact, rel, tol, strict=True):
            if abs(err) > tl:
                failures.append(f"t={day} d r={r:g} ft: IWFM {s:.4f} ft, Hantush {e:.4f} ft")
    assert not failures, "drawdown off Hantush-Jacob:\n" + "\n".join(failures)

    # Leakage is what holds the drawdown: by day 5 it is a third of Theis's
    theis = theis_drawdown(case.q, case.transmissivity, case.storativity, radii, CHECK_DAYS[-1])
    assert np.all(simulated[radii >= 1000.0] < 0.4 * theis[radii >= 1000.0])


def test_hantush_storage_share(hantush_run) -> None:  # noqa: ANN001
    """The share of pumping taken from storage is exp(-T t / (S B^2)).

    The rest leaks through the aquitard (VerticalFlow.out); with no aquitard
    storage, integrating S ds/dt over the plane gives this share exactly.
    """
    case, _model, _ray, model_dir = hantush_run
    down = -read_vertical_flow(model_dir)  # cu.ft per hour into layer 2
    assert len(down) == case.days * 24
    a = case.transmissivity / (case.storativity * case.leakage_factor**2)  # 1/day
    q_hour = case.q / 24.0
    for hour in (24, 48, 120):
        t0, t1 = (hour - 1) / 24.0, hour / 24.0
        exact = (math.exp(-a * t0) - math.exp(-a * t1)) / (a * (t1 - t0))  # hour mean
        from_storage = 1.0 - down[hour - 1] / q_hour
        assert from_storage == pytest.approx(exact, abs=0.005), f"hour {hour}"

    # The whole model balances: the well is the only boundary flow
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert df["BOUNDARY_INFLOW"].to_numpy() == pytest.approx(-q_hour, rel=1e-6)
    # Storage is ~4e14 cu.ft (the source bed's huge Sy), so hourly changes
    # carry +-1% rounding noise; the total over the run is within ~0.15%.
    released = (df["BEGIN_STORAGE"] - df["END_STORAGE"]).sum()
    assert released == pytest.approx(q_hour * len(df), rel=5e-3)


# Hunt (1999): depletion as a fraction of pumping, hourly means. After the
# first few hours (the implicit first step overshoots) IWFM is within 0.002.
DEPLETION_ABS_TOL = 0.005
DEPLETION_CHECK_HOURS = (6, 24, 48, 120)


@pytest.fixture(scope="module")
def depletion_run(tmp_path_factory, iwfm_executables):  # noqa: ANN001, ANN201
    case = StreamDepletionCase()
    root = tmp_path_factory.mktemp("depletion")
    model, ray = build_stream_depletion_model(case, root / "inputs" / "StreamInflow.dat")
    model_dir = root / "StreamDepletion"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, iwfm_executables)
    return case, model, ray, model_dir


def _hunt_hour_mean(case: StreamDepletionCase, hour: int) -> float:
    """Mean of the Hunt depletion fraction over simulation hour *hour*."""

    def f(t: float) -> float:
        return hunt_depletion(
            case.transmissivity,
            case.storativity,
            case.streambed_conductance,
            case.stream_distance,
            t,
        )

    t0, t1 = (hour - 1) / 24.0, hour / 24.0
    return (f(t0) + 4.0 * f(0.5 * (t0 + t1)) + f(t1)) / 6.0  # Simpson


def test_stream_depletion_hunt(depletion_run) -> None:  # noqa: ANN001
    case, _model, _ray, model_dir = depletion_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert len(df) == case.days * 24
    q_hour = case.q / 24.0
    failures = []
    for hour in DEPLETION_CHECK_HOURS:
        simulated = df["GAIN_FROM_STRM"].iloc[hour - 1] / q_hour
        exact = _hunt_hour_mean(case, hour)
        if abs(simulated - exact) > DEPLETION_ABS_TOL:
            failures.append(f"hour {hour}: IWFM {simulated:.4f}, Hunt {exact:.4f}")
    assert not failures, "depletion off Hunt (1999):\n" + "\n".join(failures)

    # The streambed resistance matters: Glover's erfc is well above Hunt here
    y = math.sqrt(case.storativity * case.stream_distance**2 / (4 * case.transmissivity * 5.0))
    assert math.erfc(y) - _hunt_hour_mean(case, 120) > 5 * DEPLETION_ABS_TOL


def test_stream_budget_matches_gw_budget(depletion_run) -> None:  # noqa: ANN001
    """The stream reach budget sees the same exchange from the other side."""
    case, _model, _ray, model_dir = depletion_run
    gw = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    strm_budget = BudgetReader(model_dir / "Results" / "StrmBud.hdf")
    strm = strm_budget.get_dataframe(strm_budget.locations[0])
    assert len(strm) == len(gw)
    # Inflow is read per simulation time step (an hour here)
    assert strm["UPSTRM_INFLOW"].to_numpy() == pytest.approx(case.inflow / 24.0, rel=1e-6)
    assert strm["GAIN_FRM_GW_INM"].to_numpy() == pytest.approx(
        -gw["GAIN_FROM_STRM"].to_numpy(), rel=1e-5, abs=1e-3
    )
    assert np.max(np.abs(strm["DISCREPANCY"])) < 1e-3
