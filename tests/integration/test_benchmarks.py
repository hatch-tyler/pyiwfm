"""Verification benchmarks: IWFM results against analytical solutions.

Each benchmark model is built with pyiwfm's API (not read from files),
written with pyiwfm's writers, run with the official IWFM executables, and
read back with pyiwfm's output readers. The comparison with the analytical
solution checks all three, and IWFM itself.

* Theis (1935): constant-rate pumping from a confined aquifer.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.io.budget.reader import BudgetReader
from pyiwfm.io.hydrograph_reader import IWFMHydrographReader
from pyiwfm.io.model_writer import write_model
from pyiwfm.io.timeseries.lazy import LazyNodalLoader, TimeSeriesCache
from tests.integration.analytical import theis_drawdown
from tests.integration.benchmark_models import TheisCase, build_theis_model, run_model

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
    run_model(model_dir, iwfm_executables)
    return case, model, ray, model_dir


def _heads(model_dir: Path) -> LazyNodalLoader:
    hdf = TimeSeriesCache.from_iwfm_headall_text(model_dir / "Results" / "GWHeadAll.out")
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
