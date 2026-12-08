"""Time-series boundary conditions of a model built in Python
(``AppGW.bc_time_series`` -> ``BoundTSD.dat``)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pytest

from pyiwfm.components.groundwater import BCTimeSeries, BoundaryCondition
from pyiwfm.core.exceptions import ComponentError
from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import TidalCase, build_tidal_model


def _data_rows(path) -> list[list[str]]:  # noqa: ANN001
    return [
        ln.split()
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.lstrip().startswith("C") and "_" in ln.split()[0]
    ]


def test_heads_written_as_given(tmp_path) -> None:  # noqa: ANN001
    case = TidalCase(length=500.0, days=1, observation_x=(100.0,))
    model = build_tidal_model(case)
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    gw_dir = tmp_path / "m" / "Simulation" / "GW"
    rows = _data_rows(gw_dir / "BoundTSD.dat")
    assert len(rows) == 24
    assert rows[0][0] == "01/01/2000_01:00"
    expected = model.groundwater.bc_time_series.values[:, 0]
    np.testing.assert_allclose([float(r[1]) for r in rows], expected, rtol=1e-9)
    # The BC main file names the time-series file
    assert "BoundTSD.dat" in (gw_dir / "BC_MAIN.dat").read_text()


def test_flow_columns_are_volumes_per_interval(tmp_path) -> None:  # noqa: ANN001
    """A specified-flow column holds a rate per day; IWFM reads rate-type
    data as the volume of each data interval (here 6 hours)."""
    case = TidalCase(length=500.0, days=1, observation_x=(100.0,))
    model = build_tidal_model(case)
    gw = model.groundwater
    start = case.start
    times = [start + timedelta(hours=6 * k) for k in range(1, 5)]
    heads = np.full(4, 1100.0)
    flows = np.full(4, -240.0)  # cu.ft/day
    gw.bc_time_series = BCTimeSeries(times=times, values=np.column_stack([heads, flows]))
    gw.boundary_conditions.append(
        BoundaryCondition(
            id=2, bc_type="specified_flow", nodes=[5], values=[0.0], layer=1, ts_column=2
        )
    )
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    rows = _data_rows(tmp_path / "m" / "Simulation" / "GW" / "BoundTSD.dat")
    assert [float(r[1]) for r in rows] == pytest.approx([1100.0] * 4)
    assert [float(r[2]) for r in rows] == pytest.approx([-60.0] * 4)


def test_bc_time_series_checks_shape() -> None:
    t = [datetime(2000, 1, 1, h) for h in (1, 2, 3)]
    assert BCTimeSeries(times=t, values=[1.0, 2.0, 3.0]).n_columns == 1
    with pytest.raises(ComponentError):
        BCTimeSeries(times=t, values=np.zeros((2, 2)))
    with pytest.raises(ComponentError):
        BCTimeSeries(times=t[:1], values=[1.0])
