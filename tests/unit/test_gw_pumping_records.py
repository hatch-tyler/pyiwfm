"""Pumping data file of a model built in Python (``pumping_records``)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from pyiwfm.components.groundwater import ElementPumping, Well
from pyiwfm.io.groundwater.writer import pumping_records

META = {
    "start_date": "2000-01-01T00:00:00",
    "end_date": "2000-01-02T00:00:00",
    "time_step_length": 1,
    "time_step_unit": "HOUR",
}


def _gw(wells: list[Well], elems: list[ElementPumping]) -> SimpleNamespace:
    return SimpleNamespace(wells={w.id: w for w in wells}, element_pumping=elems)


def test_columns_sum_rates_with_iwfm_signs() -> None:
    """IWFM reads pumping as negative and recharge as positive volumes per
    data interval: a pump_rate of 24 cu.ft/day is -1 per hourly record."""
    gw = _gw(
        [Well(id=1, x=0.0, y=0.0, element=1, pump_rate=24.0, pump_column=1)],
        [
            ElementPumping(element_id=5, layer=1, pump_rate=-12.0, pump_column=2),
            ElementPumping(element_id=6, layer=1, pump_rate=-36.0, pump_column=2),
        ],
    )
    times, volumes = pumping_records(gw, META)
    assert len(times) == 24
    assert times[0].hour == 1
    assert volumes.shape == (24, 2)
    np.testing.assert_allclose(volumes[:, 0], -1.0)
    np.testing.assert_allclose(volumes[:, 1], 2.0)


def test_needs_columns_and_dates() -> None:
    elems = [ElementPumping(element_id=1, layer=1, pump_rate=1.0, pump_column=0)]
    with pytest.raises(ValueError, match="pump_column"):
        pumping_records(_gw([], elems), META)
    elems[0].pump_column = 1
    with pytest.raises(ValueError, match="start_date"):
        pumping_records(_gw([], elems), {})


def test_written_with_the_model(tmp_path) -> None:  # noqa: ANN001
    """write_model writes TSPumping.dat for element pumping built in Python."""
    from pyiwfm.io.model_writer import write_model
    from tests.integration.benchmark_models import RechargeMoundCase, build_recharge_mound_model

    case = RechargeMoundCase(extent=1000.0, days=1, observation_points=((0.0, 0.0),))
    model = build_recharge_mound_model(case)
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    ts = tmp_path / "m" / "Simulation" / "GW" / "TSPumping.dat"
    rows = [
        ln.split()
        for ln in ts.read_text().splitlines()
        if ln.strip() and ln.strip()[0].isdigit() and "_" in ln.split()[0]
    ]
    assert len(rows) == 24
    assert float(rows[0][1]) == pytest.approx(case.recharge_rate / 24.0)
