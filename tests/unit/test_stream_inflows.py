"""Stream inflows set in Python (``AppStream.inflows``) and written for IWFM.

IWFM reads an inflow value as the volume for the data interval ending at its
time stamp, the interval taken from the first two records; a file with one
record has no interval and its value is used per simulation time step
(``AdjustRateTypeData`` in IWFM's TimeSeriesUtilities.f90). Rates are given
per day, so the writer must scale each record by its period.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.components.stream import (
    AppStream,
    StreamInflow,
    StreamRating,
    StrmNode,
    StrmReach,
)
from pyiwfm.io.streams.writer import inflow_records
from pyiwfm.io.timeseries.ascii import TimeSeriesReader

HOURLY = {
    "start_date": "2000-01-01T00:00:00",
    "end_date": "2000-01-02T00:00:00",
    "time_step_length": 1,
    "time_step_unit": "HOUR",
}


def _streams(*inflows: StreamInflow) -> AppStream:
    streams = AppStream()
    for f in inflows:
        streams.add_inflow(f)
    return streams


def test_constant_inflow_one_record_per_time_step() -> None:
    times, vol = inflow_records(_streams(StreamInflow(stream_node=1, rates=2400.0)), HOURLY)
    assert len(times) == 24
    assert times[0] == datetime(2000, 1, 1, 1) and times[-1] == datetime(2000, 1, 2)
    np.testing.assert_allclose(vol[:, 0], 100.0)  # 2400 per day = 100 per hour


def test_daily_series_with_constant_broadcast() -> None:
    days = [datetime(2000, 1, 2) + timedelta(days=k) for k in range(3)]
    times, vol = inflow_records(
        _streams(
            StreamInflow(stream_node=1, rates=[10.0, 20.0, 30.0], times=days),
            StreamInflow(stream_node=5, rates=7.0),
        ),
        {},
    )
    assert times == days
    np.testing.assert_allclose(vol, [[10.0, 7.0], [20.0, 7.0], [30.0, 7.0]])


def test_monthly_series_uses_calendar_months() -> None:
    # Month ends (IWFM writes these as 01/31/2000_24:00 etc.)
    ends = [datetime(2000, 2, 1), datetime(2000, 3, 1), datetime(2000, 4, 1)]
    _times, vol = inflow_records(
        _streams(StreamInflow(stream_node=1, rates=[1.0, 1.0, 1.0], times=ends)), {}
    )
    np.testing.assert_allclose(vol[:, 0], [31.0, 29.0, 31.0])  # Jan, Feb 2000, Mar


@pytest.mark.parametrize(
    ("times", "match"),
    [
        ([datetime(2000, 1, 2)], "at least two"),
        ([datetime(2000, 1, 2), datetime(2000, 1, 4)], "evenly spaced"),  # 2 days
        ([datetime(2000, 1, 2), datetime(2000, 1, 3), datetime(2000, 1, 5)], "evenly"),
    ],
)
def test_series_iwfm_cannot_read_are_rejected(times: list[datetime], match: str) -> None:
    streams = _streams(StreamInflow(stream_node=1, rates=np.ones(len(times)), times=times))
    with pytest.raises(ValueError, match=match):
        inflow_records(streams, {})


def test_inflows_must_share_times() -> None:
    a = [datetime(2000, 1, 2), datetime(2000, 1, 3)]
    b = [datetime(2000, 1, 3), datetime(2000, 1, 4)]
    streams = _streams(
        StreamInflow(stream_node=1, rates=[1.0, 1.0], times=a),
        StreamInflow(stream_node=2, rates=[1.0, 1.0], times=b),
    )
    with pytest.raises(ValueError, match="same times"):
        inflow_records(streams, {})


def test_constant_inflow_needs_simulation_dates() -> None:
    with pytest.raises(ValueError, match="start_date"):
        inflow_records(_streams(StreamInflow(stream_node=1, rates=1.0)), {})


def test_stream_inflow_validates_shapes() -> None:
    with pytest.raises(ValueError, match="constant"):
        StreamInflow(stream_node=1, rates=[1.0, 2.0])
    with pytest.raises(ValueError, match="2 rates for 1 times"):
        StreamInflow(stream_node=1, rates=[1.0, 2.0], times=[datetime(2000, 1, 2)])


def test_write_model_writes_inflow_file(tmp_path: Path) -> None:
    """The inflow file is written from the data, named in Stream main, and
    takes precedence over a source file of the same kind."""
    from pyiwfm.core.model import IWFMModel
    from pyiwfm.io.model_writer import write_model
    from pyiwfm.sample_models import create_sample_mesh, create_sample_stratigraphy

    mesh = create_sample_mesh(nx=3, ny=3, dx=100.0, dy=100.0, n_subregions=1)
    strat = create_sample_stratigraphy(mesh, n_layers=1, surface_base=100.0)
    streams = AppStream()
    rating = StreamRating(stages=np.array([0.0, 5.0]), flows=np.array([0.0, 1e6]))
    for sid, gw in enumerate((1, 2, 3), start=1):
        streams.add_node(StrmNode(id=sid, x=0.0, y=0.0, reach_id=1, gw_node=gw, rating=rating))
    streams.add_reach(StrmReach(id=1, upstream_node=1, downstream_node=3, nodes=[1, 2, 3]))
    streams.add_inflow(StreamInflow(stream_node=1, rates=4800.0, name="upstream"))

    stale = tmp_path / "old_inflow.dat"
    stale.write_text("not an inflow file\n")
    model = IWFMModel(
        name="inflows", mesh=mesh, stratigraphy=strat, streams=streams, metadata=dict(HOURLY)
    )
    model.source_files["stream_inflow_ts"] = stale
    out = tmp_path / "model"
    result = write_model(model, out, stream_version="4.0")
    assert not result.errors, result.errors

    stream_dir = out / "Simulation" / "Stream"
    main = (stream_dir / "Stream_MAIN.dat").read_text()
    inflow_line = next(ln for ln in main.splitlines() if "/ INFLOWFL" in ln)
    assert inflow_line.split("/")[0].strip() == "Stream\\StreamInflow.dat"

    times, values, _cfg = TimeSeriesReader().read(stream_dir / "StreamInflow.dat")
    assert len(times) == 24
    np.testing.assert_allclose(np.asarray(values).ravel(), 200.0)  # 4800/day, per hour
    text = (stream_dir / "StreamInflow.dat").read_text()
    assert "01/01/2000_01:00" in text and "01/01/2000_24:00" in text
    mapping = next(ln for ln in text.splitlines() if ln.rstrip().endswith("/ upstream"))
    assert mapping.split()[:2] == ["1", "1"]  # inflow 1 enters stream node 1
