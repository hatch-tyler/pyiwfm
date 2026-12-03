"""Stream v4.1 and v4.21 rating tables carry a wetted perimeter per point:
written by the preprocessor writer and read back."""

from __future__ import annotations

import numpy as np
import pytest

from pyiwfm.io.model_writer import write_model
from pyiwfm.io.streams.spec import StreamSpecReader
from tests.integration.benchmark_models import StreamStageCase, build_stream_stage_model


@pytest.mark.parametrize("version", ["4.1", "4.21"])
def test_wetted_perimeters_round_trip(tmp_path, version) -> None:  # noqa: ANN001
    model = build_stream_stage_model(StreamStageCase(days=1))
    for k, node in enumerate(model.streams.nodes.values()):
        r = node.rating
        node.rating = type(r)(
            stages=r.stages, flows=r.flows, wetted_perimeters=np.array([5.0, 15.0, 25.5]) + k
        )
    write_model(model, tmp_path / "m", stream_version=version)
    _nrh, nrtb, reaches = StreamSpecReader().read(
        tmp_path / "m" / "Preprocessor" / "StreamConfig.dat"
    )
    assert nrtb == 3
    wetted = {nid: wp for rs in reaches for nid, wp in rs.node_rating_wetted.items()}
    assert wetted[1] == pytest.approx([5.0, 15.0, 25.5])
    assert wetted[2] == pytest.approx([6.0, 16.0, 26.5])


def test_v40_has_no_wetted_perimeter_column(tmp_path) -> None:  # noqa: ANN001
    model = build_stream_stage_model(StreamStageCase(days=1))
    write_model(model, tmp_path / "m", stream_version="4.0")
    _nrh, _nrtb, reaches = StreamSpecReader().read(
        tmp_path / "m" / "Preprocessor" / "StreamConfig.dat"
    )
    assert all(not rs.node_rating_wetted for rs in reaches)
