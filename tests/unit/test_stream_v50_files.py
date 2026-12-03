"""Stream v5.0 files of a model built in Python: the layout IWFM reads
(checked against IWFM in the Manning channel benchmark) and read back."""

from __future__ import annotations

import pytest

from pyiwfm.io.model_writer import write_model
from pyiwfm.io.streams.main_reader import read_stream_main_file
from pyiwfm.io.streams.spec import read_stream_spec
from tests.integration.benchmark_models import ManningChannelCase, build_manning_channel_model


@pytest.fixture
def written(tmp_path):  # noqa: ANN001, ANN201
    case = ManningChannelCase(length=2000.0, slope=0.0004)
    model = build_manning_channel_model(case)
    model.streams.interaction_type = 2
    result = write_model(model, tmp_path / "m", stream_version="5.0")
    assert not result.errors, result.errors
    return case, model, tmp_path / "m"


def _data_lines(path) -> list[str]:  # noqa: ANN001
    return [
        ln.split("/")[0].strip()
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.startswith(("C", "c", "*"))
    ]


def test_preprocessor_stream_file_has_no_rating_tables(written) -> None:  # noqa: ANN001
    _case, model, root = written
    path = root / "Preprocessor" / "StreamConfig.dat"
    lines = _data_lines(path)
    assert lines[0] == "#5.0"
    assert lines[1] == "1"  # NRH, then the reach (no NRTB)
    assert lines[2].split()[:3] == ["1", str(len(model.streams.nodes)), "0"]
    assert lines[-1] == "0"  # NSTRPINT right after the reach's nodes
    assert len(lines) == 3 + len(model.streams.nodes) + 1
    n_reaches, _n_rtb, reaches = read_stream_spec(path)
    assert n_reaches == 1
    assert reaches[0].n_nodes == len(model.streams.nodes)


def test_v40_preprocessor_stream_file_unchanged(tmp_path) -> None:  # noqa: ANN001
    model = build_manning_channel_model(ManningChannelCase(length=2000.0))
    write_model(model, tmp_path / "m", stream_version="4.0")
    lines = _data_lines(tmp_path / "m" / "Preprocessor" / "StreamConfig.dat")
    assert lines[0] == "#4.0"
    assert lines[2] == "2"  # NRTB


def test_main_file_bed_block_and_cross_sections(written) -> None:  # noqa: ANN001
    """INTRCTYPE is the 4th line of the bed parameter block (no separate
    section after the rows), cross sections keep their precision, and the
    reader gets everything back."""
    case, model, root = written
    main = root / "Simulation" / "Stream" / "Stream_MAIN.dat"
    text = main.read_text()
    assert "Hydraulic Disconnection" not in text
    lines = _data_lines(main)
    i = next(k for k, ln in enumerate(lines) if ln == "1DAY")  # TUNITSK
    assert lines[i + 2] == "2"  # FACTL, then INTRCTYPE
    assert len(lines[i + 3].split()) == 3  # first bed row

    config = read_stream_main_file(main)
    assert config.interaction_type == 2
    assert config.hydrograph_output_type == 1
    assert len(config.bed_params) == len(model.streams.nodes)
    assert config.bed_params[0].conductivity == pytest.approx(1e-10)
    rows = {r.node_id: r for r in config.cross_section_data}
    assert len(rows) == len(model.streams.nodes)
    last = max(rows)
    # bottom elevations at full precision (IWFM takes the bed slope from them)
    assert rows[last].bottom_elev == pytest.approx(1000.0 - case.slope * case.length, abs=1e-6)
    assert rows[1].n == pytest.approx(case.n)
    assert config.ic_type == 1
    assert config.ic_time_unit.upper() == "1DAY"
    assert config.initial_conditions[0].value == pytest.approx(case.q1 * 86_400.0)
