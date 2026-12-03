"""Tile drains and subsurface irrigation of a model built in Python are
written so IWFM (and pyiwfm's reader) can read them back."""

from __future__ import annotations

import pytest

from pyiwfm.components.groundwater import SubIrrigation
from pyiwfm.io.groundwater.tiledrain import TileDrainReader
from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import DrainCase, build_drain_model


def test_tile_drains_and_subsurface_irrigation_round_trip(tmp_path) -> None:  # noqa: ANN001
    model = build_drain_model(DrainCase(days=1, conductance=1.5e-7))
    model.groundwater.add_sub_irrigation(
        SubIrrigation(id=1, gw_node=5, elevation=12.5, conductance=0.123456789)
    )
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    path = tmp_path / "m" / "Simulation" / "GW" / "TileDrain.dat"
    assert "{" not in path.read_text()  # no Python reprs
    config = TileDrainReader().read(path)
    assert [(d.id, d.gw_node) for d in config.tile_drains] == [(1, 1), (2, 22)]
    # small conductances keep their value (a fixed 6-decimal format gave 0)
    assert config.tile_drains[0].conductance == pytest.approx(1.5e-7, rel=1e-9)
    (si,) = config.sub_irrigations
    assert (si.id, si.gw_node) == (1, 5)
    assert si.elevation == pytest.approx(12.5)
    assert si.conductance == pytest.approx(0.123456789, rel=1e-7)
