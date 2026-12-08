"""Well and element pumping files of a model are written in IWFM's layout
and read back whole: per-well pumping settings and the element groups that
pumping is delivered to. (IWFM runs a pyiwfm well in the Theis-well
benchmark.)"""

from __future__ import annotations

import pytest

from pyiwfm.components.groundwater import ElementPumping, Well
from pyiwfm.io.groundwater.pumping import PumpingReader
from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import TheisCase, build_theis_model


def test_wells_and_groups_round_trip(tmp_path) -> None:  # noqa: ANN001
    model, _ray = build_theis_model(TheisCase(extent=500.0, days=1), as_well=True)
    gw = model.groundwater
    gw.add_well(
        Well(
            id=2,
            x=250.0,
            y=-150.0,
            element=0,
            name="IRRIG",
            top_screen=990.0,
            bottom_screen=910.0,
            radius=0.75,
            pump_rate=500.0,
            pump_column=1,
            pump_fraction=0.333333333,
            dist_method=1,
            dest_type=3,
            dest_id=7,
        )
    )
    gw.add_element_pumping(
        ElementPumping(
            element_id=3,
            layer=1,
            pump_rate=100.0,
            pump_column=1,
            dist_method=0,
            layer_factors=[1.0],
            dest_type=3,
            dest_id=4,
        )
    )
    gw.well_element_groups = {7: [1, 2, 5]}
    gw.element_pumping_groups = {4: [3, 9]}
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    gw_dir = tmp_path / "m" / "Simulation" / "GW"
    main = next(p for p in gw_dir.iterdir() if p.name.lower().startswith("pump"))
    cfg = PumpingReader().read(main, base_dir=gw_dir.parent, n_layers=1)
    assert cfg.factor_xy == cfg.factor_radius == cfg.factor_length == 1.0
    specs = {w.id: w for w in cfg.well_specs}
    assert specs[2].x == 250.0 and specs[2].y == -150.0
    assert specs[2].perf_top == 990.0 and specs[2].perf_bottom == 910.0
    assert specs[2].radius == pytest.approx(0.75)
    pumping = {w.well_id: w for w in cfg.well_pumping_specs}
    assert pumping[2].pump_fraction == pytest.approx(0.333333333)
    assert (pumping[2].dist_method, pumping[2].dest_type, pumping[2].dest_id) == (1, 3, 7)
    assert {g.id: g.elements for g in cfg.well_groups} == {7: [1, 2, 5]}
    assert {g.id: g.elements for g in cfg.elem_groups} == {4: [3, 9]}
    (ep,) = cfg.elem_pumping_specs
    assert (ep.element_id, ep.dest_type, ep.dest_id) == (3, 3, 4)
