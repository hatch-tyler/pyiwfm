"""Lake files of a model built in Python, both lake versions, in IWFM's
layout: the preprocessor lake file carries the lake version, v4.0 gets its
maximum lake elevation file, v5.0 its outflow rating tables, and the lake
main file reads back as written."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.components.groundwater import AppGW, AquiferParameters
from pyiwfm.components.lake import AppLake, Lake, LakeElement
from pyiwfm.core.mesh import AppGrid, Element, Node, Subregion
from pyiwfm.core.model import IWFMModel
from pyiwfm.core.stratigraphy import Stratigraphy
from pyiwfm.io.lakes import LakeMainFileReader
from pyiwfm.io.model_writer import write_model


def _lake_model(version: str) -> IWFMModel:
    nodes = {
        i + 1: Node(id=i + 1, x=float(x), y=float(y))
        for i, (x, y) in enumerate([(0, 0), (100, 0), (100, 100), (0, 100)])
    }
    mesh = AppGrid(
        nodes=nodes,
        elements={1: Element(id=1, vertices=(1, 2, 3, 4), subregion=1)},
        subregions={1: Subregion(id=1, name="A")},
    )
    mesh.compute_connectivity()
    mesh.compute_areas()
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=4,
        gs_elev=np.full(4, 100.0),
        top_elev=np.full((4, 1), 90.0),
        bottom_elev=np.full((4, 1), 0.0),
        active_node=np.ones((4, 1), dtype=bool),
    )
    gw = AppGW(n_nodes=4, n_layers=1, n_elements=1)
    ones = np.ones((4, 1))
    gw.aquifer_params = AquiferParameters(
        n_nodes=4,
        n_layers=1,
        kh=ones,
        kv=ones,
        specific_storage=ones * 1e-5,
        specific_yield=ones * 0.1,
        aquitard_kv=ones,
    )
    gw.heads = np.full((4, 1), 95.0)
    lakes = AppLake()
    lakes.add_lake(
        Lake(
            id=1,
            name="Pond",
            initial_elevation=101.5,
            max_elevation=105.25,
            elements=[1],
            bed_conductivity=0.0375,  # more digits than the old format kept
            bed_thickness=1.25,
            et_column=3,
            precip_column=2,
            max_elev_column=1,
            outflow_rating_elevations=[102.0, 104.0, 110.0],
            outflow_rating_flows=[0.0, 50.0, 400.0],
        )
    )
    lakes.add_lake_element(LakeElement(element_id=1, lake_id=1))
    start = datetime(2000, 1, 1)
    return IWFMModel(
        name="LakeFiles",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        lakes=lakes,
        metadata={
            "start_date": start.isoformat(),
            "end_date": datetime(2000, 1, 3).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "DAY",
            "lake_version": version,
        },
    )


@pytest.mark.parametrize("version", ["4.0", "5.0"])
def test_lake_files_follow_the_lake_version(tmp_path: Path, version: str) -> None:
    result = write_model(_lake_model(version), tmp_path)
    assert not result.errors, result.errors
    pp = next(tmp_path.rglob("LakeConfig.dat"))
    assert pp.read_text().splitlines()[0] == f"#{version}"

    main = next(tmp_path.rglob("Lake_MAIN.dat"))
    config = LakeMainFileReader().read(main)
    assert config.version == version
    (lp,) = config.lake_params
    assert (lp.lake_id, lp.name) == (1, "Pond")
    assert lp.conductance_coeff == pytest.approx(0.0375)
    assert lp.depth_denom == pytest.approx(1.25)
    assert (lp.et_col, lp.precip_col) == (3, 2)
    assert config.initial_elevations == {1: pytest.approx(101.5)}

    max_elev = main.parent / "MaxLakeElev.dat"
    if version == "4.0":
        assert lp.max_elev_col == 1
        assert config.max_elev_file is not None
        record = [ln for ln in max_elev.read_text().splitlines() if "_24:00" in ln]
        assert len(record) == 1 and float(record[0].split()[1]) == pytest.approx(105.25)
        assert not config.outflow_ratings
    else:
        assert config.max_elev_file is None and not max_elev.exists()
        (rating,) = config.outflow_ratings
        assert [p.elevation for p in rating.points] == pytest.approx([102.0, 104.0, 110.0])
        assert [p.outflow for p in rating.points] == pytest.approx([0.0, 50.0, 400.0])


def test_v50_lake_needs_an_outflow_rating(tmp_path: Path) -> None:
    model = _lake_model("5.0")
    lake = model.lakes.lakes[1]
    lake.outflow_rating_elevations, lake.outflow_rating_flows = [], []
    result = write_model(model, tmp_path)
    assert "outflow rating" in result.errors.get("lakes", "")
