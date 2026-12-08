"""Web viewer routes for IWFM 2026.0.1848 features.

/api/transport/*, /api/model/iwfm-features, /api/rootzone/parameter-map,
/api/diagnostics/supply-adjustment.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi", reason="FastAPI not available")

from fastapi.testclient import TestClient  # noqa: E402

from pyiwfm.io.rootzone.v4x import (  # noqa: E402
    ElementCropRow,
    NonPondedCropConfigV4x,
    UrbanConfigV4x,
    UrbanElementRowV4x,
)
from pyiwfm.io.transport import read_transport  # noqa: E402
from pyiwfm.visualization.webapi._iwfm_features import detect_iwfm_features  # noqa: E402
from pyiwfm.visualization.webapi.config import model_state  # noqa: E402
from pyiwfm.visualization.webapi.server import create_app  # noqa: E402
from tests.conftest import make_simple_grid  # noqa: E402

FIXTURES = Path(__file__).parent.parent / "fixtures" / "iwfm2026"


def _identity(x: float, y: float) -> tuple[float, float]:
    return (x, y)


@pytest.fixture
def client(monkeypatch):  # noqa: ANN001, ANN201
    saved = model_state._model
    monkeypatch.setattr(model_state, "reproject_coords", _identity)
    yield lambda model: (setattr(model_state, "_model", model), TestClient(create_app()))[1]
    model_state._model = saved


def _model(transport=None, metadata=None):  # noqa: ANN001, ANN202
    m = MagicMock()
    m.transport = transport
    m.metadata = metadata or {}
    m.mesh = make_simple_grid()
    m.rootzone = None
    return m


def _write_outputs(tmp_path: Path) -> tuple[Path, Path]:
    conc = tmp_path / "conc.out"
    hdr = [
        ("  XCOORD", ["100.00", "100.00", "600.00", "600.00"]),
        ("  YCOORD", ["600.00", "100.00", "600.00", "100.00"]),
        ("  ZCOORD", ["10.00"] * 4),
        ("  ROW", ["1", "1", "2", "2"]),
        ("  COLUMN", ["1", "2", "1", "2"]),
        ("  LAYER", ["1"] * 4),
        ("  INDEX", ["1", "2", "3", "4"]),
    ]
    lines = ["C" + "-" * 100]
    lines += [f"{lb:<17}" + "".join(f"{v:>14}" for v in vals) for lb, vals in hdr]
    lines.append("09/30/1991_24:00" + "".join(f"{v:14.3f}" for v in (0, 1, 0, 0)))
    lines.append("09/30/1992_24:00" + "".join(f"{v:14.3f}" for v in (0, 2, 5, 0)))
    conc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pt = tmp_path / "pt.out"
    pt.write_text(
        "C" + "-" * 100 + "\n"
        "    TIME   PARTICLE_ID   XCOORD   YCOORD   ZCOORD   LAYER\n"
        "09/30/1991_24:00     1     10.00     20.00     5.00     1\n"
        "09/30/1992_24:00     1     11.00     21.00     5.00     1\n"
        "09/30/1992_24:00     2     30.00     40.00     5.00     2\n",
        encoding="utf-8",
    )
    return conc, pt


def _transport(case: int, tmp_path: Path):  # noqa: ANN202
    cfg = read_transport(
        FIXTURES / f"Transport/Case{case}/TransportMain.dat", FIXTURES, list(range(1, 442)), 2
    )
    conc, pt = _write_outputs(tmp_path)
    if cfg.solute is not None and cfg.solute.lagrangian is not None:
        cfg.solute.lagrangian.output_file = conc
    if cfg.particle_tracking is not None:
        cfg.particle_tracking.output_file = pt
    return cfg


class TestTransportRoutes:
    def test_no_transport(self, client) -> None:  # noqa: ANN001
        c = client(_model())
        assert c.get("/api/transport/summary").json() == {"available": False}
        assert c.get("/api/transport/concentration").status_code == 404

    def test_summary_case2(self, client, tmp_path: Path) -> None:  # noqa: ANN001
        c = client(_model(_transport(2, tmp_path)))
        s = c.get("/api/transport/summary").json()
        assert s["available"] and not s["coupled"]
        assert s["solute"]["grid"]["nx"] == 262
        assert len(s["solute"]["sources"]) == 20
        assert s["solute"]["sources"][0]["position"] == [1878000.0, 14514000.0]
        assert s["solute"]["output"]["exists"]
        assert s["porosity"]["layer_values"] == [0.3, 0.3]
        assert s["particle_tracking"] is None

    def test_concentration(self, client, tmp_path: Path) -> None:  # noqa: ANN001
        c = client(_model(_transport(2, tmp_path)))
        j = c.get("/api/transport/concentration", params={"time": -1, "layer": 1}).json()
        assert j["time"] == "09/30/1992_24:00"
        assert j["max_value"] == 5.0
        assert sorted(cell["value"] for cell in j["cells"]) == [2.0, 5.0]  # zeros dropped
        cell = next(x for x in j["cells"] if x["value"] == 5.0)
        # point (600, 600), DX = DY = 500 -> square of half-width 250
        assert cell["polygon"][0] == [350.0, 350.0] and cell["polygon"][2] == [850.0, 850.0]
        assert (cell["ix"], cell["iy"]) == (2, 1)
        assert c.get("/api/transport/concentration", params={"layer": 3}).status_code == 400
        assert c.get("/api/transport/concentration", params={"time": 9}).status_code == 400

    def test_particles(self, client, tmp_path: Path) -> None:  # noqa: ANN001
        c = client(_model(_transport(1, tmp_path)))
        s = c.get("/api/transport/summary").json()
        assert s["particle_tracking"]["max_particles"] == 1000  # NUMPAR, a limit
        j = c.get("/api/transport/particles").json()
        assert j["track_type"] == "BACKWARD"
        assert j["n_particles"] == 2
        assert j["particles"][0]["path"] == [[10.0, 20.0], [11.0, 21.0]]
        assert j["times"] == ["09/30/1991_24:00", "09/30/1992_24:00"]
        one = c.get("/api/transport/particles", params={"max_particles": 1}).json()
        assert len(one["particles"]) == 1


class TestFeatures:
    def test_detect(self, tmp_path: Path) -> None:
        rz = MagicMock()
        rz.nonponded_config = NonPondedCropConfigV4x(
            n_crops=1,
            curve_numbers=[ElementCropRow(1, [70.0])],
            initial_abstraction_flag=0,
            root_depth_scaling=[ElementCropRow(1, [1.0])],
        )
        rz.ponded_config = None
        rz.urban_config = UrbanConfigV4x(
            element_data=[UrbanElementRowV4x(1, 0.5, 65, 1, 1, 0, 1, 1, 1, 1, 0.2)]
        )
        rz.native_riparian_config = None
        m = _model(
            _transport(3, tmp_path),
            {
                "restart_flag": 2,
                "supply_adjust_option": 111,
                "pump_dist_option": 0,
                "rootzone_version": "4.13",
            },
        )
        m.rootzone = rz
        out = detect_iwfm_features(m)
        on = {f["key"]: f for f in out["features"] if f["detected"]}
        assert set(on) >= {
            "restart_2",
            "transport",
            "rootzone_v413",
            "initial_abstraction",
            "root_depth_scaling",
            "hold_diversions",
            "pump_dist",
        }
        assert "non-ponded" in on["initial_abstraction"]["detail"]
        assert "urban" in on["initial_abstraction"]["detail"]
        assert out["minimum_iwfm"].startswith("IWFM fork")

    def test_plain_model(self, client) -> None:  # noqa: ANN001
        c = client(_model())
        j = c.get("/api/model/iwfm-features").json()
        assert j["minimum_iwfm"] is None
        assert not any(f["detected"] for f in j["features"])


class TestRootzoneParameterMap:
    def test_map(self, client) -> None:  # noqa: ANN001
        m = _model()
        ids = sorted(m.mesh.elements)
        rz = MagicMock()
        rz.nonponded_config = NonPondedCropConfigV4x(
            n_crops=1,
            crop_codes=["GR"],
            curve_numbers=[ElementCropRow(e, [70.0 + e]) for e in ids],
        )
        rz.ponded_config = None
        rz.urban_config = None
        rz.native_riparian_config = None
        m.rootzone = rz
        c = client(m)
        j = c.get(
            "/api/rootzone/parameter-map",
            params={"quantity": "initial_abstraction", "land_use": "nonponded"},
        ).json()
        assert j["values"] == [0.2] * len(ids)  # IWFM default
        assert j["land_uses"] == ["nonponded"] and j["categories"]["nonponded"] == ["GR"]
        cn = c.get("/api/rootzone/parameter-map", params={"quantity": "curve_number"}).json()
        assert cn["min"] == 71.0
        opts = c.get("/api/rootzone/parameter-options").json()
        assert opts == {"land_uses": ["nonponded"], "categories": {"nonponded": ["GR"]}}
        bad = c.get("/api/rootzone/parameter-map", params={"quantity": "x"})
        assert bad.status_code == 400
        none = c.get("/api/rootzone/parameter-map", params={"land_use": "urban"})
        assert none.status_code == 404


def test_supply_adjustment_route(client, monkeypatch) -> None:  # noqa: ANN001
    from types import SimpleNamespace

    from pyiwfm.io.simulation.messages import SupplyAdjustmentLimitRecord
    from pyiwfm.visualization.webapi.routes import diagnostics

    rec = SupplyAdjustmentLimitRecord(12, "09/30/1991_24:00", 50, 3, 125.0, "text")
    fake = SimpleNamespace(supply_adjustment_limits=[rec], diversions_held=True)
    monkeypatch.setattr(diagnostics, "_get_diagnostics_result", lambda: fake)
    c = client(_model())
    j = c.get("/api/diagnostics/supply-adjustment").json()
    assert j["diversions_held"]
    assert j["limits"][0]["timestep"] == 12 and j["limits"][0]["shortage_total"] == 125.0
