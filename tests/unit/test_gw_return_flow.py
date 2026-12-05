"""GW main file: optional return-flow section, Kh anomalies and write/read round trip."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.components.groundwater import AquiferParameters, HydrographLocation
from pyiwfm.io.groundwater import GWMainFileConfig, write_gw_main_file
from pyiwfm.io.groundwater.main_reader import read_gw_main_file
from pyiwfm.io.groundwater.main_writer import return_flow_rows
from pyiwfm.io.groundwater.reader import KhAnomalyEntry

N_NODES, N_LAYERS = 3, 2


def _config(**overrides: object) -> GWMainFileConfig:
    shape = (N_NODES, N_LAYERS)
    params = AquiferParameters(
        n_nodes=N_NODES,
        n_layers=N_LAYERS,
        kh=np.full(shape, 10.0),
        kv=np.full(shape, 1.0),
        specific_storage=np.full(shape, 1e-5),
        specific_yield=np.full(shape, 0.2),
        aquitard_kv=np.full(shape, 0.01),
    )
    cfg = GWMainFileConfig(
        version="4.0",
        coord_factor=3.2808,
        aquifer_params=params,
        hydrograph_locations=[
            HydrographLocation(node_id=0, layer=1, x=328.08, y=656.16, name="H1"),
            HydrographLocation(node_id=2, layer=2, x=0.0, y=0.0, name="H2"),
        ],
        kh_anomalies=[KhAnomalyEntry(element_id=1, kh_per_layer=[5.0, 6.0])],
        kh_anomaly_time_unit="1DAY",
        initial_heads=np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_round_trip(tmp_path: Path) -> None:
    cfg = _config(return_flow_flag=1, return_flow_destinations=[(1, 0, 0), (2, 1, 4), (3, 3, 1)])
    back = read_gw_main_file(write_gw_main_file(cfg, tmp_path / "gw.dat"))

    assert back.return_flow_flag == 1
    assert back.return_flow_destinations == [(1, 0, 0), (2, 1, 4), (3, 3, 1)]
    assert back.initial_heads is not None
    np.testing.assert_allclose(back.initial_heads, cfg.initial_heads)  # type: ignore[arg-type]
    assert back.kh_anomalies == cfg.kh_anomalies
    # PV (aquitard Kv) and PL (aquifer Kv) come back in their own arrays
    assert back.aquifer_params is not None
    np.testing.assert_allclose(back.aquifer_params.kv, 1.0)  # type: ignore[arg-type]
    np.testing.assert_allclose(back.aquifer_params.aquitard_kv, 0.01)  # type: ignore[arg-type]
    # Coordinates are stored with FACTXY applied and written without it
    h1, h2 = back.hydrograph_locations
    assert (h1.node_id, h1.x, h1.y, h1.name) == (
        0,
        pytest.approx(328.08),
        pytest.approx(656.16),
        "H1",
    )
    assert (h2.node_id, h2.layer, h2.name) == (2, 2, "H2")


def test_anomaly_factor_is_not_applied_twice(tmp_path: Path) -> None:
    """Stored anomaly values include the source FACT, so FACT 1.0 is written."""
    path = tmp_path / "gw.dat"
    write_gw_main_file(_config(), path)
    text = path.read_text(encoding="utf-8")
    text = text.replace("     1  1  5  6\n", "     1  1  2.5  3\n").replace(
        "     1.0                             / FACT\n",
        "     2.0                             / FACT\n",
    )
    path.write_text(text, encoding="utf-8")
    cfg = read_gw_main_file(path)
    assert cfg.kh_anomalies[0].kh_per_layer == [5.0, 6.0]
    back = read_gw_main_file(write_gw_main_file(cfg, tmp_path / "again.dat"))
    assert back.kh_anomalies[0].kh_per_layer == [5.0, 6.0]


def _without_flag_line(path: Path) -> None:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(ln for ln in lines if "/ IFLAGRF" not in ln), encoding="utf-8")


def test_absent_return_flow_section(tmp_path: Path) -> None:
    """Older files go straight from the anomalies to FACTHP (written ``1.0``);
    IWFM then reads no return-flow data, and the heads must still be read."""
    path = write_gw_main_file(_config(), tmp_path / "gw.dat")
    _without_flag_line(path)
    cfg = read_gw_main_file(path)
    assert cfg.return_flow_flag == 0
    assert cfg.return_flow_destinations == []
    assert cfg.initial_heads is not None
    np.testing.assert_allclose(cfg.initial_heads, [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])


def test_return_flow_flag_zero(tmp_path: Path) -> None:
    path = write_gw_main_file(_config(), tmp_path / "gw.dat")
    assert "     0                               / IFLAGRF" in path.read_text(encoding="utf-8")
    cfg = read_gw_main_file(path)
    assert cfg.return_flow_flag == 0
    assert cfg.initial_heads is not None and cfg.initial_heads.shape == (N_NODES, N_LAYERS)


def test_flag_without_destinations_is_written_as_zero(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        assert return_flow_rows(_config(return_flow_flag=1)) == (0, [])
    assert "no destinations" in caplog.text
    rows = [(1, 0, 0)]
    assert return_flow_rows(_config(return_flow_flag=1, return_flow_destinations=rows)) == (1, rows)
    assert return_flow_rows(_config(return_flow_flag=0, return_flow_destinations=rows)) == (0, [])
