"""Texture2Par writes its parameters into copies of IWFM template files:
only the parameter table changes, and pyiwfm's readers get the values
back (times the file's conversion factors)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pyiwfm.calibration.texture2par import Texture2Par
from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import (
    ManningChannelCase,
    NativeRootZoneCase,
    StreamStageCase,
    TerzaghiCase,
    build_manning_channel_model,
    build_native_rootzone_model,
    build_stream_stage_model,
    build_terzaghi_model,
)


def _t2p(model, **computed) -> Texture2Par:  # noqa: ANN001
    """A Texture2Par for *model* whose compute_* methods return *computed*."""
    t2p = object.__new__(Texture2Par)
    t2p.model = model
    t2p._n_layers = model.stratigraphy.n_layers
    for name, value in computed.items():
        setattr(t2p, name, lambda value=value: value)
    return t2p


def _unchanged_except(original: Path, written: Path, n_changed: int) -> None:
    a = original.read_text(encoding="latin-1").splitlines()
    b = written.read_text(encoding="latin-1").splitlines()
    assert len(a) == len(b)
    assert sum(x != y for x, y in zip(a, b, strict=True)) == n_changed


@pytest.fixture
def terzaghi(tmp_path):  # noqa: ANN001, ANN201
    model = build_terzaghi_model(TerzaghiCase())
    write_model(model, tmp_path / "m")
    return model, tmp_path / "m" / "Simulation" / "GW"


def test_groundwater_file(terzaghi, tmp_path) -> None:  # noqa: ANN001
    from pyiwfm.io.groundwater.main_reader import GWMainFileReader

    model, gw_dir = terzaghi
    n = model.mesh.n_nodes
    kh = np.linspace(1.0, 9.0, n)[:, None]
    params = {"Kh": kh, "Ss": kh * 1e-6, "Sy": kh * 0.01, "Kv": kh * 0.1, "AqtKv": kh * 1e-3}
    t2p = _t2p(model, compute_aquifer_params=params)
    src = gw_dir / "GW_MAIN.dat"
    out = tmp_path / "GW_new.dat"
    t2p.write_groundwater_file(src, out)
    _unchanged_except(src, out, n)  # one row per node (one layer)
    cfg = GWMainFileReader().read(out, base_dir=gw_dir.parent)
    aq = cfg.aquifer_params
    np.testing.assert_allclose(aq.kh, kh)
    np.testing.assert_allclose(aq.specific_storage, kh * 1e-6)
    np.testing.assert_allclose(aq.specific_yield, kh * 0.01)
    np.testing.assert_allclose(aq.kv, kh * 0.1)
    np.testing.assert_allclose(aq.aquitard_kv, kh * 1e-3)


@pytest.mark.parametrize("delay", [True, False], ids=["v5.0", "v4.0"])
def test_subsidence_file(tmp_path, delay) -> None:  # noqa: ANN001
    from pyiwfm.io.groundwater.subsidence import SubsidenceReader

    model = build_terzaghi_model(TerzaghiCase(), delay=delay)
    write_model(model, tmp_path / "m")
    gw_dir = tmp_path / "m" / "Simulation" / "GW"
    src = next(p for p in gw_dir.iterdir() if "ubs" in p.name and "IC" not in p.name.upper())
    n = model.mesh.n_nodes
    sce = np.linspace(1e-6, 9e-6, n)[:, None]
    t2p = _t2p(model, compute_subsidence_params={"SCE": sce, "SCI": sce * 100.0})
    out = tmp_path / "Subs_new.dat"
    t2p.write_subsidence_file(src, out)
    _unchanged_except(src, out, n)
    cfg = SubsidenceReader().read(out, n_nodes=n, n_layers=1)
    f_el, f_inel = cfg.conversion_factors[1], cfg.conversion_factors[2]
    got_el = np.array([p.elastic_sc[0] for p in cfg.node_params]) / f_el
    got_inel = np.array([p.inelastic_sc[0] for p in cfg.node_params]) / f_inel
    np.testing.assert_allclose(got_el, sce[:, 0])
    np.testing.assert_allclose(got_inel, sce[:, 0] * 100.0)
    # interbed thickness kept
    assert cfg.node_params[0].interbed_thick[0] == pytest.approx(20.0 * cfg.conversion_factors[3])


@pytest.fixture
def native(tmp_path):  # noqa: ANN001, ANN201
    model = build_native_rootzone_model(NativeRootZoneCase(uz_layers=2))
    write_model(model, tmp_path / "m")
    return model, tmp_path / "m" / "Simulation"


def test_unsaturated_file(native, tmp_path) -> None:  # noqa: ANN001
    from pyiwfm.io.unsaturated_zone.reader import UnsatZoneMainReader

    model, sim = native
    ne = model.mesh.n_elements
    pk = np.array([[1.0, 2.0]] * ne) * np.arange(1, ne + 1)[:, None]
    params = {"PK": pk, "PN": np.full((ne, 2), 0.38), "PI": np.full((ne, 2), 0.25)}
    t2p = _t2p(model, compute_unsat_params=params)
    out = tmp_path / "UZ_new.dat"
    t2p.write_unsaturated_file(sim / "UnsatZone.dat", out)
    _unchanged_except(sim / "UnsatZone.dat", out, ne)
    cfg = UnsatZoneMainReader().read(out, base_dir=sim)
    for k, row in enumerate(cfg.element_data):
        np.testing.assert_allclose(row.hyd_cond, pk[k])
        np.testing.assert_allclose(row.total_porosity, 0.38)
        np.testing.assert_allclose(row.lambda_param, 0.25)
        np.testing.assert_allclose(row.thickness_max, 10.0)  # kept


def test_rootzone_file(native, tmp_path) -> None:  # noqa: ANN001
    from pyiwfm.io.rootzone.reader import RootZoneMainFileReader

    model, sim = native
    ne = model.mesh.n_elements
    params = {
        "K": np.linspace(0.1, 0.4, ne),
        "PondedK": np.linspace(0.01, 0.04, ne),
        "FC": np.full(ne, 0.31),
        "WP": np.full(ne, 0.12),
    }
    t2p = _t2p(model, compute_rootzone_params=params)
    src = sim / "RootZone" / "RootZone_MAIN.dat"
    out = tmp_path / "RZ_new.dat"
    t2p.write_rootzone_file(src, out)
    _unchanged_except(src, out, ne)
    cfg = RootZoneMainFileReader().read(out, base_dir=sim)
    rows = cfg.element_soil_params
    assert [r.field_capacity for r in rows] == pytest.approx([0.31] * ne)
    assert [r.wilting_point for r in rows] == pytest.approx([0.12] * ne)
    assert [r.k_ponded for r in rows] == pytest.approx(list(params["PondedK"]))
    assert [r.total_porosity for r in rows] == pytest.approx([0.45] * ne)  # kept
    # K is read times FACTK (1 here)
    assert [r.hydraulic_conductivity for r in rows] == pytest.approx(list(params["K"]))


@pytest.mark.parametrize(
    ("builder", "case", "version"),
    [
        (build_stream_stage_model, StreamStageCase(days=1), "4.0"),
        (build_manning_channel_model, ManningChannelCase(length=2000.0), "5.0"),
    ],
)
def test_streams_file(tmp_path, builder, case, version) -> None:  # noqa: ANN001
    from pyiwfm.io.streams.main_reader import read_stream_main_file

    model = builder(case)
    write_model(model, tmp_path / "m", stream_version=version)
    src = tmp_path / "m" / "Simulation" / "Stream" / "Stream_MAIN.dat"
    before = read_stream_main_file(src)
    t2p = _t2p(model)
    out = tmp_path / "Stream_new.dat"
    t2p.write_streams_file(src, out, reach_multipliers={1: 3.0})
    after = read_stream_main_file(out)
    for a, b in zip(before.bed_params, after.bed_params, strict=True):
        assert b.conductivity == pytest.approx(3.0 * a.conductivity)
        assert b.bed_thickness == pytest.approx(a.bed_thickness)
    _unchanged_except(src, out, len(model.streams.nodes))


def test_streams_file_needs_reaches(tmp_path) -> None:  # noqa: ANN001
    model = build_stream_stage_model(StreamStageCase(days=1))
    write_model(model, tmp_path / "m", stream_version="4.0")
    src = tmp_path / "m" / "Simulation" / "Stream" / "Stream_MAIN.dat"
    model.streams = None
    with pytest.raises(ValueError, match="no stream component"):
        _t2p(model).write_streams_file(src, tmp_path / "x.dat", reach_multipliers={1: 2.0})


SW_FILE = """#4.1
C  small watersheds (trimmed to the parts the writer touches)
    2                         / NSW
C  root zone parameters: ID WP FC TN LAMBDA DEPTH K RHC CN
    1   0.1  0.2  0.4  0.5  3.0  0.1  1  70
    2   0.1  0.2  0.4  0.5  3.0  0.1  1  70
C  aquifer parameters
    1.0                       / FACTGW
    1.0                       / FACTT
    1DAY                      / TUNITT
C  ID  GWTHRESHOLD  MAXGWSTOR  SWKS  GWKS
    1   10.0   20.0   0.5   0.05
    2   11.0   21.0   0.6   0.06
C  initial conditions
    1   0.1  0.0
    2   0.1  0.0
"""


def test_small_watersheds_file(tmp_path) -> None:  # noqa: ANN001
    src = tmp_path / "SWShed.dat"
    src.write_text(SW_FILE)
    out = tmp_path / "SWShed_new.dat"
    model = build_stream_stage_model(StreamStageCase(days=1))
    _t2p(model).write_small_watersheds_file(
        src, out, watershed_params={2: {"SWKS": 0.9, "GWKS": 0.09}}
    )
    _unchanged_except(src, out, 1)
    rows = [ln.split() for ln in out.read_text(encoding="latin-1").splitlines()]
    row = next(r for r in rows if len(r) == 5 and r[0] == "2" and float(r[1]) == 11.0)
    assert [float(v) for v in row[3:]] == [0.9, 0.09]


def test_table_not_found(terzaghi, tmp_path) -> None:  # noqa: ANN001
    model, gw_dir = terzaghi
    other = build_terzaghi_model(TerzaghiCase(mesh_cell=500.0))
    other.mesh.nodes = {nid + 100: nd for nid, nd in other.mesh.nodes.items()}  # other IDs
    n = model.mesh.n_nodes
    ones = np.ones((n, 1))
    t2p = _t2p(other, compute_aquifer_params={"Kh": ones, "Ss": ones, "Sy": ones, "Kv": ones})
    with pytest.raises(ValueError, match="no per-node table"):
        t2p.write_groundwater_file(gw_dir / "GW_MAIN.dat", tmp_path / "x.dat")
