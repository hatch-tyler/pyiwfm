"""IWFM 2026.0.1848 transport component I/O (``pyiwfm.io.transport``).

The readers reproduce how ``Package_Transport`` reads the files, including
its quirks, and warn about them; the writer emits files upstream IWFM
reads as intended.  Fixtures are the three transport cases of the DWR
2026.0.1848 sample model.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.transport._fortran import FortranLineReader, strip_inline
from pyiwfm.io.transport.config import BACKWARD, FORWARD
from pyiwfm.io.transport.reader import read_transport
from pyiwfm.io.transport.results import (
    intended_grid_counts,
    lagrangian_grid,
    read_concentrations,
    read_particle_paths,
    read_tecplot_velocities,
)
from pyiwfm.io.transport.writer import write_transport

FIXTURES = Path(__file__).parent.parent / "fixtures" / "iwfm2026"
NODES = list(range(1, 442))
NL = 2


def _read_case(case: int, wd: Path = FIXTURES):
    return read_transport(wd / f"Transport/Case{case}/TransportMain.dat", wd, NODES, NL)


def _copy_case(tmp_path: Path, case: int) -> Path:
    import shutil

    shutil.copytree(FIXTURES / "Transport" / f"Case{case}", tmp_path / "Transport" / f"Case{case}")
    return tmp_path / "Transport" / f"Case{case}"


def _replace(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    assert old in text, (path, old)
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


# ---------------------------------------------------------------------------
# Low-level reader
# ---------------------------------------------------------------------------


class TestFortranLineReader:
    def test_list_directed_rules(self, tmp_path: Path) -> None:
        f = tmp_path / "x.dat"
        f.write_text("C comment\n\n  3 4 5 / rest\n*\n  1.5D2\n  2*7.0 1.0\n  9 / x\n")
        r = FortranLineReader(f)
        assert r.read_int("A") == 3  # rest of record discarded
        assert r.read_real("B") == 150.0  # D exponent
        assert r.read_reals(3, "C") == [7.0, 7.0, 1.0]  # repeat count
        assert r.read_int("D") == 9

    def test_array_read_crosses_records(self, tmp_path: Path) -> None:
        f = tmp_path / "x.dat"
        f.write_text("  1 2\n  3 4 99\n  5\n")
        r = FortranLineReader(f)
        assert r.read_reals(3, "A") == [1.0, 2.0, 3.0]  # 4 and 99 discarded
        assert r.read_int("B") == 5

    def test_string_read_blank_line_is_empty(self, tmp_path: Path) -> None:
        f = tmp_path / "x.dat"
        f.write_text("C c\n          / SLFL\n   a\\b.dat   / PTFL\n")
        r = FortranLineReader(f)
        assert r.read_string("SLFL") == ""
        assert r.read_string("PTFL") == "a\\b.dat"

    def test_slash_in_path_warns(self, tmp_path: Path, caplog) -> None:
        f = tmp_path / "x.dat"
        f.write_text("   Transport/Case1/X.dat   / NAME\n")
        with caplog.at_level(logging.WARNING):
            assert FortranLineReader(f).read_string("NAME") == "Transport/Case1/X.dat"
        assert "first '/'" in caplog.text

    def test_strip_inline(self) -> None:
        assert strip_inline("  ..\\R\\x.out   / VELFL") == "..\\R\\x.out"
        assert strip_inline("/ comment only") == ""


# ---------------------------------------------------------------------------
# Sample cases
# ---------------------------------------------------------------------------


class TestSampleCases:
    def test_case1_backward_particle_tracking(self) -> None:
        cfg = _read_case(1)
        assert cfg.warnings == []
        assert cfg.solute is None
        assert not cfg.common.is_coupled
        assert cfg.common.velocity_file is not None
        assert cfg.common.velocity_file.name == "TecPlotGWVelocities.out"
        assert cfg.common.porosity is not None
        assert cfg.common.porosity.layer_values == [0.3, 0.3]
        pt = cfg.particle_tracking
        assert pt is not None
        assert (pt.release_skip, pt.output_skip, pt.track_type, pt.solution_type) == (
            60,
            12,
            BACKWARD,
            3,
        )
        assert len(pt.sources) == 40
        assert pt.sources[0].z == 50.0
        assert pt.lower_left.z == -110.0

    def test_case2_solute(self) -> None:
        cfg = _read_case(2)
        assert cfg.warnings == []
        assert cfg.particle_tracking is None
        s = cfg.solute
        assert s is not None and s.lagrangian is not None and s.dispersivity is not None
        assert s.dispersivity.layer_values == [36.0, 36.0]
        assert (s.dispersivity.horizontal_ratio, s.dispersivity.vertical_ratio) == (0.1, 0.1)
        lag = s.lagrangian
        assert (lag.output_skip, lag.dx, lag.dy, lag.n_parcels) == (12, 500.0, 500.0, 100000)
        assert lag.concentration_factor == 35315.0
        assert len(lag.sources) == 20
        src = lag.sources[0]
        assert (src.concentration, src.flow_rate, src.start) == (100.0, 50.0, "09/30/1990_24:00")
        g = lagrangian_grid(lag)
        assert (g.nx, g.ny) == (262, 262)

    def test_case3_coupled(self) -> None:
        cfg = _read_case(3)
        assert cfg.common.is_coupled
        assert cfg.common.velocity_file is None  # the saved-flow lines are never read
        assert cfg.particle_tracking is not None
        assert cfg.particle_tracking.track_type == FORWARD
        assert len(cfg.particle_tracking.sources) == 324
        assert cfg.solute is not None

    @pytest.mark.parametrize("case", [1, 2, 3])
    def test_write_read_roundtrip(self, tmp_path: Path, case: int) -> None:
        cfg = _read_case(case)
        files = write_transport(cfg, tmp_path / "Transport" / "Out", tmp_path, FIXTURES)
        again = read_transport(files["main"], tmp_path, NODES, NL)
        assert again.common.porosity == cfg.common.porosity
        assert again.common.coupling_option == cfg.common.coupling_option
        assert again.solute == cfg.solute or (
            again.solute is not None
            and cfg.solute is not None
            and again.solute.lagrangian == _rebase(cfg.solute.lagrangian, again.solute.lagrangian)
        )
        if cfg.particle_tracking is not None:
            assert again.particle_tracking is not None
            assert again.particle_tracking.sources == cfg.particle_tracking.sources
        # output / saved-flow names keep their place relative to the source model
        if cfg.common.velocity_file is not None:
            text = files["common"].read_text()
            assert "..\\Results\\TecPlotGWVelocities.out" in text
        # names use '\' (upstream IWFM cuts a name at its first '/')
        data_lines = [ln for ln in files["main"].read_text().splitlines() if ln[:1] not in "Cc*"]
        assert all("/" not in ln.split(" / ")[0] for ln in data_lines)
        assert any("Transport\\Out\\" in ln for ln in data_lines)

    def test_auto_working_dir(self) -> None:
        cfg = read_transport(FIXTURES / "Transport/Case2/TransportMain.dat", None, NODES, NL)
        assert cfg.solute is not None


def _rebase(a, b):  # noqa: ANN001, ANN202 - compare everything but the output path
    import dataclasses

    return dataclasses.replace(a, output_file=b.output_file)


# ---------------------------------------------------------------------------
# Quirks reproduced from the Fortran
# ---------------------------------------------------------------------------


def _option2_porosity(rows: str) -> str:
    return "   2      / AQPARAOPT\n   1.0    / FPORSTY\n" + rows


class TestOption2Tables:
    def _read(self, tmp_path: Path, rows: str, nodes: list[int]):
        d = _copy_case(tmp_path, 1)
        (d / "Porosity.dat").write_text(_option2_porosity(rows))
        return read_transport(d / "TransportMain.dat", tmp_path, nodes, NL)

    def test_value_twice_layout(self, tmp_path: Path) -> None:
        # Reads the same in IWFM 2026.0.1848 (2 values, first ignored) and the fork (1 value)
        rows = "  1  0.30\n  0.25  0.25\n  2  0.31\n  0.26  0.26\n"
        cfg = self._read(tmp_path, rows, [1, 2])
        assert cfg.common.porosity is not None
        assert cfg.common.porosity.node_values == {1: [0.30, 0.25], 2: [0.31, 0.26]}
        assert cfg.warnings == []

    def test_id_value_layout_differs_in_fork(self, tmp_path: Path) -> None:
        # IWFM 2026.0.1848 ignores the ID; the fork reads it as the value
        rows = "  1  0.30\n  1  0.25\n  2  0.31\n  2  0.26\n"
        cfg = self._read(tmp_path, rows, [1, 2])
        assert cfg.common.porosity is not None
        assert cfg.common.porosity.node_values == {1: [0.30, 0.25], 2: [0.31, 0.26]}
        assert len(cfg.warnings) == 1
        assert "the IWFM fork reads 1" in cfg.warnings[0]

    def test_one_value_layout_is_the_forks(self, tmp_path: Path) -> None:
        # The template's (and the fork's) one-value layer-2 rows; IWFM
        # 2026.0.1848 would read 2 values per row and shift every node
        rows = "  1  0.30\n  0.25\n  2  0.31\n  0.26\n"
        cfg = self._read(tmp_path, rows, [1, 2])
        assert cfg.common.porosity is not None
        assert cfg.common.porosity.node_values == {1: [0.30, 0.25], 2: [0.31, 0.26]}
        assert len(cfg.warnings) == 1
        assert "every following node shifts" in cfg.warnings[0]

    def test_one_row_per_node_warns(self, tmp_path: Path) -> None:
        rows = "  1  0.30  0.25\n  2  0.31  0.26\n"
        with pytest.raises(FileFormatError):
            # layer 2 of node 1 is read from node 2's row; node 2 is then missing
            self._read(tmp_path, rows, [1, 2])

    def test_unknown_node(self, tmp_path: Path) -> None:
        rows = "  7  0.30\n  7  0.25\n"
        with pytest.raises(FileFormatError, match="Groundwater node ID 7"):
            self._read(tmp_path, rows, [1])

    def test_duplicate_node(self, tmp_path: Path) -> None:
        rows = "  1  0.30\n  1  0.25\n  1  0.30\n  1  0.25\n"
        with pytest.raises(FileFormatError, match="more than once"):
            self._read(tmp_path, rows, [1, 2])

    def test_writer_gives_the_value_twice(self, tmp_path: Path) -> None:
        rows = "  1  0.30\n  1  0.25\n  2  0.31\n  2  0.26\n"
        cfg = self._read(tmp_path, rows, [1, 2])
        files = write_transport(cfg, tmp_path / "out", tmp_path)
        again = read_transport(files["main"], tmp_path, [1, 2], NL)
        assert again.common.porosity == cfg.common.porosity
        assert again.warnings == []
        rows_out = [
            ln.split()
            for p in files.values()
            for ln in Path(p).read_text(encoding="utf-8").splitlines()
        ]
        assert any(len(r) == 2 and r[0] == r[1] and float(r[0]) == 0.25 for r in rows_out)

    def test_invalid_option_reads_nothing(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(
            d / "Porosity.dat", "        1                       / AQPARAOPT", "  3 / AQPARAOPT"
        )
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert cfg.common.porosity is not None
        assert cfg.common.porosity.layer_values == []
        assert any("not 1 or 2" in w for w in cfg.warnings)


class TestQuirks:
    def test_dx_dy_swap(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 2)
        _replace(
            d / "LagrangianSoluteTransport.dat", "500.0                         / DY", "250.0 / DY"
        )
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert any("DX (500.0) differs from DY" in w for w in cfg.warnings)
        assert cfg.solute is not None and cfg.solute.lagrangian is not None
        g = lagrangian_grid(cfg.solute.lagrangian)
        # IWFM: NX from DY, NY from DX
        assert (g.nx, g.ny) == (525, 262)
        assert intended_grid_counts(cfg.solute.lagrangian) == (262, 525)

    def test_zero_dispersivity_ratio(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 2)
        _replace(d / "Dispersivity.dat", "0.1                 / HTRLNGDSPR", "0.0 / HTRLNGDSPR")
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert any("unopened file" in w and "fork accepts" in w for w in cfg.warnings)
        assert cfg.solute is not None and cfg.solute.dispersivity is not None
        # Read as the fork reads it: VTRLNGDSPR follows, then the rest of the file
        assert cfg.solute.dispersivity.vertical_ratio != 0.0
        assert cfg.solute.initial_concentration is not None

    def test_facthd_two_is_not_meters(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(
            d / "TransportCommonData.dat",
            "    1                                    / FACTHD",
            "  2 / FACTHD",
        )
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert cfg.common.head_factor == 2.0
        assert any("3.2808" in w for w in cfg.warnings)

    def test_trackype_case_sensitive(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(d / "ParticleTrackingBackward.dat", "BACKWARD ", "backward ")
        with pytest.raises(FileFormatError, match="case-sensitively"):
            read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)

    def test_tracktype_truncated_to_8(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(d / "ParticleTrackingBackward.dat", "BACKWARD ", "BACKWARDS ")
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert cfg.particle_tracking is not None
        assert cfg.particle_tracking.track_type == BACKWARD

    def test_backward_needs_saved_flow(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(
            d / "TransportCommonData.dat",
            "     2                         / COUPLOPT",
            "  1 / COUPLOPT",
        )
        with pytest.raises(FileFormatError, match="Backward particle tracking is not possible"):
            read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)

    def test_coupling_option_other_than_1_2(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(
            d / "TransportCommonData.dat",
            "     2                         / COUPLOPT",
            "  7 / COUPLOPT",
        )
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert not cfg.common.is_coupled
        assert any("treats any value other than 1" in w for w in cfg.warnings)

    def test_source_x_outside_domain(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 2)
        _replace(
            d / "LagrangianSoluteTransport.dat",
            "1878000.00  14514000.00",
            "9878000.00  14514000.00",
        )
        with pytest.raises(FileFormatError, match="X coordinate for source 1"):
            read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)

    def test_source_z_not_checked_by_iwfm(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 2)
        _replace(d / "LagrangianSoluteTransport.dat", "14514000.00   250.0", "14514000.00   5000.0")
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert any("does not check Z" in w for w in cfg.warnings)

    def test_long_source_token_truncated(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 2)
        _replace(
            d / "LagrangianSoluteTransport.dat",
            "1878000.00  14514000.00",
            "1878000.0000000001  14514000.00",
        )
        cfg = read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)
        assert any("truncates them to 16" in w for w in cfg.warnings)
        assert cfg.solute is not None and cfg.solute.lagrangian is not None
        assert cfg.solute.lagrangian.sources[0].x == 1878000.0  # '1878000.00000000' kept

    def test_transport_bdt_ignored(self, tmp_path: Path) -> None:
        cfg = read_transport(
            FIXTURES / "Transport/Case2/TransportMain.dat",
            FIXTURES,
            NODES,
            NL,
            simulation_begin="10/31/1990_24:00",
        )
        assert any("always starts transport at the Simulation BDT" in w for w in cfg.warnings)

    def test_neither_solute_nor_pt(self, tmp_path: Path) -> None:
        d = _copy_case(tmp_path, 1)
        _replace(
            d / "TransportMain.dat",
            "    Transport\\Case1\\ParticleTrackingBackward.dat   / PTFL",
            "        / PTFL",
        )
        with pytest.raises(FileFormatError, match="Neither solute transport"):
            read_transport(d / "TransportMain.dat", tmp_path, NODES, NL)


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------


def _conc_file(path: Path, fork_layout: bool = False) -> None:
    """Concentration output of 2 x-points, 1 y-point, 2 layers. IWFM
    2026.0.1848 labels the x index ROW; the fork (56b83ef) labels it COLUMN
    and writes cell centres instead of corners."""
    dash = "C" + "-" * 100
    title = (
        f"{dash}\nC                 CONCENTRATIONS AT SOLUTE TRANSPORT GRIDS\n"
        "C  (UNIT=As determined by the input unit and the conversion factor-FACTCONC)\n"
        f"{dash}\n"
    )
    # 2 x-points, 1 y-point, 2 layers: columns run layer, ix, iy
    xs = ["50.00", "150.00"] * 2 if fork_layout else ["100.00", "200.00"] * 2
    x_index, y_index = ["1", "2", "1", "2"], ["1", "1", "1", "1"]
    hdr = [
        ("  XCOORD", xs),
        ("  YCOORD", ["25.00" if fork_layout else "50.00"] * 4),
        ("  ZCOORD", ["10.00", "10.00", "-5.00", "-5.00"]),
        ("  ROW", y_index if fork_layout else x_index),
        ("  COLUMN", x_index if fork_layout else y_index),
        ("  LAYER", ["1", "1", "2", "2"]),
        ("  INDEX", ["1", "2", "3", "4"]),
    ]
    lines = [title.rstrip("\n")]
    for label, vals in hdr:
        lines.append(f"{label:<17}" + "".join(f"{v:>14}" for v in vals))
    lines.append("09/30/1991_24:00" + "".join(f"{v:14.3f}" for v in (1, 2, 3, 4)))
    lines.append("09/30/1992_24:00" + "".join(f"{v:14.3f}" for v in (5, 6, 7, 8)))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_read_concentrations(tmp_path: Path) -> None:
    f = tmp_path / "conc.out"
    _conc_file(f)
    c = read_concentrations(f)
    assert c.times == ["09/30/1991_24:00", "09/30/1992_24:00"]
    assert (c.nx, c.ny, c.n_layers) == (2, 1, 2)
    g = c.grid(1)
    assert g.shape == (2, 1, 2)
    assert g[1, 0, 1] == 8.0  # layer 2, ix 2
    assert c.extent() == (100.0, 200.0, 50.0, 50.0)


def test_read_concentrations_fork_layout(tmp_path: Path) -> None:
    """The fork's ROW / COLUMN labels and cell-centre coordinates give the
    same grid: the indices come from the coordinates."""
    f = tmp_path / "conc.out"
    _conc_file(f, fork_layout=True)
    c = read_concentrations(f)
    assert (c.nx, c.ny, c.n_layers) == (2, 1, 2)
    assert c.grid(1)[1, 0, 1] == 8.0
    assert c.extent() == (50.0, 150.0, 25.0, 25.0)


def test_read_particle_paths(tmp_path: Path) -> None:
    f = tmp_path / "pt.out"
    f.write_text(
        "C" + "-" * 100 + "\nC   PARTICLE LOCATIONS AT EACH TIME STEP\n"
        "    TIME         PARTICLE_ID       XCOORD             YCOORD                 ZCOORD"
        "          LAYER\n"
        "09/30/1991_24:00     1          1895281.59          14458575.24                66.97"
        "           1\n"
        "09/30/1991_24:00     2          1895282.00          14458576.00                60.00"
        "           2\n"
    )
    df = read_particle_paths(f)
    assert list(df.columns) == ["time", "particle_id", "x", "y", "z", "layer"]
    assert df.particle_id.tolist() == [1, 2]
    assert df.x.iloc[0] == pytest.approx(1895281.59)


def test_read_tecplot_velocities(tmp_path: Path) -> None:
    # 3 nodes, 1 layer: VX VY VZ blocks
    f = tmp_path / "vel.out"
    f.write_text(
        'TITLE="IWFM RESULTS VISUALIZATION"\n'
        'VARIABLES="X","Y","VX_L1","VY_L1","VZ_L1"\n'
        'ZONE T="09/30/1990_24:00",N=3,E=1,DATAPACKING=POINT\n'
        "0 0 0 0 0\n1 0 0 0 0\n0 1 0 0 0\n\n1 2 3 3\n"
        'TEXT X=35, Y=70, CS=FRAME, T="09/30/1990_24:00", ZN=1\n'
        'ZONE T="10/31/1990_24:00",DATAPACKING=BLOCK,SOLUTIONTIME=1.0\n'
        "1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0\n"
        'TEXT X=35, Y=70, CS=FRAME, T="10/31/1990_24:00", ZN=2\n'
        'ZONE T="11/30/1990_24:00",DATAPACKING=BLOCK,SOLUTIONTIME=2.0\n'
        "-1.0 -2.0 -3.0\n-4.0 -5.0 -6.0\n-7.0 -8.0 -9.0\n"
        'TEXT X=35, Y=70, CS=FRAME, T="11/30/1990_24:00", ZN=3\n'
    )
    hdr, titles, v = read_tecplot_velocities(f)
    assert (hdr.n_nodes, hdr.n_layers) == (3, 1)
    assert hdr.x.tolist() == [0.0, 1.0, 0.0]
    assert titles == ["10/31/1990_24:00", "11/30/1990_24:00"]
    assert v.shape == (2, 1, 3, 3)
    np.testing.assert_array_equal(v[0, 0, 1], [4.0, 5.0, 6.0])  # VY of the 3 nodes


@pytest.mark.parametrize("field", ["horizontal_ratio", "vertical_ratio"])
def test_write_transport_rejects_zero_dispersivity_ratio(tmp_path: Path, field: str) -> None:
    """IWFM closes the solute file on a zero ratio without flagging an error,
    and the run stops later with "An unopened file is being accessed"."""
    from pyiwfm.io.transport.config import (
        DispersivityData,
        SoluteTransportConfig,
        TransportConfig,
    )

    disp = DispersivityData(option=1, layer_values=[10.0])
    setattr(disp, field, 0.0)
    cfg = TransportConfig(solute=SoluteTransportConfig(dispersivity=disp))
    with pytest.raises(ValueError, match="must be non-zero"):
        write_transport(cfg, tmp_path / "Transport", tmp_path)


def test_write_model_warns_about_iwfm_parcel_layer_search(tmp_path: Path) -> None:
    """IWFM never assigns a parcel to the bottom layer (Get_LP_Layer)."""
    from pyiwfm.core.model import IWFMModel
    from pyiwfm.io.model_writer import write_model
    from pyiwfm.io.transport.config import (
        DispersivityData,
        LagrangianSoluteConfig,
        SoluteSource,
        SoluteTransportConfig,
        TransportConfig,
    )
    from pyiwfm.sample_models import create_sample_mesh, create_sample_stratigraphy

    mesh = create_sample_mesh(nx=3, ny=3, dx=100.0, dy=100.0, n_subregions=1)
    src = SoluteSource(50.0, 50.0, 0.0, 1.0, 1.0, "12/31/1999_24:00", "01/31/2000_24:00")
    transport = TransportConfig(
        solute=SoluteTransportConfig(
            dispersivity=DispersivityData(layer_values=[1.0, 1.0]),
            lagrangian=LagrangianSoluteConfig(sources=[src]),
        )
    )
    meta = {"start_date": "2000-01-01T00:00:00", "end_date": "2000-02-01T00:00:00"}
    for n_layers, expected in ((1, "one-layer model"), (2, "bottom layer")):
        strat = create_sample_stratigraphy(mesh, n_layers=n_layers, surface_base=100.0)
        src.z = float(strat.bottom_elev[0, -1]) + 1.0  # inside the bottom layer
        model = IWFMModel(name="t", mesh=mesh, stratigraphy=strat, metadata=dict(meta))
        model.transport = transport
        result = write_model(model, tmp_path / f"m{n_layers}")
        assert any(expected in w for w in result.warnings), result.warnings
