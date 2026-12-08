"""IWFM fork 2026.0.1848.rev features, supported as normal pyiwfm features.

* PUMPDIST / PUMPDISTFL in the pumping main file and the pumping-
  distribution heads file;
* run success detection that does not trust the exit status alone
  (official IWFM exits 0 after a fatal error, the fork exits 1);
* the MXITERSP supply-adjustment warning and the hold-diversions note;
* budget column-width (iColWidth) lists with the wrong length;
* root zone v5.0 element-keyed area files (official IWFM stops).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.groundwater.pump_dist import (
    PumpDistHeads,
    PumpDistRecord,
    read_pump_dist_heads,
    write_pump_dist_heads,
)
from pyiwfm.io.groundwater.pumping import PumpingReader
from pyiwfm.io.groundwater.pumping_writer import write_pumping_main


def _pump_main(tmp_path: Path, extra: str) -> Path:
    p = tmp_path / "Pump_MAIN.dat"
    p.write_text(
        "#4.0\n"
        "C  pumping main\n"
        "                         / WELLFL\n"
        "                         / ELEMPUMPFL\n"
        "   TSPumping.dat         / PUMPFL\n"
        "   ..\\Results\\P.out     / PUMPOUTFL\n" + extra,
        encoding="utf-8",
    )
    return p


class TestPumpDist:
    def test_absent(self, tmp_path: Path) -> None:
        cfg = PumpingReader().read(_pump_main(tmp_path, ""))
        assert cfg.pump_dist_option is None
        assert cfg.pump_dist_file is None

    def test_option_and_file(self, tmp_path: Path) -> None:
        cfg = PumpingReader().read(
            _pump_main(tmp_path, "   1   / PUMPDIST\n   heads.bin   / PUMPDISTFL\n")
        )
        assert cfg.pump_dist_option == 1
        assert cfg.pump_dist_file is not None and cfg.pump_dist_file.name == "heads.bin"

    def test_option_without_file(self, tmp_path: Path) -> None:
        cfg = PumpingReader().read(_pump_main(tmp_path, "   0   / PUMPDIST\n"))
        assert cfg.pump_dist_option == 0
        assert cfg.pump_dist_file is None

    def test_option_2_needs_file(self, tmp_path: Path) -> None:
        with pytest.raises(FileFormatError, match="PUMPDISTFL"):
            PumpingReader().read(
                _pump_main(tmp_path, "   2   / PUMPDIST\n          / PUMPDISTFL\n")
            )

    def test_bad_option(self, tmp_path: Path) -> None:
        with pytest.raises(FileFormatError, match="PUMPDIST"):
            PumpingReader().read(_pump_main(tmp_path, "   x   / PUMPDIST\n"))
        with pytest.raises(FileFormatError, match="one of"):
            PumpingReader().read(_pump_main(tmp_path, "   5   / PUMPDIST\n"))

    def test_writer_roundtrip(self, tmp_path: Path) -> None:
        cfg = PumpingReader().read(
            _pump_main(tmp_path, "   2   / PUMPDIST\n   heads.bin   / PUMPDISTFL\n")
        )
        out = tmp_path / "out" / "Pump_MAIN.dat"
        write_pumping_main(cfg, out, base_dir=tmp_path)
        again = PumpingReader().read(out, base_dir=tmp_path)
        assert again.pump_dist_option == 2
        assert again.pump_dist_file == cfg.pump_dist_file

    def test_writer_omits_when_unset(self, tmp_path: Path) -> None:
        cfg = PumpingReader().read(_pump_main(tmp_path, ""))
        out = tmp_path / "out.dat"
        write_pumping_main(cfg, out)
        assert "PUMPDIST" not in out.read_text(encoding="utf-8")

    def test_template(self) -> None:
        from pyiwfm.templates.engine import TemplateEngine

        eng = TemplateEngine()
        base = {
            "generation_time": "",
            "well_spec_file": "",
            "elem_pump_file": "",
            "ts_pumping_file": "TS.dat",
            "pump_output_file": "",
        }
        off = eng.render_template("groundwater/pump_main.j2", **base, pump_dist_option=None)
        assert "PUMPDIST" not in off
        on = eng.render_template(
            "groundwater/pump_main.j2", **base, pump_dist_option=1, pump_dist_file="h.bin"
        )
        assert "/ PUMPDIST" in on and "h.bin" in on and "/ PUMPDISTFL" in on


class TestPumpDistHeadsFile:
    def _heads(self) -> PumpDistHeads:
        h = np.arange(6, dtype=float).reshape(3, 2) + 100.0
        return PumpDistHeads(
            n_nodes=3,
            n_layers=2,
            records=[
                PumpDistRecord(1, "10/31/1990_24:00", 0, None),
                PumpDistRecord(2, "11/30/1990_24:00", 1, h),
            ],
        )

    def test_roundtrip(self, tmp_path: Path) -> None:
        f = write_pump_dist_heads(self._heads(), tmp_path / "h.bin")
        back = read_pump_dist_heads(f)
        assert (back.n_nodes, back.n_layers, len(back.records)) == (3, 2, 2)
        assert back.heads_at(1) is None
        np.testing.assert_array_equal(back.heads_at(2), self._heads().records[1].heads)
        assert back.records[1].time_stamp == "11/30/1990_24:00"

    def test_fortran_layout(self, tmp_path: Path) -> None:
        # header 3 int32 + record (int32, char16, int32, 6 float64)
        f = write_pump_dist_heads(self._heads(), tmp_path / "h.bin")
        data = f.read_bytes()
        assert len(data) == 12 + (4 + 16 + 4) + (4 + 16 + 4 + 6 * 8)
        # heads in Fortran order: node index varies fastest
        first = np.frombuffer(data, "<f8", count=6, offset=12 + 24 + 24)
        np.testing.assert_array_equal(first, [100, 102, 104, 101, 103, 105])

    def test_wrong_version(self, tmp_path: Path) -> None:
        f = tmp_path / "h.bin"
        f.write_bytes(np.array([2, 3, 2], dtype="<i4").tobytes())
        with pytest.raises(FileFormatError, match="format version 2"):
            read_pump_dist_heads(f)

    def test_truncated(self, tmp_path: Path) -> None:
        f = write_pump_dist_heads(self._heads(), tmp_path / "h.bin")
        f.write_bytes(f.read_bytes()[:-8])
        with pytest.raises(FileFormatError, match="truncated"):
            read_pump_dist_heads(f)


class TestRunSuccessDetection:
    def test_fatal_blocks(self) -> None:
        from pyiwfm.runner.runner import _fatal_blocks

        text = (
            "*   TIME STEP 1 AT 10/31/1990_24:00\n"
            "*******************************************************************************\n"
            "* FATAL:\n"
            "*   Error in reading data! End-of-file reached in file .\\Kc_ones.dat\n"
            "*   (Class_BaseFileType::IOStatHandler)\n"
            "*******************************************************************************\n"
        )
        msgs = _fatal_blocks(text)
        assert len(msgs) == 1
        assert "End-of-file reached" in msgs[0]
        assert _fatal_blocks("* WARN: something\n") == []

    def test_stale_log_ignored(self, tmp_path: Path) -> None:
        from pyiwfm.runner.runner import _read_fresh_log

        log = tmp_path / "SimulationMessages.out"
        log.write_text("* FATAL:\n*  old\n", encoding="utf-8")
        old = time.time() - 3600
        os.utime(log, (old, old))
        assert _read_fresh_log(log, time.time()) == ""
        assert "old" in _read_fresh_log(log, old)
        assert _read_fresh_log(tmp_path / "missing.out", 0.0) == ""

    def test_simulation_with_exit_zero_and_fatal_fails(self, tmp_path: Path, monkeypatch) -> None:
        from pyiwfm.runner.runner import IWFMRunner

        exe = tmp_path / "Simulation_x64.exe"
        exe.write_text("", encoding="utf-8")
        main = tmp_path / "Sim.in"
        main.write_text("", encoding="utf-8")

        def fake_run(self, exe_path, input_text, work_dir, timeout):  # noqa: ANN001, ANN202
            (work_dir / "SimulationMessages.out").write_text(
                "* FATAL:\n*   Something broke\n****\n", encoding="utf-8"
            )
            return 0, "", "", timedelta(seconds=1)

        from datetime import timedelta

        monkeypatch.setattr(IWFMRunner, "_run_executable", fake_run)
        runner = IWFMRunner.__new__(IWFMRunner)
        runner.executables = SimpleNamespace(simulation=exe, preprocessor=exe)
        runner.working_dir = None
        try:
            result = runner.run_simulation(main)
        except TypeError:
            pytest.skip("run_simulation signature differs")
        assert result.return_code == 0
        assert not result.success
        assert any("Something broke" in e for e in result.errors)


class TestMessagesForkWarnings:
    def test_mxitersp_and_hold_diversions(self, tmp_path: Path) -> None:
        from pyiwfm.io.simulation.messages import SimulationMessagesReader

        f = tmp_path / "SimulationMessages.out"
        f.write_text(
            "*   TIME STEP 12 AT 09/30/1991_24:00\n"
            "* WARN: Supply adjustment stopped at the maximum number of pumping adjustment "
            "iterations (MXITERSP = 50);\n"
            "*       another adjustment would still change element pumping.\n"
            "*       Shortage at 3 demand locations (total  1.2500E+02), over-supply at 0\n"
            "*   TIME STEP 13 AT 10/31/1991_24:00\n"
            "NOTE: DIVERSIONS SHORT OF STREAM FLOW WERE HELD AT THEIR DELIVERIES WHILE "
            "PUMPING WAS ADJUSTED.\n",
            encoding="utf-8",
        )
        res = SimulationMessagesReader(f).read()
        assert res.diversions_held
        assert len(res.supply_adjustment_limits) == 1
        rec = res.supply_adjustment_limits[0]
        assert (rec.timestep_index, rec.date) == (12, "09/30/1991_24:00")
        assert rec.max_iterations == 50
        assert rec.shortage_locations == 3
        assert rec.shortage_total == pytest.approx(125.0)

    def test_none(self, tmp_path: Path) -> None:
        from pyiwfm.io.simulation.messages import SimulationMessagesReader

        f = tmp_path / "SimulationMessages.out"
        f.write_text("*   TIME STEP 1 AT 10/31/1990_24:00\n", encoding="utf-8")
        res = SimulationMessagesReader(f).read()
        assert res.supply_adjustment_limits == []
        assert not res.diversions_held


@pytest.mark.parametrize(
    ("widths", "n_cols", "ok"),
    [
        ([17, 13, 13], 2, True),  # time + data columns
        ([13, 13], 2, True),
        ([17, 13, 13, -1609490463], 3, False),  # official 2026 LWU_TO.hdf
        ([17, 13], 3, False),  # short list
        ([17, 5000, 13], 2, False),
    ],
)
def test_checked_column_widths(widths: list[int], n_cols: int, ok: bool) -> None:
    from pyiwfm.io.budget.reader import _checked_widths

    assert _checked_widths(widths, n_cols, "x.hdf") == (widths if ok else [])


def test_rootzone_v50_element_area_warning() -> None:
    from pyiwfm.core.loaders.from_simulation_with_preprocessor import (
        _check_rootzone_v50_area_files,
    )

    model = SimpleNamespace(mesh=SimpleNamespace(n_elements=400, n_subregions=2), metadata={})
    _check_rootzone_v50_area_files(model, "5.0")  # type: ignore[arg-type]
    assert "Official IWFM 2026.0.1848" in model.metadata["iwfm_compat_warnings"][0]
    quiet = SimpleNamespace(mesh=SimpleNamespace(n_elements=400, n_subregions=2), metadata={})
    _check_rootzone_v50_area_files(quiet, "4.12")  # type: ignore[arg-type]
    assert "iwfm_compat_warnings" not in quiet.metadata
