"""IWFM 2026.0.1848 Simulation main file changes.

* File-name block of 11, 12 or 13 lines (slot 13 = transport main file).
* RESTART accepts 0, 1, 2 (2 = start at BDT using the restart binary file).
* KOPTDV accepts 110/111 (hold short diversions, integrated-water-flow-model
  fork) and rejects 100/101.
"""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path

import pytest

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.simulation.reader import (
    VALID_RESTART_FLAGS,
    VALID_SUPPLY_ADJUST_OPTIONS,
    IWFMSimulationReader,
    SimulationConfig,
    SimulationReader,
    validate_restart_flag,
    validate_supply_adjust_option,
)
from pyiwfm.io.simulation.writer import SimulationMainConfig, SimulationMainWriter

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "iwfm2026"

_FILES_11 = "\n".join(
    f"     File{i}.dat                         / {i}: SLOT {i}" for i in range(1, 12)
)


def _main_file(file_block: str, restart: str = "0", koptdv: str = "11") -> str:
    return f"""C IWFM simulation main file
                         Title 1
                         Title 2
                         Title 3
C*****************************************************
C    FILE NAME                                      DESCRIPTION
C-----------------------------------------------------
{file_block}
C*****************************************************
C  Simulation period
C-----------------------------------------------------
        09/30/1990_24:00        / BDT
        {restart}                       / RESTART
        1MON                    / UNITT
        09/30/2000_24:00        / EDT
C  Options
    0                           / ISTRT
    0                           / KDEB
    500000                      / CACHE
C  Solver
    2                           / MSOLVE
    1.0                         / RELAX
    50                          / MXITER
    50                          / MXITERSP
    0.0001                      / STOPC
    0.001                       / STOPCVL
    0.001                       / STOPCSP
C  Supply adjustment
    {koptdv}                          / KOPTDV
"""


def _read(tmp_path: Path, text: str) -> SimulationConfig:
    path = tmp_path / "Simulation_MAIN.IN"
    path.write_text(text)
    return IWFMSimulationReader().read(path)


class TestFileNameBlock:
    def test_11_slots(self, tmp_path: Path) -> None:
        config = _read(tmp_path, _main_file(_FILES_11))
        assert config.et_file is not None and config.et_file.name == "File11.dat"
        assert config.kc_file is None
        assert config.transport_file is None
        assert config.start_date == datetime(1990, 10, 1)
        assert config.restart_flag == 0

    def test_12_slots_with_kc(self, tmp_path: Path) -> None:
        block = _FILES_11 + "\n     KC.dat                          /12: KC"
        config = _read(tmp_path, _main_file(block))
        assert config.kc_file is not None and config.kc_file.name == "KC.dat"
        assert config.transport_file is None
        assert config.start_date == datetime(1990, 10, 1)

    def test_13_slots_blank_12_and_13(self, tmp_path: Path) -> None:
        """2026 sample layout: slots 12 and 13 present but empty."""
        block = (
            _FILES_11
            + "\n                                    /12: CROP_HABITAT COEFFICIENT"
            + "\n                                    /13: TRANSPORT COMPONENT MAIN FILE"
        )
        config = _read(tmp_path, _main_file(block))
        assert config.kc_file is None
        assert config.transport_file is None
        assert config.start_date == datetime(1990, 10, 1)
        assert config.end_date == datetime(2000, 10, 1)
        assert config.restart_flag == 0
        assert config.supply_adjust_option == 11

    def test_13_slots_with_transport(self, tmp_path: Path) -> None:
        block = (
            _FILES_11
            + "\n                                    /12: CROP_HABITAT COEFFICIENT"
            + "\n     Transport\\TransportMain.dat     /13: TRANSPORT COMPONENT MAIN FILE"
        )
        config = _read(tmp_path, _main_file(block))
        assert config.kc_file is None
        assert config.transport_file is not None
        assert config.transport_file.name == "TransportMain.dat"
        assert config.transport_file.parent.name == "Transport"

    def test_bare_file_bdt_follows_slot_11(self) -> None:
        """No comment separator: a date line ends the block and is BDT."""
        text = "\n".join(f"File{i}.dat" for i in range(1, 12)) + "\n01/01/2020_24:00\n0\n"
        config = SimulationConfig()
        f = io.StringIO(text)
        assert IWFMSimulationReader()._read_input_files(f, config, Path("."))
        assert config.start_date == datetime(2020, 1, 2)
        assert config.kc_file is None
        assert f.readline().strip() == "0"

    def test_block_ends_at_comment_without_consuming_it(self) -> None:
        text = "\n".join(f"File{i}.dat" for i in range(1, 12)) + "\nC comment\nBDT\n"
        f = io.StringIO(text)
        assert not IWFMSimulationReader()._read_input_files(f, SimulationConfig(), Path("."))
        assert f.readline().startswith("C comment")


class TestSampleModelFixtures:
    """Files copied unchanged from the IWFM 2026.0.1848 sample model."""

    def test_sample_simulation_main(self) -> None:
        config = IWFMSimulationReader().read(FIXTURES / "Simulation_MAIN.IN")
        assert config.groundwater_file is not None
        assert config.groundwater_file.name == "GW_MAIN.dat"
        assert config.kc_file is None
        assert config.transport_file is None
        assert config.start_date == datetime(1990, 10, 1)
        assert config.end_date == datetime(2020, 10, 1)
        assert config.supply_adjust_option == 11

    def test_sample_transport_case1(self) -> None:
        config = IWFMSimulationReader().read(FIXTURES / "Simulation_MAIN_Transport_Case1.IN")
        assert config.transport_file is not None
        assert config.transport_file.name == "TransportMain.dat"
        assert config.start_date == datetime(1990, 10, 1)


class TestRestartFlag:
    @pytest.mark.parametrize("value", sorted(VALID_RESTART_FLAGS))
    def test_valid(self, tmp_path: Path, value: int) -> None:
        config = _read(tmp_path, _main_file(_FILES_11, restart=str(value)))
        assert config.restart_flag == value

    @pytest.mark.parametrize("value", [-1, 3, 10])
    def test_invalid(self, tmp_path: Path, value: int) -> None:
        with pytest.raises(FileFormatError, match="RESTART"):
            _read(tmp_path, _main_file(_FILES_11, restart=str(value)))

    def test_validate_helper(self) -> None:
        assert validate_restart_flag(2) == 2
        with pytest.raises(FileFormatError):
            validate_restart_flag(5)

    def test_keyword_reader_keeps_restart_and_istrt_apart(self, tmp_path: Path) -> None:
        path = tmp_path / "sim.in"
        path.write_text("2                    / RESTART\n1                    / ISTRT\n")
        config = SimulationReader().read(path)
        assert config.restart_flag == 2
        assert config.restart_output_flag == 1

    def test_keyword_reader_reports_line_of_invalid_restart(self, tmp_path: Path) -> None:
        path = tmp_path / "sim.in"
        path.write_text("C header\n7                    / RESTART\n")
        with pytest.raises(FileFormatError) as excinfo:
            SimulationReader().read(path)
        assert excinfo.value.line_number == 2


class TestSupplyAdjustOption:
    @pytest.mark.parametrize("value", sorted(VALID_SUPPLY_ADJUST_OPTIONS))
    def test_valid(self, tmp_path: Path, value: int) -> None:
        config = _read(tmp_path, _main_file(_FILES_11, koptdv=f"{value:02d}"))
        assert config.supply_adjust_option == value

    @pytest.mark.parametrize("value", [100, 101])
    def test_hold_without_pumping_adjustment(self, value: int) -> None:
        with pytest.raises(FileFormatError, match="use 110 or 111"):
            validate_supply_adjust_option(value)

    @pytest.mark.parametrize("value", [2, 12, 20, 112])
    def test_invalid(self, tmp_path: Path, value: int) -> None:
        with pytest.raises(FileFormatError, match="KOPTDV"):
            _read(tmp_path, _main_file(_FILES_11, koptdv=str(value)))


class TestWriter:
    def _write(self, tmp_path: Path, **kwargs: object) -> Path:
        config = SimulationMainConfig(output_dir=tmp_path, **kwargs)  # type: ignore[arg-type]
        return SimulationMainWriter(model=None, config=config).write_main()  # type: ignore[arg-type]

    def test_no_optional_slots(self, tmp_path: Path) -> None:
        text = self._write(tmp_path).read_text()
        assert "/12:" not in text
        assert "/13:" not in text
        config = IWFMSimulationReader().read(tmp_path / "Simulation_MAIN.IN")
        assert config.kc_file is None and config.transport_file is None

    def test_kc_only(self, tmp_path: Path) -> None:
        text = self._write(tmp_path, kc_file="KC.dat").read_text()
        assert "/12:" in text and "/13:" not in text
        config = IWFMSimulationReader().read(tmp_path / "Simulation_MAIN.IN")
        assert config.kc_file is not None and config.kc_file.name == "KC.dat"

    def test_transport_roundtrip(self, tmp_path: Path) -> None:
        self._write(
            tmp_path,
            transport_file="Transport\\TransportMain.dat",
            restart=2,
            istrt=1,
            supply_adjust_option=111,
        )
        config = IWFMSimulationReader().read(tmp_path / "Simulation_MAIN.IN")
        assert config.kc_file is None
        assert config.transport_file is not None
        assert config.transport_file.name == "TransportMain.dat"
        assert config.restart_flag == 2
        assert config.restart_output_flag == 1
        assert config.supply_adjust_option == 111

    def test_rejects_invalid_restart(self, tmp_path: Path) -> None:
        with pytest.raises(FileFormatError):
            self._write(tmp_path, restart=3)

    def test_rejects_invalid_koptdv(self, tmp_path: Path) -> None:
        with pytest.raises(FileFormatError):
            self._write(tmp_path, supply_adjust_option=100)


class TestCompleteModelWriterPassThrough:
    """RESTART/ISTRT/KC/transport survive CompleteModelWriter._write_simulation_main."""

    def test_restart_kc_and_transport(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from pyiwfm.io.config import ModelWriteConfig
        from pyiwfm.io.model_writer import CompleteModelWriter, ModelWriteResult

        model = MagicMock()
        model.lakes = None
        model.supply_adjustment = None
        model.transport = None  # referenced but not readable
        model.source_files = {
            "kc_ts": tmp_path / "src" / "KC.dat",
            "transport_main": tmp_path / "src" / "TransportMain.dat",
        }
        model.metadata = {
            "restart_flag": 2,
            "restart_output_flag": 1,
            "supply_adjust_option": 110,
        }
        writer = CompleteModelWriter(model, ModelWriteConfig(output_dir=tmp_path / "out"))
        result = ModelWriteResult()
        sim_path = writer._write_simulation_main(result)

        config = IWFMSimulationReader().read(sim_path)
        assert config.restart_flag == 2
        assert config.restart_output_flag == 1
        assert config.supply_adjust_option == 110
        assert config.kc_file is not None and config.kc_file.name == "CropHabitatCoef.dat"
        assert config.transport_file is None
        assert any("Transport component" in w for w in result.warnings)

    def test_transport_component_written(self, tmp_path: Path) -> None:
        from unittest.mock import MagicMock

        from pyiwfm.io.config import ModelWriteConfig
        from pyiwfm.io.model_writer import CompleteModelWriter, ModelWriteResult
        from pyiwfm.io.transport import read_transport

        model = MagicMock()
        model.lakes = None
        model.supply_adjustment = None
        model.transport = read_transport(
            FIXTURES / "Transport/Case2/TransportMain.dat", FIXTURES, list(range(1, 442)), 2
        )
        model.source_files = {"simulation_main": FIXTURES / "Simulation_MAIN.IN"}
        model.metadata = {}
        writer = CompleteModelWriter(model, ModelWriteConfig(output_dir=tmp_path / "out"))
        result = ModelWriteResult()
        sim_path = writer._write_simulation_main(result)

        config = IWFMSimulationReader().read(sim_path)
        assert config.transport_file is not None
        main = sim_path.parent / str(config.transport_file).replace("\\", "/")
        assert main.exists()
        assert "transport_lagrangian" in result.files
        again = read_transport(main, sim_path.parent, list(range(1, 442)), 2)
        assert again.solute is not None and again.solute.lagrangian is not None
        assert len(again.solute.lagrangian.sources) == 20
