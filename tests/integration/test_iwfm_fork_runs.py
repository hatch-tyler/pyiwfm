"""IWFM fork (2026.0.1848.rev) features, checked by running the fork's executables.

Opt-in: set ``IWFM_FORK_BIN`` (folder with the fork's PreProcessor and
Simulation) and ``IWFM_FORK_SAMPLE_DIR`` (the sample model with DSS-7 time
series; the fork does not read the official sample's DSS-6 file).

* PUMPDIST: pyiwfm writes the option into the pumping main file; the heads
  the fork records are read back by pyiwfm and replayed with PUMPDIST = 2.
* KOPTDV 110/111 (hold short diversions) and the fork's messages.
* Exit status 1 after a fatal error.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.integration.iwfm_run_helpers import (
    budget_values,
    copy_model,
    max_relative_difference,
    run_simulation,
    set_main_value,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

MAIN = "Simulation_Monthly_MAIN.IN"
N_STEPS = 24


def _pump_main(model: Path) -> Path:
    sim = model / "Simulation"
    text = (sim / "GW" / "GW_MAIN.dat").read_text(encoding="utf-8")
    m = re.search(r"^\s*(\S+)\s+/\s*PUMPFL", text, re.M)
    assert m, "PUMPFL not found in GW_MAIN.dat"
    return sim / m.group(1).replace("\\", "/")


def _set_pump_dist(model: Path, option: int, heads_file: Path) -> None:
    from pyiwfm.io.groundwater.pumping import PumpingReader
    from pyiwfm.io.groundwater.pumping_writer import write_pumping_main

    path = _pump_main(model)
    cfg = PumpingReader().read(path, base_dir=model / "Simulation")
    cfg.pump_dist_option = option
    cfg.pump_dist_file = heads_file
    write_pumping_main(cfg, path, base_dir=model / "Simulation")
    again = PumpingReader().read(path, base_dir=model / "Simulation")
    assert again.pump_dist_option == option


@pytest.fixture(scope="module")
def recorded_run(fork_short_sample: Path, fork_executables, tmp_path_factory) -> Path:  # noqa: ANN001
    """Fork run with PUMPDIST = 0 recording the heads of each step's last split."""
    model = copy_model(fork_short_sample, tmp_path_factory.mktemp("pd_record") / "SampleModel")
    _set_pump_dist(model, 0, model / "Results" / "PumpDistHeads.bin")
    sim = run_simulation(model, MAIN, fork_executables)
    assert sim.success, sim.errors[:5]
    return model


def test_recorded_pump_dist_heads_read(recorded_run: Path) -> None:
    from pyiwfm.io.groundwater.pump_dist import read_pump_dist_heads, write_pump_dist_heads

    path = recorded_run / "Results" / "PumpDistHeads.bin"
    heads = read_pump_dist_heads(path)
    assert (heads.n_nodes, heads.n_layers) == (441, 2)
    assert [r.step for r in heads.records] == list(range(1, N_STEPS + 1))
    assert heads.records[0].time_stamp == "10/31/1990_24:00"
    # pyiwfm's writer reproduces the fork's file byte for byte
    copy = write_pump_dist_heads(heads, path.with_name("rewritten.bin"))
    assert copy.read_bytes() == path.read_bytes()


def test_replay_recorded_heads(
    recorded_run: Path, fork_short_sample: Path, fork_executables, tmp_path: Path
) -> None:  # noqa: ANN001
    """PUMPDIST = 2 with the recorded heads reproduces the recording run."""
    model = copy_model(fork_short_sample, tmp_path / "SampleModel")
    heads = model / "Results" / "Recorded.bin"
    heads.write_bytes((recorded_run / "Results" / "PumpDistHeads.bin").read_bytes())
    _set_pump_dist(model, 2, heads)
    sim = run_simulation(model, MAIN, fork_executables)
    assert sim.success, sim.errors[:5]
    diffs = max_relative_difference(
        budget_values(recorded_run / "Results"), budget_values(model / "Results")
    )
    assert diffs["gw"] < 1e-3, diffs


def test_hold_diversions(fork_short_sample: Path, fork_executables, tmp_path: Path) -> None:  # noqa: ANN001
    from pyiwfm.io.simulation.messages import SimulationMessagesReader
    from pyiwfm.io.simulation.reader import IWFMSimulationReader

    model = copy_model(fork_short_sample, tmp_path / "SampleModel")
    main = model / "Simulation" / MAIN
    set_main_value(main, "KOPTDV", "111")
    assert IWFMSimulationReader().read(main).supply_adjust_option == 111
    sim = run_simulation(model, MAIN, fork_executables)
    assert sim.success, sim.errors[:5]
    msgs = SimulationMessagesReader(model / "Simulation" / "SimulationMessages.out").read()
    assert msgs.diversions_held


def test_fatal_error_exit_status(fork_short_sample: Path, fork_executables, tmp_path: Path) -> None:  # noqa: ANN001
    """The fork exits with status 1 after a fatal error (official IWFM: 0)."""
    model = copy_model(fork_short_sample, tmp_path / "SampleModel")
    set_main_value(model / "Simulation" / MAIN, "KOPTDV", "101")  # needs 110/111
    result = run_simulation(model, MAIN, fork_executables)
    assert result.return_code == 1
    assert not result.success
    assert any("110 or 111" in e for e in result.errors), result.errors[:5]
