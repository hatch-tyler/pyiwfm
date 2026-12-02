"""IWFM 2026.0.1848 features checked by running the official executables.

Each test runs IWFM on files pyiwfm read or wrote and checks the outcome,
so a regression in a reader or writer that IWFM would notice fails here:

* budgets: pyiwfm's balance check reproduces IWFM's Discrepancy columns;
* root zone v4.13: the sample converted to v4.13 by pyiwfm's writers gives
  exactly the v4.12 results with neutral settings, and different results
  when initial abstraction / root-depth scaling change;
* transport: IWFM's outputs from pyiwfm-written transport files are
  byte-identical to those from DWR's files; the coupled case runs; the
  output readers parse every case;
* runner: a fatal input error is a failed run even though official IWFM
  exits with status 0.

All runs are cut to 2 years (see ``iwfm_run_helpers``).
"""

from __future__ import annotations

import filecmp
from pathlib import Path

import numpy as np
import pytest

from tests.integration.iwfm_run_helpers import (
    SHORT_END,
    budget_values,
    check_budgets_close,
    convert_rootzone_to_v413,
    copy_model,
    max_relative_difference,
    run_simulation,
    set_main_value,
    set_slot,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow]

N_STEPS = 24  # 09/30/1990 -> 09/30/1992, monthly
NODES = list(range(1, 442))


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------


class TestBudgetsFromIWFM:
    def test_balance_check_matches_iwfm_discrepancy(self, short_flow_run: Path) -> None:
        check_budgets_close(short_flow_run / "Results")

    def test_budget_files_have_all_steps(self, short_flow_run: Path) -> None:
        from pyiwfm.io.budget import BudgetReader

        for name in ("GW.hdf", "RootZone.hdf", "StrmBud.hdf"):
            r = BudgetReader(short_flow_run / "Results" / name)
            assert r.n_timesteps == N_STEPS, name
            # IWFM always writes "LocationData1%..." keys; types must be read
            assert r.header.location_data[0].column_types, name


# ---------------------------------------------------------------------------
# Root zone v4.13 written by pyiwfm
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def v412_budgets(short_flow_run: Path) -> dict:
    return budget_values(short_flow_run / "Results")


class TestRootZoneV413:
    def test_neutral_v413_reproduces_v412(
        self, short_sample: Path, v412_budgets: dict, iwfm_executables, tmp_path: Path
    ) -> None:  # noqa: ANN001
        model = copy_model(short_sample, tmp_path / "SampleModel")
        convert_rootzone_to_v413(model, ia=0.2, scaling=1.0)
        sim = run_simulation(model, "Simulation_Monthly_MAIN.IN", iwfm_executables)
        assert sim.success, f"IWFM rejected pyiwfm's v4.13 files: {sim.errors[:5]}"
        diffs = max_relative_difference(v412_budgets, budget_values(model / "Results"))
        assert all(d == 0.0 for d in diffs.values()), diffs

    def test_ia_and_scaling_change_results(
        self, short_sample: Path, v412_budgets: dict, iwfm_executables, tmp_path: Path
    ) -> None:  # noqa: ANN001
        model = copy_model(short_sample, tmp_path / "SampleModel")
        convert_rootzone_to_v413(model, ia=0.1, scaling=1.2)
        sim = run_simulation(model, "Simulation_Monthly_MAIN.IN", iwfm_executables)
        assert sim.success, sim.errors[:5]
        diffs = max_relative_difference(v412_budgets, budget_values(model / "Results"))
        assert diffs["rootzone"] > 1e-3, diffs

    def test_pyiwfm_reads_back_v413(self, short_sample: Path, tmp_path: Path) -> None:
        from pyiwfm.core.model import IWFMModel
        from pyiwfm.io.rootzone.v4x import effective_urban_initial_abstraction

        model_dir = copy_model(short_sample, tmp_path / "SampleModel")
        convert_rootzone_to_v413(model_dir, ia=0.15, scaling=1.1)
        m = IWFMModel.from_simulation_with_preprocessor(
            simulation_file=model_dir / "Simulation" / "Simulation_Monthly_MAIN.IN",
            preprocessor_file=model_dir / "Preprocessor" / "PreProcessor_MAIN.IN",
        )
        assert m.metadata["rootzone_version"].strip() == "4.13"
        rz = m.rootzone
        assert rz.ponded_config.crop_codes[0] == "RICE_FL"
        assert rz.nonponded_config.initial_abstraction[0].values[0] == pytest.approx(0.15)
        assert rz.nonponded_config.root_depth_scaling[0].values[0] == pytest.approx(1.1)
        assert set(effective_urban_initial_abstraction(rz.urban_config).values()) == {0.15}
        assert rz.native_riparian_config.n_native == 1


# ---------------------------------------------------------------------------
# Transport
# ---------------------------------------------------------------------------


def _pyiwfm_transport_case(model: Path, case: int) -> tuple[str, Path]:
    """Write case *case* with pyiwfm into Transport/Py<case>; returns (main name, output)."""
    from pyiwfm.io.transport import read_transport, write_transport

    sim = model / "Simulation"
    cfg = read_transport(sim / f"Transport/Case{case}/TransportMain.dat", sim, NODES, 2)
    assert cfg.warnings == []
    if cfg.particle_tracking is not None:
        out = model / "Results" / f"Py{case}_PT.out"
        cfg.particle_tracking.output_file = out
    else:
        assert cfg.solute is not None and cfg.solute.lagrangian is not None
        out = model / "Results" / f"Py{case}_Solute.out"
        cfg.solute.lagrangian.output_file = out
    write_transport(cfg, sim / f"Transport/Py{case}", sim, source_working_dir=sim)
    main = sim / f"Simulation_Py{case}.IN"
    main.write_text(
        (sim / f"Simulation_MAIN_Transport_Case{case}.IN").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    set_slot(main, 13, f"Transport\\Py{case}\\TransportMain.dat")
    return main.name, out


@pytest.mark.parametrize(
    ("case", "dwr_output"),
    [(1, "BackwardParticleTrackingPathLine.out"), (2, "SoluteTranspResults.out")],
)
def test_transport_outputs_identical_from_pyiwfm_files(
    short_flow_run: Path, iwfm_executables, tmp_path: Path, case: int, dwr_output: str
) -> None:  # noqa: ANN001
    """IWFM run on pyiwfm-written transport files == IWFM run on DWR's files."""
    model = copy_model(short_flow_run, tmp_path / "SampleModel")
    dwr = run_simulation(model, f"Simulation_MAIN_Transport_Case{case}.IN", iwfm_executables)
    assert dwr.success, dwr.errors[:5]
    main, py_out = _pyiwfm_transport_case(model, case)
    py = run_simulation(model, main, iwfm_executables)
    assert py.success, f"IWFM rejected pyiwfm's transport files: {py.errors[:5]}"
    assert filecmp.cmp(model / "Results" / dwr_output, py_out, shallow=False)


def test_transport_outputs_parse(short_flow_run: Path, iwfm_executables, tmp_path: Path) -> None:  # noqa: ANN001
    from pyiwfm.io.transport import (
        lagrangian_grid,
        read_concentrations,
        read_particle_paths,
        read_tecplot_velocities,
        read_transport,
    )

    model = copy_model(short_flow_run, tmp_path / "SampleModel")
    hdr, titles, vel = read_tecplot_velocities(model / "Results" / "TecPlotGWVelocities.out")
    assert (hdr.n_nodes, hdr.n_layers) == (441, 2)
    assert len(titles) == N_STEPS and vel.shape == (N_STEPS, 2, 3, 441)

    for case in (1, 2):
        assert run_simulation(
            model, f"Simulation_MAIN_Transport_Case{case}.IN", iwfm_executables
        ).success
    paths = read_particle_paths(model / "Results" / "BackwardParticleTrackingPathLine.out")
    assert paths["particle_id"].nunique() == 40  # one release of the 40 sources
    assert paths["time"].iloc[-1] == SHORT_END

    conc = read_concentrations(model / "Results" / "SoluteTranspResults.out")
    sim = model / "Simulation"
    cfg = read_transport(sim / "Transport/Case2/TransportMain.dat", sim, NODES, 2)
    assert cfg.solute is not None and cfg.solute.lagrangian is not None
    grid = lagrangian_grid(cfg.solute.lagrangian)
    assert (conc.nx, conc.ny, conc.n_layers) == (grid.nx, grid.ny, 2)
    assert conc.times == ["09/30/1991_24:00", SHORT_END]  # NTSKIP = 12
    assert np.nanmax(conc.values) > 0.0  # the plume exists
    np.testing.assert_allclose(np.unique(conc.x), np.sort(grid.x))


def test_coupled_transport_case3_runs(short_sample: Path, iwfm_executables, tmp_path: Path) -> None:  # noqa: ANN001
    """Case 3: solute transport and forward particle tracking coupled with flow."""
    from pyiwfm.core.model import IWFMModel
    from pyiwfm.io.transport import read_concentrations, read_particle_paths

    model = copy_model(short_sample, tmp_path / "SampleModel")
    sim = run_simulation(model, "Simulation_MAIN_Transport_Case3.IN", iwfm_executables)
    assert sim.success, sim.errors[:5]
    paths = read_particle_paths(model / "Results" / "ForwardParticleTrackingPathLine.out")
    assert len(paths) > 0
    conc = read_concentrations(model / "Results" / "SoluteTranspResults.out")
    assert len(conc.times) == 2
    # The full model (flow + transport) loads with pyiwfm
    m = IWFMModel.from_simulation_with_preprocessor(
        simulation_file=model / "Simulation" / "Simulation_MAIN_Transport_Case3.IN",
        preprocessor_file=model / "Preprocessor" / "PreProcessor_MAIN.IN",
    )
    assert m.transport is not None and m.transport.common.is_coupled


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def test_fatal_error_is_a_failed_run(short_sample: Path, iwfm_executables, tmp_path: Path) -> None:  # noqa: ANN001
    """IWFM stops on RESTART = 7; the run must not count as a success."""
    model = copy_model(short_sample, tmp_path / "SampleModel")
    set_main_value(model / "Simulation" / "Simulation_Monthly_MAIN.IN", "RESTART", "7")
    result = run_simulation(model, "Simulation_Monthly_MAIN.IN", iwfm_executables)
    assert not result.success
    assert result.errors, "the fatal message should be reported"
