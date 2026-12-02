"""Integration tests for Simulation execution.

Tests run the Simulation executable on model files.
Marked with @pytest.mark.slow for conditional execution.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.integration, pytest.mark.slow]


class TestSimulationRun:
    """Tests that run the Simulation executable."""

    def test_simulation_about_flag(self, simulation_exe: Path) -> None:
        """Test running Simulation with -about flag."""
        result = subprocess.run(
            [str(simulation_exe), "-about"],
            capture_output=True,
            text=True,
            timeout=30,
            cwd=str(simulation_exe.parent),
        )
        assert result.stdout or result.stderr

    def test_simulation_runs_on_sample_model(
        self,
        sample_model_path: Path,
        sample_simulation_main: Path,
        simulation_exe: Path,
        tmp_path: Path,
    ) -> None:
        """Test running Simulation on a copy of the sample model.

        Copies sample model to tmp_path to avoid modifying originals.
        """
        # Copy sample model
        model_copy = tmp_path / "samplemodel"
        shutil.copytree(sample_model_path, model_copy)

        # Find simulation input file
        sim_dir = model_copy / "Simulation"
        if not sim_dir.exists():
            pytest.skip("Simulation directory not found in sample model")

        # Look for simulation input file
        sim_main = sim_dir / sample_simulation_main.name
        if not sim_main.exists():
            pytest.skip("No Simulation input files found")
        sim_inputs = [sim_main]

        # Run simulation
        result = subprocess.run(
            [str(simulation_exe)],
            capture_output=True,
            text=True,
            timeout=600,
            cwd=str(sim_dir),
            input=str(sim_inputs[0].name) + "\n",
        )

        # Check output exists
        log_file = sim_dir / "SimulationMessages.out"
        assert log_file.exists() or result.returncode == 0

        _check_budgets_close(model_copy / "Results")


def _check_budgets_close(results_dir: Path) -> None:
    """IWFM's own budgets must balance under pyiwfm's checker.

    Uses the (+)/(-)/(=) markers from the full column titles, so the
    computed discrepancy reproduces IWFM's Discrepancy column (including
    the root zone budget's several storage pairs).
    """
    pytest.importorskip("h5py")
    import numpy as np

    from pyiwfm.io.budget import BudgetReader
    from pyiwfm.io.budget.checks import check_budget_balance
    from pyiwfm.io.budget.water_balance import build_water_balance

    names = {
        "gw": "GW.hdf",
        "stream": "StrmBud.hdf",
        "rootzone": "RootZone.hdf",
        "lake": "LakeBud.hdf",
        "unsaturated": "UnsatZoneBud.hdf",
    }
    readers = {
        k: BudgetReader(results_dir / v) for k, v in names.items() if (results_dir / v).exists()
    }
    if not readers:
        return  # the run produced no budgets (checked by the caller's log assertion)

    for key, reader in readers.items():
        titles = reader.get_column_titles(0)
        assert titles is not None, f"{key}: full column titles not read"
        for li in range(reader.n_locations):
            report = check_budget_balance(reader, location_index=li)
            assert report.method == "titles", key
            _, values = reader.get_values(li)
            disc = [i for i, t in enumerate(titles) if t.lower().endswith("discrepancy (=)")]
            iwfm = values[:, disc].sum(axis=1)
            ours = np.array([r.discrepancy for r in report.records])
            scale = max(float(np.max(np.abs(values))), 1.0)
            assert np.max(np.abs(ours - iwfm)) <= 1e-9 * scale, f"{key} location {li}"

    wb = build_water_balance(readers)
    assert wb["links"], "water balance produced no flows"
    labels = " ".join(link["label"] for link in wb["links"])
    assert "Discrepancy" not in labels and "Storage" not in labels
