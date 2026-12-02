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
        iwfm_executables,  # noqa: ANN001
        tmp_path: Path,
    ) -> None:
        """Full-length (30-year) PreProcessor + Simulation run of the sample.

        Copies the sample to tmp_path, runs both programs through
        ``IWFMRunner`` (which also checks the messages file for fatal
        errors) and checks every budget against IWFM's own discrepancy.
        """
        from tests.integration.iwfm_run_helpers import check_budgets_close, runner_for

        model_copy = tmp_path / "samplemodel"
        shutil.copytree(
            sample_model_path, model_copy, ignore=shutil.ignore_patterns("Results", "Bin")
        )
        (model_copy / "Results").mkdir(exist_ok=True)

        runner = runner_for(iwfm_executables)
        pp = runner.run_preprocessor(model_copy / "Preprocessor" / "PreProcessor_MAIN.IN")
        assert pp.success, pp.errors[:5]
        sim = runner.run_simulation(
            model_copy / "Simulation" / sample_simulation_main.name, timeout=1200
        )
        assert sim.success, sim.errors[:5]

        check_budgets_close(model_copy / "Results")
