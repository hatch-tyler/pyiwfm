"""Models built in Python and written by pyiwfm must be readable by IWFM.

Each check here was a failure found by running the official IWFM 2026
executables on such a model (``tests/integration/test_benchmarks.py``):

* the Simulation main file referenced stream, root zone, precipitation, ET
  and irrigation-fraction files that were never written;
* the ``Results/`` folder was not created (IWFM does not create folders);
* output names were written with ``/``, where official IWFM ends the value;
* the GW main file used a layout IWFM (and pyiwfm's reader) misread: six
  factor lines instead of one, parameter columns in the wrong order, the
  aquitard Kv fixed at 0.1, all layers on one line, ``DAY`` for ``1DAY``;
* the specified-flow BC file had no time unit; BC files wrote only the
  first node of each boundary condition, rounded to 0.1;
* the BC main file had no ``BHYDOUTFL`` line and named a time-series
  file that was never written.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.components.groundwater import AppGW, AquiferParameters, BoundaryCondition
from pyiwfm.core.model import IWFMModel
from pyiwfm.io.budget._utils import epoch_seconds
from pyiwfm.io.groundwater.boundary import GWBoundaryReader
from pyiwfm.io.groundwater.main_reader import GWMainFileReader
from pyiwfm.io.model_writer import write_model
from pyiwfm.sample_models import create_sample_mesh, create_sample_stratigraphy

N_LAYERS = 2


def _gw_only_model() -> IWFMModel:
    mesh = create_sample_mesh(nx=4, ny=4, dx=100.0, dy=100.0, n_subregions=1)
    strat = create_sample_stratigraphy(
        mesh, n_layers=N_LAYERS, surface_base=100.0, surface_slope=(0.0, 0.0)
    )
    n = mesh.n_nodes
    layer = np.arange(1, N_LAYERS + 1, dtype=float)
    node = np.arange(1, n + 1, dtype=float)[:, None]
    gw = AppGW(n_nodes=n, n_layers=N_LAYERS, n_elements=mesh.n_elements)
    # Distinct values per parameter, node and layer, so a column swap shows
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=N_LAYERS,
        kh=10.0 * layer + node,
        specific_storage=1e-5 * layer + 1e-7 * node,
        specific_yield=0.1 + 0.01 * layer + 0.0001 * node,
        aquitard_kv=0.02 * layer + 0.001 * node,
        kv=1.0 * layer + 0.01 * node,
    )
    gw.heads = np.full((n, N_LAYERS), 90.0)
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1, bc_type="specified_head", nodes=[1, 5, 9], values=[95.125, 95.25, 95.5], layer=1
        ),
        BoundaryCondition(id=2, bc_type="specified_flow", nodes=[16], values=[-1234.5], layer=2),
    ]
    return IWFMModel(
        name="python-built",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": "2000-01-01T00:00:00",
            "end_date": "2000-01-03T00:00:00",
            "time_step_length": 1,
            "time_step_unit": "DAY",
        },
    )


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[IWFMModel, Path]:
    model = _gw_only_model()
    out = tmp_path_factory.mktemp("python_built")
    result = write_model(model, out)
    assert not result.errors, result.errors
    assert not result.warnings, result.warnings
    return model, out


def _data_value(line: str) -> str:
    return line.split(" /", 1)[0].strip()


def test_simulation_main_omits_files_not_written(written: tuple[IWFMModel, Path]) -> None:
    _model, out = written
    sim = (out / "Simulation" / "Simulation_MAIN.IN").read_text()
    for slot in ("3:", "5:", "8:", "10:", "11:"):
        line = next(ln for ln in sim.splitlines() if re.search(rf"/\s*{slot}", ln))
        assert _data_value(line) == "", line
    assert (out / "Results").is_dir()


def test_no_forward_slash_in_written_values(written: tuple[IWFMModel, Path]) -> None:
    """Official IWFM ends a value at the first '/', so a path must not hold one."""
    _model, out = written
    bad = []
    for f in out.rglob("*"):
        if f.suffix.lower() not in {".dat", ".in"}:
            continue
        for ln in f.read_text().splitlines():
            if ln[:1] in "Cc*" or " /" not in ln:
                continue
            value = _data_value(ln)
            if "/" in value and not re.fullmatch(r"\d\d/\d\d/\d{4}_\d\d:\d\d", value):
                bad.append(f"{f.name}: {ln.strip()}")
    assert not bad, bad


def test_gw_main_parameters_read_back(written: tuple[IWFMModel, Path]) -> None:
    model, out = written
    gw_main = out / "Simulation" / "GW" / "GW_MAIN.dat"
    text = gw_main.read_text()
    assert "\n  1.0      1.0      1.0      1.0      1.0      1.0\n" in text
    assert re.search(r"^\s*1DAY\s+/ TUNITKH", text, re.M)

    cfg = GWMainFileReader().read(gw_main)
    back = cfg.aquifer_params
    assert back is not None
    src = model.groundwater.aquifer_params
    for name in ("kh", "specific_storage", "specific_yield", "aquitard_kv", "kv"):
        np.testing.assert_allclose(getattr(back, name), getattr(src, name), rtol=1e-7)
    np.testing.assert_allclose(cfg.initial_heads, model.groundwater.heads)


def test_boundary_conditions_read_back(written: tuple[IWFMModel, Path]) -> None:
    _model, out = written
    gw_dir = out / "Simulation" / "GW"
    bc_main = (gw_dir / "BC_MAIN.dat").read_text()
    assert "/ BHYDOUTFL" in bc_main
    ts_line = next(ln for ln in bc_main.splitlines() if "/ TSBCDATAFL" in ln)
    assert _data_value(ts_line) == ""
    assert re.search(r"^\s*1DAY\s+/ TUNIT", (gw_dir / "SpecFlowBC.dat").read_text(), re.M)

    bc = GWBoundaryReader().read(gw_dir / "BC_MAIN.dat", base_dir=out / "Simulation")
    heads = [(b.node_id, b.layer, b.head_value) for b in bc.specified_head_bcs]
    assert heads == [(1, 1, 95.125), (5, 1, 95.25), (9, 1, 95.5)]
    flows = [(b.node_id, b.layer, b.base_flow) for b in bc.specified_flow_bcs]
    assert flows == [(16, 2, -1234.5)]


def test_budget_epoch_seconds_are_utc() -> None:
    """Budget times convert back with pd.to_datetime(unit='s'), i.e. as UTC."""
    assert epoch_seconds(datetime(2000, 1, 1)) == 946684800.0
    assert epoch_seconds(datetime(2000, 1, 1, 1)) == 946688400.0
