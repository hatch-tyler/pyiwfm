"""Verification benchmarks: IWFM results against analytical solutions.

Each benchmark model is built with pyiwfm's API (not read from files),
written with pyiwfm's writers, run with the official IWFM executables, and
read back with pyiwfm's output readers. The comparison with the analytical
solution checks all three, and IWFM itself.

* Theis (1935): constant-rate pumping from a confined aquifer.
* Hantush & Jacob (1955): the same, from a leaky confined aquifer under an
  aquitard fed by a source bed at constant head.
* Neuman & Witherspoon (1969) / Hantush (1967): two confined aquifers
  coupled through an aquitard (no storage, as in IWFM), one pumped; both
  draw down.
* Hantush (1967): the head mound under uniform recharge over a rectangle
  (element pumping with a negative rate, shared out by element area).
* Ferris (1951): a sinusoidal boundary head (tide, river stage) damps and
  lags into a confined aquifer (time-series specified head, storage).
* Hall & Moench (1972): a step rise in stream stage spreads into the
  aquifer through the streambed's conductance.
* Bear & Jacob (1965): particle travel time to a well in steady radial flow
  (IWFM particle tracking).
* Thiem (1906): steady radial flow to a well, edges at the Thiem head.
* Dupuit-Forchheimer: steady unconfined flow between two heads, with and
  without recharge.
* Image wells: a well near a no-flow edge or a fixed-head line (Theis
  superposition).
* Theis recovery (Cooper & Jacob 1946): residual drawdown after the well
  stops (time-series specified flow).
* Hooghoudt / Donnan: the water table between parallel tile drains under
  recharge, with drain conductance.
* Glover & Balmer (1954): stream depletion with a fully connected stream.
* Cooper & Rorabaugh (1963): bank storage from a flood wave in the stream.
* Manning channel (stream v5.0): normal depth, and the storage taken up by
  a step in inflow (kinematic-wave travel time).
* Javandel & Tsang (1986): the capture zone of a well in uniform flow
  (IWFM particle tracking).
* Hunt (1999): stream depletion by a well near a stream connected to the
  aquifer through a streambed of finite conductance.
* Ogata & Banks (1961) / continuous injection: 1-D advection-dispersion of a
  solute with IWFM's Lagrangian transport.
* Helm (1975): a delay interbed under a declining (inelastic) and an
  oscillating (elastic) aquifer head.
* Leake & Prudic (1991) IBS1: no-delay interbeds through decline, recovery
  and decline past the preconsolidation head.
* Wilson & Miller (1978) / Wexler (1992): the 2-D plume from a continuous
  point source in uniform flow (longitudinal and transverse dispersion).
* SCS curve number with the HELP soil-moisture modification: runoff of a
  storm from native vegetation (root zone built in Python).
* FAO-56 (Allen et al. 1998): soil water depletion under ET with IWFM's
  stress coefficient (p = 0.5).
* Kinematic wave in the unsaturated zone: a step in percolation through
  100 ft of vadose zone (storage, front arrival).
* Terzaghi (1925): consolidation of a doubly drained delay interbed (IWFM
  subsidence v5.0) after a step drop of the aquifer head.
* Lakes (both versions): a lake and the aquifer below exchanging water
  through the bed (two linear reservoirs; exact per implicit step, and the
  exponential as the step shrinks); a perched lake draining to its bed;
  rain, evaporation and drying; spilling above the maximum elevation
  (v4.0); a linear outflow rating (v5.0, a linear reservoir).
* Confined-unconfined storage: the head under uniform pumping falls at
  w / (Ss b) above the layer top and w / Sy below it.
* Method of manufactured solutions: the steady head error falls fourfold
  each time the mesh spacing halves (second order).
* Campbell gravity drainage of the root zone (closed form, and IWFM's
  implicit steps).
* Linear-reservoir recession of a small watershed's aquifer (baseflow).
"""

from __future__ import annotations

import dataclasses
import math
import os
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.io.budget.reader import BudgetReader
from pyiwfm.io.hydrograph_reader import IWFMHydrographReader
from pyiwfm.io.model_writer import write_model
from pyiwfm.io.timeseries.lazy import LazyNodalLoader, TimeSeriesCache
from pyiwfm.io.transport.config import AquiferPropertyData
from pyiwfm.io.transport.results import read_concentrations, read_particle_paths
from pyiwfm.runner.runner import find_iwfm_executables
from tests.integration.analytical import (
    campbell_drainage,
    campbell_drainage_steps,
    campbell_moisture,
    delay_interbed_compaction,
    dupuit_head,
    fao56_drydown,
    ferris_from_rest,
    hantush_drawdown,
    hunt_depletion,
    injection_1d,
    lake_aquifer_steps,
    lake_steps,
    no_delay_compaction,
    ogata_banks,
    point_source_plume,
    recharge_mound_rise,
    scs_runoff,
    stream_stage_steps_loss,
    stream_stage_steps_rise,
    stream_step_loss,
    stream_step_rise,
    terzaghi_consolidation,
    theis_drawdown,
    thiem_drawdown,
    two_aquifer_drawdown,
    two_aquifer_drawdown_volume,
    van_genuchten_moisture,
)
from tests.integration.benchmark_models import (
    CaptureZoneCase,
    DrainCase,
    DupuitCase,
    FloodWaveCase,
    GeneralHeadCase,
    HantushCase,
    ImageWellCase,
    LakeCase,
    ManningChannelCase,
    ManufacturedCase,
    NativeRootZoneCase,
    PlumeCase,
    RadialTravelCase,
    RechargeMoundCase,
    RecoveryCase,
    StorageSwitchCase,
    StreamDepletionCase,
    StreamStageCase,
    TerzaghiCase,
    TheisCase,
    ThiemCase,
    TidalCase,
    TransportCase,
    TwoAquiferCase,
    build_capture_zone_model,
    build_drain_model,
    build_dupuit_model,
    build_flood_wave_model,
    build_general_head_model,
    build_hantush_model,
    build_image_well_model,
    build_lake_model,
    build_manning_channel_model,
    build_manufactured_model,
    build_native_rootzone_model,
    build_radial_travel_model,
    build_recharge_mound_model,
    build_recovery_model,
    build_small_watershed_model,
    build_storage_switch_model,
    build_stream_depletion_model,
    build_stream_stage_model,
    build_terzaghi_model,
    build_theis_model,
    build_thiem_model,
    build_tidal_model,
    build_transport_model,
    build_ts_flow_model,
    build_two_aquifer_model,
    read_element_velocities,
    read_final_heads,
    read_lake_budget,
    read_rootzone_budget,
    read_subsidence_hydrograph,
    read_vertical_flow,
    run_model,
    set_benchmark_gw_outputs,
)

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.verification]

# Another IWFM build (a folder with its PreProcessor and Simulation, e.g. the
# fork) to run the benchmarks with instead of the official 2026.0.1848
# executables shipped with the sample model.
BENCHMARK_BIN = os.environ.get("IWFM_BENCHMARK_BIN", "")

# IWFM bugs the benchmarks found, recorded as xfails. With the official
# executables they are strict: a fixed official build makes the test fail
# ("XPASS(strict)"), the signal to remove the marker. With IWFM_BENCHMARK_BIN
# they are not strict, so a build that fixes a bug reports XPASS (run with
# -rxX to list them) and one that does not reports xfail.
KNOWN_IWFM_BUGS = {
    "nodal-velocity": (
        "nodal GW velocities (ComputeVelocity in Class_GWZBudget.f90) are twice "
        "the Darcy flux at interior nodes of a regular quad mesh (both faces on "
        "either side of a node add the full flux), and equal to it at boundary "
        "nodes; transport and the velocity outputs use them; fixed in the fork (7a4c622)"
    ),
    "outflow-storage-cap": (
        "a specified-flow outflow (and pumping) at a node is capped at the node's "
        "storage, (head - bottom) * Sy * area (Class_LayerBC SpecifiedFlowBC_Simulate, "
        "AppPumping ComputeRHS), every time step, even in a confined, full layer "
        "fed by its neighbours; the cap is a volume compared with a rate per time "
        "step, so the delivered rate falls with longer steps (a daily step on a "
        "100 ft mesh delivers 100,000 of 1,000,000 cu.ft/day), silently for BCs; fixed in the fork (7a4c622)"
    ),
    "ts-flow-bc-first-step": (
        "a time-series specified flow is read once at start-up (Class_TSBCDataFile "
        "New) and set on the BCs; Simulation then converts all specified flows "
        "from the BC file's time unit to the time step (AppBC ConvertTimeUnit), so "
        "the first step's value is converted twice (1/24 of it with TUNIT 1DAY "
        "and hourly steps); later records are read after the conversion; fixed in the fork (7a4c622)"
    ),
    "fast-exp-kunsat": (
        "the unsaturated hydraulic conductivity (root zone and unsaturated zone; "
        "UnsatZoneOps Kunsat_*) raises to powers with FEXP, a bit-level exp "
        "approximation (Schraudolph 1999) that is never low and up to 6.1% high: "
        "Campbell's K is up to 6% high, but van Genuchten's 1 - F2^m cancels and "
        "amplifies it, K ~40% low for moistures up to field capacity (sample soil: "
        "K x0.56-0.59 at 0.05-0.20, x0.71 at 0.30, x1.07 near saturation); fixed in the fork (7a4c622)"
    ),
    "stream-v50-slope": (
        "stream v5.0 divides the bed drop between two nodes by half their "
        "spacing (CompileDistanceLengthSlope), so every slope is doubled and "
        "Manning flows are sqrt(2) too high; fixed in the fork (1e0cc80)"
    ),
    "subsidence-neq-thinning": (
        "v5.0 subsidence thins the representative interbed by the compaction of "
        "all NEQ interbeds (InterbedThick = InterbedThick_P - Subsidence, "
        "Subsidence already multiplied by NEQ in UpdateSubsidence), so with "
        "NEQ > 1 the interbed loses thickness NEQ times too fast; fixed in the fork (918a192)"
    ),
}


def known_iwfm_bug(key: str) -> pytest.MarkDecorator:
    """xfail for a bug in :data:`KNOWN_IWFM_BUGS` (strict for official IWFM)."""
    return pytest.mark.xfail(
        strict=not BENCHMARK_BIN,
        reason=f"IWFM 2026.0.1848 bug [{key}]: {KNOWN_IWFM_BUGS[key]}",
    )


@pytest.fixture(scope="session")
def benchmark_executables(request):  # noqa: ANN001, ANN201
    """IWFM executables for the benchmarks: IWFM_BENCHMARK_BIN if set, else
    the official ones that come with the sample model."""
    if not BENCHMARK_BIN:
        return request.getfixturevalue("iwfm_executables")
    folder = Path(BENCHMARK_BIN)
    exes = find_iwfm_executables(search_paths=[folder])
    for exe in (exes.preprocessor, exes.simulation):
        if exe is None or Path(exe).parent.resolve() != folder.resolve():
            pytest.fail(f"IWFM_BENCHMARK_BIN={folder}: PreProcessor/Simulation not found there")
    return exes


# The well is a point sink at one node; drawdown one cell away carries the
# largest discretisation error (~5% on the 100 ft mesh), beyond that ~1.5%.
THEIS_REL_TOL_FIRST_CELL = 0.06
THEIS_REL_TOL = 0.025
CHECK_DAYS = (1, 2, 5)


@pytest.fixture(scope="module")
def theis_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = TheisCase()
    model, ray = build_theis_model(case)
    model_dir = tmp_path_factory.mktemp("theis") / "Theis"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, ray, model_dir


def _heads(model_dir: Path, n_layers: int = 1) -> LazyNodalLoader:
    hdf = TimeSeriesCache.from_iwfm_headall_text(
        model_dir / "Results" / "GWHeadAll.out", n_layers=n_layers
    )
    return LazyNodalLoader(hdf)


def test_theis_drawdown(theis_run) -> None:  # noqa: ANN001
    case, model, ray, model_dir = theis_run
    heads = _heads(model_dir)
    h0 = float(model.groundwater.heads[0, 0])
    locs = model.groundwater.hydrograph_locations
    radii = np.array([loc.x for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        simulated = np.array([h0 - frame[loc.node_id - 1, 0] for loc in locs])
        exact = theis_drawdown(case.q, case.transmissivity, case.storativity, radii, day)
        rel = (simulated - exact) / exact
        tol = np.where(radii <= ray[1] + 1e-6, THEIS_REL_TOL_FIRST_CELL, THEIS_REL_TOL)
        for r, s, e, err, tl in zip(radii, simulated, exact, rel, tol, strict=True):
            if abs(err) > tl:
                failures.append(f"t={day} d r={r:g} ft: IWFM {s:.4f} ft, Theis {e:.4f} ft")
    assert not failures, "drawdown off Theis:\n" + "\n".join(failures)


def test_theis_hydrographs_match_head_output(theis_run) -> None:  # noqa: ANN001
    """GWHYDOUTFL (written from pyiwfm's hydrograph specs) repeats GWALLOUTFL."""
    case, model, _ray, model_dir = theis_run
    heads = _heads(model_dir)
    hyd = IWFMHydrographReader(model_dir / "Results" / "GWHyd.out")
    locs = model.groundwater.hydrograph_locations
    assert hyd.n_columns == len(locs)
    assert hyd.n_timesteps == case.days * 24 + 1  # initial heads + one row per hour
    final = heads.get_frame(heads.n_frames - 1)
    for col, loc in enumerate(locs):
        _times, values = hyd.get_time_series(col)
        assert values[-1] == pytest.approx(final[loc.node_id - 1, 0], abs=1e-3)


def test_theis_budget(theis_run) -> None:  # noqa: ANN001
    """The pumped volume comes out of storage; the budget is hourly."""
    case, _model, _ray, model_dir = theis_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert len(df) == case.days * 24
    assert df.index[0] == case.start + timedelta(hours=1)
    pumped = -df["BOUNDARY_INFLOW"].sum()
    released = (df["BEGIN_STORAGE"] - df["END_STORAGE"]).sum()
    assert pumped > 0
    assert released == pytest.approx(pumped, rel=1e-4)
    assert np.max(np.abs(df["DISCREPANCY"])) < 1e-4 * pumped


@pytest.fixture(scope="module")
def theis_well_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = TheisCase(days=2)
    model, ray = build_theis_model(case, as_well=True)
    model_dir = tmp_path_factory.mktemp("theis_well") / "TheisWell"
    _write_and_run(model, model_dir, benchmark_executables)
    return case, model, ray, model_dir


def test_theis_well(theis_well_run) -> None:  # noqa: ANN001
    """The Theis well as an IWFM well (pyiwfm's well and pumping files, read
    by IWFM): it pumps its rate, and beyond two cells the drawdown follows
    Theis around the well's element centre."""
    case, model, _ray, model_dir = theis_well_run
    pumped = _gw_budget(model_dir)["PUMPING"].to_numpy() * 24.0  # cu.ft/day
    np.testing.assert_allclose(np.abs(pumped), case.q, rtol=1e-6)
    heads = _heads(model_dir)
    h0 = float(model.groundwater.heads[0, 0])
    frame = heads.get_frame(heads.times.index(case.start + timedelta(days=2)))
    well = model.groundwater.wells[1]
    for loc in model.groundwater.hydrograph_locations[1:]:  # 200 ft and beyond
        r = math.hypot(loc.x - well.x, loc.y - well.y)
        simulated = h0 - frame[loc.node_id - 1, 0]
        exact = theis_drawdown(case.q, case.transmissivity, case.storativity, [r], 2.0)[0]
        assert simulated == pytest.approx(exact, rel=THEIS_REL_TOL), f"r = {r:.0f}"


@pytest.mark.parametrize("max_flow", [None, 50.0], ids=["general", "constrained"])
def test_general_head_boundary(tmp_path, benchmark_executables, max_flow) -> None:  # noqa: ANN001
    """Steady flow from a general-head boundary (boundary and aquifer
    resistances in series), and from a constrained one whose cap binds:
    the heads along the strip (pyiwfm's general-head files, read by IWFM)."""
    case = GeneralHeadCase(max_flow=max_flow)
    model_dir = _write_and_run(
        build_general_head_model(case), tmp_path / "GeneralHead", benchmark_executables
    )
    heads = _hydrographs(model_dir)[:, -1]
    exact = [case.head(x) for x in case.observation_x]
    np.testing.assert_allclose(heads, exact, atol=HEAD_OUTPUT_TOL)
    # the boundary moved water: the head at x = 0 is above the fixed head
    assert heads[0] > case.h_right + 1.0


# Hantush-Jacob: after the first day ~1% off, ~2.7% at 2000 ft on day 1
# where the drawdown is small; one cell from the well ~5%, as for Theis.
HANTUSH_REL_TOL_FIRST_CELL = 0.06
HANTUSH_REL_TOL = 0.03


@pytest.fixture(scope="module")
def hantush_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = HantushCase()
    model, ray = build_hantush_model(case)
    model_dir = tmp_path_factory.mktemp("hantush") / "Hantush"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, ray, model_dir


def test_hantush_drawdown(hantush_run) -> None:  # noqa: ANN001
    case, model, ray, model_dir = hantush_run
    heads = _heads(model_dir, n_layers=2)
    h0 = float(model.groundwater.heads[0, 1])
    locs = model.groundwater.hydrograph_locations
    radii = np.array([loc.x for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        # The source bed (huge Sy) keeps its head
        assert np.max(np.abs(frame[:, 0] - h0)) < 1e-3
        simulated = np.array([h0 - frame[loc.node_id - 1, 1] for loc in locs])
        exact = hantush_drawdown(
            case.q, case.transmissivity, case.storativity, case.leakage_factor, radii, day
        )
        rel = (simulated - exact) / exact
        tol = np.where(radii <= ray[1] + 1e-6, HANTUSH_REL_TOL_FIRST_CELL, HANTUSH_REL_TOL)
        for r, s, e, err, tl in zip(radii, simulated, exact, rel, tol, strict=True):
            if abs(err) > tl:
                failures.append(f"t={day} d r={r:g} ft: IWFM {s:.4f} ft, Hantush {e:.4f} ft")
    assert not failures, "drawdown off Hantush-Jacob:\n" + "\n".join(failures)

    # Leakage is what holds the drawdown: by day 5 it is a third of Theis's
    theis = theis_drawdown(case.q, case.transmissivity, case.storativity, radii, CHECK_DAYS[-1])
    assert np.all(simulated[radii >= 1000.0] < 0.4 * theis[radii >= 1000.0])


def test_hantush_storage_share(hantush_run) -> None:  # noqa: ANN001
    """The share of pumping taken from storage is exp(-T t / (S B^2)).

    The rest leaks through the aquitard (VerticalFlow.out); with no aquitard
    storage, integrating S ds/dt over the plane gives this share exactly.
    """
    case, _model, _ray, model_dir = hantush_run
    down = -read_vertical_flow(model_dir)  # cu.ft per hour into layer 2
    assert len(down) == case.days * 24
    a = case.transmissivity / (case.storativity * case.leakage_factor**2)  # 1/day
    q_hour = case.q / 24.0
    for hour in (24, 48, 120):
        t0, t1 = (hour - 1) / 24.0, hour / 24.0
        exact = (math.exp(-a * t0) - math.exp(-a * t1)) / (a * (t1 - t0))  # hour mean
        from_storage = 1.0 - down[hour - 1] / q_hour
        assert from_storage == pytest.approx(exact, abs=0.005), f"hour {hour}"

    # The whole model balances: the well is the only boundary flow
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert df["BOUNDARY_INFLOW"].to_numpy() == pytest.approx(-q_hour, rel=1e-6)
    # Storage is ~4e14 cu.ft (the source bed's huge Sy), so hourly changes
    # carry +-1% rounding noise; the total over the run is within ~0.15%.
    released = (df["BEGIN_STORAGE"] - df["END_STORAGE"]).sum()
    assert released == pytest.approx(q_hour * len(df), rel=5e-3)


# Two aquifers (Neuman & Witherspoon 1969 without aquitard storage =
# Hantush 1967). IWFM 2026.0.1848 and the fork: one cell from the well ~6%
# in the pumped aquifer (point sink, as for Theis), elsewhere within 1.6%.
TWO_AQUIFER_REL_TOL_FIRST_CELL = 0.07
TWO_AQUIFER_REL_TOL = 0.025


@pytest.fixture(scope="module")
def two_aquifer_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = TwoAquiferCase()
    model, ray = build_two_aquifer_model(case)
    model_dir = tmp_path_factory.mktemp("two_aquifers") / "TwoAquifers"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, ray, model_dir


def test_two_aquifer_drawdown(two_aquifer_run) -> None:  # noqa: ANN001
    """Both aquifers draw down: leakage through aquitard Kv couples them."""
    case, model, ray, model_dir = two_aquifer_run
    heads = _heads(model_dir, n_layers=2)
    h0 = float(model.groundwater.heads[0, 0])
    locs = [loc for loc in model.groundwater.hydrograph_locations if loc.layer == 1]
    radii = np.array([loc.x for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        exact = two_aquifer_drawdown(
            case.q,
            case.upper_transmissivity,
            case.upper_storativity,
            case.transmissivity,
            case.storativity,
            case.leakance,
            radii,
            day,
            pumped=2,
        )
        for layer in (1, 2):
            simulated = np.array([h0 - frame[loc.node_id - 1, layer - 1] for loc in locs])
            rel = (simulated - exact[layer - 1]) / exact[layer - 1]
            tol = np.where(
                radii <= ray[1] + 1e-6, TWO_AQUIFER_REL_TOL_FIRST_CELL, TWO_AQUIFER_REL_TOL
            )
            for r, s, e, err, tl in zip(radii, simulated, exact[layer - 1], rel, tol, strict=True):
                if abs(err) > tl:
                    failures.append(
                        f"t={day} d layer {layer} r={r:g} ft: IWFM {s:.4f} ft, exact {e:.4f} ft"
                    )
    assert not failures, "drawdown off the two-aquifer solution:\n" + "\n".join(failures)


def test_two_aquifer_leakage(two_aquifer_run) -> None:  # noqa: ANN001
    """Flow through the aquitard (VerticalFlow.out) is what the upper
    aquifer releases from storage, S1 dV1/dt (hourly means)."""
    case, _model, _ray, model_dir = two_aquifer_run
    down = -read_vertical_flow(model_dir)  # cu.ft per hour into layer 2
    assert len(down) == case.days * 24
    params = (
        case.q,
        case.upper_transmissivity,
        case.upper_storativity,
        case.transmissivity,
        case.storativity,
        case.leakance,
    )
    # First hours ~2% (the implicit first steps), from day 1 within 0.7%
    for hour, tol in ((6, 0.03), (24, 0.01), (48, 0.01), (120, 0.01)):
        v0 = two_aquifer_drawdown_volume(*params, (hour - 1) / 24.0)[0]
        v1 = two_aquifer_drawdown_volume(*params, hour / 24.0)[0]
        exact = case.upper_storativity * (v1 - v0)
        assert down[hour - 1] == pytest.approx(exact, rel=tol), f"hour {hour}"
    # By day 5 two thirds of the well's water leaks from the upper aquifer
    assert down[-1] / (case.q / 24.0) == pytest.approx(0.667, abs=0.01)

    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    q_hour = case.q / 24.0
    assert df["BOUNDARY_INFLOW"].to_numpy() == pytest.approx(-q_hour, rel=1e-6)
    released = (df["BEGIN_STORAGE"] - df["END_STORAGE"]).to_numpy()
    assert released == pytest.approx(q_hour, rel=1e-4)


# Recharge mound (Hantush 1967, linear form). IWFM 2026.0.1848 and the
# fork: within 1.3% on day 1, 0.7% on day 2, 0.3% on day 5.
MOUND_REL_TOL = 0.02


@pytest.fixture(scope="module")
def mound_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = RechargeMoundCase()
    model = build_recharge_mound_model(case)
    model_dir = tmp_path_factory.mktemp("mound") / "RechargeMound"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, model_dir


def test_recharge_mound(mound_run) -> None:  # noqa: ANN001
    """Recharge over a rectangle (element pumping with a negative rate,
    shared out by element area) raises the head in Hantush's mound."""
    case, model, model_dir = mound_run
    heads = _heads(model_dir)
    h0 = float(model.groundwater.heads[0, 0])
    locs = model.groundwater.hydrograph_locations
    xs = np.array([loc.x for loc in locs])
    ys = np.array([loc.y for loc in locs])

    failures = []
    for day in CHECK_DAYS:
        frame = heads.get_frame(heads.times.index(case.start + timedelta(days=day)))
        simulated = np.array([frame[loc.node_id - 1, 0] - h0 for loc in locs])
        exact = recharge_mound_rise(
            case.recharge,
            case.transmissivity,
            case.storativity,
            case.half_x,
            case.half_y,
            xs,
            ys,
            day,
        )
        for x, y, s, e in zip(xs, ys, simulated, exact, strict=True):
            if abs(s - e) > MOUND_REL_TOL * e:
                failures.append(f"t={day} d ({x:g}, {y:g}): IWFM {s:.4f} ft, exact {e:.4f} ft")
    assert not failures, "head rise off the recharge mound:\n" + "\n".join(failures)


def test_recharge_mound_budget(mound_run) -> None:  # noqa: ANN001
    """All of the recharge reaches the aquifer, every hour, and is stored."""
    case, _model, model_dir = mound_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    hourly = case.recharge_rate / 24.0
    assert df["RECHARGE"].to_numpy() == pytest.approx(hourly, rel=1e-6)
    assert np.all(df["PUMPING"].to_numpy() == 0.0)
    stored = (df["END_STORAGE"] - df["BEGIN_STORAGE"]).sum()
    assert stored == pytest.approx(hourly * len(df), rel=1e-3)


# Ferris (1951) tidal boundary, from rest. IWFM's implicit time stepping
# damps the wave and shortens its lag at first order in the step: amplitude
# 10% low at 1000 ft with 24 steps per period, 2.9% with 96, 1.1% with 288
# (IWFM 2026.0.1848 and the fork alike). The benchmark uses 5-minute steps.
TIDAL_ABS_TOL = 0.006  # ft, for a 1 ft boundary amplitude
TIDAL_AMP_REL_TOL = 0.025
TIDAL_LAG_TOL_HOURS = 0.15


@pytest.fixture(scope="module")
def tidal_runs(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    """The tidal model with 15- and 5-minute steps."""
    runs = {}
    for steps_per_hour in (4, 12):
        case = TidalCase(steps_per_hour=steps_per_hour)
        model = build_tidal_model(case)
        model_dir = tmp_path_factory.mktemp(f"tidal{steps_per_hour}") / "Tidal"
        result = write_model(model, model_dir)
        assert not result.errors, result.errors
        set_benchmark_gw_outputs(model_dir)
        run_model(model_dir, benchmark_executables)
        runs[steps_per_hour] = (case, model, model_dir)
    return runs


def _tidal_series(case, model, model_dir):  # noqa: ANN001, ANN202
    """Times (days), simulated and exact head changes per hydrograph."""
    hyd = IWFMHydrographReader(model_dir / "Results" / "GWHyd.out")
    assert hyd.n_timesteps == case.days * 24 * case.steps_per_hour + 1
    h0 = float(model.groundwater.heads[0, 0])
    t_days = np.arange(hyd.n_timesteps) / (24.0 * case.steps_per_hour)
    out = []
    for col, loc in enumerate(model.groundwater.hydrograph_locations):
        simulated = np.array(hyd.get_time_series(col)[1]) - h0
        exact = np.array(
            [
                ferris_from_rest(
                    case.amplitude, case.period, case.transmissivity, case.storativity, loc.x, t
                )
                for t in t_days
            ]
        )
        out.append((loc.x, simulated, exact))
    return t_days, out


def _amplitude_and_lag(t_days, series, period):  # noqa: ANN001, ANN202
    """Amplitude and lag (hours) of a sine fitted over the last period."""
    last = t_days >= t_days[-1] - period
    w = 2.0 * math.pi / period
    design = np.column_stack(
        [np.sin(w * t_days[last]), np.cos(w * t_days[last]), np.ones(int(last.sum()))]
    )
    c, *_ = np.linalg.lstsq(design, series[last], rcond=None)
    return math.hypot(c[0], c[1]), -math.atan2(c[1], c[0]) / w * 24.0


def test_tidal_head(tidal_runs) -> None:  # noqa: ANN001
    """A sinusoidal specified head (BC time series) damps and lags into the
    aquifer as Ferris's solution says, at every step from rest."""
    case, model, model_dir = tidal_runs[12]
    t_days, series = _tidal_series(case, model, model_dir)
    failures = []
    for x, simulated, exact in series:
        err = float(np.max(np.abs(simulated - exact)))
        if err > TIDAL_ABS_TOL:
            failures.append(f"x={x:g} ft: max |IWFM - exact| = {err:.4f} ft")
        amp_s, lag_s = _amplitude_and_lag(t_days, simulated, case.period)
        amp_e, lag_e = _amplitude_and_lag(t_days, exact, case.period)
        if abs(amp_s - amp_e) > TIDAL_AMP_REL_TOL * amp_e:
            failures.append(f"x={x:g} ft: amplitude {amp_s:.4f} ft, exact {amp_e:.4f} ft")
        if abs(lag_s - lag_e) > TIDAL_LAG_TOL_HOURS:
            failures.append(f"x={x:g} ft: lag {lag_s:.2f} h, exact {lag_e:.2f} h")
    assert not failures, "off Ferris's solution:\n" + "\n".join(failures)


def test_tidal_error_falls_with_the_time_step(tidal_runs) -> None:  # noqa: ANN001
    """The damping error is the time stepping's: a third of the step, at
    most half the amplitude error (first order: ~a third)."""
    errors = {}
    for steps_per_hour, (case, model, model_dir) in tidal_runs.items():
        t_days, series = _tidal_series(case, model, model_dir)
        x, simulated, exact = next(s for s in series if s[0] == 1000.0)
        amp_s, _ = _amplitude_and_lag(t_days, simulated, case.period)
        amp_e, _ = _amplitude_and_lag(t_days, exact, case.period)
        errors[steps_per_hour] = abs(amp_s / amp_e - 1.0)
    assert errors[12] < 0.5 * errors[4], errors


# Hall & Moench (1972) step in stream stage. IWFM 2026.0.1848 and the fork:
# heads within 0.004 ft of a 1 ft rise (GWHyd.out has 3 decimals); the
# stream's loss to the aquifer within 0.4% from hour 6 (hour 1: -3.9%, the
# implicit first step).
STAGE_ABS_TOL = 0.006  # ft
STAGE_LOSS_REL_TOL = 0.01


@pytest.fixture(scope="module")
def stream_stage_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = StreamStageCase()
    model = build_stream_stage_model(case)
    model_dir = tmp_path_factory.mktemp("stream_stage") / "StreamStage"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, model_dir


def test_stream_stage_step_heads(stream_stage_run) -> None:  # noqa: ANN001
    """A step rise in stream stage spreads into the aquifer through the
    streambed's conductance (Hall & Moench / Carslaw & Jaeger)."""
    case, model, model_dir = stream_stage_run
    h0 = float(model.groundwater.heads[0, 0])
    hyd = IWFMHydrographReader(model_dir / "Results" / "GWHyd.out")
    assert hyd.n_timesteps == case.days * 24 + 1
    failures = []
    for col, loc in enumerate(model.groundwater.hydrograph_locations):
        series = np.array(hyd.get_time_series(col)[1]) - h0
        for day in CHECK_DAYS:
            simulated = series[day * 24]
            exact = stream_step_rise(
                case.rise,
                case.transmissivity,
                case.storativity,
                case.streambed_conductance,
                [loc.x],
                day,
            )[0]
            if abs(simulated - exact) > STAGE_ABS_TOL:
                failures.append(
                    f"t={day} d x={loc.x:g} ft: IWFM {simulated:.4f}, exact {exact:.4f}"
                )
    assert not failures, "head rise off Hall & Moench:\n" + "\n".join(failures)


def test_stream_stage_step_loss(stream_stage_run) -> None:  # noqa: ANN001
    """The stream's hourly loss to the aquifer (GAIN_FROM_STRM) is
    C (H - s(0, t)) = C H erfcx(h sqrt(nu t)) over the strip's width."""
    case, _model, model_dir = stream_stage_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    gain = df["GAIN_FROM_STRM"].to_numpy()  # cu.ft per hour
    for hour in (6, 24, 48, 120):
        ts = np.linspace((hour - 1) / 24.0, hour / 24.0, 41)
        rate = np.array(
            [
                stream_step_loss(
                    case.rise,
                    case.transmissivity,
                    case.storativity,
                    case.streambed_conductance,
                    t,
                )
                for t in ts
            ]
        )
        exact = float(np.sum(0.5 * (rate[1:] + rate[:-1]) * np.diff(ts))) * case.spacing
        assert gain[hour - 1] == pytest.approx(exact, rel=STAGE_LOSS_REL_TOL), f"hour {hour}"
    # The water the stream loses is stored in the aquifer
    stored = (df["END_STORAGE"] - df["BEGIN_STORAGE"]).sum()
    assert stored == pytest.approx(gain.sum(), rel=1e-4)


@pytest.mark.parametrize("version", ["4.1", "4.2", "4.21"])
def test_stream_versions_give_the_same_exchange(
    stream_stage_run, tmp_path, benchmark_executables, version
) -> None:  # noqa: ANN001
    """The stream stage problem written as stream v4.1, v4.2 and v4.21
    (each version's bed parameter rows and preprocessor rating tables, with
    the v4.1/v4.21 wetted perimeter column) exchanges exactly what v4.0
    does: the wetted perimeter is the same constant."""
    case, _model, model_dir = stream_stage_run
    model = build_stream_stage_model(case)
    other = tmp_path / f"StreamV{version.replace('.', '')}"
    result = write_model(model, other, stream_version=version)
    assert not result.errors, result.errors
    header = (other / "Preprocessor" / "StreamConfig.dat").read_text(encoding="utf-8")
    assert header.startswith(f"#{version}")
    set_benchmark_gw_outputs(other)
    run_model(other, benchmark_executables)
    ref = _gw_budget(model_dir)["GAIN_FROM_STRM"].to_numpy()
    got = _gw_budget(other)["GAIN_FROM_STRM"].to_numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-8, atol=1e-9 * np.abs(ref).max())


# Radial travel time to a well (Bear & Jacob 1965). IWFM's particles travel
# at twice the pore velocity (r^2 = r0^2 - 2 Q t / (pi B n) to within 1 ft,
# official and fork): the nodal-velocity bug.
RADIAL_REL_TOL = 0.05
RADIAL_MIN_RADIUS = 300.0  # ft; closer, the FE velocity varies within a cell


@pytest.fixture(scope="module")
def radial_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = RadialTravelCase()
    model_dir = tmp_path_factory.mktemp("radial") / "RadialTravel"
    model = build_radial_travel_model(case, model_dir)
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model_dir


def test_radial_flow_is_steady_and_full(radial_run) -> None:  # noqa: ANN001
    """The flow field the particles follow: the well delivers its full rate
    (below IWFM's outflow cap) and storage does not change."""
    case, model_dir = radial_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    late = df.iloc[24:]
    assert np.abs(late["END_STORAGE"] - late["BEGIN_STORAGE"]).max() < 1e-3 * case.q / 24.0
    assert np.abs(late["BOUNDARY_INFLOW"]).max() < 1e-3 * case.q / 24.0  # edges = well


@known_iwfm_bug("nodal-velocity")
def test_radial_travel_time(radial_run) -> None:  # noqa: ANN001
    """Particles drawn to the well by steady radial flow: from r0, after t
    days r^2 = r0^2 - Q t / (pi B n) (exact particle tracking check)."""
    case, model_dir = radial_run
    paths = read_particle_paths(model_dir / "Results" / "ParticlePaths.out")
    times = list(dict.fromkeys(paths["time"]))
    assert len(times) == case.days
    failures = []
    for day, stamp in enumerate(times, start=1):
        exact = case.radius(day)
        if exact < RADIAL_MIN_RADIUS:
            break
        at = paths[paths["time"] == stamp]
        assert len(at) == case.n_particles
        radius = float(np.hypot(at["x"], at["y"]).mean())
        if abs(radius - exact) > RADIAL_REL_TOL * exact:
            failures.append(f"day {day}: IWFM r = {radius:.1f} ft, exact {exact:.1f} ft")
    assert not failures, "particles off the radial travel time:\n" + "\n".join(failures)


@pytest.fixture(scope="module")
def capture_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = CaptureZoneCase()
    model_dir = tmp_path_factory.mktemp("capture") / "CaptureZone"
    model = build_capture_zone_model(case, model_dir)
    _write_and_run(model, model_dir, benchmark_executables)
    return case, read_particle_paths(model_dir / "Results" / "ParticlePaths.out")


def test_capture_zone(capture_run) -> None:  # noqa: ANN001
    """Javandel & Tsang (1986): particles released upstream inside the
    capture boundary end at the well; those outside pass it downstream."""
    case, paths = capture_run
    last = paths[paths["time"] == paths["time"].iloc[-1]].sort_values("particle_id")
    assert len(last) == len(case.release_fractions)
    for f, x, y in zip(case.release_fractions, last["x"], last["y"], strict=True):
        if abs(f) < 1.0:
            assert math.hypot(x, y) < 2.0 * case.spacing, f"fraction {f} not captured"
        else:
            assert x > 2.0 * case.stagnation_x, f"fraction {f} captured"


def test_capture_zone_streamlines(capture_run) -> None:  # noqa: ANN001
    """Particles away from the well keep their stream function
    ``q B y - Q theta / 2 pi`` (IWFM within 2.4 ft of a 435 ft half-width)."""
    case, paths = capture_run
    scale = case.q / (2.0 * math.pi * case.thickness * case.darcy_flux)
    for k, (x0, y0) in enumerate(case.release_points(), start=1):
        if y0 == 0.0:
            continue
        psi0 = y0 - scale * math.atan2(y0, x0)
        at = paths[paths["particle_id"] == k]
        far = np.hypot(at["x"], at["y"]) > 3.0 * case.spacing
        res = at["y"][far] - scale * np.arctan2(at["y"][far], at["x"][far]) - psi0
        assert np.abs(res).max() < 6.0, f"particle {k}"


@known_iwfm_bug("nodal-velocity")
def test_capture_zone_travel_time(capture_run) -> None:  # noqa: ANN001
    """Along the axis, the time from x0 to x is
    n [(x - x0) / q - a / q^2 ln((q |x0| + a) / (q |x| + a))], a = Q / (2 pi B)."""
    case, paths = capture_run
    q, n = case.darcy_flux, case.porosity
    a = case.q / (2.0 * math.pi * case.thickness)
    r0 = -case.release_x
    centre = case.release_fractions.index(0.0) + 1
    at = paths[paths["particle_id"] == centre]
    days = np.arange(1, len(at) + 1) * case.output_every
    for day, x in zip(days, at["x"], strict=True):
        r = -float(x)
        if r < 3.0 * case.spacing:
            break
        t = n * ((r0 - r) / q - a / q**2 * math.log((q * r0 + a) / (q * r + a)))
        assert t == pytest.approx(day, rel=0.05), f"day {day}: at x = {x:.0f}, exact t = {t:.1f}"


@pytest.fixture(scope="module")
def outflow_cap_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    """A confined well asking twice the cap (100 ft x Sy 0.1 x 10,000 ft^2 =
    100,000 cu.ft per daily step)."""
    case = TheisCase(kh=100.0, q=200_000.0, days=2)
    model, _ray = build_theis_model(case)
    model.metadata["time_step_unit"] = "DAY"
    model_dir = tmp_path_factory.mktemp("outflow_cap") / "OutflowCap"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, model_dir


@known_iwfm_bug("outflow-storage-cap")
def test_confined_well_delivers_its_rate(outflow_cap_run) -> None:  # noqa: ANN001
    """A specified outflow from a confined, full node fed by its neighbours
    is not limited by the node's storage."""
    case, model, model_dir = outflow_cap_run
    heads = _heads(model_dir)
    top = float(model.stratigraphy.top_elev[0, 0])
    assert heads.get_frame(heads.n_frames - 1).min() > top  # confined throughout
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert -df["BOUNDARY_INFLOW"].to_numpy() == pytest.approx(case.q, rel=1e-3)


def _write_and_run(model, model_dir: Path, exes) -> Path:  # noqa: ANN001
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, exes)
    return model_dir


def _hydrographs(model_dir: Path) -> np.ndarray:
    """GWHyd.out as (n_locations, n_rows); row 0 is the initial state."""
    hyd = IWFMHydrographReader(model_dir / "Results" / "GWHyd.out")
    return np.array([hyd.get_time_series(i)[1] for i in range(hyd.n_columns)])


def _gw_budget(model_dir: Path):  # noqa: ANN202
    return BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")


# Hydrograph output has three decimals
HEAD_OUTPUT_TOL = 0.002  # ft


@pytest.fixture(scope="module")
def thiem_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = ThiemCase()
    model = build_thiem_model(case)
    model_dir = tmp_path_factory.mktemp("thiem") / "Thiem"
    return case, _write_and_run(model, model_dir, benchmark_executables)


def test_thiem_drawdown(thiem_run) -> None:  # noqa: ANN001
    """Steady radial flow to a well: ~3.4% low one cell from the well (point
    sink), within 0.6% beyond."""
    case, model_dir = thiem_run
    radii = np.array(case.observation_radii)
    simulated = 1100.0 - _hydrographs(model_dir)[:, -1]
    exact = thiem_drawdown(case.q, case.transmissivity, radii, case.radius)
    tol = np.where(radii <= 100.0, 0.04, 0.01)
    rel = np.abs(simulated - exact) / exact
    assert np.all(rel < tol), list(zip(radii, simulated, exact, strict=True))


@pytest.fixture(scope="module", params=[0.0, 0.005], ids=["no-recharge", "recharge"])
def dupuit_run(request, tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = DupuitCase(recharge=request.param)
    model = build_dupuit_model(case)
    model_dir = tmp_path_factory.mktemp("dupuit") / "Dupuit"
    return case, _write_and_run(model, model_dir, benchmark_executables)


def test_dupuit_head(dupuit_run) -> None:  # noqa: ANN001
    """Unconfined steady flow between two heads, with and without recharge:
    IWFM's saturated-thickness transmissivity gives the Dupuit parabola."""
    case, model_dir = dupuit_run
    heads = _hydrographs(model_dir)
    assert np.abs(heads[:, -1] - heads[:, -6]).max() < 1e-3  # steady
    x = np.array(case.observation_x)
    exact = dupuit_head(x, case.h_left, case.h_right, case.length, case.kh, case.recharge)
    np.testing.assert_allclose(heads[:, -1], exact, atol=HEAD_OUTPUT_TOL)


def test_dupuit_budget(dupuit_run) -> None:  # noqa: ANN001
    """At steady state the fixed heads take out the recharge (or pass the
    flow through)."""
    case, model_dir = dupuit_run
    last = _gw_budget(model_dir).iloc[-1]
    recharge = case.recharge * case.length * case.spacing
    assert last["RECHARGE"] == pytest.approx(recharge, abs=1e-6)
    assert -last["BOUNDARY_INFLOW"] == pytest.approx(recharge, abs=1e-3)


@pytest.fixture(scope="module", params=["no_flow", "head"])
def image_well_run(request, tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = ImageWellCase(boundary=request.param)
    model = build_image_well_model(case)
    model_dir = tmp_path_factory.mktemp(f"image_{request.param}") / "ImageWell"
    return case, _write_and_run(model, model_dir, benchmark_executables)


def test_image_well_drawdown(image_well_run) -> None:  # noqa: ANN001
    """A well 500 ft from a no-flow edge or a fixed-head line: Theis plus an
    image well (within 1.8%)."""
    case, model_dir = image_well_run
    heads = _hydrographs(model_dir)
    failures = []
    for day in range(1, case.days + 1):
        for (x, y), col in zip(case.observation_points, heads, strict=True):
            simulated = 1100.0 - col[day * 24]
            exact = case.drawdown(x, y, day)
            if abs(simulated - exact) > 0.025 * exact:
                failures.append(
                    f"day {day} ({x:g}, {y:g}): IWFM {simulated:.4f}, exact {exact:.4f}"
                )
    assert not failures, "drawdown off the image-well solution:\n" + "\n".join(failures)


@pytest.fixture(scope="module")
def recovery_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = RecoveryCase()
    model, _ray = build_recovery_model(case)
    model_dir = tmp_path_factory.mktemp("recovery") / "Recovery"
    return case, model, _write_and_run(model, model_dir, benchmark_executables)


def test_recovery(recovery_run) -> None:  # noqa: ANN001
    """Drawdown while pumping and residual drawdown after the well stops
    (Theis superposition); the time-series flow switches on and off."""
    case, model, model_dir = recovery_run
    heads = _hydrographs(model_dir)
    radii = [loc.x for loc in model.groundwater.hydrograph_locations]
    failures = []
    # From 12 h after the stop: just after it IWFM's implicit steps lag (~4% at 6 h)
    for day in (1.0, 2.0, 2.5, 3.0, 4.0, 5.0):
        for r, col in zip(radii, heads, strict=True):
            simulated = 1100.0 - col[int(round(day * 24))]
            exact = case.drawdown(r, day)
            tol = THEIS_REL_TOL_FIRST_CELL if r <= case.first_spacing else THEIS_REL_TOL
            if abs(simulated - exact) > tol * exact:
                failures.append(f"t={day} d r={r:g}: IWFM {simulated:.4f}, exact {exact:.4f}")
    assert not failures, "recovery off Theis:\n" + "\n".join(failures)
    pumped = -_gw_budget(model_dir)["BOUNDARY_INFLOW"].to_numpy() * 24.0
    on = slice(case.delay_hours, case.delay_hours + int(case.pump_days * 24))
    np.testing.assert_allclose(pumped[on], case.q, rtol=1e-6)
    assert np.abs(pumped[on.stop :]).max() < 1e-6


@pytest.fixture(scope="module")
def ts_flow_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    model = build_ts_flow_model()
    model_dir = tmp_path_factory.mktemp("ts_flow") / "TSFlow"
    return _write_and_run(model, model_dir, benchmark_executables)


@known_iwfm_bug("ts-flow-bc-first-step")
def test_ts_flow_bc_first_step(ts_flow_run) -> None:  # noqa: ANN001
    """A time-series specified flow delivers its first record in step 1."""
    pumped = -_gw_budget(ts_flow_run)["BOUNDARY_INFLOW"].to_numpy() * 24.0
    np.testing.assert_allclose(pumped[1:], 10_000.0, rtol=1e-6)  # the rest is right
    assert pumped[0] == pytest.approx(10_000.0, rel=1e-6)


@pytest.fixture(scope="module")
def drain_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = DrainCase()
    model = build_drain_model(case)
    model_dir = tmp_path_factory.mktemp("drains") / "Drains"
    return case, _write_and_run(model, model_dir, benchmark_executables)


def test_drain_heads(drain_run) -> None:  # noqa: ANN001
    """Water table between parallel drains under recharge (Hooghoudt /
    Donnan), raised at the drain by the drain conductance."""
    case, model_dir = drain_run
    heads = _hydrographs(model_dir)
    assert np.abs(heads[:, -1] - heads[:, -6]).max() < 1e-3  # steady
    exact = case.head(np.array(case.observation_x))
    np.testing.assert_allclose(heads[:, -1], exact, atol=HEAD_OUTPUT_TOL)


def test_drain_flow_balances_recharge(drain_run) -> None:  # noqa: ANN001
    case, model_dir = drain_run
    last = _gw_budget(model_dir).iloc[-1]
    recharge = case.recharge * case.drain_spacing / 2.0 * case.spacing
    assert last["RECHARGE"] == pytest.approx(recharge, rel=1e-9)
    assert last["TILE_DRAINS"] == pytest.approx(recharge, rel=1e-4)  # drain outflow > 0


@pytest.fixture(scope="module")
def glover_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    # lambda = 1e4 * 20 / 2 = 1e5 ft/day: the streambed offers no resistance
    case = StreamDepletionCase(bed_k=10_000.0)
    model, _ray = build_stream_depletion_model(case)
    model_dir = tmp_path_factory.mktemp("glover") / "Glover"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model_dir


def test_stream_depletion_glover_balmer(glover_run) -> None:  # noqa: ANN001
    """A fully connected stream: depletion = erfc(sqrt(S d^2 / 4 T t))
    (Glover & Balmer 1954), the Hunt solution's limit."""
    case, model_dir = glover_run
    gain = _gw_budget(model_dir)["GAIN_FROM_STRM"].to_numpy() / (case.q / 24.0)

    def glover(t: float) -> float:
        return math.erfc(
            math.sqrt(case.storativity * case.stream_distance**2 / (4.0 * case.transmissivity * t))
        )

    for hour in DEPLETION_CHECK_HOURS:
        t0, t1 = (hour - 1) / 24.0, hour / 24.0
        exact = (glover(t0) + 4.0 * glover(0.5 * (t0 + t1)) + glover(t1)) / 6.0
        assert gain[hour - 1] == pytest.approx(exact, abs=DEPLETION_ABS_TOL), f"hour {hour}"


@pytest.fixture(scope="module")
def flood_wave_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = FloodWaveCase()
    model = build_flood_wave_model(case)
    model_dir = tmp_path_factory.mktemp("flood_wave") / "FloodWave"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, model_dir


FLOOD_HOURS = (6, 12, 24, 36, 48, 72, 96, 144)


def test_flood_wave_bank_storage(flood_wave_run) -> None:  # noqa: ANN001
    """Cooper & Rorabaugh (1963): a 2 ft flood wave over 2 days spreads into
    the bank and drains back (heads within 0.015 ft)."""
    case, model, model_dir = flood_wave_run
    heads = _hydrographs(model_dir) - float(model.groundwater.heads[0, 0])
    stages = case.hourly_stages()
    failures = []
    for loc, series in zip(model.groundwater.hydrograph_locations, heads, strict=True):
        for hour in FLOOD_HOURS:
            exact = stream_stage_steps_rise(
                stages,
                1.0 / 24.0,
                case.transmissivity,
                case.storativity,
                case.streambed_conductance,
                [loc.x],
                hour / 24.0,
            )[0]
            if abs(series[hour] - exact) > 0.02:
                failures.append(
                    f"{hour} h x={loc.x:g}: IWFM {series[hour]:+.4f}, exact {exact:+.4f}"
                )
    assert not failures, "bank storage off Cooper & Rorabaugh:\n" + "\n".join(failures)


def test_flood_wave_exchange(flood_wave_run) -> None:  # noqa: ANN001
    """The stream loses water while the stage is up and gains it back after."""
    case, _model, model_dir = flood_wave_run
    df = _gw_budget(model_dir)
    gain = df["GAIN_FROM_STRM"].to_numpy()  # cu.ft per hour
    stages = case.hourly_stages()
    peak = 0.0
    for hour in FLOOD_HOURS:
        ts = np.linspace((hour - 1) / 24.0, hour / 24.0, 41)
        rate = np.array(
            [
                stream_stage_steps_loss(
                    stages,
                    1.0 / 24.0,
                    case.transmissivity,
                    case.storativity,
                    case.streambed_conductance,
                    max(t, 1e-9),
                )
                for t in ts
            ]
        )
        exact = float(np.sum(0.5 * (rate[1:] + rate[:-1]) * np.diff(ts))) * case.spacing
        peak = max(peak, abs(exact))
        assert gain[hour - 1] == pytest.approx(exact, abs=0.015 * 1.6), f"hour {hour}"
    assert gain[47] < 0.0 < gain[11]  # in, then back out
    stored = (df["END_STORAGE"] - df["BEGIN_STORAGE"]).sum()
    assert stored == pytest.approx(gain.sum(), rel=1e-4)


@pytest.fixture(scope="module")
def manning_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = ManningChannelCase()
    model = build_manning_channel_model(case)
    model_dir = tmp_path_factory.mktemp("manning") / "ManningChannel"
    result = write_model(model, model_dir, stream_version="5.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    hyd = IWFMHydrographReader(model_dir / "Results" / "StrmHyd.out")  # flow depths
    depths = np.array([hyd.get_time_series(i)[1] for i in range(hyd.n_columns)])
    budget = BudgetReader(model_dir / "Results" / "StrmBud.hdf")
    return case, depths, budget.get_dataframe(budget.locations[0])


def test_manning_channel_storage(manning_run) -> None:  # noqa: ANN001
    """Stream v5.0 routing conserves water: after a step in inflow the reach
    stores the difference of its steady storages, length x width x the depth
    change (IWFM's own depths), before its outflow catches up."""
    case, depths, df = manning_run
    hour = 3600.0
    inflow = df["UPSTRM_INFLOW"].to_numpy() / hour
    outflow = df["DOWNSTRM_OUTFLOW"].to_numpy() / hour
    step = int(case.step_day * 24)
    np.testing.assert_allclose(inflow[:step], case.q1, rtol=1e-6)
    np.testing.assert_allclose(inflow[step:], case.q2, rtol=1e-6)
    np.testing.assert_allclose(outflow[-6:], case.q2, rtol=1e-4)  # steady again
    stored = float(np.sum(df["UPSTRM_INFLOW"] - df["DOWNSTRM_OUTFLOW"]))
    dy = float(np.mean(depths[:, -1] - depths[:, step - 1]))
    assert stored == pytest.approx(case.length * case.width * dy, rel=0.01)
    assert np.max(np.abs(df["DISCREPANCY"])) < 1e-6 * case.q2 * hour


@known_iwfm_bug("stream-v50-slope")
def test_manning_normal_depth(manning_run) -> None:  # noqa: ANN001
    """Steady flow in the channel is at Manning's normal depth for the bed
    slope (before and after the step), and the reach stores
    length x width x (y2 - y1)."""
    case, depths, df = manning_run
    step = int(case.step_day * 24)
    np.testing.assert_allclose(depths[:, step - 1], case.depth(case.q1), atol=0.011)
    np.testing.assert_allclose(depths[:, -1], case.depth(case.q2), atol=0.011)
    stored = float(np.sum(df["UPSTRM_INFLOW"] - df["DOWNSTRM_OUTFLOW"]))
    assert stored == pytest.approx(case.stored_volume, rel=0.01)


# Hunt (1999): depletion as a fraction of pumping, hourly means. After the
# first few hours (the implicit first step overshoots) IWFM is within 0.002.
DEPLETION_ABS_TOL = 0.005
DEPLETION_CHECK_HOURS = (6, 24, 48, 120)


@pytest.fixture(scope="module")
def depletion_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = StreamDepletionCase()
    model, ray = build_stream_depletion_model(case)
    model_dir = tmp_path_factory.mktemp("depletion") / "StreamDepletion"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    return case, model, ray, model_dir


def _hunt_hour_mean(case: StreamDepletionCase, hour: int) -> float:
    """Mean of the Hunt depletion fraction over simulation hour *hour*."""

    def f(t: float) -> float:
        return hunt_depletion(
            case.transmissivity,
            case.storativity,
            case.streambed_conductance,
            case.stream_distance,
            t,
        )

    t0, t1 = (hour - 1) / 24.0, hour / 24.0
    return (f(t0) + 4.0 * f(0.5 * (t0 + t1)) + f(t1)) / 6.0  # Simpson


def test_stream_depletion_hunt(depletion_run) -> None:  # noqa: ANN001
    case, _model, _ray, model_dir = depletion_run
    df = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    assert len(df) == case.days * 24
    q_hour = case.q / 24.0
    failures = []
    for hour in DEPLETION_CHECK_HOURS:
        simulated = df["GAIN_FROM_STRM"].iloc[hour - 1] / q_hour
        exact = _hunt_hour_mean(case, hour)
        if abs(simulated - exact) > DEPLETION_ABS_TOL:
            failures.append(f"hour {hour}: IWFM {simulated:.4f}, Hunt {exact:.4f}")
    assert not failures, "depletion off Hunt (1999):\n" + "\n".join(failures)

    # The streambed resistance matters: Glover's erfc is well above Hunt here
    y = math.sqrt(case.storativity * case.stream_distance**2 / (4 * case.transmissivity * 5.0))
    assert math.erfc(y) - _hunt_hour_mean(case, 120) > 5 * DEPLETION_ABS_TOL


def test_stream_budget_matches_gw_budget(depletion_run) -> None:  # noqa: ANN001
    """The stream reach budget sees the same exchange from the other side."""
    case, _model, _ray, model_dir = depletion_run
    gw = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe("ENTIRE MODEL AREA")
    strm_budget = BudgetReader(model_dir / "Results" / "StrmBud.hdf")
    strm = strm_budget.get_dataframe(strm_budget.locations[0])
    assert len(strm) == len(gw)
    # Inflow is read per simulation time step (an hour here)
    assert strm["UPSTRM_INFLOW"].to_numpy() == pytest.approx(case.inflow / 24.0, rel=1e-6)
    assert strm["GAIN_FRM_GW_INM"].to_numpy() == pytest.approx(
        -gw["GAIN_FROM_STRM"].to_numpy(), rel=1e-5, abs=1e-3
    )
    assert np.max(np.abs(strm["DISCREPANCY"])) < 1e-3


# 1-D transport (IWFM's Lagrangian random walk). Parcel noise in 10 ft cells
# is ~1-2% rms of C0 (max ~7% over the profile).
TRANSPORT_RMS_TOL = 0.035
TRANSPORT_MAX_TOL = 0.12


@pytest.fixture(scope="module")
def transport_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = TransportCase()
    model_dir = tmp_path_factory.mktemp("transport") / "Transport1D"
    model = build_transport_model(case, model_dir)
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, benchmark_executables)
    conc = read_concentrations(model_dir / "Results" / "SoluteConc.out")
    return case, model_dir, conc


def _profile(case: TransportCase, conc, ti: int):  # noqa: ANN001, ANN202
    """Row-averaged layer-1 concentration and cell-centre distance from the
    source. Centres from the cell index (the transport domain starts at
    x = 0): IWFM 2026.0.1848 writes cell corners, the fork cell centres."""
    xc = (np.arange(1, conc.nx + 1) - 0.5) * case.cell - case.source_x
    return xc, np.nanmean(conc.grid(ti)[0], axis=0)


def _iwfm_pore_velocity(case: TransportCase, model_dir: Path) -> float:
    """IWFM's velocity in the transport domain (uniform), divided by porosity."""
    cents, vx, vy = read_element_velocities(model_dir)
    inside = (
        (cents[:, 0] > 0)
        & (cents[:, 0] < case.length)
        & (cents[:, 1] > 0)
        & (cents[:, 1] < case.width)
    )
    assert np.ptp(vx[inside]) < 1e-6 * vx[inside].mean() and np.max(np.abs(vy[inside])) < 1e-9
    return float(vx[inside].mean()) / case.porosity


def test_transport_mass_conserved(transport_run) -> None:  # noqa: ANN001
    """The mass on the concentration grid is the mass the sources released.

    Checks the units pyiwfm writes (FACTCONC, source CONC and Q) against
    IWFM's (mass = CONC / 1000 * Q per day) and that no parcel is lost.
    """
    case, _model_dir, conc = transport_run
    assert len(conc.times) == case.days // case.output_every
    for ti in range(len(conc.times)):
        t = (ti + 1) * case.output_every
        grid = conc.grid(ti)
        mass = np.nansum(grid) * case.cell**2 * case.thickness * case.porosity / case.conc_factor
        released = case.n_sources * case.source_conc * case.source_flow / 1000.0 * t
        assert mass == pytest.approx(released, rel=1e-3), conc.times[ti]
        assert np.nansum(grid[1]) == 0.0  # nothing reaches layer 2


def test_transport_matches_advection_dispersion(transport_run) -> None:  # noqa: ANN001
    """Concentrations follow the 1-D advection-dispersion solution for the
    velocity IWFM computes (see the xfail below for that velocity).

    IWFM's sources release mass at a fixed rate, so the matching solution is
    continuous injection, i.e. Ogata-Banks with the sign of its second term
    flipped. Ogata-Banks itself (concentration held at the source) puts more
    mass in near the front, by ~1/sqrt(vt/alpha) (~0.07 C0 here): IWFM
    must match injection and be clearly further from Ogata-Banks.
    """
    case, model_dir, conc = transport_run
    v = _iwfm_pore_velocity(case, model_dir)
    d = case.dispersivity * v
    c0 = case.plateau * case.velocity / v  # mass rate / water flux at IWFM's velocity
    failures = []
    for ti in range(1, len(conc.times)):
        t = (ti + 1) * case.output_every
        xc, prof = _profile(case, conc, ti)
        ok = xc > 5 * case.dispersivity  # beyond the source cells
        err = prof[ok] / c0 - injection_1d(xc[ok], t, v, d)
        rms, worst = float(np.sqrt(np.mean(err**2))), float(np.max(np.abs(err)))
        if rms > TRANSPORT_RMS_TOL or worst > TRANSPORT_MAX_TOL:
            failures.append(f"t={t} d: rms {rms:.3f}, max {worst:.3f}")
        err_ob = prof[ok] / c0 - ogata_banks(xc[ok], t, v, d)
        assert float(np.sqrt(np.mean(err_ob**2))) > 1.5 * rms, f"t={t} d: not distinguished"
    assert not failures, "off the advection-dispersion solution:\n" + "\n".join(failures)


def test_transport_node_tables_read_as_written(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Option-2 (per node) tables: IWFM 2026.0.1848 reads two values per
    layer-2..NL row and ignores the first, the fork one value per row;
    pyiwfm writes the value twice, so both read layer 2 as written."""
    case = TransportCase(days=20, output_every=10)
    model_dir = tmp_path / "Transport1D"
    model = build_transport_model(case, model_dir)
    assert model.transport is not None and model.transport.solute is not None
    model.transport.solute.initial_concentration = AquiferPropertyData(
        option=2, node_values={nid: [0.0, 5.0] for nid in model.mesh.nodes}
    )
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, benchmark_executables)
    layer2 = read_concentrations(model_dir / "Results" / "SoluteConc.out").grid(0)[1]
    assert np.nanmin(layer2) == pytest.approx(5.0)
    assert np.nanmax(layer2) == pytest.approx(5.0)


@known_iwfm_bug("nodal-velocity")
def test_transport_velocity_is_darcy_flux(transport_run) -> None:  # noqa: ANN001
    case, model_dir, _conc = transport_run
    assert _iwfm_pore_velocity(case, model_dir) == pytest.approx(case.velocity, rel=0.01)


@pytest.fixture(scope="module")
def plume_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = PlumeCase()
    model_dir = tmp_path_factory.mktemp("plume") / "Plume"
    model = build_transport_model(case, model_dir)
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, benchmark_executables)
    conc = read_concentrations(model_dir / "Results" / "SoluteConc.out")
    return case, model_dir, conc


def _plume_errors(case: PlumeCase, model_dir: Path, conc, ti: int):  # noqa: ANN001, ANN202
    """IWFM minus Wilson & Miller over the plume (x from 40 ft past the
    source to the front, |y| <= 80 ft), as fractions of the peak."""
    v = _iwfm_pore_velocity(case, model_dir)
    dl = case.dispersivity * v
    dt = dl * case.transverse_ratio
    t = (ti + 1) * case.output_every
    rate = case.source_conc * case.source_flow / 1000.0
    grid = conc.grid(ti)[0]  # rows from the top (largest y)
    xc = (np.arange(1, conc.nx + 1) - 0.5) * case.cell - case.source_x
    yc = case.width / 2.0 - (np.arange(1, conc.ny + 1) - 0.5) * case.cell
    cols = np.flatnonzero((xc >= 40.0) & (xc <= v * t))
    rows = np.flatnonzero(np.abs(yc) <= 80.0)
    exact = np.array(
        [
            [
                case.conc_factor
                * point_source_plume(
                    rate, case.porosity, case.thickness, v, dl, dt, xc[i], yc[j], float(t)
                )
                for i in cols
            ]
            for j in rows
        ]
    )
    return (grid[np.ix_(rows, cols)] - exact) / exact.max()


def test_plume_mass_conserved(plume_run) -> None:  # noqa: ANN001
    case, _model_dir, conc = plume_run
    for ti in range(len(conc.times)):
        t = (ti + 1) * case.output_every
        mass = (
            np.nansum(conc.grid(ti))
            * case.cell**2
            * case.thickness
            * case.porosity
            / case.conc_factor
        )
        assert mass == pytest.approx(case.source_conc * case.source_flow / 1000.0 * t, rel=1e-3)


def test_plume_matches_point_source(plume_run) -> None:  # noqa: ANN001
    """A continuous point source in uniform 2-D flow (Wilson & Miller 1978,
    Wexler 1992): longitudinal and transverse spreading of the plume, for
    the velocity IWFM computes (parcel noise ~1-2% of the peak)."""
    case, model_dir, conc = plume_run
    for ti in range(1, len(conc.times)):
        err = _plume_errors(case, model_dir, conc, ti)
        assert float(np.sqrt(np.mean(err**2))) < 0.03, conc.times[ti]
        assert float(np.abs(err).max()) < 0.10, conc.times[ti]


# --- Root zone and unsaturated zone (models built in Python) -----------------


@pytest.fixture(scope="module")
def scs_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = NativeRootZoneCase()
    model_dir = tmp_path_factory.mktemp("scs") / "SCS"
    _write_and_run(build_native_rootzone_model(case), model_dir, benchmark_executables)
    return case, read_rootzone_budget(model_dir)


def test_scs_curve_number_runoff(scs_run) -> None:  # noqa: ANN001
    """SCS curve-number runoff of a 3 in storm (native vegetation, root
    zone v4.12): two curve numbers, two initial abstraction ratios, and a
    wet soil whose retention the HELP modification reduces. Exact."""
    case, budgets = scs_run
    volume = case.element_area * case.root_depth
    for k in range(4):
        df = budgets[k]
        assert df["NRV_RUNOFF"].iloc[0] == 0.0  # no rain on day 1
        smi = df["NRV_BGN_STOR"].iloc[1] / volume
        rain = case.precip[1]
        exact = scs_runoff(rain, case.smax(k), case.ia[k], smi, case.field_capacity, case.porosity)
        runoff = df["NRV_RUNOFF"].iloc[1] / case.element_area
        assert runoff == pytest.approx(exact, rel=1e-9), f"element {k + 1}"
        assert df["NRV_INFILTR"].iloc[1] / case.element_area == pytest.approx(
            rain - exact, rel=1e-9
        )
    # wet soil: less retention, more runoff than the same CN and IA dry
    assert budgets[3]["NRV_RUNOFF"].iloc[1] > budgets[2]["NRV_RUNOFF"].iloc[1] * 2.0


@pytest.fixture(scope="module", params=["HOUR", "DAY"])
def fao56_run(request, tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = NativeRootZoneCase(
        initial_moisture=(0.20,) * 4,  # field capacity
        precip=(),
        et=0.02,
        k_sat=1.0e-9,  # no drainage
        days=40,
        time_step=request.param,
    )
    model_dir = tmp_path_factory.mktemp(f"fao56_{request.param}") / "FAO56"
    _write_and_run(build_native_rootzone_model(case), model_dir, benchmark_executables)
    df = read_rootzone_budget(model_dir)[-1]
    moisture = df["NRV_END_STOR"].to_numpy() / (4.0 * case.element_area * case.root_depth)
    per_day = len(moisture) // case.days
    t = np.arange(1, len(moisture) + 1) / per_day
    exact = fao56_drydown(
        t, 0.20, case.wilting_point, case.field_capacity, case.et, case.root_depth
    )
    error = np.abs(moisture - exact) / (exact - case.wilting_point)
    return request.param, case, error


def test_fao56_drydown(fao56_run) -> None:  # noqa: ANN001
    """FAO-56 soil water depletion (p = 0.5, IWFM's ET reduction): ET at
    the potential rate down to half the available water, then exponential
    decay towards the wilting point. Hourly steps: within 0.5% of the water
    above the wilting point after 40 days."""
    step, _case, error = fao56_run
    if step == "HOUR":
        assert error.max() < 0.006


def test_fao56_error_falls_with_the_time_step(fao56_run) -> None:  # noqa: ANN001
    """IWFM's implicit step lags the decay (11% with daily steps after 40
    days, first order in the step)."""
    step, _case, error = fao56_run
    if step == "DAY":
        assert 0.05 < error.max() < 0.15


def test_small_watershed_runoff(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """A small watershed built in Python (pyiwfm's watershed file, read by
    IWFM): the SCS runoff of a 3 in storm on its dry soil reaches the
    stream the same day."""
    case = NativeRootZoneCase(precip=(0.0, 0.25, 0.0), days=3, water_table=900.0)
    model = build_small_watershed_model(case, cn=70.0)
    model_dir = tmp_path / "SmallWatershed"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    sw = BudgetReader(model_dir / "Results" / "SWShedBud.hdf").get_dataframe(0)
    area = model.small_watersheds.watersheds[1].area
    smax = (1000.0 / 70.0 - 10.0) * case.inch_to_ft
    exact = scs_runoff(0.25, smax, 0.2, case.initial_moisture[0], case.field_capacity)
    assert sw["RUNOFF"].iloc[1] / area == pytest.approx(exact, rel=1e-9)
    assert sw["NET_STRM_INFLOW"].iloc[1] / area == pytest.approx(exact, rel=1e-9)
    strm = BudgetReader(model_dir / "Results" / "StrmBud.hdf")
    trib = strm.get_dataframe(strm.locations[0])["TRIB_INFLOW"].to_numpy()
    assert trib[1] == pytest.approx(exact * area, rel=1e-9)


UZ_Q1, UZ_Q2, UZ_DAYS = 0.005, 0.01, 3000


UZ_SOIL = {"k_sat": 1.0, "porosity": 0.45, "pore_size_index": 0.6}


def _uz_case(theta1: float, days: int) -> NativeRootZoneCase:
    return NativeRootZoneCase(
        cn=(30.0,) * 4,
        ia=(0.2,) * 4,
        initial_moisture=(theta1,) * 4,
        k_sat=1.0,
        precip=(UZ_Q2,) * days,
        days=days,
        uz_layers=20,
        uz_layer_thickness=5.0,
        uz_k_sat=1.0,
        uz_initial_moisture=theta1,
        water_table=900.0,
    )


def _uz_outflow(case: NativeRootZoneCase, model_dir: Path, exes) -> np.ndarray:  # noqa: ANN001
    _write_and_run(build_native_rootzone_model(case), model_dir, exes)
    gw = BudgetReader(model_dir / "Results" / "GW.hdf")
    entire = gw.get_dataframe(len(gw.locations) - 1)
    return entire["DEEP_PERC"].to_numpy() / (4.0 * case.element_area)  # ft/day


@pytest.fixture(scope="module")
def uz_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    """Root zone and 20 unsaturated layers (5 ft) at steady drainage of
    UZ_Q1, then rain of UZ_Q2 (no runoff or ET).

    The steady moisture depends on the build's conductivity (IWFM
    2026.0.1848's is up to 6% high, KNOWN_IWFM_BUGS["fast-exp-kunsat"]): a
    2-day probe started at the moisture of the approximate conductivity
    drains at UZ_Q1 only on a build that uses it. The run then starts at
    the build's own steady moisture."""
    exes = benchmark_executables
    theta_fast = campbell_moisture(UZ_Q1, **UZ_SOIL, fast=True)
    probe = _uz_outflow(_uz_case(theta_fast, 2), tmp_path_factory.mktemp("uz_probe") / "P", exes)
    fast = abs(probe[0] - UZ_Q1) < 1e-3 * UZ_Q1
    theta1 = campbell_moisture(UZ_Q1, **UZ_SOIL, fast=fast)
    case = _uz_case(theta1, UZ_DAYS)
    model_dir = tmp_path_factory.mktemp("uz") / "UnsatZone"
    outflow = _uz_outflow(case, model_dir, exes)
    return case, model_dir, outflow, fast


def test_unsaturated_zone_kinematic_wave(uz_run) -> None:  # noqa: ANN001
    """A step in percolation through 100 ft of vadose zone (kinematic
    wave): the outflow keeps the old rate until the front arrives, near
    L dtheta / dq; the column stores (theta2 - theta1) L, theta from the
    build's conductivity, whatever the layering; then outflow equals
    inflow."""
    case, _model_dir, outflow, fast = uz_run
    theta1 = campbell_moisture(UZ_Q1, **UZ_SOIL, fast=fast)
    theta2 = campbell_moisture(UZ_Q2, **UZ_SOIL, fast=fast)
    column = case.root_depth + (1000.0 - case.water_table)  # root zone + vadose zone
    expected = (theta2 - theta1) * column
    stored = float(np.sum(UZ_Q2 - outflow))
    assert stored == pytest.approx(expected, rel=1e-4)
    assert outflow[0] == pytest.approx(UZ_Q1, rel=1e-4)
    assert outflow[-1] == pytest.approx(UZ_Q2, rel=1e-6)
    arrival = expected / (UZ_Q2 - UZ_Q1)  # mean travel time of the front, days
    half = int(np.argmax(outflow > 0.5 * (UZ_Q1 + UZ_Q2))) + 1
    assert half == pytest.approx(arrival, rel=0.05)


@known_iwfm_bug("fast-exp-kunsat")
def test_unsaturated_conductivity_is_campbell(uz_run) -> None:  # noqa: ANN001
    """At steady drainage of q the vadose zone holds Campbell's moisture
    for q (IWFM's FinalUZ.out, four decimals)."""
    _case, model_dir, _outflow, _fast = uz_run
    rows = [
        [float(v) for v in ln.split()[1:]]
        for ln in (model_dir / "Results" / "FinalUZ.out").read_text().splitlines()
        if ln.strip() and not ln.startswith("C")
    ]
    exact = campbell_moisture(UZ_Q2, 1.0, 0.45, 0.6)
    np.testing.assert_allclose(np.array(rows), exact, atol=2e-4)


VG_DAYS = 1500


@pytest.fixture(scope="module")
def vg_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    """The root zone and unsaturated zone of ``uz_run`` with van Genuchten
    conductivity, started at the exact steady moisture for rain of UZ_Q2."""
    theta = van_genuchten_moisture(UZ_Q2, **UZ_SOIL)
    case = dataclasses.replace(_uz_case(theta, VG_DAYS), kunsat_method=2)
    model_dir = tmp_path_factory.mktemp("uz_vg") / "UnsatZoneVG"
    outflow = _uz_outflow(case, model_dir, benchmark_executables)
    return theta, model_dir, outflow


@known_iwfm_bug("fast-exp-kunsat")
def test_unsaturated_conductivity_is_van_genuchten(vg_run) -> None:  # noqa: ANN001
    """At van Genuchten's moisture for a flux q, the column drains q and
    keeps that moisture (IWFM 2026.0.1848's K is ~30% low there: water piles
    up until the moisture of the approximate K)."""
    theta, model_dir, outflow = vg_run
    rows = [
        [float(v) for v in ln.split()[1:]]
        for ln in (model_dir / "Results" / "FinalUZ.out").read_text().splitlines()
        if ln.strip() and not ln.startswith("C")
    ]
    np.testing.assert_allclose(np.array(rows), theta, atol=2e-4)
    assert outflow[-1] == pytest.approx(UZ_Q2, rel=1e-4)


# --- Terzaghi consolidation of a delay interbed --------------------------------

# IWFM steps the interbed diffusion with backward Euler at the simulation
# step (1 day here): it lags the solution by ~0.7% of the ultimate
# compaction at a few days and less later. Refining the sub-layers (SUBDZ)
# changes the error by <0.1%.
TERZAGHI_MAX_TOL = 0.01  # fraction of the ultimate compaction, from day 5
TERZAGHI_RMS_TOL = 0.004


def _run_terzaghi(case: TerzaghiCase, model_dir: Path, exes):  # noqa: ANN001, ANN202
    """Write and run the model; return the GW budget (domain) per day."""
    result = write_model(build_terzaghi_model(case), model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, exes)
    return BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe(0)


@pytest.fixture(scope="module")
def terzaghi_run(tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = TerzaghiCase()
    model_dir = tmp_path_factory.mktemp("terzaghi") / "Terzaghi"
    budget = _run_terzaghi(case, model_dir, benchmark_executables)
    return case, model_dir, budget


def test_terzaghi_consolidation(terzaghi_run) -> None:  # noqa: ANN001
    """Compaction of a delay interbed after a step drop of the aquifer head
    follows Terzaghi's degree of consolidation U(cv t / H^2)."""
    case, _model_dir, budget = terzaghi_run
    compaction = budget["CUM_SUBSIDENCE"].to_numpy() / case.area
    days = np.arange(1, len(compaction) + 1, dtype=float)
    assert len(days) == case.days
    h = case.interbed_thickness / 2.0
    u = terzaghi_consolidation(case.consolidation_coefficient * days / h**2)
    err = compaction / case.ultimate_compaction - u
    later = days >= 5
    assert np.abs(err[later]).max() < TERZAGHI_MAX_TOL
    assert np.sqrt(np.mean(err**2)) < TERZAGHI_RMS_TOL
    # Final state: fully consolidated (to the 0.05% finite-strain loss)
    assert compaction[-1] == pytest.approx(case.ultimate_compaction, rel=2e-3)


def test_terzaghi_water_balance(terzaghi_run) -> None:  # noqa: ANN001
    """Water squeezed from the interbeds leaves through the specified heads,
    and its volume equals the compaction volume."""
    _case, _model_dir, budget = terzaghi_run
    released = budget["SUBSIDENCE"].to_numpy()
    assert np.all(released >= 0.0)
    np.testing.assert_allclose(released.cumsum(), budget["CUM_SUBSIDENCE"], rtol=1e-6)
    np.testing.assert_allclose(budget["BOUNDARY_INFLOW"], -released, rtol=1e-6, atol=1e-3)
    assert np.abs(budget["DISCREPANCY"]).max() < 1e-3


def test_terzaghi_hydrograph_output(terzaghi_run) -> None:  # noqa: ANN001
    """The subsidence hydrograph pyiwfm requested (v5.0 hydrograph section)
    agrees with the budget, to the three digits IWFM prints."""
    case, model_dir, budget = terzaghi_run
    hyd = read_subsidence_hydrograph(model_dir)
    assert len(hyd) == case.days + 1  # initial value, then one per step
    assert hyd[0] == 0.0
    np.testing.assert_allclose(hyd[1:], budget["CUM_SUBSIDENCE"] / case.area, rtol=5e-3)


H0_INTERBED = 1100.0  # initial aquifer head of build_terzaghi_model


def _interbed_run(model_dir: Path, exes, case: TerzaghiCase, heads, **kw):  # noqa: ANN001, ANN202
    result = write_model(build_terzaghi_model(case, heads=heads, **kw), model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, exes)
    budget = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe(0)
    return budget["CUM_SUBSIDENCE"].to_numpy() / case.area


def test_helm_head_decline(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Helm (1975): a delay interbed under a head declining 0.1 ft/day for
    100 days, then held: compaction lags the decline (Terzaghi responses
    superposed; all inelastic)."""
    case = TerzaghiCase()
    days = np.arange(1, case.days + 1)
    heads = H0_INTERBED - 0.1 * np.minimum(days - 1, 100)
    sim = _interbed_run(tmp_path / "HelmRamp", benchmark_executables, case, heads)
    exact = np.array(
        [
            delay_interbed_compaction(
                heads,
                H0_INTERBED,
                case.inelastic_ss,
                case.interbed_thickness,
                case.consolidation_coefficient,
                1.0,
                float(d),
            )
            for d in days
        ]
    )
    assert np.abs(sim - exact).max() < 0.006 * case.ultimate_compaction
    # still compacting 100 days after the decline stopped
    assert sim[149] < 0.95 * sim[-1]


def test_helm_elastic_oscillation(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """An elastic delay interbed (preconsolidation head far below) under a
    5 ft head oscillation of 50 days: damped, lagged compaction and
    rebound."""
    case = TerzaghiCase(elastic_ss=1.0e-5, interbed_kv=1.0e-5)
    days = np.arange(1, case.days + 1)
    heads = H0_INTERBED - 5.0 * np.sin(2.0 * np.pi * (days - 1) / 50.0)
    sim = _interbed_run(
        tmp_path / "HelmSine",
        benchmark_executables,
        case,
        heads,
        precompact_head=H0_INTERBED - 1000.0,
    )
    cv = case.interbed_kv / case.elastic_ss
    exact = np.array(
        [
            delay_interbed_compaction(
                heads, H0_INTERBED, case.elastic_ss, case.interbed_thickness, cv, 1.0, float(d)
            )
            for d in days
        ]
    )
    amplitude = case.elastic_ss * case.interbed_thickness * 5.0
    assert np.abs(sim - exact).max() < 0.02 * amplitude
    assert sim.min() < 0.0 < sim.max()  # rebound above the start


def test_no_delay_interbeds_ibs1(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Leake & Prudic (1991) IBS1 (subsidence v4.0, no delay): 10 ft of
    decline (inelastic), 5 ft of recovery (elastic), 10 ft more (5 ft
    elastic back to the preconsolidation head, then 5 ft inelastic)."""
    case = TerzaghiCase(days=40)
    heads = np.full(case.days, H0_INTERBED)
    for k, day in enumerate(range(1, case.days + 1)):
        if 2 <= day <= 11:
            heads[k] = H0_INTERBED - (day - 1)
        elif 12 <= day <= 16:
            heads[k] = H0_INTERBED - 10 + (day - 11)
        elif 17 <= day <= 26:
            heads[k] = H0_INTERBED - 5 - (day - 16)
        elif day > 26:
            heads[k] = H0_INTERBED - 15
    sim = _interbed_run(
        tmp_path / "IBS1",
        benchmark_executables,
        case,
        heads,
        delay=False,
        precompact_head=H0_INTERBED,
    )
    exact = no_delay_compaction(
        heads,
        H0_INTERBED,
        H0_INTERBED,
        case.elastic_ss,
        case.inelastic_ss,
        case.interbed_thickness,
    )
    np.testing.assert_allclose(sim, exact, rtol=2e-3, atol=1e-7)


@pytest.mark.skipif(
    not BENCHMARK_BIN, reason="subsidence v5.1 is read by the IWFM fork only (IWFM_BENCHMARK_BIN)"
)
def test_terzaghi_subsidence_v51(tmp_path, benchmark_executables, terzaghi_run) -> None:  # noqa: ANN001
    """The fork's subsidence v5.1 (v5.0 plus the subsidence-at-all-nodes
    output line): pyiwfm's v5.1 file gives the v5.0 compaction and the
    extra output."""
    case, _model_dir, budget = terzaghi_run
    model = build_terzaghi_model(case)
    cfg = model.groundwater.subsidence_config
    cfg.version = "5.1"
    cfg._raw_all_subs_out_file = "..\\Results\\SubsidenceAll.out"
    model_dir = tmp_path / "TerzaghiV51"
    result = write_model(model, model_dir)
    assert not result.errors, result.errors
    run_model(model_dir, benchmark_executables)
    v51 = BudgetReader(model_dir / "Results" / "GW.hdf").get_dataframe(0)
    np.testing.assert_allclose(v51["CUM_SUBSIDENCE"], budget["CUM_SUBSIDENCE"], rtol=1e-9)
    assert (model_dir / "Results" / "SubsidenceAll.out").stat().st_size > 0


@pytest.mark.skipif(
    not BENCHMARK_BIN, reason="TUNITKV is read by the IWFM fork only (IWFM_BENCHMARK_BIN)"
)
def test_terzaghi_kv_time_unit(tmp_path, benchmark_executables, terzaghi_run) -> None:  # noqa: ANN001
    """The fork's TUNITKV line: Kv given per hour (1/24 of the per-day
    value) gives the same compaction as Kv per daily time step."""
    case = TerzaghiCase(interbed_kv=TerzaghiCase.interbed_kv / 24.0, kv_time_unit="1HOUR")
    budget = _run_terzaghi(case, tmp_path / "Terzaghi", benchmark_executables)
    _case, _dir, per_step = terzaghi_run
    # Kv / 24 is written with 8 significant digits
    np.testing.assert_allclose(budget["CUM_SUBSIDENCE"], per_step["CUM_SUBSIDENCE"], rtol=1e-6)


@known_iwfm_bug("subsidence-neq-thinning")
def test_terzaghi_equivalent_interbeds(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """NEQ equivalent interbeds compact NEQ times as much as one."""
    case = TerzaghiCase(n_interbeds=10.0, aquifer_thickness=2000.0)  # > NEQ * b
    budget = _run_terzaghi(case, tmp_path / "Terzaghi", benchmark_executables)
    final = float(budget["CUM_SUBSIDENCE"].iloc[-1]) / case.area
    # One interbed reaches 0.9990 of Ss*b*dh (0.05% finite strain, Tv = 3);
    # IWFM gives 0.9947 for NEQ = 10 (the interbed thins 10x too fast)
    assert final == pytest.approx(case.ultimate_compaction, rel=2e-3)


# --- Lakes ----------------------------------------------------------------------

# Lake elevations are read from the lake budget (full precision); heads from
# GWHeadAll.out (four decimals)
LAKE_TOL = 1e-6  # ft
GW_HEAD_TOL = 2e-4  # ft


def _run_lake(case: LakeCase, model_dir: Path, exes):  # noqa: ANN001, ANN202
    _write_and_run(build_lake_model(case), model_dir, exes)
    return read_lake_budget(model_dir), read_final_heads(model_dir)


@pytest.fixture(scope="module", params=["4.0", "5.0"])
def lake_exchange_run(request, tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = LakeCase(version=request.param)
    model_dir = tmp_path_factory.mktemp(f"lake_{request.param}") / "Lake"
    return (case, model_dir, *_run_lake(case, model_dir, benchmark_executables))


def test_lake_aquifer_exchange(lake_exchange_run) -> None:  # noqa: ANN001
    """A lake over an aquifer of the same area, both above the ground:
    each implicit step takes ``k (1 + 1/S) dt / (1 + k (1 + 1/S) dt)`` of
    the difference (k = K'/b'), towards the level that conserves
    ``E + S h``. Both lake versions; lake and aquifer exactly."""
    case, _model_dir, lake, heads = lake_exchange_run
    lake_e, head = lake_aquifer_steps(
        case.lake_elevation, case.head, case.leakance, case.storativity, 1.0, case.days
    )
    np.testing.assert_allclose(lake["SURFACE_ELEV"].to_numpy(), lake_e, atol=LAKE_TOL)
    np.testing.assert_allclose(heads[1:], np.tile(head[:, None], heads.shape[1]), atol=GW_HEAD_TOL)


def test_lake_and_gw_budgets_agree(lake_exchange_run) -> None:  # noqa: ANN001
    """The lake loses what the aquifer gains, and the lake budget closes."""
    case, model_dir, lake, _heads = lake_exchange_run
    gw = _gw_budget(model_dir)
    np.testing.assert_allclose(
        -lake["GAIN_FRM_GW"].to_numpy(), gw["GAIN_FROM_LAKE"].to_numpy(), rtol=1e-9
    )
    stored = lake["BEGIN_STORAGE"] - lake["END_STORAGE"]
    np.testing.assert_allclose(stored, -lake["GAIN_FRM_GW"], rtol=1e-6)
    assert lake["BEGIN_STORAGE"].iloc[0] == pytest.approx(
        case.area * (case.lake_elevation - case.ground), rel=1e-12
    )


def test_lake_aquifer_exchange_converges(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """The time-continuous solution, an exponential: hourly steps come
    within 0.015 ft (daily steps lag by ~0.19 ft; first order)."""
    case = LakeCase(time_step="HOUR", days=5)
    lake, _heads = _run_lake(case, tmp_path / "Lake", benchmark_executables)
    t = np.arange(1, 5 * 24 + 1) / 24.0
    s = case.storativity
    final = (case.lake_elevation + s * case.head) / (1.0 + s)
    rate = case.leakance * (1.0 + 1.0 / s)
    exact = final + (case.lake_elevation - case.head) * np.exp(-rate * t) * s / (1.0 + s)
    assert np.abs(lake["SURFACE_ELEV"].to_numpy() - exact).max() < 0.015


def test_perched_lake_drains_to_its_bed(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """With the aquifer below the ground the lake drains at
    ``k (E - ground)`` whatever the head, towards its bed; the aquifer
    (unconfined) rises by the water drained over Sy."""
    case = LakeCase(head=850.0)
    lake, heads = _run_lake(case, tmp_path / "Lake", benchmark_executables)
    elev, _out = lake_steps(
        case.lake_elevation, case.ground, case.leakance, 1.0, [0.0] * case.days, 0.0
    )
    np.testing.assert_allclose(lake["SURFACE_ELEV"].to_numpy(), elev, atol=LAKE_TOL)
    rise = (case.lake_elevation - elev) / case.sy
    np.testing.assert_allclose(heads[1:, 4], case.head + rise, atol=GW_HEAD_TOL)


def test_lake_rain_evaporation_and_drying(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Rain, then evaporation at the potential rate, from a lake that also
    drains through its bed, until it dries: evaporation is then limited to
    the water left (IWFM's ETa), and the lake stays at its bed."""
    case = LakeCase(
        head=850.0,
        bed_k=0.1,
        lake_elevation=1001.0,
        precip=(0.1, 0.1, 0.0, 0.0, 0.0, 0.0),
        et=0.3,
        days=6,
    )
    lake, _heads = _run_lake(case, tmp_path / "Lake", benchmark_executables)
    elev, _out = lake_steps(
        case.lake_elevation, case.ground, case.leakance, 1.0, case.precip, case.et
    )
    np.testing.assert_allclose(lake["SURFACE_ELEV"].to_numpy(), elev, atol=LAKE_TOL)
    np.testing.assert_allclose(lake["PRECIP"], np.array(case.precip) * case.area, rtol=1e-12)
    assert lake["EVAPOTR"].iloc[0] == pytest.approx(case.et * case.area, rel=1e-12)
    assert 0.0 < lake["EVAPOTR"].iloc[3] < case.et * case.area  # the last of the water
    assert elev[-1] == case.ground and lake["EVAPOTR"].iloc[-1] == 0.0


def test_lake_spills_above_its_maximum_elevation(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Version 4.0: rain fills the lake to its maximum elevation; from then
    on the lake stays there and lets out the rain less the bed drainage."""
    case = LakeCase(
        head=850.0,
        bed_k=0.1,
        lake_elevation=1002.0,
        precip=(1.0,) * 6,
        days=6,
        max_elevation=1003.5,
    )
    lake, _heads = _run_lake(case, tmp_path / "Lake", benchmark_executables)
    elev, out = lake_steps(
        case.lake_elevation,
        case.ground,
        case.leakance,
        1.0,
        case.precip,
        0.0,
        max_elev=case.max_elevation,
    )
    np.testing.assert_allclose(lake["SURFACE_ELEV"].to_numpy(), elev, atol=LAKE_TOL)
    np.testing.assert_allclose(lake["OUTFLOW"].to_numpy(), out * case.area, rtol=1e-9, atol=1e-3)
    assert lake["OUTFLOW"].iloc[-1] == pytest.approx(
        case.area * (1.0 - case.leakance * (case.max_elevation - case.ground)), rel=1e-9
    )


@pytest.mark.parametrize("step", ["DAY", "HOUR"])
def test_lake_outflow_rating_v50(tmp_path, benchmark_executables, step) -> None:  # noqa: ANN001
    """Version 5.0: a linear outflow rating ``Q = a (E - E1)`` makes the
    lake a linear reservoir under steady rain (with bed drainage); IWFM
    takes the outflow implicitly, so each step is exact."""
    a = 2.0e6  # cu.ft/day per ft
    case = LakeCase(
        version="5.0",
        head=850.0,
        bed_k=0.1,
        lake_elevation=1002.0,
        precip=(1.0,) * 4,
        days=4,
        rating_elevations=(1002.0, 1010.0),
        rating_flows=(0.0, 8.0 * a),
        time_step=step,
    )
    lake, _heads = _run_lake(case, tmp_path / "Lake", benchmark_executables)
    per_day = 24 if step == "HOUR" else 1
    elev, out = lake_steps(
        case.lake_elevation,
        case.ground,
        case.leakance,
        1.0 / per_day,
        np.repeat(case.precip, per_day),
        0.0,
        outflow_coeff=a / case.area,
        outflow_elev=1002.0,
    )
    np.testing.assert_allclose(lake["SURFACE_ELEV"].to_numpy(), elev, atol=LAKE_TOL)
    np.testing.assert_allclose(lake["OUTFLOW"].to_numpy(), out * case.area, rtol=1e-6)


# --- Groundwater storage, mesh convergence ---------------------------------------


@pytest.mark.parametrize("ss", [1.0e-4, 2.0e-3], ids=["confined-then-unconfined", "capped-at-Sy"])
def test_storage_switches_at_the_layer_top(tmp_path, benchmark_executables, ss) -> None:  # noqa: ANN001
    """Uniform pumping from a closed aquifer: the head falls at w / (Ss b)
    while above the layer top and at w / Sy below it, exactly (a step
    crosses the top). IWFM caps Ss b at Sy (second case: the slope is
    w / Sy throughout)."""
    case = StorageSwitchCase(ss=ss)
    model_dir = _write_and_run(
        build_storage_switch_model(case), tmp_path / "Switch", benchmark_executables
    )
    heads = read_final_heads(model_dir)
    exact = case.exact(np.arange(heads.shape[0]))
    np.testing.assert_allclose(heads, np.tile(exact[:, None], heads.shape[1]), atol=GW_HEAD_TOL)


def test_manufactured_solution_converges_second_order(tmp_path, benchmark_executables) -> None:  # noqa: ANN001
    """Method of manufactured solutions: steady head
    ``h0 + A sin(pi x/L) sin(pi y/L)`` under the recharge it needs; the
    largest nodal error falls 4x each time the mesh spacing halves
    (second order; 0.13, 0.032, 0.008 ft for 8, 16, 32 elements a side)."""
    errors = []
    for n in (8, 16, 32):
        case = ManufacturedCase(n=n)
        model = build_manufactured_model(case)
        model_dir = _write_and_run(model, tmp_path / f"MMS{n}", benchmark_executables)
        heads = read_final_heads(model_dir)[-1]
        nodes = [model.mesh.nodes[i] for i in sorted(model.mesh.nodes)]
        exact = case.head(np.array([nd.x for nd in nodes]), np.array([nd.y for nd in nodes]))
        errors.append(np.abs(heads - exact).max())
    ratios = [errors[0] / errors[1], errors[1] / errors[2]]
    assert all(3.6 < r < 4.4 for r in ratios), (errors, ratios)
    assert errors[-1] < 0.01


# --- Root zone drainage, small watershed baseflow --------------------------------

DRAIN_THETA0 = 0.40


def _drainage_case(step: str) -> NativeRootZoneCase:
    return NativeRootZoneCase(
        initial_moisture=(DRAIN_THETA0,) * 4,
        precip=(),
        et=0.0,
        k_sat=0.1,
        days=30,
        time_step=step,
    )


@pytest.fixture(scope="module", params=["DAY", "HOUR"])
def drainage_run(request, tmp_path_factory, benchmark_executables):  # noqa: ANN001, ANN201
    case = _drainage_case(request.param)
    model_dir = tmp_path_factory.mktemp(f"drain_{request.param}") / "Drain"
    _write_and_run(build_native_rootzone_model(case), model_dir, benchmark_executables)
    df = read_rootzone_budget(model_dir)[-1]
    theta = df["NRV_END_STOR"].to_numpy() / (4.0 * case.element_area * case.root_depth)
    return request.param, case, theta, df


def test_rootzone_gravity_drainage_steps(drainage_run) -> None:  # noqa: ANN001
    """A wet root zone drains by gravity (no rain or ET): IWFM's implicit
    step ``theta' + (dt/D) K(theta') = theta``, with the build's Campbell
    conductivity (IWFM 2026.0.1848: KNOWN_IWFM_BUGS["fast-exp-kunsat"]),
    to the root zone solver's tolerance."""
    step, case, theta, df = drainage_run
    dt = 1.0 / 24.0 if step == "HOUR" else 1.0
    args = (DRAIN_THETA0, case.k_sat, case.porosity, case.pore_size_index, case.root_depth, dt)
    exact = campbell_drainage_steps(*args, len(theta))
    fast = campbell_drainage_steps(*args, len(theta), fast=True)
    err = min(np.abs(theta - exact).max(), np.abs(theta - fast).max())
    assert err < 1e-7
    perc = df["NRV_PERC"].to_numpy() / (4.0 * case.element_area * case.root_depth)
    np.testing.assert_allclose(perc, -np.diff(np.concatenate([[DRAIN_THETA0], theta])), atol=1e-9)


@known_iwfm_bug("fast-exp-kunsat")
def test_rootzone_gravity_drainage_campbell(drainage_run) -> None:  # noqa: ANN001
    """Hourly steps follow the closed-form Campbell drainage within 0.5%
    of the moisture lost in 30 days (IWFM 2026.0.1848's conductivity is
    up to 6% high: 1.4%)."""
    step, case, theta, _df = drainage_run
    if step != "HOUR":
        pytest.skip("hourly steps only")
    t = np.arange(1, len(theta) + 1) / 24.0
    exact = campbell_drainage(
        t, DRAIN_THETA0, case.k_sat, case.porosity, case.pore_size_index, case.root_depth
    )
    assert np.abs(theta - exact).max() < 0.005 * (DRAIN_THETA0 - exact[-1])


@pytest.mark.parametrize("step", ["DAY", "HOUR"])
def test_small_watershed_baseflow_recession(tmp_path, benchmark_executables, step) -> None:  # noqa: ANN001
    """A small watershed's aquifer (initial storage 1 ft, no recharge)
    drains as a linear reservoir, baseflow ``c S`` taken from the storage
    at the start of each step (explicit): ``S_n = S0 (1 - c dt)^n``,
    within 0.5% of ``S0 exp(-c t)`` with hourly steps."""
    from pyiwfm.components.small_watershed import WatershedGWNode

    case = NativeRootZoneCase(precip=(), days=20, water_table=900.0, time_step=step)
    model = build_small_watershed_model(case)
    ws = model.small_watersheds.watersheds[1]
    # baseflow to a node on the model boundary (IWFM requires it)
    ws.gw_nodes = [WatershedGWNode(gw_node_id=1, is_baseflow=True, layer=1)]
    ws.initial_gw_storage, ws.baseflow_coeff = 1.0, 0.1
    model_dir = tmp_path / "SWShed"
    result = write_model(model, model_dir, stream_version="4.0")
    assert not result.errors, result.errors
    set_benchmark_gw_outputs(model_dir)
    run_model(model_dir, benchmark_executables)
    sw = BudgetReader(model_dir / "Results" / "SWShedBud.hdf").get_dataframe(0)
    dt = 1.0 / 24.0 if step == "HOUR" else 1.0
    n = np.arange(1, len(sw) + 1)
    store = sw["GW_END_STOR"].to_numpy() / ws.area
    np.testing.assert_allclose(store, (1.0 - ws.baseflow_coeff * dt) ** n, rtol=1e-9)
    np.testing.assert_allclose(sw["BASEFLOW"], sw["GW_BEGIN_STOR"] - sw["GW_END_STOR"], rtol=1e-9)
    np.testing.assert_allclose(sw["TOTAL_GW_INFLOW"], sw["BASEFLOW"], rtol=1e-12)
    if step == "HOUR":
        exact = np.exp(-ws.baseflow_coeff * n * dt)
        assert np.abs(store / exact - 1.0).max() < 0.005
