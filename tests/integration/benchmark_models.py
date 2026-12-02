"""Benchmark models built with pyiwfm's own API and run with IWFM.

Each builder returns an :class:`~pyiwfm.core.model.IWFMModel` assembled in
Python (mesh, stratigraphy, groundwater) — not read from files — so a
benchmark exercises pyiwfm's writers, IWFM, and pyiwfm's output readers
together, and the results are compared with an analytical solution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyiwfm.components.groundwater import (
    AppGW,
    AquiferParameters,
    BoundaryCondition,
    HydrographLocation,
)
from pyiwfm.core.mesh import AppGrid, Element, Node, Subregion
from pyiwfm.core.model import IWFMModel
from pyiwfm.core.stratigraphy import Stratigraphy
from pyiwfm.runner.executables import IWFMExecutables
from pyiwfm.runner.runner import IWFMRunner


def graded_axis(first: float, growth: float, extent: float) -> NDArray[np.float64]:
    """Coordinates symmetric about 0: spacing *first* at the centre, growing
    by *growth* per cell until *extent* is reached."""
    pos = [0.0]
    step = first
    while pos[-1] < extent:
        pos.append(min(pos[-1] + step, extent))
        step *= growth
    half = np.array(pos)
    return np.concatenate([-half[:0:-1], half])


def quad_mesh(xs: NDArray[np.float64], ys: NDArray[np.float64]) -> AppGrid:
    """Quadrilateral mesh on the tensor grid *xs* x *ys* (one subregion)."""
    nx, ny = len(xs), len(ys)
    nodes = {}
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            nid = j * nx + i + 1
            nodes[nid] = Node(id=nid, x=float(x), y=float(y))
    elements = {}
    eid = 1
    for j in range(ny - 1):
        for i in range(nx - 1):
            n1 = j * nx + i + 1
            elements[eid] = Element(
                id=eid, vertices=(n1, n1 + 1, n1 + 1 + nx, n1 + nx), subregion=1
            )
            eid += 1
    mesh = AppGrid(nodes=nodes, elements=elements, subregions={1: Subregion(id=1, name="Domain")})
    mesh.compute_connectivity()
    mesh.compute_areas()
    return mesh


@dataclass
class TheisCase:
    """A confined aquifer pumped at a constant rate from one node."""

    kh: float = 10.0  # ft/day
    thickness: float = 100.0  # ft
    ss: float = 1.0e-5  # 1/ft
    q: float = 10_000.0  # cu.ft/day, pumped
    extent: float = 8_000.0  # half-width of the square domain, ft
    # Uniform 100 ft mesh. On a graded tensor mesh (5 ft at the well,
    # x1.15 per cell, element aspect ratios up to ~140 along the axes)
    # IWFM's drawdowns were 80-90% below Theis; a uniform mesh is within ~1%.
    first_spacing: float = 100.0  # ft, at the well
    growth: float = 1.0
    days: int = 5
    observation_radii: tuple[float, ...] = (100.0, 200.0, 500.0, 1000.0, 2000.0)
    start: datetime = datetime(2000, 1, 1)

    @property
    def transmissivity(self) -> float:
        return self.kh * self.thickness

    @property
    def storativity(self) -> float:
        return self.ss * self.thickness


def build_theis_model(case: TheisCase) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The Theis problem as an IWFM model.

    Returns the model and the x coordinates of the nodes on the ray
    ``y = 0, x >= 0`` (the well is the node at the origin).
    """
    axis = graded_axis(case.first_spacing, case.growth, case.extent)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    top, bottom = 1000.0, 1000.0 - case.thickness

    # IWFM treats a layer whose top is the ground surface as unconfined
    # (storage = Sy); a 50 ft confining unit above keeps storage = Ss * b.
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),
        top_elev=np.full((n, 1), top),
        bottom_elev=np.full((n, 1), bottom),
        active_node=np.ones((n, 1), dtype=bool),
    )

    gw = AppGW(n_nodes=n, n_layers=1, n_elements=mesh.n_elements)
    ones = np.ones((n, 1))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=1,
        kh=ones * case.kh,
        kv=ones * case.kh,
        specific_storage=ones * case.ss,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * case.kh,
    )
    # Heads well above the aquifer top keep it confined (storage = Ss * b)
    gw.heads = np.full((n, 1), top + 100.0)

    centre = len(axis) // 2
    well_node = centre * len(axis) + centre + 1
    gw.boundary_conditions.append(
        BoundaryCondition(
            id=1, bc_type="specified_flow", nodes=[well_node], values=[-case.q], layer=1
        )
    )

    # Head hydrographs at the observation radii (east of the well)
    for r in case.observation_radii:
        i = centre + int(np.argmin(np.abs(axis[centre:] - r)))
        gw.hydrograph_locations.append(
            HydrographLocation(
                node_id=centre * len(axis) + i + 1,
                layer=1,
                x=float(axis[i]),
                y=0.0,
                name=f"OBS_R{int(r)}",
            )
        )

    model = IWFMModel(
        name="Theis",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "HOUR",
            "convergence_tolerance": 1e-6,
        },
    )
    return model, axis[centre:]


@dataclass
class HantushCase(TheisCase):
    """A leaky confined aquifer (layer 2) pumped at a constant rate, under an
    aquitard (no storage) over a source bed whose head does not change.

    The source bed is layer 1 with a huge specific yield, so its head moves
    by well under 0.001 ft. A specified head at every layer-1 node does the
    same, but IWFM 2026 then takes ~190 s instead of ~20 s for this run.
    """

    aquitard_thickness: float = 10.0  # ft
    aquitard_kv: float = 0.01  # ft/day -> B = sqrt(T b'/K') = 1000 ft
    # Vertical conductivity of both aquifer layers: high, so IWFM's leakance
    # (which adds half of each layer's thickness / Kv to b'/K') is b'/K'.
    layer_kv: float = 1.0e4
    source_thickness: float = 50.0  # ft, layer 1
    source_sy: float = 1.0e4  # storage per ft of head in layer 1 (unphysical on purpose)
    observation_radii: tuple[float, ...] = (100.0, 200.0, 500.0, 1000.0, 2000.0, 3000.0)

    @property
    def leakage_factor(self) -> float:
        return float(np.sqrt(self.transmissivity * self.aquitard_thickness / self.aquitard_kv))


def build_hantush_model(case: HantushCase) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The Hantush–Jacob leaky-aquifer problem as a two-layer IWFM model.

    Returns the model and the x coordinates of the nodes on the ray
    ``y = 0, x >= 0`` (the well is the layer-2 node at the origin).
    """
    axis = graded_axis(case.first_spacing, case.growth, case.extent)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    gse = 1100.0
    l1_bottom = gse - case.source_thickness
    l2_top = l1_bottom - case.aquitard_thickness
    l2_bottom = l2_top - case.thickness
    strat = Stratigraphy(
        n_layers=2,
        n_nodes=n,
        gs_elev=np.full(n, gse),
        top_elev=np.tile([gse, l2_top], (n, 1)),
        bottom_elev=np.tile([l1_bottom, l2_bottom], (n, 1)),
        active_node=np.ones((n, 2), dtype=bool),
    )

    gw = AppGW(n_nodes=n, n_layers=2, n_elements=mesh.n_elements)
    ones = np.ones((n, 2))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=2,
        kh=ones * case.kh,
        kv=ones * case.layer_kv,
        specific_storage=ones * case.ss,
        # Layer 1's top is the ground surface, so IWFM uses Sy for its storage
        specific_yield=np.tile([case.source_sy, 0.1], (n, 1)),
        # Aquitard above each layer: none above layer 1 (thickness 0)
        aquitard_kv=np.tile([case.layer_kv, case.aquitard_kv], (n, 1)),
    )
    h0 = gse + 100.0
    gw.heads = np.full((n, 2), h0)

    centre = len(axis) // 2
    well_node = centre * len(axis) + centre + 1
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1, bc_type="specified_flow", nodes=[well_node], values=[-case.q], layer=2
        ),
    ]
    for r in case.observation_radii:
        i = centre + int(np.argmin(np.abs(axis[centre:] - r)))
        gw.hydrograph_locations.append(
            HydrographLocation(
                node_id=centre * len(axis) + i + 1,
                layer=2,
                x=float(axis[i]),
                y=0.0,
                name=f"OBS_R{int(r)}",
            )
        )

    model = IWFMModel(
        name="Hantush",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "HOUR",
            "convergence_tolerance": 1e-6,
        },
    )
    return model, axis[centre:]


@dataclass
class StreamDepletionCase(TheisCase):
    """A well pumping a confined aquifer next to a straight stream.

    The stream runs along ``x = stream_distance`` over the whole domain and
    is connected to the aquifer through a streambed of conductance
    ``lambda = K' w / b'`` per unit length (Hunt, 1999). Its stage stays at
    the initial head: the inflow is huge and the rating table puts it at
    exactly ``stage_depth`` above the bed, so depletion changes it by
    ~1e-4 ft. The bed sits ``stage_depth`` below the initial head, so the
    drawn-down aquifer stays connected.
    """

    stream_distance: float = 500.0  # ft, well to stream
    bed_k: float = 1.0  # ft/day
    bed_thickness: float = 2.0  # ft
    wetted_perimeter: float = 20.0  # ft
    stage_depth: float = 10.0  # ft
    inflow: float = 1.0e9  # cu.ft/day at the upstream end
    observation_radii: tuple[float, ...] = (100.0, 200.0, 300.0, 400.0)

    @property
    def streambed_conductance(self) -> float:
        """Hunt's lambda, conductance per unit stream length (ft/day)."""
        return self.bed_k * self.wetted_perimeter / self.bed_thickness


def build_stream_depletion_model(
    case: StreamDepletionCase, inflow_file: Path
) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The Hunt (1999) stream-depletion problem as an IWFM model.

    *inflow_file* is where the stream inflow time series is written; the
    model's ``source_files`` point at it, so :func:`write_model` copies it.
    Returns the model and the x coordinates of the nodes on ``y = 0, x >= 0``.
    """
    from pyiwfm.components.stream import AppStream, StreamRating, StrmNode, StrmReach
    from pyiwfm.io.timeseries.writer import (
        IWFMTimeSeriesDataWriter,
        make_stream_inflow_ts_config,
    )
    from pyiwfm.templates.engine import TemplateEngine

    axis = graded_axis(case.first_spacing, case.growth, case.extent)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    top, bottom = 1000.0, 1000.0 - case.thickness
    h0 = top + 100.0
    # Confined (GSE above the aquifer top), and the stream bed below GSE
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + 200.0),
        top_elev=np.full((n, 1), top),
        bottom_elev=np.full((n, 1), bottom),
        active_node=np.ones((n, 1), dtype=bool),
    )
    gw = AppGW(n_nodes=n, n_layers=1, n_elements=mesh.n_elements)
    ones = np.ones((n, 1))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=1,
        kh=ones * case.kh,
        kv=ones * case.kh,
        specific_storage=ones * case.ss,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * case.kh,
    )
    gw.heads = np.full((n, 1), h0)

    nx = len(axis)
    centre = nx // 2
    well_node = centre * nx + centre + 1
    gw.boundary_conditions.append(
        BoundaryCondition(
            id=1, bc_type="specified_flow", nodes=[well_node], values=[-case.q], layer=1
        )
    )
    for r in case.observation_radii:
        i = centre + int(np.argmin(np.abs(axis[centre:] - r)))
        gw.hydrograph_locations.append(
            HydrographLocation(
                node_id=centre * nx + i + 1, layer=1, x=float(axis[i]), y=0.0, name=f"OBS_R{int(r)}"
            )
        )

    # Stream: one reach up the column of nodes at x = stream_distance,
    # flowing from y = -extent to y = +extent, leaving the model
    col = centre + int(np.argmin(np.abs(axis[centre:] - case.stream_distance)))
    streams = AppStream(conductivity_time_unit="1DAY")
    rating = StreamRating(
        stages=np.array([0.0, case.stage_depth, 2.0 * case.stage_depth]),
        flows=np.array([0.0, case.inflow, 2.0 * case.inflow]),
    )
    ids = []
    for j in range(nx):
        sid = j + 1
        gw_node = j * nx + col + 1
        nd = mesh.nodes[gw_node]
        streams.add_node(
            StrmNode(
                id=sid,
                x=nd.x,
                y=nd.y,
                reach_id=1,
                gw_node=gw_node,
                bottom_elev=h0 - case.stage_depth,
                wetted_perimeter=case.wetted_perimeter,
                conductivity=case.bed_k,
                bed_thickness=case.bed_thickness,
                rating=rating,
            )
        )
        ids.append(sid)
    streams.add_reach(
        StrmReach(
            id=1,
            upstream_node=ids[0],
            downstream_node=ids[-1],
            name="Stream",
            nodes=ids,
            outflow_destination=("boundary", 0),
        )
    )

    inflow_file.parent.mkdir(parents=True, exist_ok=True)
    # IWFM reads inflow rates per simulation time step (here per hour); the
    # rating table has its own time unit (1DAY, below)
    ts = make_stream_inflow_ts_config(
        ncol=1,
        nfq=1,
        dates=["09/30/2100_24:00"],  # one record: constant through the run
        data=np.array([[case.inflow / 24.0]]),
        column_mapping=[f"     1      {ids[0]}"],
        column_header="ID    IRST (Stream node ID, Reach ID)",
        data_fmt="%16.1f",
    )
    IWFMTimeSeriesDataWriter(TemplateEngine()).write(ts, inflow_file)

    model = IWFMModel(
        name="StreamDepletion",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        streams=streams,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "HOUR",
            "convergence_tolerance": 1e-6,
            "stream_rating_factors": [1.0, 1.0, "1DAY"],
        },
    )
    model.source_files["stream_inflow_ts"] = inflow_file
    return model, axis[centre:]


_BENCHMARK_GW_OUTPUTS = {
    # Never read by the benchmarks, and ~0.9 GB on a 26,000-node mesh with
    # hourly steps: blank (IWFM skips an output whose file name is blank)
    "VELOUTFL": "",
    "HTPOUTFL": "",
    "ZBUDFL": "",
    # Volumes in cu.ft: in ac.ft with two decimals an hour of a 10,000
    # cu.ft/day well (0.0096 ac.ft) does not show in VerticalFlow.out
    "FACTVLOU": "1.0",
    "UNITVLOU": "cu.ft.",
}


def set_benchmark_gw_outputs(model_dir: Path) -> None:
    """Adjust the GW main file's output options for a benchmark run."""
    gw_main = model_dir / "Simulation" / "GW" / "GW_MAIN.dat"
    lines = gw_main.read_text().splitlines()
    for i, line in enumerate(lines):
        value, sep, tag = line.partition(" / ")
        key = tag.split()[0] if sep and tag.split() else ""
        if key in _BENCHMARK_GW_OUTPUTS:
            new = _BENCHMARK_GW_OUTPUTS[key]
            lines[i] = f"          {new}".ljust(len(value)) + sep + tag
    gw_main.write_text("\n".join(lines) + "\n")


def read_vertical_flow(model_dir: Path) -> NDArray[np.float64]:
    """Per-step flow from layer 2 up to layer 1 (one region) from
    ``VerticalFlow.out``; negative when water moves down."""
    rows = []
    for line in (model_dir / "Results" / "VerticalFlow.out").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("*"):
            continue
        rows.append(float(line.split()[1]))
    return np.array(rows)


def run_model(model_dir: Path, exes: IWFMExecutables) -> None:
    """Run the PreProcessor and Simulation of a model written by pyiwfm."""
    runner = IWFMRunner(executables=exes)
    pp = runner.run_preprocessor(model_dir / "Preprocessor" / "Preprocessor.in", timeout=300)
    assert pp.success, f"PreProcessor failed: {pp.errors[:5]}"
    sim = runner.run_simulation(model_dir / "Simulation" / "Simulation_MAIN.IN", timeout=900)
    assert sim.success, f"Simulation failed: {sim.errors[:5]}"


def node_ids_on_ray(model: IWFMModel, xs: NDArray[np.float64]) -> list[int]:
    """IDs of the nodes at (x, 0) for each x in *xs*."""
    lookup = {(round(nd.x, 6), round(nd.y, 6)): nid for nid, nd in model.mesh.nodes.items()}
    return [lookup[(round(float(x), 6), 0.0)] for x in xs]
