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
    inflow: float = 1.0e9  # cu.ft/day into the upstream end
    observation_radii: tuple[float, ...] = (100.0, 200.0, 300.0, 400.0)

    @property
    def streambed_conductance(self) -> float:
        """Hunt's lambda, conductance per unit stream length (ft/day)."""
        return self.bed_k * self.wetted_perimeter / self.bed_thickness


def build_stream_depletion_model(
    case: StreamDepletionCase,
) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The Hunt (1999) stream-depletion problem as an IWFM model.

    Returns the model and the x coordinates of the nodes on ``y = 0, x >= 0``.
    """
    from pyiwfm.components.stream import (
        AppStream,
        StreamInflow,
        StreamRating,
        StrmNode,
        StrmReach,
    )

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

    streams.add_inflow(StreamInflow(stream_node=ids[0], rates=case.inflow, name="upstream"))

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
    return model, axis[centre:]


@dataclass
class TransportCase:
    """1-D advection-dispersion: a continuous solute source in uniform flow.

    A strip ``length`` x ``width`` of square elements carries a uniform
    pore velocity ``v = K i / n`` (fixed heads at both ends, initial heads
    already at steady state). Sources across the strip at ``source_x``
    release ``conc * flow_rate / 1000`` of mass per day each (IWFM's
    Lagrangian source); the transport grid is one cell per element, and the
    concentrations averaged over its rows are 1-D.
    """

    kh: float = 100.0  # ft/day
    porosity: float = 0.3
    gradient: float = 0.003  # -> v = 1 ft/day
    thickness: float = 100.0  # ft
    dispersivity: float = 10.0  # ft, longitudinal
    transverse_ratio: float = 0.1  # horizontal transverse / longitudinal
    vertical_ratio: float = 0.01  # IWFM cannot run with 0 (see write_transport)
    length: float = 2000.0  # ft
    width: float = 100.0  # ft
    mesh_cell: float = 50.0  # ft, element size
    cell: float = 10.0  # ft, transport-grid size (DX = DY)
    source_x: float = 200.0  # ft
    source_conc: float = 100.0
    source_flow: float = 300.0  # cu.ft/day per source (mass only; no water is added)
    conc_factor: float = 1000.0  # FACTCONC
    n_parcels: int = 200_000
    days: int = 400
    output_every: int = 100  # days (NTSKIP)
    start: datetime = datetime(2000, 1, 1)

    @property
    def velocity(self) -> float:
        return self.kh * self.gradient / self.porosity

    @property
    def dispersion(self) -> float:
        return self.dispersivity * self.velocity

    @property
    def n_sources(self) -> int:
        return round(self.width / self.cell)

    @property
    def plateau(self) -> float:
        """Concentration behind the front: mass rate / water flux, in output units."""
        mass_per_day = self.n_sources * self.source_conc * self.source_flow / 1000.0
        water_per_day = self.porosity * self.velocity * self.width * self.thickness
        return self.conc_factor * mass_per_day / water_per_day


def build_transport_model(case: TransportCase, model_dir: Path) -> IWFMModel:
    """The 1-D transport problem as an IWFM model with coupled solute transport.

    *model_dir* is where the model will be written (the concentration
    output file is named relative to it).
    """
    from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp
    from pyiwfm.io.transport.config import (
        COUPLED,
        LAGRANGIAN,
        AquiferPropertyData,
        CommonDataConfig,
        DispersivityData,
        LagrangianSoluteConfig,
        Point3D,
        SoluteSource,
        SoluteTransportConfig,
        TransportConfig,
    )

    # The mesh extends one element beyond the transport domain on every
    # side. IWFM looks up a parcel's element before reflecting it at the
    # transport-domain edge; a parcel dispersed past the edge of the *mesh*
    # is in no element, and that error ends the step for every parcel after
    # it in the list (they are neither moved nor counted). It also makes
    # every node in the transport domain an interior node: IWFM's nodal
    # velocity is twice the Darcy flux at interior nodes of a regular quad
    # mesh but equal to it at boundary nodes (Class_GWZBudget ComputeVelocity).
    m = case.mesh_cell
    xs = np.arange(-m, case.length + m + m / 2, m)
    ys = np.arange(-m, case.width + m + m / 2, m)
    mesh = quad_mesh(xs, ys)
    n = mesh.n_nodes
    # Two identical layers; the solute stays in layer 1. IWFM's parcel layer
    # search (Get_LP_Layer) never returns the bottom layer: in a one-layer
    # model every parcel is "outside the transport domain" (the error is
    # dropped, so each step keeps one parcel), and with more layers parcels
    # in the bottom layer are counted in the layer above.
    top, bottom = 1000.0, 1000.0 - case.thickness
    strat = Stratigraphy(
        n_layers=2,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),
        top_elev=np.tile([top, bottom], (n, 1)),
        bottom_elev=np.tile([bottom, bottom - case.thickness], (n, 1)),
        active_node=np.ones((n, 2), dtype=bool),
    )
    gw = AppGW(n_nodes=n, n_layers=2, n_elements=mesh.n_elements)
    ones = np.ones((n, 2))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=2,
        kh=ones * case.kh,
        kv=ones * case.kh,
        specific_storage=ones * 1e-6,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * case.kh,
    )
    # Confined, and already at the steady linear profile
    h_right = top + 20.0
    node_x = np.array([mesh.nodes[i].x for i in range(1, n + 1)])
    heads = h_right + case.gradient * (case.length - node_x)
    gw.heads = np.column_stack([heads, heads])
    nx = len(xs)
    left = [j * nx + 1 for j in range(len(ys))]
    right = [j * nx + nx for j in range(len(ys))]
    gw.boundary_conditions = [
        BoundaryCondition(
            id=layer,
            bc_type="specified_head",
            nodes=left + right,
            values=[float(heads[i - 1]) for i in left + right],
            layer=layer,
        )
        for layer in (1, 2)
    ]

    begin = format_iwfm_timestamp(case.start)
    end = format_iwfm_timestamp(case.start + timedelta(days=case.days))
    z_mid = 0.5 * (top + bottom)
    sources = [
        SoluteSource(
            x=case.source_x,
            y=(k + 0.5) * case.cell,
            z=z_mid,
            concentration=case.source_conc,
            flow_rate=case.source_flow,
            start=begin,
            end=end,
        )
        for k in range(case.n_sources)
    ]
    transport = TransportConfig(
        common=CommonDataConfig(
            coupling_option=COUPLED,
            porosity=AquiferPropertyData(option=1, layer_values=[case.porosity] * 2),
        ),
        solute=SoluteTransportConfig(
            solution_type=LAGRANGIAN,
            dispersivity=DispersivityData(
                option=1,
                layer_values=[case.dispersivity] * 2,
                horizontal_ratio=case.transverse_ratio,
                vertical_ratio=case.vertical_ratio,
            ),
            initial_concentration=AquiferPropertyData(option=1, layer_values=[0.0, 0.0]),
            lagrangian=LagrangianSoluteConfig(
                output_skip=case.output_every,
                begin_date=begin,
                end_date=end,
                dx=case.cell,  # DX = DY: IWFM swaps them when counting cells
                dy=case.cell,
                lower_left=Point3D(0.0, 0.0, bottom - case.thickness),
                upper_right=Point3D(case.length, case.width, top),
                n_parcels=case.n_parcels,
                concentration_factor=case.conc_factor,
                sources=sources,
                output_file=model_dir / "Results" / "SoluteConc.out",
            ),
        ),
    )

    model = IWFMModel(
        name="Transport1D",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "DAY",
            "convergence_tolerance": 1e-6,
        },
    )
    model.transport = transport
    return model


def read_element_velocities(
    model_dir: Path,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Element centroids and layer-1 velocities at the first time step from
    IWFM's GW cell velocity output (``Results/GWVelocities.out``).

    Returns ``(centroids (n, 2), vx (n,), vy (n,))``, velocities as IWFM
    writes them (Darcy flux, before division by porosity).
    """
    lines = (model_dir / "Results" / "GWVelocities.out").read_text().splitlines()
    cents: dict[int, tuple[float, float]] = {}
    vel: dict[int, tuple[float, float]] = {}
    in_data = False
    for line in lines:
        if not line.strip() or line.lstrip().startswith("*"):
            if in_data:
                break
            continue
        parts = line.split()
        if "/" in parts[0]:  # first row of the first time step
            if in_data:
                break
            in_data = True
            parts = parts[1:]
        if in_data:
            if len(parts) < 4:
                break
            vel[int(parts[0])] = (float(parts[1]), float(parts[2]))
        elif len(parts) == 3:
            cents[int(parts[0])] = (float(parts[1]), float(parts[2]))
    ids = sorted(vel)
    return (
        np.array([cents[i] for i in ids]),
        np.array([vel[i][0] for i in ids]),
        np.array([vel[i][1] for i in ids]),
    )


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


@dataclass
class TerzaghiCase:
    """A doubly drained clay interbed in a confined aquifer whose head drops
    by ``head_drop`` at time zero and is then held (Terzaghi consolidation).

    The aquifer is one layer held at a specified head at every node of a
    small mesh, so it only acts as the drained boundary of the interbeds
    (IWFM v5.0 delay interbeds at every node). The interbeds start at
    their preconsolidation head, so all compaction is inelastic.

    IWFM thins the interbed as it compacts (finite strain), so the strain
    ``Ss * dh`` is kept at 0.1%. Compaction (0.02 ft) is read from the GW
    budget's cumulative subsidence volume: the hydrograph file has three
    significant digits only.
    """

    interbed_thickness: float = 20.0  # ft, one interbed (b); drains both faces
    n_interbeds: float = 1.0  # NEQ
    # Must exceed NEQ * b: the fork subtracts all NEQ interbeds from the
    # aquifer thickness and stops at startup otherwise
    aquifer_thickness: float = 100.0  # ft
    inelastic_ss: float = 1.0e-4  # 1/ft, skeletal inelastic specific storage
    elastic_ss: float = 1.0e-6  # 1/ft
    # IWFM reads the interbed Kv as length per simulation time step (no
    # time unit, no conversion): ft/day with daily steps -> cv = 1 ft2/day
    interbed_kv: float = 1.0e-4
    # Fork only (TUNITKV): the time unit interbed_kv is given in; the fork
    # converts it to the time step's. Blank: per time step.
    kv_time_unit: str = ""
    head_drop: float = 10.0  # ft
    interbed_dz: float = 0.5  # ft, IWFM sub-layer target thickness
    mesh_cell: float = 1000.0  # ft
    days: int = 300
    start: datetime = datetime(2000, 1, 1)

    @property
    def consolidation_coefficient(self) -> float:
        return self.interbed_kv / self.inelastic_ss

    @property
    def ultimate_compaction(self) -> float:
        return self.inelastic_ss * self.interbed_thickness * self.head_drop * self.n_interbeds

    @property
    def area(self) -> float:
        return (2.0 * self.mesh_cell) ** 2


def build_terzaghi_model(case: TerzaghiCase) -> IWFMModel:
    """The Terzaghi problem as an IWFM model with v5.0 delay interbeds."""
    from pyiwfm.components.groundwater import NodeSubsidence
    from pyiwfm.io.groundwater.subsidence import (
        SubsidenceHydrographSpec,
        subsidence_config_from_nodes,
    )

    axis = np.array([0.0, 1.0, 2.0]) * case.mesh_cell
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    top = 1000.0
    bottom = top - case.aquifer_thickness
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
        kh=ones * 10.0,
        kv=ones * 10.0,
        specific_storage=ones * 1.0e-6,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * 10.0,
    )
    # Heads stay above the layer top: IWFM scales the interbed thickness by
    # the saturated fraction of the layer otherwise
    h0 = top + 100.0
    gw.heads = np.full((n, 1), h0)
    node_ids = sorted(mesh.nodes)
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1,
            bc_type="specified_head",
            nodes=list(node_ids),
            values=[h0 - case.head_drop] * n,
            layer=1,
        )
    ]
    gw.node_subsidence = [
        NodeSubsidence(
            node_id=nid,
            elastic_sc=[case.elastic_ss],
            inelastic_sc=[case.inelastic_ss],
            interbed_thick=[case.interbed_thickness],
            interbed_thick_min=[0.0],
            # Above any head: IWFM lowers it to the initial interbed head
            precompact_head=[h0 + 1000.0],
            kv_sub=[case.interbed_kv],
            n_eq=[case.n_interbeds],
        )
        for nid in node_ids
    ]
    centre = node_ids[len(node_ids) // 2]
    gw.subsidence_config = subsidence_config_from_nodes(
        gw.node_subsidence,
        interbed_dz=case.interbed_dz,
        output_unit="FEET",
        hydrograph_specs=[
            SubsidenceHydrographSpec(id=1, hydtyp=1, layer=1, x=float(centre), name="CENTRE")
        ],
        hydrograph_output_file="..\\Results\\Subsidence.out",
        # IWFM applies the specified head to the initial heads, so the
        # interbeds would start at the lowered head: give their heads
        # before the drop explicitly
        initial_heads=np.full((n, 1), h0),
        kv_time_unit=case.kv_time_unit,
    )

    return IWFMModel(
        name="Terzaghi",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": 1,
            "time_step_unit": "DAY",
            "convergence_tolerance": 1e-8,
        },
    )


def read_subsidence_hydrograph(model_dir: Path) -> NDArray[np.float64]:
    """Cumulative subsidence per time step from ``Results/Subsidence.out``
    (first hydrograph column)."""
    rows = []
    for line in (model_dir / "Results" / "Subsidence.out").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("*"):
            continue
        rows.append(float(line.split()[1]))
    return np.array(rows)
