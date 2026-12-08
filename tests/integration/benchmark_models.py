"""Benchmark models built with pyiwfm's own API and run with IWFM.

Each builder returns an :class:`~pyiwfm.core.model.IWFMModel` assembled in
Python (mesh, stratigraphy, groundwater) — not read from files — so a
benchmark exercises pyiwfm's writers, IWFM, and pyiwfm's output readers
together, and the results are compared with an analytical solution.
"""

from __future__ import annotations

import math
import os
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


def build_theis_model(
    case: TheisCase, as_well: bool = False
) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The Theis problem as an IWFM model.

    Returns the model and the x coordinates of the nodes on the ray
    ``y = 0, x >= 0`` (the well is the node at the origin). ``as_well``:
    the pumping is a well screened over the aquifer (well and pumping data
    files) instead of a specified-flow boundary condition. IWFM shares a
    well's pumping equally among the nodes of the element it is in, so the
    well is at the centre of the element north-east of the origin,
    ``(spacing / 2, spacing / 2)``.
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
    if as_well:
        from pyiwfm.components.groundwater import Well

        gw.add_well(
            Well(
                id=1,
                x=case.first_spacing / 2.0,
                y=case.first_spacing / 2.0,
                element=0,
                name="THEIS",
                top_screen=top,
                bottom_screen=bottom,
                radius=0.5,
                pump_rate=case.q,  # pumping positive
                pump_column=1,
                dist_method=0,
                dest_type=0,  # outside the model
            )
        )
    else:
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
class TwoAquiferCase(TheisCase):
    """Two confined aquifers coupled through an aquitard (no storage), the
    lower one (layer 2) pumped at a constant rate: Neuman & Witherspoon
    (1969) without aquitard storage, i.e. Hantush (1967).

    Unlike Hantush-Jacob, the unpumped aquifer draws down too. IWFM
    aquitards have no storage, so this is the form IWFM can reproduce.
    """

    # Upper aquifer (layer 1), under a confining unit
    upper_kh: float = 10.0  # ft/day
    upper_thickness: float = 100.0  # ft -> T1 = 1000 ft^2/day
    upper_ss: float = 1.0e-5  # 1/ft -> S1 = 1e-3
    # Lower aquifer (layer 2, pumped): kh, thickness, ss of TheisCase
    thickness: float = 50.0  # -> T2 = 500 ft^2/day, S2 = 5e-4
    aquitard_thickness: float = 10.0  # ft
    aquitard_kv: float = 0.01  # ft/day -> leakance c = 1e-3 1/day
    # Aquifer Kv: high, so IWFM's leakance (which adds half of each layer's
    # thickness / Kv to b'/K') is b'/K'
    layer_kv: float = 1.0e4
    confining_thickness: float = 50.0  # ft, above layer 1
    observation_radii: tuple[float, ...] = (100.0, 200.0, 500.0, 1000.0, 2000.0)

    @property
    def upper_transmissivity(self) -> float:
        return self.upper_kh * self.upper_thickness

    @property
    def upper_storativity(self) -> float:
        return self.upper_ss * self.upper_thickness

    @property
    def leakance(self) -> float:
        return self.aquitard_kv / self.aquitard_thickness


def build_two_aquifer_model(case: TwoAquiferCase) -> tuple[IWFMModel, NDArray[np.float64]]:
    """The two-aquifer problem as a two-layer IWFM model.

    Hydrographs at the observation radii in both layers (layer 1 first).
    Returns the model and the x coordinates of the nodes on the ray
    ``y = 0, x >= 0`` (the well is the layer-2 node at the origin).
    """
    axis = graded_axis(case.first_spacing, case.growth, case.extent)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    l1_top = 1000.0
    gse = l1_top + case.confining_thickness  # layer 1 confined (storage Ss b)
    l1_bottom = l1_top - case.upper_thickness
    l2_top = l1_bottom - case.aquitard_thickness
    l2_bottom = l2_top - case.thickness
    strat = Stratigraphy(
        n_layers=2,
        n_nodes=n,
        gs_elev=np.full(n, gse),
        top_elev=np.tile([l1_top, l2_top], (n, 1)),
        bottom_elev=np.tile([l1_bottom, l2_bottom], (n, 1)),
        active_node=np.ones((n, 2), dtype=bool),
    )

    gw = AppGW(n_nodes=n, n_layers=2, n_elements=mesh.n_elements)
    ones = np.ones((n, 2))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=2,
        kh=np.tile([case.upper_kh, case.kh], (n, 1)),
        kv=ones * case.layer_kv,
        specific_storage=np.tile([case.upper_ss, case.ss], (n, 1)),
        specific_yield=ones * 0.1,
        # Aquitard above each layer: the confining unit (no layer above, so
        # unused) and the aquitard between the aquifers
        aquitard_kv=np.tile([case.layer_kv, case.aquitard_kv], (n, 1)),
    )
    gw.heads = np.full((n, 2), gse + 100.0)  # both confined

    centre = len(axis) // 2
    well_node = centre * len(axis) + centre + 1
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1, bc_type="specified_flow", nodes=[well_node], values=[-case.q], layer=2
        ),
    ]
    for layer in (1, 2):
        for r in case.observation_radii:
            i = centre + int(np.argmin(np.abs(axis[centre:] - r)))
            gw.hydrograph_locations.append(
                HydrographLocation(
                    node_id=centre * len(axis) + i + 1,
                    layer=layer,
                    x=float(axis[i]),
                    y=0.0,
                    name=f"L{layer}_R{int(r)}",
                )
            )

    model = IWFMModel(
        name="TwoAquifers",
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
class RechargeMoundCase(TheisCase):
    """Uniform recharge over a rectangle of a confined aquifer: the head
    rises in a mound (Hantush 1967, linear form; exact for constant T, S).

    The recharge is element "pumping" with a negative rate (IWFM: a positive
    value in the pumping file) on every element of the rectangle, one data
    column shared out by element area (IOPTSK = 1).
    """

    recharge: float = 0.01  # ft/day
    half_x: float = 500.0  # ft; the rectangle is |x| < 500, |y| < 300 ...
    half_y: float = 300.0  # ... on element edges of the 100 ft mesh
    observation_points: tuple[tuple[float, float], ...] = (
        (0.0, 0.0),
        (300.0, 0.0),
        (500.0, 0.0),
        (700.0, 0.0),
        (1000.0, 0.0),
        (2000.0, 0.0),
        (0.0, 300.0),
        (0.0, 600.0),
        (500.0, 300.0),
    )

    @property
    def recharge_rate(self) -> float:
        """Total recharge, cu.ft/day."""
        return self.recharge * 4.0 * self.half_x * self.half_y


def build_recharge_mound_model(case: RechargeMoundCase) -> IWFMModel:
    """The recharge-mound problem as a one-layer IWFM model with hydrographs
    at ``case.observation_points``."""
    from pyiwfm.components.groundwater import ElementPumping

    axis = graded_axis(case.first_spacing, case.growth, case.extent)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    top, bottom = 1000.0, 1000.0 - case.thickness
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),  # confining unit: storage Ss * b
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
    gw.heads = np.full((n, 1), top + 100.0)

    tol = 1e-6
    for eid, elem in mesh.elements.items():
        xs = [mesh.nodes[v].x for v in elem.vertices]
        ys = [mesh.nodes[v].y for v in elem.vertices]
        inside = (
            min(xs) >= -case.half_x - tol
            and max(xs) <= case.half_x + tol
            and min(ys) >= -case.half_y - tol
            and max(ys) <= case.half_y + tol
        )
        if inside:
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            gw.element_pumping.append(
                ElementPumping(
                    element_id=eid,
                    layer=1,
                    pump_rate=-case.recharge * area,  # negative: recharge
                    pump_column=1,
                    pump_fraction=1.0,
                    dist_method=1,  # share the column by element area
                    layer_factors=[1.0],
                    dest_type=0,  # "outside the model": no irrigation fraction needed
                )
            )

    lookup = {(round(nd.x, 6), round(nd.y, 6)): nid for nid, nd in mesh.nodes.items()}
    for x, y in case.observation_points:
        gw.hydrograph_locations.append(
            HydrographLocation(
                node_id=lookup[(round(x, 6), round(y, 6))],
                layer=1,
                x=x,
                y=y,
                name=f"OBS_{int(x)}_{int(y)}",
            )
        )

    return IWFMModel(
        name="RechargeMound",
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


@dataclass
class TidalCase:
    """A semi-infinite confined aquifer (a long 1-D strip) whose boundary
    head follows a sine from rest (Ferris 1951): time-varying specified
    heads and storage. Amplitude damps as exp(-a x), the lag grows as a x."""

    kh: float = 10.0  # ft/day
    thickness: float = 100.0  # ft -> T = 1000 ft^2/day
    ss: float = 1.0e-5  # 1/ft -> S = 1e-3; damping length 1/a = 564 ft
    amplitude: float = 1.0  # ft
    period: float = 1.0  # day
    length: float = 8_000.0  # ft (~14 damping lengths)
    spacing: float = 50.0  # ft, square elements one cell wide
    days: int = 5
    steps_per_hour: int = 1
    observation_x: tuple[float, ...] = (100.0, 300.0, 600.0, 1000.0, 1500.0)
    start: datetime = datetime(2000, 1, 1)

    @property
    def transmissivity(self) -> float:
        return self.kh * self.thickness

    @property
    def storativity(self) -> float:
        return self.ss * self.thickness


def build_tidal_model(case: TidalCase) -> IWFMModel:
    """The Ferris problem: specified head ``h0 + A sin(2 pi t / P)`` at
    ``x = 0`` (a :class:`BCTimeSeries` column, hourly records), hydrographs
    at ``case.observation_x`` (y = 0)."""
    from pyiwfm.components.groundwater import BCTimeSeries

    xs = np.arange(0.0, case.length + case.spacing / 2, case.spacing)
    ys = np.array([0.0, case.spacing])
    mesh = quad_mesh(xs, ys)
    n = mesh.n_nodes
    top, bottom = 1000.0, 1000.0 - case.thickness
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),  # confining unit: storage Ss * b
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
    h0 = top + 100.0
    gw.heads = np.full((n, 1), h0)

    nx = len(xs)
    boundary = [1, nx + 1]  # x = 0, both rows
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1,
            bc_type="specified_head",
            nodes=boundary,
            values=[h0, h0],
            layer=1,
            ts_column=1,
        )
    ]
    step_minutes = 60 // case.steps_per_hour
    n_steps = case.days * 24 * case.steps_per_hour
    times = [case.start + timedelta(minutes=step_minutes * k) for k in range(1, n_steps + 1)]
    t_days = np.arange(1, n_steps + 1) * step_minutes / 1440.0
    heads = h0 + case.amplitude * np.sin(2.0 * np.pi * t_days / case.period)
    gw.bc_time_series = BCTimeSeries(times=times, values=heads[:, None])

    for x in case.observation_x:
        i = int(round(x / case.spacing))
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=i + 1, layer=1, x=float(xs[i]), y=0.0, name=f"X{int(x)}")
        )

    return IWFMModel(
        name="Tidal",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata={
            "start_date": case.start.isoformat(),
            "end_date": (case.start + timedelta(days=case.days)).isoformat(),
            "time_step_length": step_minutes if step_minutes < 60 else 1,
            "time_step_unit": "MIN" if step_minutes < 60 else "HOUR",
            "convergence_tolerance": 1e-6,
        },
    )


@dataclass
class StreamStageCase(TidalCase):
    """A semi-infinite confined aquifer (1-D strip) on one bank of a stream
    whose stage rises by ``rise`` at t = 0 (Hall & Moench 1972): the aquifer
    is connected through a streambed of conductance ``K' w / b'`` per unit
    length. The stage is held by a huge inflow and the rating table (as in
    the Hunt benchmark); the aquifer starts at the old stage."""

    rise: float = 1.0  # ft
    bed_k: float = 0.1  # ft/day
    bed_thickness: float = 2.0  # ft
    wetted_perimeter: float = 20.0  # ft -> conductance 1 ft/day, 1/h = 1000 ft
    stage_depth: float = 10.0  # ft above the bed before the rise
    inflow: float = 1.0e9  # cu.ft/day
    observation_x: tuple[float, ...] = (0.0, 100.0, 300.0, 600.0, 1000.0, 2000.0)

    @property
    def streambed_conductance(self) -> float:
        """Conductance per unit stream length, ft/day."""
        return self.bed_k * self.wetted_perimeter / self.bed_thickness


def build_stream_stage_model(case: StreamStageCase) -> IWFMModel:
    """The Hall & Moench problem: a strip along x, the stream along its
    x = 0 edge (two stream nodes, the strip's width), hydrographs at
    ``case.observation_x`` (y = 0)."""
    from pyiwfm.components.stream import (
        AppStream,
        StreamInflow,
        StreamRating,
        StrmNode,
        StrmReach,
    )

    xs = np.arange(0.0, case.length + case.spacing / 2, case.spacing)
    ys = np.array([0.0, case.spacing])
    mesh = quad_mesh(xs, ys)
    n = mesh.n_nodes
    top, bottom = 1000.0, 1000.0 - case.thickness
    h0 = top + 100.0
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + 200.0),  # confined; the stream bed below GSE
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
    for x in case.observation_x:
        i = int(round(x / case.spacing))
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=i + 1, layer=1, x=float(xs[i]), y=0.0, name=f"X{int(x)}")
        )

    nx = len(xs)
    depth = case.stage_depth + case.rise  # stage after the rise, above the bed
    rating = StreamRating(
        stages=np.array([0.0, depth, 2.0 * depth]),
        flows=np.array([0.0, case.inflow, 2.0 * case.inflow]),
    )
    streams = AppStream(conductivity_time_unit="1DAY")
    for sid, gw_node in ((1, nx + 1), (2, 1)):  # flowing from y = spacing to y = 0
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
    streams.add_reach(
        StrmReach(
            id=1,
            upstream_node=1,
            downstream_node=2,
            name="Stream",
            nodes=[1, 2],
            outflow_destination=("boundary", 0),
        )
    )
    streams.add_inflow(StreamInflow(stream_node=1, rates=case.inflow, name="upstream"))

    return IWFMModel(
        name="StreamStage",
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


@dataclass
class FloodWaveCase(StreamStageCase):
    """Bank storage from a flood wave (Cooper & Rorabaugh 1963): the stream
    stage rises and falls as ``H0 exp(-delta t) (1 - cos(2 pi t / tau))``
    for ``tau`` days, through the streambed of :class:`StreamStageCase`.
    The stage follows hourly inflow records through a linear rating (stage
    above the bed proportional to flow), so it is constant over each hour;
    the reference superposes Hall & Moench step responses on those hourly
    stages."""

    rise: float = 0.0
    flood_height: float = 2.0  # ft, H0
    decay: float = 1.0  # 1/day, delta
    duration: float = 2.0  # days, tau
    days: int = 6

    def hourly_stages(self) -> NDArray[np.float64]:
        """Stage above the initial head over each hour (the wave at mid-hour)."""
        from tests.integration.analytical import flood_wave_stage

        mid = (np.arange(self.days * 24) + 0.5) / 24.0
        return flood_wave_stage(self.flood_height, self.decay, self.duration, mid)


def build_flood_wave_model(case: FloodWaveCase) -> IWFMModel:
    from pyiwfm.components.stream import StreamInflow, StreamRating

    model = build_stream_stage_model(case)
    streams = model.streams
    assert streams is not None
    d = case.stage_depth
    linear = StreamRating(stages=np.array([0.0, 4.0 * d]), flows=np.array([0.0, 4.0 * case.inflow]))
    for node in streams.nodes.values():
        node.rating = linear
    times = [case.start + timedelta(hours=k) for k in range(1, case.days * 24 + 1)]
    rates = case.inflow * (d + case.hourly_stages()) / d
    streams.inflows = [StreamInflow(stream_node=1, rates=rates, times=times, name="flood")]
    model.name = "FloodWave"
    return model


@dataclass
class ManningChannelCase:
    """A stream (IWFM v5.0) in a rectangular channel of uniform slope, cut
    off from the aquifer (zero bed conductivity). v5.0 routes flow through
    a storage at every node (flow area x node length) with Manning outflow.

    * Steady state: every node at Manning's normal depth for the inflow.
    * After a step in inflow from ``q1`` to ``q2`` the reach stores
      ``length x width x (y2 - y1)`` before its outflow is ``q2``: the
      cumulative inflow minus outflow approaches that volume (the kinematic
      wave's mean travel time ``L dA/dQ``), whatever the discretisation.
    """

    length: float = 10_000.0  # ft of stream
    spacing: float = 500.0  # ft between stream nodes
    slope: float = 0.001
    width: float = 20.0  # ft, B0
    n: float = 0.03  # IWFM's n: Q = A R^(2/3) S^(1/2) / n, ft and seconds
    q1: float = 50.0  # cu.ft/s
    q2: float = 100.0  # cu.ft/s
    step_day: float = 1.0  # day of the step
    days: int = 3
    start: datetime = datetime(2000, 1, 1)

    def depth(self, q: float) -> float:
        from tests.integration.analytical import manning_normal_depth

        return manning_normal_depth(q, self.width, 0.0, self.n, self.slope)

    @property
    def stored_volume(self) -> float:
        """Extra storage of the reach at q2 over q1, cu.ft."""
        return self.length * self.width * (self.depth(self.q2) - self.depth(self.q1))


def build_manning_channel_model(case: ManningChannelCase) -> IWFMModel:
    """The Manning channel along y = 0 of a one-element-wide strip; stream
    hydrographs are stages (IHSQR = 1). Write with ``stream_version="5.0"``."""
    from pyiwfm.components.stream import (
        AppStream,
        CrossSectionData,
        StreamInflow,
        StrmNode,
        StrmReach,
    )

    mesh, xs = _strip(case.length, case.spacing)
    top = 900.0
    strat, gw = _one_layer(mesh, top, top - 100.0, 10.0, 1.0e-5, 0.1, top - 50.0)
    strat.gs_elev[:] = 1_050.0  # above the stream bed
    streams = AppStream(conductivity_time_unit="1DAY")
    streams.hydrograph_output_type = 1  # stage
    streams.ic_type = 1  # initial flows
    streams.ic_time_unit = "1DAY"
    ids = []
    for i, x in enumerate(xs):
        bed = 1_000.0 - case.slope * float(x)
        streams.add_node(
            StrmNode(
                id=i + 1,
                x=float(x),
                y=0.0,
                reach_id=1,
                gw_node=i + 1,
                bottom_elev=bed,
                conductivity=1.0e-10,  # cut off (0 is written as the default 10)
                bed_thickness=1.0,
                cross_section=CrossSectionData(
                    bottom_elev=bed, B0=case.width, s=0.0, n=case.n, max_flow_depth=20.0
                ),
                initial_condition=case.q1 * 86_400.0,
            )
        )
        ids.append(i + 1)
    streams.add_reach(
        StrmReach(
            id=1,
            upstream_node=1,
            downstream_node=ids[-1],
            name="Channel",
            nodes=ids,
            outflow_destination=("boundary", 0),
        )
    )
    n_steps = case.days * 24
    times = [case.start + timedelta(hours=k) for k in range(1, n_steps + 1)]
    rates = np.where(np.arange(1, n_steps + 1) <= case.step_day * 24, case.q1, case.q2) * 86_400.0
    streams.add_inflow(StreamInflow(stream_node=1, rates=rates, times=times, name="upstream"))
    return IWFMModel(
        name="ManningChannel",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        streams=streams,
        metadata=_metadata(case.start, case.days),
    )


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

    def source_ys(self) -> list[float]:
        """y of the sources at ``source_x``: one per transport cell across the strip."""
        return [(k + 0.5) * self.cell for k in range(round(self.width / self.cell))]

    @property
    def n_sources(self) -> int:
        return len(self.source_ys())

    @property
    def plateau(self) -> float:
        """Concentration behind the front: mass rate / water flux, in output units."""
        mass_per_day = self.n_sources * self.source_conc * self.source_flow / 1000.0
        water_per_day = self.porosity * self.velocity * self.width * self.thickness
        return self.conc_factor * mass_per_day / water_per_day


@dataclass
class PlumeCase(TransportCase):
    """A plume from a continuous point source in uniform 2-D flow (Wilson &
    Miller 1978; Wexler 1992): longitudinal and transverse dispersion. One
    source in the middle of a 400 ft wide strip; layer-1 concentrations
    are compared on the transport grid."""

    width: float = 400.0  # ft (the source at y = 200)
    length: float = 1_200.0  # ft
    transverse_ratio: float = 0.1  # alpha_T = 1 ft
    source_flow: float = 3_000.0  # cu.ft/day (mass only)
    n_parcels: int = 400_000

    def source_ys(self) -> list[float]:
        return [self.width / 2.0]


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
            y=y,
            z=z_mid,
            concentration=case.source_conc,
            flow_rate=case.source_flow,
            start=begin,
            end=end,
        )
        for y in case.source_ys()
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
                dx=case.cell,  # DX = DY: IWFM 2026.0.1848 swaps them when counting cells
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


@dataclass
class RadialTravelCase:
    """Particles drawn to a well by steady radial flow: from radius r0 the
    radius after time t is ``r^2 = r0^2 - Q t / (pi B n)`` (Bear & Jacob
    1965), B the screened thickness, n the porosity.

    Two identical layers (IWFM's particle layer search never returns the
    bottom layer), each pumped Q/2; specified heads on the edges and tiny
    storage make the flow steady at once. Particles start on a circle in
    layer 1 and are tracked forward (RK4), released once.

    Hourly steps on a 100 ft mesh keep the well's outflow below IWFM's cap
    of a node's Sy storage per time step (KNOWN_IWFM_BUGS
    ["outflow-storage-cap"]): with daily steps on a 50 ft mesh IWFM pumps
    ~2% of the rate.
    """

    kh: float = 100.0  # ft/day
    layer_thickness: float = 50.0  # ft, each of 2 layers -> B = 100 ft
    porosity: float = 0.3
    q: float = 1.0e6  # cu.ft/day, total
    ss: float = 1.0e-9  # 1/ft: steady at once
    extent: float = 2000.0  # ft, half-width of the mesh
    spacing: float = 100.0  # ft
    release_radius: float = 600.0  # ft
    n_particles: int = 8  # on the circle
    days: int = 30
    output_every: int = 24  # time steps (hours)
    start: datetime = datetime(2000, 1, 1)

    @property
    def screened_thickness(self) -> float:
        return 2.0 * self.layer_thickness

    def radius(self, t: float) -> float:
        """Exact radius after *t* days."""
        r2 = self.release_radius**2 - self.q * t / (
            math.pi * self.screened_thickness * self.porosity
        )
        return math.sqrt(max(r2, 0.0))


def build_radial_travel_model(case: RadialTravelCase, model_dir: Path) -> IWFMModel:
    """The radial travel-time problem with IWFM particle tracking (output
    ``model_dir/Results/ParticlePaths.out``)."""
    from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp
    from pyiwfm.io.transport.config import (
        COUPLED,
        FORWARD,
        AquiferPropertyData,
        CommonDataConfig,
        ParticleSource,
        PartTrackingConfig,
        Point3D,
        TransportConfig,
    )

    axis = np.arange(-case.extent, case.extent + case.spacing / 2, case.spacing)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    b = case.layer_thickness
    top = 1000.0
    strat = Stratigraphy(
        n_layers=2,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),  # confined
        top_elev=np.tile([top, top - b], (n, 1)),
        bottom_elev=np.tile([top - b, top - 2.0 * b], (n, 1)),
        active_node=np.ones((n, 2), dtype=bool),
    )
    gw = AppGW(n_nodes=n, n_layers=2, n_elements=mesh.n_elements)
    ones = np.ones((n, 2))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=2,
        kh=ones * case.kh,
        kv=ones * case.kh,
        specific_storage=ones * case.ss,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * case.kh,
    )
    h0 = top + 100.0
    gw.heads = np.full((n, 2), h0)
    nx = len(axis)
    edge = [
        j * nx + i + 1 for j in range(nx) for i in range(nx) if i in (0, nx - 1) or j in (0, nx - 1)
    ]
    centre = nx // 2
    well = centre * nx + centre + 1
    gw.boundary_conditions = [
        BoundaryCondition(
            id=layer,
            bc_type="specified_head",
            nodes=edge,
            values=[h0] * len(edge),
            layer=layer,
        )
        for layer in (1, 2)
    ] + [
        BoundaryCondition(
            id=2 + layer,
            bc_type="specified_flow",
            nodes=[well],
            values=[-case.q / 2.0],
            layer=layer,
        )
        for layer in (1, 2)
    ]

    begin = format_iwfm_timestamp(case.start)
    end = format_iwfm_timestamp(case.start + timedelta(days=case.days))
    z = top - 0.5 * b  # middle of layer 1
    sources = [
        ParticleSource(
            x=case.release_radius * math.cos(2.0 * math.pi * k / case.n_particles),
            y=case.release_radius * math.sin(2.0 * math.pi * k / case.n_particles),
            z=z,
            start=begin,
            end=end,
        )
        for k in range(case.n_particles)
    ]
    inner = case.extent - case.spacing  # transport domain: one element inside the mesh
    model = IWFMModel(
        name="RadialTravel",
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
    model.transport = TransportConfig(
        common=CommonDataConfig(
            coupling_option=COUPLED,
            porosity=AquiferPropertyData(option=1, layer_values=[case.porosity] * 2),
        ),
        particle_tracking=PartTrackingConfig(
            release_skip=100_000,  # release at step 1 only
            output_skip=case.output_every,
            begin_date=begin,
            end_date=end,
            lower_left=Point3D(-inner, -inner, top - 2.0 * b),
            upper_right=Point3D(inner, inner, top),
            n_particles=case.n_particles,
            track_type=FORWARD,
            solution_type=3,  # Runge-Kutta 4
            sources=sources,
            output_file=model_dir / "Results" / "ParticlePaths.out",
        ),
    )
    return model


@dataclass
class CaptureZoneCase:
    """A well in uniform regional flow (Javandel & Tsang 1986): the edge
    heads are the superposition ``h0 - i x + Q / (2 pi T) ln(r / R)``, so the
    steady field inside is exact. Particles released upstream inside the
    capture boundary end at the well; those outside pass it.

    Two layers (IWFM's particle layer search never returns the bottom
    layer), each pumped Q/2; the particles start in layer 1.
    """

    kh: float = 100.0  # ft/day
    layer_thickness: float = 50.0  # ft, each of 2 layers -> B = 100 ft
    gradient: float = 0.01  # regional, along +x -> q = 1 ft/day
    porosity: float = 0.3
    q: float = 100_000.0  # cu.ft/day -> Q / (B q) = 1000 ft
    ss: float = 1.0e-9
    radius: float = 5_000.0  # ft, R of the Thiem term
    extent: float = 2_500.0  # ft, half-width of the mesh
    spacing: float = 100.0  # ft
    release_x: float = -1_000.0  # ft
    release_fractions: tuple[float, ...] = (-1.2, -0.8, -0.4, 0.0, 0.4, 0.8, 1.2)
    days: int = 500
    output_every: int = 10  # days
    start: datetime = datetime(2000, 1, 1)

    @property
    def thickness(self) -> float:
        return 2.0 * self.layer_thickness

    @property
    def darcy_flux(self) -> float:
        return self.kh * self.gradient

    @property
    def stagnation_x(self) -> float:
        return self.q / (2.0 * math.pi * self.thickness * self.darcy_flux)

    def halfwidth(self, x: float) -> float:
        from tests.integration.analytical import capture_zone_halfwidth

        return capture_zone_halfwidth(x, self.q, self.thickness, self.darcy_flux)

    def release_points(self) -> list[tuple[float, float]]:
        w = self.halfwidth(self.release_x)
        return [(self.release_x, f * w) for f in self.release_fractions]

    def head(self, x: float, y: float) -> float:
        h0 = 1100.0
        r = max(math.hypot(x, y), 1e-9)
        return (
            h0
            - self.gradient * x
            + self.q / (2.0 * math.pi * self.kh * self.thickness) * math.log(r / self.radius)
        )


def build_capture_zone_model(case: CaptureZoneCase, model_dir: Path) -> IWFMModel:
    """The capture-zone problem with IWFM particle tracking (daily steps,
    output ``model_dir/Results/ParticlePaths.out``)."""
    from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp
    from pyiwfm.io.transport.config import (
        COUPLED,
        FORWARD,
        AquiferPropertyData,
        CommonDataConfig,
        ParticleSource,
        PartTrackingConfig,
        Point3D,
        TransportConfig,
    )

    axis = np.arange(-case.extent, case.extent + case.spacing / 2, case.spacing)
    mesh = quad_mesh(axis, axis)
    n = mesh.n_nodes
    b = case.layer_thickness
    top = 1000.0
    strat = Stratigraphy(
        n_layers=2,
        n_nodes=n,
        gs_elev=np.full(n, top + 50.0),
        top_elev=np.tile([top, top - b], (n, 1)),
        bottom_elev=np.tile([top - b, top - 2.0 * b], (n, 1)),
        active_node=np.ones((n, 2), dtype=bool),
    )
    gw = AppGW(n_nodes=n, n_layers=2, n_elements=mesh.n_elements)
    ones = np.ones((n, 2))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=2,
        kh=ones * case.kh,
        kv=ones * case.kh,
        specific_storage=ones * case.ss,
        specific_yield=ones * 0.1,
        aquitard_kv=ones * case.kh,
    )
    heads = np.array([case.head(mesh.nodes[i].x, mesh.nodes[i].y) for i in sorted(mesh.nodes)])
    gw.heads = np.column_stack([heads, heads])
    edge = [
        nid
        for nid, nd in mesh.nodes.items()
        if abs(abs(nd.x) - case.extent) < 1e-6 or abs(abs(nd.y) - case.extent) < 1e-6
    ]
    edge_heads = [float(heads[nid - 1]) for nid in edge]
    well = _node_lookup(mesh)[(0.0, 0.0)]
    gw.boundary_conditions = [
        BoundaryCondition(
            id=layer, bc_type="specified_head", nodes=edge, values=edge_heads, layer=layer
        )
        for layer in (1, 2)
    ] + [
        BoundaryCondition(
            id=2 + layer,
            bc_type="specified_flow",
            nodes=[well],
            values=[-case.q / 2.0],
            layer=layer,
        )
        for layer in (1, 2)
    ]
    begin = format_iwfm_timestamp(case.start)
    end = format_iwfm_timestamp(case.start + timedelta(days=case.days))
    sources = [
        ParticleSource(x=x, y=y, z=top - 0.5 * b, start=begin, end=end)
        for x, y in case.release_points()
    ]
    inner = case.extent - case.spacing
    model = IWFMModel(
        name="CaptureZone",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days, "DAY"),
    )
    model.transport = TransportConfig(
        common=CommonDataConfig(
            coupling_option=COUPLED,
            porosity=AquiferPropertyData(option=1, layer_values=[case.porosity] * 2),
        ),
        particle_tracking=PartTrackingConfig(
            release_skip=100_000,
            output_skip=case.output_every,
            begin_date=begin,
            end_date=end,
            lower_left=Point3D(-inner, -inner, top - 2.0 * b),
            upper_right=Point3D(inner, inner, top),
            n_particles=len(sources),
            track_type=FORWARD,
            solution_type=3,
            sources=sources,
            output_file=model_dir / "Results" / "ParticlePaths.out",
        ),
    )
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
    # IWFM_BENCHMARK_TIMEOUT_SCALE stretches the timeouts (debug or coverage
    # builds of IWFM are many times slower on the large meshes)
    scale = float(os.environ.get("IWFM_BENCHMARK_TIMEOUT_SCALE", "1"))
    runner = IWFMRunner(executables=exes)
    pp = runner.run_preprocessor(
        model_dir / "Preprocessor" / "Preprocessor.in", timeout=300 * scale
    )
    assert pp.success, f"PreProcessor failed: {pp.errors[:5]}"
    sim = runner.run_simulation(
        model_dir / "Simulation" / "Simulation_MAIN.IN", timeout=900 * scale
    )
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


def build_terzaghi_model(
    case: TerzaghiCase,
    heads: NDArray[np.float64] | None = None,
    precompact_head: float | None = None,
    delay: bool = True,
) -> IWFMModel:
    """The Terzaghi problem as an IWFM model with v5.0 delay interbeds.

    *heads*: the aquifer head for each day (a time-series specified head,
    daily records) instead of the step drop. *precompact_head*: the
    interbeds' preconsolidation head (default: above every head, so all
    compaction is inelastic). ``delay=False``: v4.0 no-delay interbeds.
    """
    from pyiwfm.components.groundwater import BCTimeSeries, NodeSubsidence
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
            ts_column=0 if heads is None else 1,
        )
    ]
    if heads is not None:
        times = [case.start + timedelta(days=k) for k in range(1, len(heads) + 1)]
        gw.bc_time_series = BCTimeSeries(times=times, values=np.asarray(heads)[:, None])
    # Default above any head: IWFM lowers it to the initial interbed head
    precon = h0 + 1000.0 if precompact_head is None else precompact_head
    gw.node_subsidence = [
        NodeSubsidence(
            node_id=nid,
            elastic_sc=[case.elastic_ss],
            inelastic_sc=[case.inelastic_ss],
            interbed_thick=[case.interbed_thickness],
            interbed_thick_min=[0.0],
            precompact_head=[precon],
            kv_sub=[case.interbed_kv] if delay else [],
            n_eq=[case.n_interbeds] if delay else [],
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
        initial_heads=np.full((n, 1), h0) if delay else None,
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


def _one_layer(
    mesh: AppGrid,
    top: float,
    bottom: float,
    kh: float,
    ss: float,
    sy: float,
    head: float | NDArray[np.float64],
    confined: bool = True,
) -> tuple[Stratigraphy, AppGW]:
    """Stratigraphy and groundwater of a uniform one-layer aquifer. Confined:
    a 50 ft confining unit above the layer (IWFM storage Ss * b); otherwise
    the layer top is the ground surface (unconfined, storage Sy)."""
    n = mesh.n_nodes
    strat = Stratigraphy(
        n_layers=1,
        n_nodes=n,
        gs_elev=np.full(n, top + (50.0 if confined else 0.0)),
        top_elev=np.full((n, 1), top),
        bottom_elev=np.full((n, 1), bottom),
        active_node=np.ones((n, 1), dtype=bool),
    )
    gw = AppGW(n_nodes=n, n_layers=1, n_elements=mesh.n_elements)
    ones = np.ones((n, 1))
    gw.aquifer_params = AquiferParameters(
        n_nodes=n,
        n_layers=1,
        kh=ones * kh,
        kv=ones * kh,
        specific_storage=ones * ss,
        specific_yield=ones * sy,
        aquitard_kv=ones * kh,
    )
    gw.heads = np.broadcast_to(np.asarray(head, dtype=float).reshape(-1, 1), (n, 1)).copy()
    return strat, gw


def _node_lookup(mesh: AppGrid) -> dict[tuple[float, float], int]:
    return {(round(nd.x, 6), round(nd.y, 6)): nid for nid, nd in mesh.nodes.items()}


def _metadata(start: datetime, days: int, unit: str = "HOUR", length: int = 1) -> dict:
    return {
        "start_date": start.isoformat(),
        "end_date": (start + timedelta(days=days)).isoformat(),
        "time_step_length": length,
        "time_step_unit": unit,
        "convergence_tolerance": 1e-6,
    }


@dataclass
class ThiemCase:
    """Steady radial flow to a well in a confined aquifer (Thiem 1906): the
    edge nodes of a square mesh are held at the Thiem head for a circle of
    radius ``radius``; inside, ``s = Q / (2 pi T) ln(R / r)``. Tiny storage
    makes the flow steady within the first steps."""

    kh: float = 10.0  # ft/day
    thickness: float = 100.0  # ft -> T = 1000 ft^2/day
    ss: float = 1.0e-8  # 1/ft
    q: float = 50_000.0  # cu.ft/day
    radius: float = 3_000.0  # ft, R (beyond the corners)
    extent: float = 2_000.0  # ft, half-width of the mesh
    spacing: float = 100.0  # ft
    days: int = 1
    observation_radii: tuple[float, ...] = (100.0, 200.0, 500.0, 1000.0, 1500.0)
    start: datetime = datetime(2000, 1, 1)

    @property
    def transmissivity(self) -> float:
        return self.kh * self.thickness


def build_thiem_model(case: ThiemCase) -> IWFMModel:
    """The Thiem problem; hydrographs ``R{r}`` east of the well."""
    axis = np.arange(-case.extent, case.extent + case.spacing / 2, case.spacing)
    mesh = quad_mesh(axis, axis)
    top = 1000.0
    h0 = top + 100.0
    strat, gw = _one_layer(mesh, top, top - case.thickness, case.kh, case.ss, 0.1, h0)
    edge = [
        nid
        for nid, nd in mesh.nodes.items()
        if abs(abs(nd.x) - case.extent) < 1e-6 or abs(abs(nd.y) - case.extent) < 1e-6
    ]
    coef = case.q / (2.0 * math.pi * case.transmissivity)
    edge_heads = [
        h0 - coef * math.log(case.radius / math.hypot(mesh.nodes[n].x, mesh.nodes[n].y))
        for n in edge
    ]
    lookup = _node_lookup(mesh)
    gw.boundary_conditions = [
        BoundaryCondition(id=1, bc_type="specified_head", nodes=edge, values=edge_heads, layer=1),
        BoundaryCondition(
            id=2,
            bc_type="specified_flow",
            nodes=[lookup[(0.0, 0.0)]],
            values=[-case.q],
            layer=1,
        ),
    ]
    for r in case.observation_radii:
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=lookup[(r, 0.0)], layer=1, x=r, y=0.0, name=f"R{int(r)}")
        )
    return IWFMModel(
        name="Thiem",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days),
    )


@dataclass
class DupuitCase:
    """Steady flow in an unconfined strip between two fixed heads, with
    optional uniform recharge (Dupuit-Forchheimer): the saturated thickness
    follows ``h^2 = h1^2 - (h1^2 - h2^2) x / L + (w / K) x (L - x)``.

    The layer top is the ground surface (unconfined: IWFM's transmissivity
    is K times the saturated thickness). A small Sy brings the strip to
    steady state within the run (daily steps)."""

    kh: float = 10.0  # ft/day
    top: float = 200.0  # ft above the impervious base (at 0)
    sy: float = 0.001
    h_left: float = 100.0  # ft, at x = 0
    h_right: float = 50.0  # ft, at x = length
    recharge: float = 0.0  # ft/day
    length: float = 2_000.0  # ft
    spacing: float = 50.0  # ft, square elements one cell wide
    days: int = 60
    observation_x: tuple[float, ...] = (250.0, 500.0, 1000.0, 1500.0, 1750.0)
    start: datetime = datetime(2000, 1, 1)


def _strip(length: float, spacing: float) -> tuple[AppGrid, NDArray[np.float64]]:
    xs = np.arange(0.0, length + spacing / 2, spacing)
    return quad_mesh(xs, np.array([0.0, spacing])), xs


def _areal_recharge(mesh: AppGrid, gw: AppGW, rate: float) -> None:
    """Uniform recharge *rate* (ft/day) on every element: element pumping
    with a negative rate, one column shared by element area."""
    from pyiwfm.components.groundwater import ElementPumping

    for eid in sorted(mesh.elements):
        gw.element_pumping.append(
            ElementPumping(
                element_id=eid,
                layer=1,
                pump_rate=-rate * float(mesh.elements[eid].area),
                pump_column=1,
                pump_fraction=1.0,
                dist_method=1,
                layer_factors=[1.0],
                dest_type=0,
            )
        )


def build_dupuit_model(case: DupuitCase) -> IWFMModel:
    """The Dupuit problem; hydrographs ``X{x}`` on y = 0."""
    mesh, xs = _strip(case.length, case.spacing)
    nx = len(xs)
    start_heads = np.tile(np.interp(xs, [0.0, case.length], [case.h_left, case.h_right]), 2)
    strat, gw = _one_layer(
        mesh, case.top, 0.0, case.kh, 1.0e-6, case.sy, start_heads, confined=False
    )
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1,
            bc_type="specified_head",
            nodes=[1, nx + 1, nx, 2 * nx],
            values=[case.h_left, case.h_left, case.h_right, case.h_right],
            layer=1,
        )
    ]
    if case.recharge:
        _areal_recharge(mesh, gw, case.recharge)
    for x in case.observation_x:
        i = int(round(x / case.spacing))
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=i + 1, layer=1, x=float(xs[i]), y=0.0, name=f"X{int(x)}")
        )
    return IWFMModel(
        name="Dupuit",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days, "DAY"),
    )


@dataclass
class ImageWellCase(TheisCase):
    """A well at ``distance`` from a straight boundary of a confined
    aquifer: Theis plus an image well across the boundary, pumping
    (no-flow boundary: the mesh edge) or injecting (fixed-head boundary)."""

    distance: float = 500.0  # ft, well to boundary (x = -distance)
    boundary: str = "no_flow"  # or "head"
    extent: float = 6_000.0
    days: int = 3
    observation_points: tuple[tuple[float, float], ...] = (
        (-400.0, 0.0),
        (-200.0, 0.0),
        (200.0, 0.0),
        (500.0, 0.0),
        (1000.0, 0.0),
        (0.0, 500.0),
        (-300.0, 400.0),
    )

    def drawdown(self, x: float, y: float, t: float) -> float:
        from tests.integration.analytical import theis_drawdown

        sign = 1.0 if self.boundary == "no_flow" else -1.0
        r1 = math.hypot(x, y)
        r2 = math.hypot(x + 2.0 * self.distance, y)
        s1 = theis_drawdown(self.q, self.transmissivity, self.storativity, r1, t)
        s2 = theis_drawdown(self.q, self.transmissivity, self.storativity, r2, t)
        return float(s1[0] + sign * s2[0])


def build_image_well_model(case: ImageWellCase) -> IWFMModel:
    """A well near a boundary; hydrographs ``P{i}`` at the observation points."""
    xs = np.arange(-case.distance, case.extent + case.first_spacing / 2, case.first_spacing)
    ys = np.arange(-case.extent, case.extent + case.first_spacing / 2, case.first_spacing)
    mesh = quad_mesh(xs, ys)
    top = 1000.0
    h0 = top + 100.0
    strat, gw = _one_layer(mesh, top, top - case.thickness, case.kh, case.ss, 0.1, h0)
    lookup = _node_lookup(mesh)
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1,
            bc_type="specified_flow",
            nodes=[lookup[(0.0, 0.0)]],
            values=[-case.q],
            layer=1,
        )
    ]
    if case.boundary == "head":
        west = [lookup[(round(-case.distance, 6), round(float(y), 6))] for y in ys]
        gw.boundary_conditions.append(
            BoundaryCondition(
                id=2, bc_type="specified_head", nodes=west, values=[h0] * len(west), layer=1
            )
        )
    for i, (x, y) in enumerate(case.observation_points, start=1):
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=lookup[(x, y)], layer=1, x=x, y=y, name=f"P{i}")
        )
    return IWFMModel(
        name="ImageWell",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days),
    )


@dataclass
class RecoveryCase(TheisCase):
    """Theis pumping for ``pump_days``, then recovery (Theis 1935 / Cooper &
    Jacob 1946): residual drawdown ``s' = s_Theis(t') - s_Theis(t' - tp)``,
    t' the time since pumping began. The well is a specified flow from a
    time-series column (hourly records).

    Pumping starts with the second hour: IWFM gets the first time step of a
    time-series specified flow wrong (KNOWN_IWFM_BUGS["ts-flow-bc-first-step"]).
    """

    pump_days: float = 2.0
    days: int = 5
    delay_hours: int = 1

    def drawdown(self, r: float, t: float) -> float:
        """Exact drawdown at *r* and *t* days after the start of the run."""
        from tests.integration.analytical import theis_drawdown

        s = 0.0
        for begin, sign in (
            (self.delay_hours / 24.0, 1.0),
            (self.delay_hours / 24.0 + self.pump_days, -1.0),
        ):
            if t > begin:
                s += sign * float(
                    theis_drawdown(self.q, self.transmissivity, self.storativity, r, t - begin)[0]
                )
        return s


def ts_flow_rates(n_steps: int, q: float, first: int, last: int) -> NDArray[np.float64]:
    """Hourly specified-flow records: -q for steps first..last (1-based)."""
    k = np.arange(1, n_steps + 1)
    return np.where((k >= first) & (k <= last), -q, 0.0)


def build_recovery_model(case: RecoveryCase) -> tuple[IWFMModel, NDArray[np.float64]]:
    from pyiwfm.components.groundwater import BCTimeSeries

    model, ray = build_theis_model(case)
    gw = model.groundwater
    assert gw is not None
    gw.boundary_conditions[0].ts_column = 1
    n_steps = case.days * 24
    times = [case.start + timedelta(hours=k) for k in range(1, n_steps + 1)]
    first = case.delay_hours + 1
    rates = ts_flow_rates(n_steps, case.q, first, first - 1 + int(case.pump_days * 24))
    gw.bc_time_series = BCTimeSeries(times=times, values=rates[:, None])
    model.name = "Recovery"
    return model, ray


def build_ts_flow_model(q: float = 10_000.0) -> IWFMModel:
    """A small confined model (no other boundary conditions) whose well
    pumps *q* every hour of one day from a time-series specified flow (BC
    file time unit 1DAY, hourly steps)."""
    from pyiwfm.components.groundwater import BCTimeSeries

    case = ThiemCase(extent=1_000.0, ss=1.0e-5, q=q, observation_radii=(100.0,))
    model = build_thiem_model(case)
    gw = model.groundwater
    assert gw is not None
    well = gw.boundary_conditions[1]
    well.ts_column = 1
    gw.boundary_conditions = [well]  # no fixed heads: the budget's boundary flow is the well
    times = [case.start + timedelta(hours=k) for k in range(1, 25)]
    gw.bc_time_series = BCTimeSeries(times=times, values=ts_flow_rates(24, q, 1, 24)[:, None])
    model.name = "TSFlow"
    return model


@dataclass
class DrainCase:
    """Parallel tile drains on the impervious base of an unconfined aquifer
    under uniform recharge (Hooghoudt / Donnan): half the spacing between
    two drains, drain at x = 0, divide at x = L/2 (no flow). Between drain
    and divide ``h^2 = hd^2 + (w / K) x (L - x)``, hd the head at the drain
    line, raised above the drain elevation by the drain's conductance:
    ``hd = elevation + w (L / 2) width / (2 C)`` (two drain nodes)."""

    kh: float = 10.0  # ft/day
    top: float = 100.0  # ft above the impervious base (unconfined)
    sy: float = 0.001
    recharge: float = 0.01  # ft/day
    drain_spacing: float = 1_000.0  # ft, L
    drain_elevation: float = 20.0  # ft above the base
    conductance: float = 50.0  # ft^2/day per drain node
    spacing: float = 25.0  # ft, square elements one cell wide
    days: int = 60
    observation_x: tuple[float, ...] = (0.0, 100.0, 250.0, 500.0)
    start: datetime = datetime(2000, 1, 1)

    @property
    def drain_head(self) -> float:
        inflow = self.recharge * (self.drain_spacing / 2.0) * self.spacing
        return self.drain_elevation + inflow / (2.0 * self.conductance)

    def head(self, x: NDArray[np.float64] | float) -> NDArray[np.float64]:
        x = np.asarray(x, dtype=float)
        return np.sqrt(self.drain_head**2 + self.recharge / self.kh * x * (self.drain_spacing - x))


def build_drain_model(case: DrainCase) -> IWFMModel:
    """The drain problem; tile drains at the two x = 0 nodes, hydrographs
    ``X{x}`` on y = 0."""
    from pyiwfm.components.groundwater import TileDrain

    mesh, xs = _strip(case.drain_spacing / 2.0, case.spacing)
    nx = len(xs)
    strat, gw = _one_layer(
        mesh,
        case.top,
        0.0,
        case.kh,
        1.0e-6,
        case.sy,
        case.drain_elevation + 5.0,
        confined=False,
    )
    for i, node in enumerate((1, nx + 1), start=1):
        # TileDrain.element holds the GW node (IWFM's NODEDR)
        gw.add_tile_drain(
            TileDrain(
                id=i,
                element=node,
                elevation=case.drain_elevation,
                conductance=case.conductance,
                destination_type="outside",
            )
        )
    _areal_recharge(mesh, gw, case.recharge)
    for x in case.observation_x:
        i = int(round(x / case.spacing))
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=i + 1, layer=1, x=float(xs[i]), y=0.0, name=f"X{int(x)}")
        )
    return IWFMModel(
        name="Drains",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days, "DAY"),
    )


@dataclass
class NativeRootZoneCase:
    """Native vegetation over a 2 x 2 mesh of 1000 ft elements, each its own
    subregion (the root zone budget reports each), with its own curve
    number, initial abstraction ratio and initial soil moisture; uniform
    soil, precipitation and ET. The aquifer lies far below the root zone.
    """

    cn: tuple[float, ...] = (70.0, 85.0, 70.0, 85.0)
    ia: tuple[float, ...] = (0.2, 0.2, 0.05, 0.05)
    initial_moisture: tuple[float, ...] = (0.08, 0.08, 0.08, 0.30)
    wilting_point: float = 0.05
    field_capacity: float = 0.20
    porosity: float = 0.45
    pore_size_index: float = 0.6
    kunsat_method: int = 1  # 1 Campbell, 2 van Genuchten (root and unsaturated zone)
    k_sat: float = 1.0e-6  # ft/day
    root_depth: float = 3.0  # ft
    precip: tuple[float, ...] = (0.0, 0.25, 0.0)  # ft/day, daily records
    et: float = 0.0  # ft/day
    days: int = 3
    time_step: str = "DAY"  # or "HOUR"
    inch_to_ft: float = 0.0833333  # FACTCN as pyiwfm writes it
    # Optional unsaturated zone below the root zone (same soil)
    uz_layers: int = 0
    uz_layer_thickness: float = 10.0  # ft
    uz_k_sat: float = 1.0  # ft/day
    uz_initial_moisture: float = 0.0  # volume fraction
    # Water table held at this head at every node (IWFM's unsaturated zone
    # reaches from the ground surface, 1000 ft, down to the water table; its
    # last layer stretches to it). None: no boundary conditions.
    water_table: float | None = None
    start: datetime = datetime(2000, 1, 1)

    @property
    def element_area(self) -> float:
        return 1000.0 * 1000.0

    def smax(self, k: int) -> float:
        """IWFM's maximum retention of element k (0-based), ft."""
        return (1000.0 / self.cn[k] - 10.0) * self.inch_to_ft


def build_native_rootzone_model(case: NativeRootZoneCase) -> IWFMModel:
    """The native-vegetation root zone problem (root zone v4.12, written by
    pyiwfm from the model: land-use, area, precipitation and ET files)."""
    from pyiwfm.components.rootzone import (
        ClimateSeries,
        LandUseAreaSeries,
        RootZone,
        SoilParameters,
    )
    from pyiwfm.io.rootzone.v4x import (
        NativeRiparianConfigV4x,
        NativeRiparianElementRowV4x,
        NativeRiparianInitialRowV4x,
    )

    mesh = quad_mesh(np.array([0.0, 1000.0, 2000.0]), np.array([0.0, 1000.0, 2000.0]))
    eids = sorted(mesh.elements)
    mesh.subregions = {e: Subregion(id=e, name=f"Element {e}") for e in eids}
    for e in eids:
        mesh.elements[e].subregion = e
    head = 950.0 if case.water_table is None else case.water_table
    strat, gw = _one_layer(mesh, 900.0, 800.0, 10.0, 1.0e-5, 0.1, head)
    strat.gs_elev[:] = 1000.0
    if case.water_table is not None:
        nodes = sorted(mesh.nodes)
        gw.boundary_conditions = [
            BoundaryCondition(
                id=1,
                bc_type="specified_head",
                nodes=nodes,
                values=[case.water_table] * len(nodes),
                layer=1,
            )
        ]
    rz = RootZone(n_elements=len(eids), n_layers=1)
    for e in eids:
        rz.soil_params[e] = SoilParameters(
            porosity=case.porosity,
            field_capacity=case.field_capacity,
            wilting_point=case.wilting_point,
            saturated_kv=case.k_sat,
            lambda_param=case.pore_size_index,
            kunsat_method=case.kunsat_method,
        )
    rz.native_riparian_config = NativeRiparianConfigV4x(
        native_root_depth=case.root_depth,
        riparian_root_depth=case.root_depth,
        element_data=[
            NativeRiparianElementRowV4x(e, case.cn[k], case.cn[k], 1, 1, 0, case.ia[k], case.ia[k])
            for k, e in enumerate(eids)
        ],
        initial_conditions=[
            NativeRiparianInitialRowV4x(e, case.initial_moisture[k], case.initial_moisture[k])
            for k, e in enumerate(eids)
        ],
    )
    end = case.start + timedelta(days=case.days)
    rz.native_riparian_areas = LandUseAreaSeries(
        times=[end],
        element_ids=eids,
        areas=np.array([[[mesh.elements[e].area, 0.0] for e in eids]]),
    )
    times = [case.start + timedelta(days=k) for k in range(1, case.days + 1)]
    precip = np.zeros(case.days)
    precip[: len(case.precip)] = case.precip
    rz.precipitation = ClimateSeries(times=times, values=precip[:, None])
    rz.evapotranspiration = ClimateSeries(times=times, values=np.full((case.days, 1), case.et))
    uz = None
    if case.uz_layers:
        from pyiwfm.components.unsaturated_zone import (
            AppUnsatZone,
            UnsatZoneElement,
            UnsatZoneLayer,
        )

        uz = AppUnsatZone(n_layers=case.uz_layers, time_unit="1DAY")
        for e in eids:
            uz.add_element(
                UnsatZoneElement(
                    element_id=e,
                    layers=[
                        UnsatZoneLayer(
                            thickness_max=case.uz_layer_thickness,
                            total_porosity=case.porosity,
                            lambda_param=case.pore_size_index,
                            hyd_cond=case.uz_k_sat,
                            kunsat_method=case.kunsat_method,
                        )
                        for _ in range(case.uz_layers)
                    ],
                    initial_moisture=np.full(case.uz_layers, case.uz_initial_moisture),
                )
            )
    meta = _metadata(case.start, case.days, case.time_step)
    meta.update(
        rootzone_k_factor=1.0,
        rootzone_k_time_unit="1DAY",
        rootzone_convergence=1.0e-8,
        rootzone_max_iterations=500,
    )
    return IWFMModel(
        name="NativeRootZone",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        rootzone=rz,
        unsaturated_zone=uz,
        metadata=meta,
    )


def read_rootzone_budget(model_dir: Path) -> list:
    """Root zone budget per subregion (location order of the file, the
    entire model area last)."""
    from pyiwfm.io.budget.reader import BudgetReader

    reader = BudgetReader(model_dir / "Results" / "RootZone.hdf")
    return [reader.get_dataframe(i) for i in range(len(reader.locations))]


@dataclass
class GeneralHeadCase:
    """Steady confined flow along a strip from a general-head boundary at
    x = 0 (external head ``h_boundary``, conductance ``conductance`` at each
    of the two edge nodes) to a fixed head ``h_right`` at x = length: the
    boundary and the aquifer resist in series, so the flow is
    ``Q = dh / (1 / (2 C) + L / (T W))`` and the head falls linearly.
    ``max_flow`` (per node): a constrained general-head boundary whose cap
    binds, so ``Q = 2 max_flow``."""

    kh: float = 10.0  # ft/day
    thickness: float = 100.0  # ft -> T = 1000 ft^2/day
    length: float = 2_000.0  # ft
    spacing: float = 50.0  # ft (W)
    conductance: float = 100.0  # ft^2/day per node
    h_boundary: float = 1_110.0
    h_right: float = 1_100.0
    max_flow: float | None = None  # cu.ft/day per node
    observation_x: tuple[float, ...] = (0.0, 500.0, 1000.0, 1500.0)
    days: int = 5
    start: datetime = datetime(2000, 1, 1)

    @property
    def flow(self) -> float:
        """Steady flow from the boundary into the strip, cu.ft/day."""
        if self.max_flow is not None:
            return 2.0 * self.max_flow
        resistance = 1.0 / (2.0 * self.conductance) + self.length / (
            self.kh * self.thickness * self.spacing
        )
        return (self.h_boundary - self.h_right) / resistance

    def head(self, x: float) -> float:
        return self.h_right + self.flow * (self.length - x) / (
            self.kh * self.thickness * self.spacing
        )


def build_general_head_model(case: GeneralHeadCase) -> IWFMModel:
    """The general-head problem; hydrographs ``X{x}`` on y = 0."""
    mesh, xs = _strip(case.length, case.spacing)
    nx = len(xs)
    top = 1000.0
    strat, gw = _one_layer(mesh, top, top - case.thickness, case.kh, 1.0e-7, 0.1, case.h_right)
    left, right = [1, nx + 1], [nx, 2 * nx]
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1,
            bc_type="specified_head",
            nodes=right,
            values=[case.h_right] * 2,
            layer=1,
        ),
        BoundaryCondition(
            id=2,
            bc_type="general_head" if case.max_flow is None else "constrained_general_head",
            nodes=left,
            values=[case.h_boundary] * 2,
            layer=1,
            conductance=[case.conductance] * 2,
            constraining_head=top - case.thickness,  # below every head: no effect
            max_flow=case.max_flow or 0.0,
        ),
    ]
    for x in case.observation_x:
        i = int(round(x / case.spacing))
        gw.hydrograph_locations.append(
            HydrographLocation(node_id=i + 1, layer=1, x=float(xs[i]), y=0.0, name=f"X{int(x)}")
        )
    return IWFMModel(
        name="GeneralHead",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(case.start, case.days, "DAY"),
    )


def build_small_watershed_model(case: NativeRootZoneCase, cn: float = 70.0) -> IWFMModel:
    """The native root zone model with a short stream along y = 0 and one
    small watershed (1e7 sq ft, curve number *cn*, the root zone soil and
    initial moisture of element 1) draining to stream node 1. Write with
    ``stream_version="4.0"``."""
    from pyiwfm.components.small_watershed import (
        AppSmallWatershed,
        WatershedGWNode,
        WatershedUnit,
    )
    from pyiwfm.components.stream import AppStream, StreamRating, StrmNode, StrmReach

    model = build_native_rootzone_model(case)
    streams = AppStream(conductivity_time_unit="1DAY")
    rating = StreamRating(stages=np.array([0.0, 10.0, 20.0]), flows=np.array([0.0, 1e6, 2e6]))
    for sid, g in ((1, 1), (2, 2)):
        nd = model.mesh.nodes[g]
        streams.add_node(
            StrmNode(
                id=sid,
                x=nd.x,
                y=nd.y,
                reach_id=1,
                gw_node=g,
                bottom_elev=990.0,
                wetted_perimeter=10.0,
                conductivity=1.0e-10,  # cut off from the aquifer
                bed_thickness=1.0,
                rating=rating,
            )
        )
    streams.add_reach(
        StrmReach(
            id=1,
            upstream_node=1,
            downstream_node=2,
            name="Stream",
            nodes=[1, 2],
            outflow_destination=("boundary", 0),
        )
    )
    model.streams = streams
    model.metadata["stream_rating_factors"] = [1.0, 1.0, "1DAY"]
    sw = AppSmallWatershed(
        area_factor=1.0,
        flow_factor=1.0,
        flow_time_unit="1DAY",
        rz_length_factor=1.0,
        rz_cn_factor=case.inch_to_ft,
        rz_k_factor=1.0,
        rz_k_time_unit="1DAY",
        aq_gw_factor=1.0,
        aq_time_factor=1.0,
        aq_time_unit="1DAY",
    )
    sw.watersheds[1] = WatershedUnit(
        id=1,
        area=1.0e7,
        dest_stream_node=1,
        gw_nodes=[WatershedGWNode(gw_node_id=5, max_perc_rate=1.0e-12)],
        precip_col=1,
        precip_factor=1.0,
        et_col=1,
        wilting_point=case.wilting_point,
        field_capacity=case.field_capacity,
        total_porosity=case.porosity,
        lambda_param=case.pore_size_index,
        root_depth=case.root_depth,
        hydraulic_cond=1.0e-9,
        kunsat_method=1,
        curve_number=cn,
        gw_threshold=10.0,
        max_gw_storage=20.0,
        surface_flow_coeff=0.3,
        baseflow_coeff=0.05,
        initial_soil_moisture=case.initial_moisture[0],
    )
    model.small_watersheds = sw
    return model


@dataclass
class LakeCase:
    """A lake over all four 1000 ft elements of the native root zone mesh
    (flat ground at 1000 ft: IWFM's storage rating is the lake area times
    the depth), above a confined aquifer (top 900, bottom 800 ft) whose
    heads are uniform (high Kh, every node takes water in proportion to
    its area).

    Lake and aquifer exchange ``(K'/b') A (E - h)`` while both stand above
    the ground surface; with the aquifer below it the lake drains at
    ``(K'/b') A (E - G)`` whatever the head. Confined storage is
    ``Ss b``, capped at Sy (IWFM), so keep ``Ss b <= Sy``.

    Version 4.0 lakes spill above ``max_elevation``; version 5.0 lakes
    release the flow of the outflow rating table (its last point is the
    maximum elevation)."""

    version: str = "4.0"
    bed_k: float = 0.5  # ft/day
    bed_thickness: float = 2.0  # ft -> K'/b' = 0.25 per day
    lake_elevation: float = 1008.0
    head: float = 1002.0
    ss: float = 0.0025  # 1/ft -> S = 0.25 over the 100 ft layer
    sy: float = 0.3
    kh: float = 1000.0
    precip: tuple[float, ...] = (0.0,)  # ft/day, daily records
    et: float = 0.0  # ft/day
    days: int = 10
    time_step: str = "DAY"
    max_elevation: float = float("inf")  # v4.0
    rating_elevations: tuple[float, ...] = (1009.0, 1010.0)  # v5.0
    rating_flows: tuple[float, ...] = (0.0, 0.0)  # cu.ft/day
    ground: float = 1000.0
    top: float = 900.0
    bottom: float = 800.0

    @property
    def area(self) -> float:
        return 4.0e6

    @property
    def leakance(self) -> float:
        """K'/b', 1/day."""
        return self.bed_k / self.bed_thickness

    @property
    def storativity(self) -> float:
        """The aquifer's storage per unit area at the current head."""
        if self.head >= self.top:
            return min(self.ss * (self.top - self.bottom), self.sy)
        return self.sy


def build_lake_model(case: LakeCase) -> IWFMModel:
    """The lake problem (pyiwfm's lake writers, both lake versions)."""
    from pyiwfm.components.lake import AppLake, Lake, LakeElement

    rz = NativeRootZoneCase(
        precip=case.precip, et=case.et, days=case.days, time_step=case.time_step
    )
    model = build_native_rootzone_model(rz)
    model.name = "Lake"
    gw = model.groundwater
    gw.heads[:] = case.head
    params = gw.aquifer_params
    params.kh[:] = case.kh
    params.specific_storage[:] = case.ss
    params.specific_yield[:] = case.sy
    model.stratigraphy.gs_elev[:] = case.ground
    model.stratigraphy.top_elev[:] = case.top
    model.stratigraphy.bottom_elev[:] = case.bottom
    eids = sorted(model.mesh.elements)
    lakes = AppLake()
    lakes.add_lake(
        Lake(
            id=1,
            name="Lake",
            initial_elevation=case.lake_elevation,
            max_elevation=case.max_elevation,
            elements=eids,
            bed_conductivity=case.bed_k,
            bed_thickness=case.bed_thickness,
            et_column=1,
            precip_column=1,
            max_elev_column=1,
            outflow_rating_elevations=list(case.rating_elevations),
            outflow_rating_flows=list(case.rating_flows),
        )
    )
    for e in eids:
        lakes.add_lake_element(LakeElement(element_id=e, lake_id=1))
    model.lakes = lakes
    model.metadata["lake_version"] = case.version
    return model


def read_lake_budget(model_dir: Path):  # noqa: ANN201
    """Lake budget of the first lake (one row per time step)."""
    from pyiwfm.io.budget.reader import BudgetReader

    return BudgetReader(model_dir / "Results" / "LakeBud.hdf").get_dataframe(0)


def read_final_heads(model_dir: Path) -> NDArray[np.float64]:
    """GWHeadAll.out (one layer) as (n_rows, n_nodes); row 0 is the
    initial state."""
    rows = []
    for line in (model_dir / "Results" / "GWHeadAll.out").read_text().splitlines():
        parts = line.split()
        if not parts or line.lstrip().startswith("*") or "_" not in parts[0]:
            continue
        rows.append([float(v) for v in parts[1:]])
    return np.array(rows)


@dataclass
class StorageSwitchCase:
    """Uniform pumping ``w`` from a closed one-layer aquifer whose head
    starts above the layer top (confined, storage ``Ss b``, capped at Sy
    by IWFM) and falls below it (unconfined, storage Sy): the head falls
    linearly, at ``w / (Ss b)`` and then ``w / Sy``. IWFM's storage is a
    piecewise-linear function of head, so each implicit step lands on the
    exact solution, a step that crosses the top included."""

    pumping: float = 0.01  # ft/day
    ss: float = 1.0e-4  # 1/ft -> S = 0.01
    sy: float = 0.1
    top: float = 100.0
    bottom: float = 0.0
    head: float = 101.5
    days: int = 10

    @property
    def confined_storage(self) -> float:
        return min(self.ss * (self.top - self.bottom), self.sy)

    def exact(self, t: NDArray[np.float64]) -> NDArray[np.float64]:
        water = self.pumping * np.asarray(t, dtype=float)  # depth of water removed
        above = (self.head - self.top) * self.confined_storage  # water above the top
        return np.where(
            water <= above,
            self.head - water / self.confined_storage,
            self.top - (water - above) / self.sy,
        )


def build_storage_switch_model(case: StorageSwitchCase) -> IWFMModel:
    """The storage switch problem on a 2 x 2 mesh of 1000 ft elements."""
    mesh = quad_mesh(np.array([0.0, 1000.0, 2000.0]), np.array([0.0, 1000.0, 2000.0]))
    strat, gw = _one_layer(
        mesh, case.top, case.bottom, 10.0, case.ss, case.sy, case.head, confined=True
    )
    _areal_recharge(mesh, gw, -case.pumping)
    gw.hydrograph_locations.append(
        HydrographLocation(node_id=5, layer=1, x=1000.0, y=1000.0, name="C")
    )
    return IWFMModel(
        name="StorageSwitch",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(datetime(2000, 1, 1), case.days, "DAY"),
    )


@dataclass
class ManufacturedCase:
    """Method of manufactured solutions: on a square of side L with the
    head fixed at h0 on the edges, the steady head
    ``h0 + A sin(pi x / L) sin(pi y / L)`` solves ``T lap(h) + w = 0`` for
    recharge ``w = 2 T (pi / L)^2 (h - h0)``. Each element gets the exact
    average of w over its area; a second-order scheme's nodal error falls
    four times when the mesh spacing halves."""

    n: int = 8  # elements per side
    length: float = 1000.0
    amplitude: float = 10.0
    h0: float = 1100.0
    kh: float = 10.0
    thickness: float = 100.0
    days: int = 3

    @property
    def transmissivity(self) -> float:
        return self.kh * self.thickness

    def head(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        k = math.pi / self.length
        return self.h0 + self.amplitude * np.sin(k * x) * np.sin(k * y)

    def mean_recharge(self, x1: float, x2: float, y1: float, y2: float) -> float:
        """Exact mean of w over the rectangle [x1, x2] x [y1, y2]."""
        k = math.pi / self.length
        mx = (math.cos(k * x1) - math.cos(k * x2)) / (k * (x2 - x1))
        my = (math.cos(k * y1) - math.cos(k * y2)) / (k * (y2 - y1))
        return 2.0 * self.transmissivity * k * k * self.amplitude * mx * my


def build_manufactured_model(case: ManufacturedCase) -> IWFMModel:
    """The manufactured problem on an n x n quadrilateral mesh."""
    from pyiwfm.components.groundwater import ElementPumping

    xs = np.linspace(0.0, case.length, case.n + 1)
    mesh = quad_mesh(xs, xs)
    top = 1000.0
    strat, gw = _one_layer(mesh, top, top - case.thickness, case.kh, 1.0e-6, 0.1, case.h0)
    edge = [
        nid
        for nid, nd in sorted(mesh.nodes.items())
        if min(nd.x, nd.y) < 1e-6 or max(nd.x, nd.y) > case.length - 1e-6
    ]
    gw.boundary_conditions = [
        BoundaryCondition(
            id=1, bc_type="specified_head", nodes=edge, values=[case.h0] * len(edge), layer=1
        )
    ]
    for eid in sorted(mesh.elements):
        el = mesh.elements[eid]
        vx = [mesh.nodes[v].x for v in el.vertices]
        vy = [mesh.nodes[v].y for v in el.vertices]
        w = case.mean_recharge(min(vx), max(vx), min(vy), max(vy))
        gw.element_pumping.append(
            ElementPumping(
                element_id=eid,
                layer=1,
                pump_rate=-w * float(el.area),
                pump_column=eid,  # each element its own rate
                pump_fraction=1.0,
                dist_method=1,
                layer_factors=[1.0],
                dest_type=0,
            )
        )
    return IWFMModel(
        name="Manufactured",
        mesh=mesh,
        stratigraphy=strat,
        groundwater=gw,
        metadata=_metadata(datetime(2000, 1, 1), case.days, "DAY"),
    )
