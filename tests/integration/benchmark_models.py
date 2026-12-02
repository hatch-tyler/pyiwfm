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
