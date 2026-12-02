"""Transport component (IWFM 2026.0.1848+) API routes.

- ``GET /api/transport/summary`` - setup: coupling, domains, sources, grid,
  outputs, and the reader's warnings about IWFM quirks
- ``GET /api/transport/concentration`` - one layer of the solute
  concentration output at one time, as WGS84 cell polygons (non-zero cells)
- ``GET /api/transport/particles`` - particle tracking paths in WGS84
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query

from pyiwfm.visualization.webapi.config import model_state

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/transport", tags=["transport"])

#: Cap on cells returned per concentration frame
MAX_CELLS = 60000

_cache: dict[tuple[str, float], Any] = {}


def _transport() -> Any:
    model_state.require_loaded()
    model = model_state.model
    transport = getattr(model, "transport", None) if model is not None else None
    if transport is None:
        raise HTTPException(status_code=404, detail="The model has no transport component")
    return transport


def _cached(path: Path, loader: Any) -> Any:
    key = (str(path), path.stat().st_mtime)
    if key not in _cache:
        for k in [k for k in _cache if k[0] == str(path)]:
            del _cache[k]
        _cache[key] = loader(path)
    return _cache[key]


def _lnglat(x: float, y: float) -> list[float]:
    lng, lat = model_state.reproject_coords(float(x), float(y))
    return [round(lng, 7), round(lat, 7)]


def _domain(ll: Any, ur: Any) -> list[list[float]]:
    corners = [(ll.x, ll.y), (ur.x, ll.y), (ur.x, ur.y), (ll.x, ur.y), (ll.x, ll.y)]
    return [_lnglat(x, y) for x, y in corners]


def _file_info(path: Path | None) -> dict[str, Any]:
    return {
        "path": str(path) if path is not None else None,
        "name": path.name if path is not None else None,
        "exists": bool(path is not None and path.exists()),
    }


@router.get("/summary")
def get_transport_summary() -> dict[str, Any]:
    """Transport setup for the viewer (input QA)."""
    model_state.require_loaded()
    model = model_state.model
    t = getattr(model, "transport", None) if model is not None else None
    if t is None:
        return {"available": False}

    from pyiwfm.io.transport.results import intended_grid_counts, lagrangian_grid

    common = t.common
    out: dict[str, Any] = {
        "available": True,
        "main_file": str(t.main_file) if t.main_file else None,
        "coupled": common.is_coupled,
        "coupling_option": common.coupling_option,
        "velocity_file": _file_info(common.velocity_file),
        "head_file": _file_info(common.head_file),
        "velocity_factor": common.velocity_factor,
        "head_factor": common.head_factor,
        "porosity": _property_summary(common.porosity),
        "warnings": list(t.warnings),
        "solute": None,
        "particle_tracking": None,
    }
    s = t.solute
    if s is not None:
        sol: dict[str, Any] = {
            "solution_type": s.solution_type,
            "dispersivity": _property_summary(s.dispersivity),
            "horizontal_ratio": getattr(s.dispersivity, "horizontal_ratio", None),
            "vertical_ratio": getattr(s.dispersivity, "vertical_ratio", None),
            "initial_concentration": _property_summary(s.initial_concentration),
        }
        lag = s.lagrangian
        if lag is not None:
            g = lagrangian_grid(lag)
            inx, iny = intended_grid_counts(lag)
            sol.update(
                {
                    "begin_date": lag.begin_date,
                    "end_date": lag.end_date,
                    "output_skip": lag.output_skip,
                    "n_parcels": lag.n_parcels,
                    "concentration_factor": lag.concentration_factor,
                    "grid": {
                        "nx": g.nx,
                        "ny": g.ny,
                        "dx": lag.dx,
                        "dy": lag.dy,
                        "intended_nx": inx,
                        "intended_ny": iny,
                    },
                    "domain": _domain(lag.lower_left, lag.upper_right),
                    "sources": [
                        {
                            "position": _lnglat(src.x, src.y),
                            "z": src.z,
                            "concentration": src.concentration,
                            "flow_rate": src.flow_rate,
                            "start": src.start,
                            "end": src.end,
                        }
                        for src in lag.sources
                    ],
                    "output": _file_info(lag.output_file),
                }
            )
        out["solute"] = sol
    pt = t.particle_tracking
    if pt is not None:
        out["particle_tracking"] = {
            "track_type": pt.track_type,
            "solution_type": pt.solution_type,
            "release_skip": pt.release_skip,
            "output_skip": pt.output_skip,
            "begin_date": pt.begin_date,
            "end_date": pt.end_date,
            # NUMPAR: an upper limit; the particles actually released are in
            # the output (/particles -> n_particles)
            "max_particles": pt.n_particles,
            "domain": _domain(pt.lower_left, pt.upper_right),
            "sources": [
                {"position": _lnglat(src.x, src.y), "z": src.z, "start": src.start, "end": src.end}
                for src in pt.sources
            ],
            "output": _file_info(pt.output_file),
        }
    return out


def _property_summary(data: Any) -> dict[str, Any] | None:
    if data is None:
        return None
    summary: dict[str, Any] = {"option": data.option, "factor": data.factor}
    if data.option == 1:
        summary["layer_values"] = list(data.layer_values)
    else:
        vals = np.array([v for vs in data.node_values.values() for v in vs], dtype=float)
        summary["n_nodes"] = len(data.node_values)
        summary["min"] = float(vals.min()) if vals.size else None
        summary["max"] = float(vals.max()) if vals.size else None
    return summary


@router.get("/concentration")
def get_concentration(
    time: int = Query(default=-1, description="Output index (negative counts from the end)"),
    layer: int = Query(default=1, ge=1),
    min_value: float = Query(default=0.0, description="Only cells above this value"),
) -> dict[str, Any]:
    """One layer of solute concentrations at one output time (WGS84 cells)."""
    t = _transport()
    lag = t.solute.lagrangian if t.solute is not None else None
    if lag is None or lag.output_file is None or not lag.output_file.exists():
        raise HTTPException(status_code=404, detail="No solute concentration output found")

    from pyiwfm.io.transport.results import read_concentrations

    res = _cached(lag.output_file, read_concentrations)
    if not res.times:
        raise HTTPException(status_code=404, detail="The concentration output has no times")
    if layer > res.n_layers:
        raise HTTPException(status_code=400, detail=f"layer must be 1..{res.n_layers}")
    n_t = len(res.times)
    ti = time if time >= 0 else n_t + time
    if not 0 <= ti < n_t:
        raise HTTPException(status_code=400, detail=f"time index must be in 0..{n_t - 1}")

    cols = np.flatnonzero(res.layer == layer)
    vals = res.values[ti, cols]
    layer_max = float(np.nanmax(res.values[:, cols])) if cols.size else 0.0
    keep = np.flatnonzero(vals > min_value)
    truncated = keep.size > MAX_CELLS
    if truncated:
        keep = keep[np.argsort(vals[keep])[::-1][:MAX_CELLS]]
    hx, hy = lag.dx / 2.0, lag.dy / 2.0
    cells = []
    for k in keep:
        j = cols[k]
        x, y = float(res.x[j]), float(res.y[j])
        cells.append(
            {
                "polygon": [
                    _lnglat(x - hx, y - hy),
                    _lnglat(x + hx, y - hy),
                    _lnglat(x + hx, y + hy),
                    _lnglat(x - hx, y + hy),
                ],
                "value": round(float(vals[k]), 6),
                "ix": int(res.ix[j]),
                "iy": int(res.iy[j]),
            }
        )
    return {
        "times": res.times,
        "time_index": ti,
        "time": res.times[ti],
        "layer": layer,
        "n_layers": res.n_layers,
        "max_value": layer_max,
        "n_cells": int(cols.size),
        "truncated": truncated,
        "cells": cells,
    }


@router.get("/particles")
def get_particles(max_particles: int = Query(default=2000, ge=1)) -> dict[str, Any]:
    """Particle tracking paths in WGS84 (one path per particle)."""
    t = _transport()
    pt = t.particle_tracking
    if pt is None or pt.output_file is None or not pt.output_file.exists():
        raise HTTPException(status_code=404, detail="No particle tracking output found")

    from pyiwfm.io.transport.results import read_particle_paths

    df = _cached(pt.output_file, read_particle_paths)
    times = list(dict.fromkeys(df["time"].tolist()))
    particles: list[dict[str, Any]] = []
    for pid, grp in df.groupby("particle_id", sort=True):
        if len(particles) >= max_particles:
            break
        particles.append(
            {
                "id": int(pid),
                "path": [_lnglat(x, y) for x, y in zip(grp["x"], grp["y"], strict=True)],
                "times": grp["time"].tolist(),
                "z": [round(float(z), 3) for z in grp["z"]],
                "layers": [int(v) for v in grp["layer"]],
            }
        )
    return {
        "track_type": pt.track_type,
        "times": times,
        "n_particles": int(df["particle_id"].nunique()),
        "particles": particles,
    }
