"""Transport outputs and the saved-flow velocity file.

* :func:`read_concentrations` - solute concentration output (STROFL)
* :func:`read_particle_paths` - particle tracking output (PARTRCKOUT)
* :func:`iter_tecplot_velocities` / :func:`read_tecplot_velocities` - the
  groundwater Tecplot velocity output that transport reads as VELFL
* :func:`lagrangian_grid` - the concentration grid as IWFM builds it

Layout notes (``Package_LagrangianSoluteTransport.f90``):

* The concentration header row labelled ``ROW`` holds the **x** index (ix)
  and the row labelled ``COLUMN`` holds the **y** index (iy, counted down
  from the top of the domain): IWFM swaps the labels.
* Columns run layer (outer), ix, iy (inner).  The header label field is 17
  characters wide and the data time stamp 16, so header and data columns
  are offset by one character; both are parsed by whitespace here.
* IWFM 2026.0.1848 counts the grid with DX and DY swapped:
  ``NX = nint((Xur-Xll)/DY)``, ``NY = nint((Yur-Yll)/DX)``; points are at
  ``Xll + ix*DX`` and ``Yur - iy*DY``.  The IWFM fork (from ac66ffa) counts
  with DX for x and DY for y (:func:`intended_grid_counts`).
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from pyiwfm.core.exceptions import FileFormatError

if TYPE_CHECKING:
    import pandas as pd

    from pyiwfm.io.transport.config import LagrangianSoluteConfig

logger = logging.getLogger(__name__)

_HEADER_LABELS = ("XCOORD", "YCOORD", "ZCOORD", "ROW", "COLUMN", "LAYER", "INDEX")


# ---------------------------------------------------------------------------
# Concentration grid
# ---------------------------------------------------------------------------


def _nint(v: float) -> int:
    """Fortran NINT (round half away from zero)."""
    return int(math.floor(abs(v) + 0.5)) * (1 if v >= 0 else -1)


@dataclass
class LagrangianGrid:
    """Concentration grid of the Lagrangian solute transport, as IWFM builds it."""

    nx: int
    ny: int
    x: NDArray[np.float64]  # (nx,) point x for ix = 1..nx
    y: NDArray[np.float64]  # (ny,) point y for iy = 1..ny (top down)
    dx: float
    dy: float

    @property
    def n_cells(self) -> int:
        return self.nx * self.ny


def lagrangian_grid(cfg: LagrangianSoluteConfig) -> LagrangianGrid:
    """Grid points as IWFM 2026.0.1848's ``Package_LagrangianSoluteTransport``
    computes them.

    Reproduces its DX/DY swap in the counts; :func:`intended_grid_counts`
    gives the counts it was meant to use (and the IWFM fork uses).
    """
    ll, ur = cfg.lower_left, cfg.upper_right
    nx = _nint((ur.x - ll.x) / cfg.dy)
    ny = _nint((ur.y - ll.y) / cfg.dx)
    if cfg.dx != cfg.dy:
        logger.warning(
            "Lagrangian grid: DX (%s) != DY (%s); IWFM 2026.0.1848's grid has %d x %d "
            "points (intended %d x %d, as in the IWFM fork)",
            cfg.dx,
            cfg.dy,
            nx,
            ny,
            *intended_grid_counts(cfg),
        )
    x = (ll.x + np.arange(1, nx + 1) * cfg.dx).astype(np.float64)
    y = (ur.y - np.arange(1, ny + 1) * cfg.dy).astype(np.float64)
    return LagrangianGrid(nx, ny, x, y, cfg.dx, cfg.dy)


def intended_grid_counts(cfg: LagrangianSoluteConfig) -> tuple[int, int]:
    """(nx, ny) with DX for x and DY for y (the IWFM fork from ac66ffa)."""
    ll, ur = cfg.lower_left, cfg.upper_right
    return _nint((ur.x - ll.x) / cfg.dx), _nint((ur.y - ll.y) / cfg.dy)


# ---------------------------------------------------------------------------
# Concentration output
# ---------------------------------------------------------------------------


@dataclass
class ConcentrationResults:
    """Solute concentrations at the transport grid points.

    ``values[t, j]`` is the concentration at time ``times[t]`` and column
    ``j``; ``ix``/``iy``/``layer`` give the grid indices of each column
    (``ix`` counts along x, ``iy`` from the top row down), ranked from the
    coordinates: IWFM 2026.0.1848 and the IWFM fork label ROW / COLUMN
    differently. ``x``/``y`` are as written: the cell's lower-right corner
    (2026.0.1848) or its centre (fork).
    """

    times: list[str]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    z: NDArray[np.float64]
    ix: NDArray[np.int64]
    iy: NDArray[np.int64]
    layer: NDArray[np.int64]
    values: NDArray[np.float64]
    title: list[str] = field(default_factory=list)

    @property
    def nx(self) -> int:
        return int(np.max(self.ix)) if self.ix.size else 0

    @property
    def ny(self) -> int:
        return int(np.max(self.iy)) if self.iy.size else 0

    @property
    def n_layers(self) -> int:
        return int(np.max(self.layer)) if self.layer.size else 0

    def grid(self, t: int | str) -> NDArray[np.float64]:
        """Concentrations at one time as ``(layer, iy, ix)`` (row 0 = top)."""
        ti = self.times.index(t) if isinstance(t, str) else t
        out = np.full((self.n_layers, self.ny, self.nx), np.nan)
        out[self.layer - 1, self.iy - 1, self.ix - 1] = self.values[ti]
        return out

    def extent(self) -> tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) of the grid points."""
        return (
            float(np.min(self.x)),
            float(np.max(self.x)),
            float(np.min(self.y)),
            float(np.max(self.y)),
        )


def read_concentrations(path: Path | str) -> ConcentrationResults:
    """Read the Lagrangian solute transport concentration output (STROFL)."""
    path = Path(path)
    header: dict[str, NDArray[np.float64]] = {}
    title: list[str] = []
    times: list[str] = []
    rows: list[NDArray[np.float64]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            if line[0] in "Cc*":
                title.append(line.rstrip())
                continue
            first = line.split(None, 1)[0]
            if first in _HEADER_LABELS and len(header) < len(_HEADER_LABELS):
                rest = line.split(None, 1)[1] if len(line.split(None, 1)) > 1 else ""
                header[first] = np.array(rest.split(), dtype=float)
                continue
            stamp = line[:16].strip()
            vals = np.array(line[16:].split(), dtype=float)
            times.append(stamp)
            rows.append(vals)
    missing = [lb for lb in _HEADER_LABELS if lb not in header]
    if missing:
        raise FileFormatError(f"{path.name}: missing header row(s) {missing}")
    n = header["INDEX"].size
    for lb in _HEADER_LABELS:
        if header[lb].size != n:
            raise FileFormatError(
                f"{path.name}: header row {lb} has {header[lb].size} values, expected {n}"
            )
    values = np.vstack(rows) if rows else np.empty((0, n))
    if values.shape[1] != n:
        raise FileFormatError(f"{path.name}: data rows have {values.shape[1]} values, expected {n}")
    # Grid indices from the coordinates: IWFM 2026.0.1848 labels the x index
    # "ROW" and the y index "COLUMN" and writes each cell's lower-right
    # corner; the IWFM fork (from 56b83ef) labels them the other way round
    # and writes cell centres. Ranking the coordinates reads both.
    x, y = header["XCOORD"], header["YCOORD"]
    ux = np.unique(x)
    uy = np.unique(y)
    ix = np.searchsorted(ux, x).astype(np.int64) + 1
    iy = (uy.size - np.searchsorted(uy, y)).astype(np.int64)  # 1 = top row
    return ConcentrationResults(
        times=times,
        x=x,
        y=y,
        z=header["ZCOORD"],
        ix=ix,
        iy=iy,
        layer=header["LAYER"].astype(np.int64),
        values=values,
        title=title,
    )


# ---------------------------------------------------------------------------
# Particle tracking output
# ---------------------------------------------------------------------------


def read_particle_paths(path: Path | str) -> pd.DataFrame:
    """Read the particle tracking output (PARTRCKOUT).

    Returns a DataFrame with columns ``time``, ``particle_id``, ``x``,
    ``y``, ``z``, ``layer`` (one row per live particle per output step).
    For BACKWARD tracking IWFM stamps rows with the forward simulation
    date.
    """
    import pandas as pd

    path = Path(path)
    recs: list[tuple[str, int, float, float, float, int]] = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip() or line[0] in "Cc*":
                continue
            parts = line.split()
            if parts[0] == "TIME":
                continue
            if len(parts) < 6:
                continue
            recs.append(
                (
                    parts[0],
                    int(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                    int(parts[5]),
                )
            )
    df: pd.DataFrame = pd.DataFrame.from_records(
        recs, columns=["time", "particle_id", "x", "y", "z", "layer"]
    )
    return df


# ---------------------------------------------------------------------------
# Tecplot velocity file (VELFL)
# ---------------------------------------------------------------------------

_ZONE_T_RE = re.compile(r'T\s*=\s*"([^"]*)"', re.IGNORECASE)
_ZONE_N_RE = re.compile(r"\bN\s*=\s*(\d+)", re.IGNORECASE)


@dataclass
class TecplotVelocityHeader:
    n_nodes: int
    n_layers: int
    variables: list[str]
    x: NDArray[np.float64]
    y: NDArray[np.float64]


@dataclass
class VelocityBlock:
    """One time step: ``velocities[layer, component, node]`` (VX, VY, VZ)."""

    zone_title: str
    velocities: NDArray[np.float64]


def _read_header(fh: Iterator[str]) -> tuple[TecplotVelocityHeader, str]:
    variables: list[str] = []
    n_nodes = 0
    coords: list[list[float]] = []
    for line in fh:
        s = line.strip()
        up = s.upper()
        if up.startswith("VARIABLES"):
            variables = re.findall(r'"([^"]+)"', s)
            continue
        if up.startswith("ZONE") and n_nodes == 0:
            m = _ZONE_N_RE.search(s)
            if m:
                n_nodes = int(m.group(1))
            continue
        if up.startswith("TEXT"):
            break
        if n_nodes and len(coords) < n_nodes and s:
            parts = s.split()
            try:
                coords.append([float(parts[0]), float(parts[1])])
            except (ValueError, IndexError):
                pass
    else:
        raise FileFormatError("Tecplot velocity file: no TEXT record before the first time step")
    n_layers = sum(1 for v in variables if v.upper().startswith("VX"))
    if n_nodes == 0 or n_layers == 0:
        raise FileFormatError(
            "Tecplot velocity file: could not determine nodes (ZONE N=) or layers (VX_L*)"
        )
    arr = np.array(coords, dtype=float) if coords else np.zeros((0, 2))
    hdr = TecplotVelocityHeader(
        n_nodes=n_nodes,
        n_layers=n_layers,
        variables=variables,
        x=arr[:, 0] if arr.size else np.array([]),
        y=arr[:, 1] if arr.size else np.array([]),
    )
    return hdr, line


def iter_tecplot_velocities(
    path: Path | str,
) -> tuple[TecplotVelocityHeader, Iterator[VelocityBlock]]:
    """Header plus an iterator over the velocity blocks, one per flow step.

    Blocks hold the raw velocities as written by the groundwater component
    (multiply by FACTVEL and divide by porosity for IWFM's pore velocity).
    """
    path = Path(path)
    fh = open(path, encoding="utf-8", errors="replace")  # noqa: SIM115 - closed by generator
    try:
        hdr, _ = _read_header(fh)
    except Exception:
        fh.close()
        raise
    need = 3 * hdr.n_nodes * hdr.n_layers

    def blocks() -> Iterator[VelocityBlock]:
        with fh:
            title = ""
            values: list[float] = []
            in_block = False
            blank_inside = False
            for line in fh:
                s = line.strip()
                up = s[:4].upper()
                if up == "ZONE":
                    m = _ZONE_T_RE.search(s)
                    title = m.group(1) if m else s
                    values, in_block, blank_inside = [], True, False
                    continue
                if up == "TEXT":
                    continue
                if not in_block:
                    continue
                if not s:
                    blank_inside = True
                    continue
                values.extend(float(v) for v in s.split())
                if len(values) >= need:
                    if blank_inside:
                        logger.warning(
                            "%s: blank line inside velocity block %r; IWFM's reader stops "
                            "with 'Velocity read error' on this file",
                            path.name,
                            title,
                        )
                    arr = np.array(values[:need]).reshape(hdr.n_layers, 3, hdr.n_nodes)
                    in_block = False
                    yield VelocityBlock(title, arr)

    return hdr, blocks()


def read_tecplot_velocities(
    path: Path | str, max_steps: int | None = None
) -> tuple[TecplotVelocityHeader, list[str], NDArray[np.float64]]:
    """All velocity blocks as ``(n_steps, layer, component, node)``."""
    hdr, it = iter_tecplot_velocities(path)
    titles: list[str] = []
    arrays: list[NDArray[np.float64]] = []
    for i, blk in enumerate(it):
        if max_steps is not None and i >= max_steps:
            break
        titles.append(blk.zone_title)
        arrays.append(blk.velocities)
    data = np.stack(arrays) if arrays else np.empty((0, hdr.n_layers, 3, hdr.n_nodes))
    return hdr, titles, data
