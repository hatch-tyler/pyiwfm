"""Plots for the IWFM transport component (IWFM 2026.0.1848+).

* :func:`plot_transport_setup` - mesh, transport domains and sources (input QA)
* :func:`plot_concentration_map` - solute concentrations on the transport grid
* :func:`plot_concentration_timeseries` - concentration at a point over time
* :func:`plot_particle_paths` - particle tracking paths
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from pyiwfm.core.mesh import AppGrid
    from pyiwfm.io.transport.config import Point3D, TransportConfig
    from pyiwfm.io.transport.results import ConcentrationResults


def _axes(ax: Axes | None, figsize: tuple[float, float]) -> tuple[Figure, Axes]:
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax
    return ax.get_figure(), ax  # type: ignore[return-value]


def _mesh_outline(grid: AppGrid, ax: Axes, color: str = "0.7", lw: float = 0.3) -> None:
    from pyiwfm.visualization.plot_mesh import plot_mesh

    plot_mesh(grid, ax=ax, edge_color=color, edge_width=lw, fill_color="none")


def _rectangle(ax: Axes, ll: Point3D, ur: Point3D, color: str, label: str) -> None:
    from matplotlib.patches import Rectangle

    ax.add_patch(
        Rectangle(
            (ll.x, ll.y),
            ur.x - ll.x,
            ur.y - ll.y,
            fill=False,
            edgecolor=color,
            linewidth=1.5,
            linestyle="--",
            label=label,
        )
    )


def plot_transport_setup(
    cfg: TransportConfig,
    grid: AppGrid | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (10, 8),
) -> tuple[Figure, Axes]:
    """Mesh, transport domains and sources, for checking transport input.

    Draws the Lagrangian solute domain and its concentration grid extent,
    the particle-tracking domain, and the solute (squares) and particle
    (dots) sources.
    """
    fig, ax = _axes(ax, figsize)
    if grid is not None:
        _mesh_outline(grid, ax)
    sol = cfg.solute.lagrangian if cfg.solute is not None else None
    if sol is not None:
        _rectangle(ax, sol.lower_left, sol.upper_right, "tab:red", "solute domain")
        if sol.sources:
            ax.scatter(
                [s.x for s in sol.sources],
                [s.y for s in sol.sources],
                marker="s",
                s=18,
                color="tab:red",
                label=f"solute sources ({len(sol.sources)})",
                zorder=3,
            )
    pt = cfg.particle_tracking
    if pt is not None:
        _rectangle(ax, pt.lower_left, pt.upper_right, "tab:blue", "particle domain")
        if pt.sources:
            ax.scatter(
                [s.x for s in pt.sources],
                [s.y for s in pt.sources],
                marker="o",
                s=12,
                color="tab:blue",
                label=f"{pt.track_type.lower()} particle sources ({len(pt.sources)})",
                zorder=3,
            )
    mode = "coupled with flow" if cfg.common.is_coupled else "from saved flow results"
    ax.set_title(f"Transport setup ({mode})")
    ax.set_aspect("equal")
    ax.legend(loc="best", fontsize=8)
    return fig, ax


def plot_concentration_map(
    results: ConcentrationResults,
    time: int | str = -1,
    layer: int = 1,
    grid: AppGrid | None = None,
    ax: Axes | None = None,
    cmap: str = "viridis",
    log: bool = False,
    mask_zero: bool = True,
    vmin: float | None = None,
    vmax: float | None = None,
    figsize: tuple[float, float] = (10, 8),
) -> tuple[Figure, Axes]:
    """Solute concentrations of one layer at one output time.

    Parameters
    ----------
    results : ConcentrationResults
        From :func:`pyiwfm.io.transport.read_concentrations`.
    time : int or str
        Output index or time stamp (default: last).
    layer : int
        1-based layer.
    grid : AppGrid, optional
        Model mesh drawn underneath.
    log : bool
        Logarithmic colour scale (zeros are left blank).
    mask_zero : bool
        Leave cells with zero concentration blank so the mesh shows.
    """
    from matplotlib.colors import LogNorm

    fig, ax = _axes(ax, figsize)
    ti = results.times.index(time) if isinstance(time, str) else time
    stamp = results.times[ti]
    data = results.grid(ti)[layer - 1]  # (iy, ix), row 0 = top
    xs = np.unique(results.x)
    ys = np.unique(results.y)
    dx = float(np.min(np.diff(xs))) if xs.size > 1 else 1.0
    dy = float(np.min(np.diff(ys))) if ys.size > 1 else 1.0
    extent = (np.min(xs) - dx / 2, np.max(xs) + dx / 2, np.min(ys) - dy / 2, np.max(ys) + dy / 2)
    masked = np.ma.masked_invalid(data)
    if mask_zero:
        masked = np.ma.masked_equal(masked, 0.0)
    norm: Any = None
    if log:
        masked = np.ma.masked_less_equal(masked, 0.0)
        norm = LogNorm(vmin=vmin, vmax=vmax)
    if grid is not None:
        _mesh_outline(grid, ax)
    im = ax.imshow(
        masked,
        extent=extent,
        origin="upper",
        cmap=cmap,
        norm=norm,
        vmin=None if log else vmin,
        vmax=None if log else vmax,
        interpolation="nearest",
        zorder=2,
    )
    fig.colorbar(im, ax=ax, label="Concentration")
    ax.set_title(f"Solute concentration, layer {layer}, {stamp}")
    ax.set_aspect("equal")
    ax.tick_params(axis="x", labelrotation=30)
    return fig, ax


def plot_concentration_timeseries(
    results: ConcentrationResults,
    x: float,
    y: float,
    layers: list[int] | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (10, 5),
) -> tuple[Figure, Axes]:
    """Concentration over time at the grid point nearest (x, y), per layer."""
    from pyiwfm.io.timeseries.ascii import iwfm_date_to_iso

    fig, ax = _axes(ax, figsize)
    layers = layers or list(range(1, results.n_layers + 1))
    d2 = (results.x - x) ** 2 + (results.y - y) ** 2
    try:
        times = np.array([np.datetime64(iwfm_date_to_iso(t)) for t in results.times])
    except (ValueError, TypeError):
        times = np.arange(len(results.times))
    for lay in layers:
        cols = np.flatnonzero(results.layer == lay)
        if cols.size == 0:
            continue
        j = cols[np.argmin(d2[cols])]
        ax.plot(times, results.values[:, j], marker="o", ms=3, label=f"layer {lay}")
    j0 = int(np.argmin(d2))
    ax.set_title(f"Concentration near ({results.x[j0]:.0f}, {results.y[j0]:.0f})")
    ax.set_ylabel("Concentration")
    ax.legend()
    return fig, ax


def plot_particle_paths(
    paths: pd.DataFrame,
    grid: AppGrid | None = None,
    color_by: str = "particle_id",
    max_particles: int | None = None,
    ax: Axes | None = None,
    figsize: tuple[float, float] = (10, 8),
) -> tuple[Figure, Axes]:
    """Particle tracking paths.

    Parameters
    ----------
    paths : DataFrame
        From :func:`pyiwfm.io.transport.read_particle_paths`.
    color_by : str
        ``"particle_id"`` (one colour per particle) or ``"layer"``.
    max_particles : int, optional
        Draw only the first *n* particles.
    """
    fig, ax = _axes(ax, figsize)
    if grid is not None:
        _mesh_outline(grid, ax)
    ids = sorted(paths["particle_id"].unique())
    if max_particles is not None:
        ids = ids[:max_particles]
    cmap = plt.get_cmap("tab20")
    for k, pid in enumerate(ids):
        p = paths[paths["particle_id"] == pid]
        if color_by == "layer":
            for lay, seg in p.groupby("layer"):
                ax.plot(seg["x"], seg["y"], ".", ms=2, color=cmap(int(lay) % 20))
            ax.plot(p["x"], p["y"], "-", lw=0.5, color="0.5")
        else:
            ax.plot(p["x"], p["y"], "-", lw=0.8, color=cmap(k % 20))
        ax.plot(p["x"].iloc[0], p["y"].iloc[0], "o", ms=3, color="k")
    ax.set_title(f"Particle paths ({len(ids)} particles)")
    ax.set_aspect("equal")
    ax.tick_params(axis="x", labelrotation=30)
    return fig, ax
