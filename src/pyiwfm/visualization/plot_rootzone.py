"""Element maps of root zone v4.x land-use parameters.

Shows the values IWFM actually uses, which is what matters for QA:

* ``"initial_abstraction"`` - SCS lambda after IWFM's defaults (0.2 when
  not given; urban IA <= 0 and native/riparian IA < 0 also mean 0.2);
* ``"root_depth_scaling"`` - per-element root-depth scaling factors
  (1.0 where no table is given);
* ``"curve_number"`` - curve numbers.

Land uses: ``"nonponded"``, ``"ponded"``, ``"urban"``, ``"native"``; for
non-ponded and ponded crops and native/riparian categories, *index* picks
the crop or category (0-based, native categories first).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from pyiwfm.core.model import IWFMModel

QUANTITIES = ("initial_abstraction", "root_depth_scaling", "curve_number")
LAND_USES = ("nonponded", "ponded", "urban", "native")

_CONFIG_ATTR = {
    "nonponded": "nonponded_config",
    "ponded": "ponded_config",
    "urban": "urban_config",
    "native": "native_riparian_config",
}


def _per_element(cfg: Any, quantity: str, land_use: str, index: int) -> dict[int, float]:
    from pyiwfm.io.rootzone import v4x

    if quantity == "initial_abstraction":
        if land_use in ("nonponded", "ponded"):
            return {e: vals[index] for e, vals in v4x.effective_ag_initial_abstraction(cfg).items()}
        if land_use == "urban":
            return v4x.effective_urban_initial_abstraction(cfg)
        return {e: vals[index] for e, vals in v4x.effective_native_initial_abstraction(cfg).items()}
    if quantity == "root_depth_scaling":
        rows = {r.element_id: r.values for r in getattr(cfg, "root_depth_scaling", [])}
        ids = _element_ids(cfg, land_use)
        return {e: (rows[e][index] if e in rows else 1.0) for e in ids}
    if quantity == "curve_number":
        if land_use in ("nonponded", "ponded"):
            return {r.element_id: r.values[index] for r in cfg.curve_numbers}
        if land_use == "urban":
            return {r.element_id: r.curve_number for r in cfg.element_data}
        return {
            r.element_id: (r.cns[index] if r.cns else [r.native_cn, r.riparian_cn][index])
            for r in cfg.element_data
        }
    raise ValueError(f"quantity must be one of {QUANTITIES}, got {quantity!r}")


def _element_ids(cfg: Any, land_use: str) -> list[int]:
    if land_use in ("nonponded", "ponded"):
        return [r.element_id for r in cfg.curve_numbers]
    return [r.element_id for r in cfg.element_data]


def rootzone_element_values(
    model: IWFMModel, quantity: str, land_use: str, index: int = 0
) -> NDArray[np.float64]:
    """Values per element (sorted element-ID order, NaN where undefined)."""
    if land_use not in LAND_USES:
        raise ValueError(f"land_use must be one of {LAND_USES}, got {land_use!r}")
    rz = model.rootzone
    cfg = getattr(rz, _CONFIG_ATTR[land_use], None) if rz is not None else None
    if cfg is None:
        raise ValueError(f"the model has no v4.x {land_use} root zone data")
    if model.mesh is None:
        raise ValueError("the model has no mesh")
    values = _per_element(cfg, quantity, land_use, index)
    ids = sorted(model.mesh.elements)
    return np.array([values.get(e, np.nan) for e in ids], dtype=float)


def plot_rootzone_parameter_map(
    model: IWFMModel,
    quantity: str = "initial_abstraction",
    land_use: str = "nonponded",
    index: int = 0,
    ax: Axes | None = None,
    cmap: str = "viridis",
    figsize: tuple[float, float] = (10, 8),
) -> tuple[Figure, Axes]:
    """Map of a root zone land-use parameter by element (values IWFM uses)."""
    from pyiwfm.visualization.plot_mesh import plot_scalar_field

    assert model.mesh is not None
    values = rootzone_element_values(model, quantity, land_use, index)
    fig, ax = plot_scalar_field(
        model.mesh,
        values,
        field_type="cell",
        ax=ax,
        cmap=cmap,
        figsize=figsize,
    )
    label = quantity.replace("_", " ")
    ax.set_title(f"{land_use} {label}" + (f" [{index}]" if land_use != "urban" else ""))
    ax.set_aspect("equal")
    ax.tick_params(axis="x", labelrotation=30)
    return fig, ax
