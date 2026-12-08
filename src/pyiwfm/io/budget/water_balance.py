"""Model-wide water balance flows between components (for Sankey diagrams).

Turns the IWFM component budgets (groundwater, streams, root zone, lakes,
unsaturated zone) into a list of flows between components.

How flows are found
-------------------
* Each budget column is classified by IWFM's own balance markers in the full
  column titles (see :meth:`BudgetReader.get_column_titles`): ``(+)`` terms
  enter the component, ``(-)`` terms leave it.  Storage, discrepancy and
  unmarked (informational) columns are not flows.  Files without titles fall
  back to keyword classification.
* The other end of each flow is found with an ordered rule list per budget,
  most specific first, so ``GW Return Flow`` is not taken for ``Return Flow``
  and ``Diversion Spills`` (an inflow to the stream) is not taken for
  ``Diversion``.
* A flow between two components appears in both budgets.  It is drawn once,
  from the budget of the component receiving it, so it is not double
  counted.  A net term (e.g. ``Gain from Stream``) whose total is negative
  is drawn in the reverse direction.
* Each budget is totalled over the whole simulation, for the model-wide
  location (``ENTIRE MODEL AREA``) when the file has one, otherwise summed
  over all locations.  Stream reach budgets have no model-wide location;
  their upstream, tributary and downstream terms also carry flow between
  reaches, so only their net is drawn.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pyiwfm.io.budget.reader import BudgetReader

__all__ = ["COMPONENT_NAMES", "WaterBalanceFlow", "build_water_balance", "budget_flows"]

#: Sankey node name for each budget type key used by the web viewer.
COMPONENT_NAMES: dict[str, str] = {
    "gw": "Groundwater",
    "stream": "Streams",
    "rootzone": "Root Zone",
    "lake": "Lakes",
    "unsaturated": "Unsaturated Zone",
}

# Placeholders resolved by which budgets are present.
_ABOVE_GW = "@above_gw"  # Unsaturated Zone if modelled, else Root Zone
_BELOW_RZ = "@below_rz"  # Unsaturated Zone if modelled, else Groundwater

# Ordered (pattern, counterpart) rules, most specific first.  Patterns are
# matched against the title with "_" read as a space, so the short DSS names
# of files without full titles (GW_RTRN_FLOW, DIV_SPILL) also match.
_RULES: dict[str, list[tuple[str, str]]] = {
    "gw": [
        (r"deep perc", _ABOVE_GW),
        (r"gain from (stream|strm)", "Streams"),
        (r"gain from lake", "Lakes"),
        (r"boundary inflow", "Boundary Inflow"),
        (r"subsurf\w* irrigation", "Subsurface Irrigation"),
        (r"subsidence", "Subsidence"),
        (r"tile drain", "Streams"),
        (r"gw (return|rtrn) flow", "Streams"),
        (r"recharge", "Recharge"),
        (r"pumping", "Pumping"),
        (r"(outflow to root zone|flow to rootzone)", "Root Zone"),
        (r"net subsurf\w* inflow", "Adjacent Subregions"),
    ],
    "stream": [
        (r"upstr\w* inflow", "Upstream Inflow"),
        (r"downstr\w* outflow", "Downstream Outflow"),
        (r"trib\w* inflow", "Tributary Inflow"),
        (r"tile dr", "Groundwater"),
        (r"gw (return|rtrn) flow", "Groundwater"),
        (r"div\w* spill", "Diversions"),
        (r"pond dr", "Root Zone"),
        (r"return flow", "Root Zone"),
        (r"runoff", "Root Zone"),
        (r"gain (from|frm) gw", "Groundwater"),
        (r"gain (from|frm) lake", "Lakes"),
        (r"riparian et", "Root Zone"),
        (r"evap", "Evaporation"),
        (r"by-?pass", "Bypasses"),
        (r"diversion", "Diversions"),
    ],
    "lake": [
        # Lake-to-lake flow is internal to the lake component (dropped).
        (r"upstream lake|frm uplake", "Lakes"),
        (r"(from|frm) (streams|strm)", "Streams"),
        (r"(from|frm) bypass", "Bypasses"),
        (r"gw (return|rtrn) flow", "Groundwater"),
        (r"pond dr", "Root Zone"),
        (r"return flow", "Root Zone"),
        (r"runoff", "Root Zone"),
        (r"precip", "Precipitation"),
        (r"gain (from|frm) (groundwater|gw)", "Groundwater"),
        (r"evap", "Evaporation"),
        # Lake outflow enters the stream network (the stream budget's
        # "Gain from Lake") or a downstream lake.
        (r"outflow", "Streams"),
    ],
    "rootzone": [
        (r"land expansion", "Land Expansion"),
        (r"infiltr", "Precipitation & Applied Water"),
        (r"stream inflow for et|strm in et", "Streams"),
        (r"(groundwater|gw) inflow", "Groundwater"),
        (r"other inflow", "Other Inflow"),
        (r"pond drain", "Streams"),
        (r"\bet\b", "Evapotranspiration"),
        (r"perc", _BELOW_RZ),
    ],
    "unsaturated": [
        (r"deep perc", "Groundwater"),
        (r"perc", "Root Zone"),
    ],
}

_COMPILED: dict[str, list[tuple[re.Pattern[str], str]]] = {
    btype: [(re.compile(p, re.IGNORECASE), dst) for p, dst in rules]
    for btype, rules in _RULES.items()
}

_MODEL_WIDE_RE = re.compile(r"entire model|whole model|model area|^total", re.IGNORECASE)
_SIGN_SUFFIX_RE = re.compile(r"\s*\((\+|-|=)\)\s*$")
# Stream-reach terms that also carry flow between reaches.
_STREAM_ROUTING_RE = re.compile(r"upstr\w* inflow|downstr\w* outflow|trib\w* inflow", re.IGNORECASE)


@dataclass
class WaterBalanceFlow:
    """One flow between two Sankey nodes, totalled over the simulation."""

    source: str
    target: str
    value: float
    labels: list[str] = field(default_factory=list)


def _location_totals(reader: BudgetReader) -> tuple[np.ndarray, str]:
    """Per-column totals over all timesteps for the model-wide location.

    Returns the totals and a short description of the location basis.
    """
    locations = list(reader.locations)
    for i, name in enumerate(locations):
        if _MODEL_WIDE_RE.search(name):
            _, values = reader.get_values(i)
            return np.nansum(np.asarray(values, dtype=float), axis=0), name
    total: np.ndarray | None = None
    for i in range(len(locations) or 1):
        _, values = reader.get_values(i)
        col_sum = np.nansum(np.asarray(values, dtype=float), axis=0)
        total = col_sum if total is None else total + col_sum
    assert total is not None
    n = len(locations) or 1
    return total, f"sum of {n} locations" if n > 1 else (locations[0] if locations else "")


def _signed_columns(
    reader: BudgetReader, location: int, headers: list[str]
) -> list[tuple[int, str]]:
    """Return ``(column, '+'|'-')`` for the flow columns of a budget."""
    from pyiwfm.io.budget.checks import (
        _classify_by_titles,
        _classify_columns,
        _get_column_types,
        _get_titles,
    )

    titles = _get_titles(reader, location, len(headers))
    cls = None
    if titles is not None:
        cls = _classify_by_titles(titles, _get_column_types(reader, location))
    if cls is None:
        cls = _classify_columns(headers)
    return [(i, "+") for i in cls.inflow] + [(i, "-") for i in cls.outflow]


def _counterpart(btype: str, name: str, present: set[str]) -> str:
    words = name.replace("_", " ")
    for pattern, dst in _COMPILED.get(btype, []):
        if pattern.search(words):
            if dst == _ABOVE_GW:
                return COMPONENT_NAMES["unsaturated"] if "unsaturated" in present else "Root Zone"
            if dst == _BELOW_RZ:
                return COMPONENT_NAMES["unsaturated"] if "unsaturated" in present else "Groundwater"
            return dst
    return _SIGN_SUFFIX_RE.sub("", name)


def budget_flows(
    btype: str,
    reader: BudgetReader,
    present: set[str] | None = None,
) -> tuple[list[WaterBalanceFlow], str]:
    """Flows of one component budget, before de-duplication across budgets.

    Parameters
    ----------
    btype : str
        Budget type key (``"gw"``, ``"stream"``, ``"rootzone"``, ``"lake"``,
        ``"unsaturated"``).
    reader : BudgetReader
        Open reader for that budget.
    present : set[str], optional
        Budget type keys available in the model; decides where percolation
        goes (unsaturated zone or groundwater).

    Returns
    -------
    tuple[list[WaterBalanceFlow], str]
        The flows (oriented by the sign of their totals) and the location
        basis used.
    """
    present = present if present is not None else {btype}
    component = COMPONENT_NAMES[btype]
    headers = reader.get_column_headers(0)
    titles = reader.get_column_titles(0) if hasattr(reader, "get_column_titles") else None
    names = titles if isinstance(titles, list) and len(titles) == len(headers) else headers

    totals, basis = _location_totals(reader)
    is_reach_sum = btype == "stream" and basis.startswith("sum of")

    flows: list[WaterBalanceFlow] = []
    routing_net = 0.0
    routing_labels: list[str] = []
    for col, sign in _signed_columns(reader, 0, headers):
        if col >= len(totals):
            continue
        total = float(totals[col])
        if not np.isfinite(total):
            continue
        signed = total if sign == "+" else -total  # > 0: into the component
        label = _SIGN_SUFFIX_RE.sub("", names[col])
        if is_reach_sum and _STREAM_ROUTING_RE.search(names[col].replace("_", " ")):
            routing_net += signed
            routing_labels.append(label)
            continue
        other = _counterpart(btype, names[col], present)
        if signed == 0.0 or other == component:
            # No flow, or flow internal to the component (lake to lake)
            continue
        if signed > 0:
            flows.append(WaterBalanceFlow(other, component, signed, [label]))
        else:
            flows.append(WaterBalanceFlow(component, other, -signed, [label]))

    if routing_labels:
        if routing_net >= 0:
            flows.append(
                WaterBalanceFlow("Net Stream Inflow", component, routing_net, routing_labels)
            )
        else:
            flows.append(
                WaterBalanceFlow(component, "Net Stream Outflow", -routing_net, routing_labels)
            )
    return flows, basis


def build_water_balance(
    readers: dict[str, BudgetReader],
    min_value: float = 1e-6,
) -> dict[str, Any]:
    """Build Sankey nodes and links from the component budgets.

    Parameters
    ----------
    readers : dict[str, BudgetReader]
        Budget readers keyed by budget type (``"gw"``, ``"stream"``,
        ``"rootzone"``, ``"lake"``, ``"unsaturated"``).  Other keys are
        ignored.
    min_value : float
        Flows with a smaller total are dropped.

    Returns
    -------
    dict
        ``{"nodes": [...], "links": [{"source", "target", "value",
        "label"}...], "basis": {btype: location basis}}`` where ``source``
        and ``target`` index ``nodes``.
    """
    used = {k: r for k, r in readers.items() if k in COMPONENT_NAMES}
    modelled = {COMPONENT_NAMES[k] for k in used}
    present = set(used)

    merged: dict[tuple[str, str], WaterBalanceFlow] = {}
    basis: dict[str, str] = {}
    for btype, reader in used.items():
        try:
            flows, basis[btype] = budget_flows(btype, reader, present)
        except (KeyError, IndexError, ValueError):
            continue
        component = COMPONENT_NAMES[btype]
        for flow in flows:
            if flow.value < min_value:
                continue
            # A flow to another modelled component is drawn from the
            # receiver's budget, which reports it as an inflow.
            if flow.source == component and flow.target in modelled:
                continue
            key = (flow.source, flow.target)
            if key in merged:
                merged[key].value += flow.value
                merged[key].labels.extend(lb for lb in flow.labels if lb not in merged[key].labels)
            else:
                merged[key] = WaterBalanceFlow(
                    flow.source, flow.target, flow.value, list(flow.labels)
                )

    nodes: list[str] = []
    index: dict[str, int] = {}

    def node(name: str) -> int:
        if name not in index:
            index[name] = len(nodes)
            nodes.append(name)
        return index[name]

    links: list[dict[str, Any]] = []
    for flow in sorted(merged.values(), key=lambda f: -f.value):
        if flow.value < min_value:
            continue
        links.append(
            {
                "source": node(flow.source),
                "target": node(flow.target),
                "value": round(flow.value, 1),
                "label": ", ".join(flow.labels),
            }
        )
    return {"nodes": nodes, "links": links, "basis": basis}
