"""Water budget mass balance sanity checks.

This module provides utilities for verifying mass balance closure in IWFM
budget output.  Given a :class:`BudgetReader`, it classifies columns as
inflows, outflows, or storage changes and computes per-timestep discrepancies.

When the budget file carries IWFM's full column titles (see
:meth:`BudgetReader.get_column_titles`), classification follows IWFM's own
balance markers: ``(+)`` terms are added, ``(-)`` terms subtracted, and each
``Discrepancy (=)`` column closes one balance.  This handles budgets with
several balances and several Begin/End storage pairs (e.g. the root zone
budget's Ag moisture and pond storage plus Urban and Native&Riparian
storage) and reproduces IWFM's discrepancy exactly.  Otherwise columns are
classified by keyword.

Example
-------
>>> from pyiwfm.io.budget import BudgetReader
>>> from pyiwfm.io.budget.checks import check_budget_balance
>>> reader = BudgetReader("GW_Budget.hdf")
>>> report = check_budget_balance(reader, location_index=0)
>>> print(report.max_percent_error)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from pyiwfm.io.budget import BudgetReader

# -------------------------------------------------------------------
# Keyword patterns used to auto-classify budget columns
# -------------------------------------------------------------------
_INFLOW_PATTERNS: list[re.Pattern[str]] = [
    # Diversion spills re-enter the stream: an inflow, despite "diversion".
    re.compile(r"spill", re.IGNORECASE),
    re.compile(r"inflow", re.IGNORECASE),
    re.compile(r"recharge", re.IGNORECASE),
    re.compile(r"\bgain\b", re.IGNORECASE),
    re.compile(r"precip", re.IGNORECASE),
    re.compile(r"applied water", re.IGNORECASE),
    re.compile(r"return flow", re.IGNORECASE),
    re.compile(r"tile drain$", re.IGNORECASE),
    re.compile(r"runoff", re.IGNORECASE),
    re.compile(r"deep percolation", re.IGNORECASE),
    re.compile(r"percolation in", re.IGNORECASE),
    re.compile(r"boundary inflow", re.IGNORECASE),
    re.compile(r"subsurface irrigation", re.IGNORECASE),
]

_OUTFLOW_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"outflow", re.IGNORECASE),
    re.compile(r"discharge", re.IGNORECASE),
    re.compile(r"\bloss\b", re.IGNORECASE),
    re.compile(r"pumping", re.IGNORECASE),
    re.compile(r"diversion", re.IGNORECASE),
    re.compile(r"evaporation", re.IGNORECASE),
    re.compile(r"\bET\b"),
    re.compile(r"percolation out", re.IGNORECASE),
    re.compile(r"tile drain outflow", re.IGNORECASE),
    re.compile(r"by-?pass", re.IGNORECASE),
]

_STORAGE_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"begin storage", re.IGNORECASE),
    re.compile(r"end storage", re.IGNORECASE),
    re.compile(r"storage", re.IGNORECASE),
    re.compile(r"\bchange\b", re.IGNORECASE),
]

# Columns that should be ignored during mass balance checks
_SKIP_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"discrepancy", re.IGNORECASE),
    re.compile(r"\barea\b", re.IGNORECASE),
    re.compile(r"cumulative", re.IGNORECASE),
    re.compile(r"shortage", re.IGNORECASE),
    re.compile(r"potential", re.IGNORECASE),
    re.compile(r"supply req", re.IGNORECASE),
]


_SPILL_PATTERN = re.compile(r"spill", re.IGNORECASE)

# Begin/End storage, in full titles ("Ag. Beginning Pond Storage (+)") or
# short DSS names ("AG_BGN_MS_STOR", "BEGIN_STORAGE", "RZ_END_STOR").
_BEGIN_STORAGE_RE = re.compile(r"\b(begin|beginning|bgn)\b.*\bstor", re.IGNORECASE)
_END_STORAGE_RE = re.compile(r"\b(end|ending)\b.*\bstor", re.IGNORECASE)

# IWFM column type codes for Begin/End storage volumes (f_iVLB / f_iVLE)
_COLTYPE_BEGIN_STORAGE = 2
_COLTYPE_END_STORAGE = 3

_SIGN_RE = re.compile(r"\((\+|-|=)\)\s*$")


def _matches_any(text: str, patterns: list[re.Pattern[str]]) -> bool:
    """Return True if *text* matches any of the compiled patterns."""
    return any(p.search(text) for p in patterns)


def _words(name: str) -> str:
    """Normalise a column name for word matching (``AG_BGN_STOR`` -> ``AG BGN STOR``)."""
    return name.replace("_", " ")


def _balance_sign(title: str) -> str | None:
    """Return ``'+'``, ``'-'`` or ``'='`` from a title's trailing marker, else None."""
    m = _SIGN_RE.search(title)
    return m.group(1) if m else None


def _is_begin_storage(name: str) -> bool:
    return bool(_BEGIN_STORAGE_RE.search(_words(name)))


def _is_end_storage(name: str) -> bool:
    return bool(_END_STORAGE_RE.search(_words(name)))


@dataclass
class _Classification:
    """Column indices taking part in the balance."""

    inflow: list[int]
    outflow: list[int]
    begin_storage: list[int]
    end_storage: list[int]
    other_storage: list[int]
    method: str  # "titles" (IWFM balance markers) or "keywords"


def _classify_by_titles(
    titles: list[str], column_types: list[int] | None = None
) -> _Classification | None:
    """Classify columns from IWFM's ``(+)``/``(-)``/``(=)`` balance markers.

    Only the columns of segments closed by a ``... Discrepancy (=)`` column
    take part; other ``(=)`` results (e.g. the small-watershed
    ``Net Stream Inflow (=)``) are derived totals, not balances.  Unmarked
    columns (areas, potential ET, cumulative subsidence) are informational.

    Budgets whose titles define no discrepancy (land & water use, whose
    ``(=)`` is a supply shortage; diversion details, with no markers) are not
    mass balances: the result has no columns and method ``"none"``.
    """
    signs = [_balance_sign(t) for t in titles]
    disc_ends = [i for i, t in enumerate(titles) if signs[i] == "=" and "discrepancy" in t.lower()]
    if not any(s in ("+", "-") for s in signs) or (not disc_ends and "=" in signs):
        return _Classification([], [], [], [], [], "none")

    if disc_ends:
        members: list[int] = []
        start = 0
        for end in disc_ends:
            members.extend(range(start, end))
            start = end + 1
    else:
        members = list(range(len(titles)))

    cls = _Classification([], [], [], [], [], "titles")
    types = column_types if column_types and len(column_types) == len(titles) else None
    for i in members:
        sign = signs[i]
        if sign not in ("+", "-"):
            continue
        ctype = types[i] if types else None
        if ctype == _COLTYPE_BEGIN_STORAGE or _is_begin_storage(titles[i]):
            # Beginning storage is a (+) term; record it as storage so the
            # report shows storage change rather than an inflow.
            (cls.begin_storage if sign == "+" else cls.end_storage).append(i)
        elif ctype == _COLTYPE_END_STORAGE or _is_end_storage(titles[i]):
            (cls.end_storage if sign == "-" else cls.begin_storage).append(i)
        elif sign == "+":
            cls.inflow.append(i)
        else:
            cls.outflow.append(i)
    return cls


# -------------------------------------------------------------------
# Result data classes
# -------------------------------------------------------------------


@dataclass
class BalanceCheckResult:
    """Result of a mass balance check for one timestep."""

    timestep_index: int
    date: str
    total_inflow: float
    total_outflow: float
    storage_change: float
    discrepancy: float  # inflows - outflows - storage_change
    percent_error: float  # discrepancy / max(|inflows|, |outflows|) * 100
    within_tolerance: bool


@dataclass
class BudgetSanityReport:
    """Full sanity check report for a budget."""

    budget_type: str
    location: str
    n_timesteps: int
    n_violations: int  # timesteps exceeding tolerance
    max_percent_error: float
    mean_percent_error: float
    records: list[BalanceCheckResult] = field(default_factory=list)
    # How columns were classified: "titles" (IWFM (+)/(-)/(=) markers),
    # "keywords" (name patterns) or "explicit" (caller-supplied columns).
    method: str = "keywords"

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize summary (without per-timestep records) for API."""
        return {
            "budget_type": self.budget_type,
            "location": self.location,
            "n_timesteps": self.n_timesteps,
            "n_violations": self.n_violations,
            "max_percent_error": self.max_percent_error,
            "mean_percent_error": self.mean_percent_error,
            "method": self.method,
        }


# -------------------------------------------------------------------
# Column classification helpers
# -------------------------------------------------------------------


def _classify_columns(
    headers: list[str],
    inflow_columns: list[str] | None = None,
    outflow_columns: list[str] | None = None,
    storage_column: str | None = None,
) -> _Classification:
    """Classify columns into inflow, outflow, and storage indices by keyword.

    Parameters
    ----------
    headers : list[str]
        Column header names from the budget reader.
    inflow_columns, outflow_columns : list[str] or None
        Explicit column names.  When *None* the function auto-detects by
        matching against keyword patterns.
    storage_column : str or None
        Explicit storage-change column name (summed as the change in
        storage).  Auto-detected when *None*.

    Returns
    -------
    _Classification
        Every Begin/End storage pair found is used, so budgets with several
        pairs (root zone moisture + pond storage per land use) balance.
    """
    lower_map = {h.lower(): i for i, h in enumerate(headers)}
    explicit_storage: list[int] | None = None
    if storage_column is not None and storage_column.lower() in lower_map:
        explicit_storage = [lower_map[storage_column.lower()]]

    if inflow_columns is not None and outflow_columns is not None:
        return _Classification(
            inflow=[lower_map[c.lower()] for c in inflow_columns if c.lower() in lower_map],
            outflow=[lower_map[c.lower()] for c in outflow_columns if c.lower() in lower_map],
            begin_storage=[],
            end_storage=[],
            other_storage=explicit_storage or [],
            method="explicit",
        )

    cls = _Classification([], [], [], [], [], "keywords")
    for i, h in enumerate(headers):
        if _matches_any(h, _SKIP_PATTERNS):
            continue

        # Storage first (more specific patterns)
        if _is_begin_storage(h):
            cls.begin_storage.append(i)
            continue
        if _is_end_storage(h):
            cls.end_storage.append(i)
            continue

        # Spills are returned to the stream: inflow even though the name
        # also contains "diversion".
        if _SPILL_PATTERN.search(h):
            cls.inflow.append(i)
            continue

        # Outflow patterns that are more specific must be checked before
        # the generic inflow patterns (e.g. "Tile Drain Outflow" should be
        # outflow, not inflow via "Tile Drain").
        if _matches_any(h, _OUTFLOW_PATTERNS):
            cls.outflow.append(i)
            continue

        if _matches_any(h, _INFLOW_PATTERNS):
            cls.inflow.append(i)
            continue

        if _matches_any(h, _STORAGE_PATTERNS):
            cls.other_storage.append(i)
            continue

    if explicit_storage is not None:
        cls.begin_storage, cls.end_storage, cls.other_storage = [], [], explicit_storage
    elif cls.begin_storage or cls.end_storage:
        # Begin/End pairs define the change; a separate "change" column
        # would double count it.
        cls.other_storage = []

    return cls


# -------------------------------------------------------------------
# Time-string generation (mirrors budgets route logic)
# -------------------------------------------------------------------


def _make_time_strings(reader: BudgetReader, n_timesteps: int) -> list[str]:
    """Generate ISO date strings for each timestep."""
    ts = reader.header.timestep
    if ts.start_datetime:
        use_months = "MON" in ts.unit.upper() if ts.unit else False
        if use_months:
            from dateutil.relativedelta import relativedelta

            return [
                (ts.start_datetime + relativedelta(months=i)).isoformat()
                for i in range(n_timesteps)
            ]
        delta = timedelta(minutes=ts.delta_t_minutes)
        return [(ts.start_datetime + delta * i).isoformat() for i in range(n_timesteps)]
    return [str(i) for i in range(n_timesteps)]


# -------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------


def check_budget_balance(
    reader: BudgetReader,
    location_index: int = 0,
    tolerance_percent: float = 1.0,
    inflow_columns: list[str] | None = None,
    outflow_columns: list[str] | None = None,
    storage_column: str | None = None,
) -> BudgetSanityReport:
    """Check mass balance for a budget location.

    If column names are not specified, auto-detect by looking for columns
    containing ``'inflow'``/``'recharge'``/``'gain'`` for inflows,
    ``'outflow'``/``'discharge'``/``'loss'`` for outflows, and
    ``'storage'``/``'change'`` for storage.

    Parameters
    ----------
    reader : BudgetReader
        An already-opened budget reader.
    location_index : int
        Zero-based location index.
    tolerance_percent : float
        Maximum acceptable percent error.
    inflow_columns, outflow_columns : list[str] or None
        Explicit column names for inflows/outflows.
    storage_column : str or None
        Explicit storage column name.

    Returns
    -------
    BudgetSanityReport
    """
    headers = reader.get_column_headers(location_index)
    times_arr, values_arr = reader.get_values(location_index)
    n_timesteps = values_arr.shape[0]

    cls: _Classification | None = None
    explicit = (
        inflow_columns is not None and outflow_columns is not None
    ) or storage_column is not None
    if not explicit:
        titles = _get_titles(reader, location_index, len(headers))
        if titles is not None:
            cls = _classify_by_titles(titles, _get_column_types(reader, location_index))
    if cls is None:
        cls = _classify_columns(
            headers,
            inflow_columns=inflow_columns,
            outflow_columns=outflow_columns,
            storage_column=storage_column,
        )
    in_idx, out_idx = cls.inflow, cls.outflow

    time_strings = _make_time_strings(reader, n_timesteps)
    location_name = (
        reader.locations[location_index]
        if location_index < len(reader.locations)
        else str(location_index)
    )

    records: list[BalanceCheckResult] = []
    max_pct = 0.0
    sum_pct = 0.0
    n_violations = 0

    for t in range(n_timesteps):
        total_inflow = float(np.nansum(values_arr[t, in_idx])) if in_idx else 0.0
        total_outflow = float(np.nansum(values_arr[t, out_idx])) if out_idx else 0.0

        # Storage change: sum of all End Storage minus sum of all Begin
        # Storage (any number of pairs), plus any explicit change columns.
        storage_change = 0.0
        if cls.end_storage:
            storage_change += float(np.nansum(values_arr[t, cls.end_storage]))
        if cls.begin_storage:
            storage_change -= float(np.nansum(values_arr[t, cls.begin_storage]))
        if cls.other_storage:
            storage_change += float(np.nansum(values_arr[t, cls.other_storage]))

        discrepancy = total_inflow - total_outflow - storage_change

        denom = max(abs(total_inflow), abs(total_outflow))
        if denom > 0:
            percent_error = abs(discrepancy) / denom * 100.0
        else:
            percent_error = 0.0

        within_tol = percent_error <= tolerance_percent
        if not within_tol:
            n_violations += 1

        abs_pct = abs(percent_error)
        if abs_pct > max_pct:
            max_pct = abs_pct
        sum_pct += abs_pct

        records.append(
            BalanceCheckResult(
                timestep_index=t,
                date=time_strings[t] if t < len(time_strings) else str(t),
                total_inflow=total_inflow,
                total_outflow=total_outflow,
                storage_change=storage_change,
                discrepancy=discrepancy,
                percent_error=percent_error,
                within_tolerance=within_tol,
            )
        )

    mean_pct = sum_pct / n_timesteps if n_timesteps > 0 else 0.0

    return BudgetSanityReport(
        budget_type=reader.descriptor,
        location=location_name,
        n_timesteps=n_timesteps,
        n_violations=n_violations,
        max_percent_error=max_pct,
        mean_percent_error=mean_pct,
        records=records,
        method=cls.method,
    )


def _get_titles(reader: BudgetReader, location_index: int, n_columns: int) -> list[str] | None:
    """Full IWFM titles for *location_index*, or None if unavailable."""
    getter = getattr(reader, "get_column_titles", None)
    if getter is None:
        return None
    try:
        titles = getter(location_index)
    except (KeyError, IndexError, ValueError):
        return None
    if not isinstance(titles, list) or len(titles) != n_columns:
        return None
    return [str(t) for t in titles]


def _get_column_types(reader: BudgetReader, location_index: int) -> list[int] | None:
    """IWFM column type codes for *location_index*, or None if unavailable."""
    try:
        loc_data_list = reader.header.location_data
        loc_data = loc_data_list[0] if len(loc_data_list) == 1 else loc_data_list[location_index]
        types = list(loc_data.column_types)
    except (AttributeError, IndexError, TypeError):
        return None
    if not types or not all(isinstance(t, (int, np.integer)) for t in types):
        return None
    return [int(t) for t in types]


def check_all_budgets(
    budget_readers: dict[str, BudgetReader],
    tolerance_percent: float = 1.0,
) -> dict[str, BudgetSanityReport]:
    """Check mass balance across all available budgets.

    Parameters
    ----------
    budget_readers : dict[str, BudgetReader]
        Mapping of budget type name to reader instance.
    tolerance_percent : float
        Maximum acceptable percent error per timestep.

    Returns
    -------
    dict[str, BudgetSanityReport]
        Mapping of budget type name to its sanity report (first location only).
    """
    results: dict[str, BudgetSanityReport] = {}
    for name, reader in budget_readers.items():
        try:
            results[name] = check_budget_balance(
                reader,
                location_index=0,
                tolerance_percent=tolerance_percent,
            )
        except (KeyError, IndexError, ValueError):
            # Skip budgets that cannot be read
            continue
    return results
