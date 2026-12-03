"""
v4.x sub-file readers and writers for IWFM RootZone component.

This module handles the per-element, v4.0-v4.13 Fortran file formats
for the four land-use sub-files (non-ponded ag, ponded ag, urban,
native/riparian).  These formats differ from the v5.0/subregion-based
readers in ``rootzone_nonponded.py`` etc.

IWFM 2026.0.1848 additions
--------------------------
Read the way IWFM 2026.0.1848 reads them (``Class_*LandUse_v41.f90``):

* **Initial abstraction (IA)** - the SCS curve-number lambda, default 0.2.

  - Non-ponded / ponded ag, **v4.13 only**: an optional section after the
    curve-number table: a flag line ``FIA`` (0 = default, 1 = table
    follows) and, for ``FIA = 1``, an ``IE IA[1..NCROP]`` table
    (``IE = 0`` applies one row to all elements).  The section is
    detected the way IWFM does: if the line after the curve numbers holds
    ``1 + NCROP`` numbers it is the ETc pointer row and the section is
    absent.
  - Urban and native/riparian, **v4.1-v4.13**: extra column(s) right
    after the curve number(s), detected from the column count of the first
    element row.  IWFM keeps 0.2 for urban IA <= 0 and for native/riparian
    IA < 0.

* **Root-depth scaling factors**, **v4.1-v4.13**, all four files: an
  optional trailing table of exactly NElements rows
  ``IE SCLFACT[...]`` multiplying the root depths element by element.
  As in IWFM, a missing, short or malformed table means "no scaling"
  (factors 1.0), and ``IE = 0`` is not allowed.

* **v4.13 layouts**: ponded files start with NRICE, NREFUGE and their crop
  codes; native/riparian files start with NNTV, NRPN and their codes and
  list one root depth per category; crop/habitat coefficient column
  pointers (ICCFF) follow the ETc pointers; ponded application-water
  pointers have one column per crop.

Inputs that IWFM accepts but that are probably mistakes (IA outside
[0, 1), scaling factors <= 0, a flag other than 0/1, curve numbers outside
0-100, which IWFM 2026 rejects) are logged as warnings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TextIO

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.ascii.reader import (
    LineBuffer as _LineBuffer,
)
from pyiwfm.io.ascii.reader import (
    is_comment_line as _is_comment_line,
)
from pyiwfm.io.ascii.reader import (
    parse_version as _parse_version,
)
from pyiwfm.io.ascii.reader import (
    resolve_path as _resolve_path_canonical,
)
from pyiwfm.io.ascii.reader import (
    strip_inline_comment as _strip_inline_comment,
)
from pyiwfm.io.ascii.writer import (
    ensure_parent_dir as _ensure_parent_dir,
)
from pyiwfm.io.ascii.writer import (
    write_comment as _write_comment,
)

logger = logging.getLogger(__name__)

#: IWFM's default initial abstraction (SCS lambda)
DEFAULT_INITIAL_ABSTRACTION = 0.2

# Fixed v4.1-v4.12 ponded crop set (3 rice + 2 refuge)
_N_PONDED_LEGACY = 5

# =====================================================================
# Helper data classes
# =====================================================================


@dataclass
class RootDepthRow:
    """Root depth entry for one crop."""

    crop_index: int
    max_root_depth: float
    fractions_column: int


@dataclass
class ElementCropRow:
    """Per-element row with one value per crop (or per category)."""

    element_id: int
    values: list[float] = field(default_factory=list)


@dataclass
class AgInitialConditionRow:
    """Initial condition row: element_id, precip_fraction, MC per crop."""

    element_id: int
    precip_fraction: float
    moisture_contents: list[float] = field(default_factory=list)


# =====================================================================
# Non-ponded agricultural config (v4.x)
# =====================================================================


@dataclass
class NonPondedCropConfigV4x:
    """Configuration parsed from a v4.x non-ponded agricultural sub-file."""

    n_crops: int = 0
    demand_from_moisture_flag: int = 1
    crop_codes: list[str] = field(default_factory=list)
    area_data_file: Path | None = None
    n_budget_crops: int = 0
    budget_crop_codes: list[str] = field(default_factory=list)
    lwu_budget_file: Path | None = None
    rz_budget_file: Path | None = None
    root_depth_fractions_file: Path | None = None
    root_depth_factor: float = 1.0
    root_depth_data: list[RootDepthRow] = field(default_factory=list)
    curve_numbers: list[ElementCropRow] = field(default_factory=list)
    # v4.13: FIA flag (None = section absent; 0 = default 0.2; 1 = table)
    initial_abstraction_flag: int | None = None
    initial_abstraction: list[ElementCropRow] = field(default_factory=list)
    etc_pointers: list[ElementCropRow] = field(default_factory=list)
    # v4.13: crop coefficient (ICCFF) column pointers
    crop_coeff_pointers: list[ElementCropRow] = field(default_factory=list)
    supply_req_pointers: list[ElementCropRow] = field(default_factory=list)
    irrigation_pointers: list[ElementCropRow] = field(default_factory=list)
    min_soil_moisture_file: Path | None = None
    min_moisture_pointers: list[ElementCropRow] = field(default_factory=list)
    target_soil_moisture_file: Path | None = None
    target_moisture_pointers: list[ElementCropRow] = field(default_factory=list)
    return_flow_pointers: list[ElementCropRow] = field(default_factory=list)
    reuse_pointers: list[ElementCropRow] = field(default_factory=list)
    leaching_factors_file: Path | None = None
    leaching_pointers: list[ElementCropRow] = field(default_factory=list)
    initial_conditions: list[AgInitialConditionRow] = field(default_factory=list)
    # v4.1+: per-element root-depth scaling factors (empty = all 1.0)
    root_depth_scaling: list[ElementCropRow] = field(default_factory=list)
    version: str = ""


# =====================================================================
# Ponded agricultural config (v4.x)
# =====================================================================


@dataclass
class PondedCropConfigV4x:
    """Configuration parsed from a v4.x ponded agricultural sub-file.

    v4.1-v4.12: fixed 5 crop types, rice (3 decomp variants) + refuge
    (2 types).  v4.13: ``n_rice`` rice and ``n_refuge`` refuge categories
    with their own codes.
    """

    # v4.13 only (0 = legacy fixed 5 crops)
    n_rice: int = 0
    n_refuge: int = 0
    crop_codes: list[str] = field(default_factory=list)
    area_data_file: Path | None = None
    n_budget_crops: int = 0
    budget_crop_codes: list[str] = field(default_factory=list)
    lwu_budget_file: Path | None = None
    rz_budget_file: Path | None = None
    root_depth_factor: float = 1.0
    root_depths: list[float] = field(default_factory=list)  # one per crop
    curve_numbers: list[ElementCropRow] = field(default_factory=list)
    initial_abstraction_flag: int | None = None  # v4.13
    initial_abstraction: list[ElementCropRow] = field(default_factory=list)
    etc_pointers: list[ElementCropRow] = field(default_factory=list)
    crop_coeff_pointers: list[ElementCropRow] = field(default_factory=list)  # v4.13
    supply_req_pointers: list[ElementCropRow] = field(default_factory=list)
    irrigation_pointers: list[ElementCropRow] = field(default_factory=list)
    ponding_depth_file: Path | None = None
    operations_flow_file: Path | None = None
    ponding_depth_pointers: list[ElementCropRow] = field(default_factory=list)
    # v4.1-v4.12: non-flooded rice decomposition water (1 column);
    # v4.13: application water for any purpose (one column per crop)
    decomp_water_pointers: list[ElementCropRow] = field(default_factory=list)
    return_flow_pointers: list[ElementCropRow] = field(default_factory=list)
    reuse_pointers: list[ElementCropRow] = field(default_factory=list)
    initial_conditions: list[AgInitialConditionRow] = field(default_factory=list)
    root_depth_scaling: list[ElementCropRow] = field(default_factory=list)  # v4.1+
    version: str = ""

    @property
    def n_crops(self) -> int:
        """Number of ponded crops (5 for v4.1-v4.12)."""
        if self.n_rice or self.n_refuge:
            return self.n_rice + self.n_refuge
        return len(self.root_depths) or _N_PONDED_LEGACY


# =====================================================================
# Urban config (v4.x)
# =====================================================================


@dataclass
class UrbanElementRowV4x:
    """Per-element urban data.

    10 columns (v4.0-v4.12), plus ``initial_abstraction`` after the curve
    number when present (v4.1+), plus ``crop_coeff_column`` (ICCFFURB)
    after the ETc column in v4.13.
    """

    element_id: int
    pervious_fraction: float
    curve_number: float
    pop_column: int
    per_cap_column: int
    demand_fraction: float
    etc_column: int
    return_flow_column: int
    reuse_column: int
    water_use_column: int
    initial_abstraction: float | None = None
    crop_coeff_column: int | None = None


@dataclass
class UrbanInitialRowV4x:
    """Urban initial conditions: element_id, precip_frac, moisture."""

    element_id: int
    precip_fraction: float
    moisture_content: float


@dataclass
class UrbanConfigV4x:
    """Configuration parsed from a v4.x urban land-use sub-file."""

    area_data_file: Path | None = None
    root_depth_factor: float = 1.0
    root_depth: float = 0.0
    population_file: Path | None = None
    per_capita_water_use_file: Path | None = None
    water_use_specs_file: Path | None = None
    element_data: list[UrbanElementRowV4x] = field(default_factory=list)
    initial_conditions: list[UrbanInitialRowV4x] = field(default_factory=list)
    root_depth_scaling: list[ElementCropRow] = field(default_factory=list)  # v4.1+
    version: str = ""


# =====================================================================
# Native/riparian config (v4.x)
# =====================================================================


@dataclass
class NativeRiparianElementRowV4x:
    """Per-element native/riparian data.

    v4.0: 5 columns; v4.1-v4.12: 6 (``riparian_stream_node``, ISTRMRV),
    or 8 with initial abstraction (``native_ia``, ``riparian_ia``).

    v4.13 files have NNTV native and NRPN riparian categories; their
    values are in the list fields (``cns``, ``ias``, ``etc_columns``,
    ``coeff_columns``; native categories first), and the scalar fields
    hold the first native / first riparian values.
    """

    element_id: int
    native_cn: float
    riparian_cn: float
    native_etc_column: int
    riparian_etc_column: int
    riparian_stream_node: int = 0
    native_ia: float | None = None
    riparian_ia: float | None = None
    cns: list[float] = field(default_factory=list)
    ias: list[float] | None = None
    etc_columns: list[int] = field(default_factory=list)
    coeff_columns: list[int] = field(default_factory=list)


@dataclass
class NativeRiparianInitialRowV4x:
    """Native/riparian initial conditions (3-column row; v4.13: 1 + NNTV + NRPN)."""

    element_id: int
    native_moisture: float
    riparian_moisture: float
    moistures: list[float] = field(default_factory=list)


@dataclass
class NativeRiparianConfigV4x:
    """Configuration parsed from a v4.x native/riparian sub-file."""

    # v4.13 only (0 = legacy: one native + one riparian class)
    n_native: int = 0
    n_riparian: int = 0
    veg_codes: list[str] = field(default_factory=list)
    root_depths: list[float] = field(default_factory=list)  # v4.13, one per category
    area_data_file: Path | None = None
    root_depth_factor: float = 1.0
    native_root_depth: float = 0.0
    riparian_root_depth: float = 0.0
    element_data: list[NativeRiparianElementRowV4x] = field(default_factory=list)
    initial_conditions: list[NativeRiparianInitialRowV4x] = field(default_factory=list)
    root_depth_scaling: list[ElementCropRow] = field(default_factory=list)  # v4.1+
    version: str = ""


# =====================================================================
# Effective values (how IWFM uses what was read)
# =====================================================================


def effective_ag_initial_abstraction(
    cfg: NonPondedCropConfigV4x | PondedCropConfigV4x, n_crops: int | None = None
) -> dict[int, list[float]]:
    """IA used by IWFM per element and crop for an ag file (default 0.2)."""
    n = n_crops if n_crops is not None else cfg.n_crops
    ia = {row.element_id: list(row.values) for row in cfg.initial_abstraction}
    if cfg.initial_abstraction_flag != 1:
        ia = {}
    out: dict[int, list[float]] = {}
    for row in cfg.curve_numbers:
        out[row.element_id] = ia.get(row.element_id, [DEFAULT_INITIAL_ABSTRACTION] * n)
    return out


def effective_urban_initial_abstraction(cfg: UrbanConfigV4x) -> dict[int, float]:
    """IA used by IWFM per element for urban lands (IA <= 0 means 0.2)."""
    out: dict[int, float] = {}
    for row in cfg.element_data:
        v = row.initial_abstraction
        out[row.element_id] = v if v is not None and v > 0.0 else DEFAULT_INITIAL_ABSTRACTION
    return out


def effective_native_initial_abstraction(cfg: NativeRiparianConfigV4x) -> dict[int, list[float]]:
    """IA used by IWFM per element and category (native first; IA < 0 means 0.2)."""
    out: dict[int, list[float]] = {}
    for row in cfg.element_data:
        if row.ias is not None:
            vals = list(row.ias)
        elif row.native_ia is not None and row.riparian_ia is not None:
            vals = [row.native_ia, row.riparian_ia]
        else:
            n = (cfg.n_native + cfg.n_riparian) or 2
            vals = [DEFAULT_INITIAL_ABSTRACTION] * n
        out[row.element_id] = [v if v >= 0.0 else DEFAULT_INITIAL_ABSTRACTION for v in vals]
    return out


# =====================================================================
# Base reader helper
# =====================================================================


def _clean_version(version: str) -> str:
    return version.strip().lstrip("#").strip()


def _version_tuple(version: str) -> tuple[int, int] | None:
    s = _clean_version(version)
    if not s:
        return None
    try:
        major, minor = _parse_version(s)
    except (ValueError, TypeError):
        return None
    return (major, minor)


def _version_family(version: str) -> str:
    """``"v40"`` (4.0/4.01), ``"v41"`` (4.1-4.13), ``"v5"`` or ``"unknown"``.

    String based: ``parse_version`` maps both "4.01" and "4.1" to (4, 1).
    """
    s = _clean_version(version)
    if s in ("4.0", "4.00", "4.01", "4"):
        return "v40"
    v = _version_tuple(s)
    if v is None:
        return "unknown"
    if v[0] == 4 and v[1] in (1, 10, 11, 12, 13):
        return "v41"
    if v[0] >= 5:
        return "v5"
    return "unknown"


def _is_v413_version(version: str) -> bool:
    return _version_family(version) == "v41" and _version_tuple(version) == (4, 13)


def _numeric_count(text: str) -> int:
    """Leading tokens of *text* that parse as numbers (list-directed read)."""
    n = 0
    for tok in text.split():
        try:
            float(tok)
        except ValueError:
            break
        n += 1
    return n


class _V4xReaderBase:
    """Shared helpers for v4.x sub-file readers."""

    def __init__(self, n_elements: int = 0, version: str = "") -> None:
        self.n_elements = n_elements
        self.version = version
        self._source = ""

    # -- version gates ------------------------------------------------

    @property
    def _is_v41x(self) -> bool:
        """v4.1-v4.13 (shared ``*_v41`` land-use classes). Unknown -> True."""
        return _version_family(self.version) in ("v41", "unknown")

    @property
    def _is_v413(self) -> bool:
        return _is_v413_version(self.version)

    # -- buffers and paths -------------------------------------------

    def _make_buffer(self, filepath: Path | str) -> _LineBuffer:
        filepath = Path(filepath)
        self._source = filepath.name
        with open(filepath, encoding="utf-8") as fh:
            lines = fh.readlines()
        return _LineBuffer(lines)

    @staticmethod
    def _resolve_path(base_dir: Path | None, raw: str) -> Path | None:
        if base_dir is None:
            stripped = raw.strip()
            if not stripped:
                return None
            return Path(stripped)
        return _resolve_path_canonical(base_dir, raw, allow_empty=True)

    # -- tables --------------------------------------------------------

    def _read_rows(self, buf: _LineBuffer, n_values: int) -> list[list[str]]:
        """Read an element table as token lists (``IE`` + values).

        Handles the IWFM ``IE=0`` shorthand: when the first row has
        ``element_id == 0``, a single row of values applies to every
        element and only one data line is present in the file.
        """
        first = buf.next_data().split()
        if first and int(float(first[0])) == 0:
            return [[str(eid), *first[1 : 1 + n_values]] for eid in range(1, self.n_elements + 1)]
        rows = [first]
        for _ in range(self.n_elements - 1):
            rows.append(buf.next_data().split())
        return rows

    def _read_element_table(self, buf: _LineBuffer, n_values: int) -> list[ElementCropRow]:
        """Read *n_elements* rows each with *element_id + n_values* cols."""
        return [
            ElementCropRow(element_id=int(r[0]), values=[float(v) for v in r[1 : 1 + n_values]])
            for r in self._read_rows(buf, n_values)
        ]

    def _read_ag_initial_conditions(
        self, buf: _LineBuffer, n_crops: int
    ) -> list[AgInitialConditionRow]:
        """Read NElements rows: elem_id, precip_frac, MC_crop1..N."""
        rows: list[AgInitialConditionRow] = []
        for _ in range(self.n_elements):
            line = buf.next_data()
            parts = line.split()
            elem_id = int(parts[0])
            precip_frac = float(parts[1])
            mcs = [float(v) for v in parts[2 : 2 + n_crops]]
            rows.append(
                AgInitialConditionRow(
                    element_id=elem_id,
                    precip_fraction=precip_frac,
                    moisture_contents=mcs,
                )
            )
        return rows

    def _read_ag_initial_abstraction(
        self, buf: _LineBuffer, n_crops: int, label: str
    ) -> tuple[int | None, list[ElementCropRow]]:
        """Optional v4.13 IA section after the curve numbers (``FIA`` + table).

        Mirrors IWFM: the next data line is the ETc pointer row (section
        absent) if it holds ``1 + n_crops`` numbers; otherwise it is the
        integer flag.
        """
        pos = buf.tell()
        line = buf.next_data()
        if _numeric_count(line) >= 1 + n_crops:
            buf.seek(pos)
            return None, []
        token = line.split()[0] if line.split() else ""
        try:
            flag = int(token)
        except ValueError as exc:
            raise FileFormatError(
                f"{self._source}: initial abstraction flag (FIA) for {label} must be "
                f"an integer 0 or 1, got {token!r} (IWFM stops on this line)",
                line_number=buf.line_num,
            ) from exc
        if flag != 1:
            if flag != 0:
                logger.warning(
                    "%s: initial abstraction flag FIA=%d for %s is not 0 or 1; IWFM "
                    "treats it as 0 (default IA = 0.2) and reads the next line as the "
                    "ETc pointers",
                    self._source,
                    flag,
                    label,
                )
            return flag, []
        rows = self._read_element_table(buf, n_crops)
        bad = [r.element_id for r in rows if any(v < 0.0 or v >= 1.0 for v in r.values)]
        if bad:
            logger.warning(
                "%s: initial abstraction for %s outside [0, 1) at %d element(s) (first: %d); "
                "IWFM uses these values as given",
                self._source,
                label,
                len(bad),
                bad[0],
            )
        return flag, rows

    def _read_scaling_table(
        self, buf: _LineBuffer, n_values: int, label: str
    ) -> list[ElementCropRow]:
        """Optional trailing root-depth scaling table (v4.1+).

        IWFM reads NElements x (1 + n_values) numbers in one list-directed
        read; any failure (EOF, short or malformed table) means "no
        scaling".  ``IE = 0`` and duplicate elements are fatal in IWFM.
        """
        if not self._is_v41x or self.n_elements <= 0:
            return []
        need = self.n_elements * (1 + n_values)
        tokens: list[str] = []
        saw_data = False
        while len(tokens) < need:
            raw = buf.next_line()
            if raw is None:
                break
            if _is_comment_line(raw):
                continue
            value, _ = _strip_inline_comment(raw)
            if not value.strip():
                continue
            saw_data = True
            tokens.extend(value.split())
        try:
            numbers = [float(t) for t in tokens[:need]]
        except ValueError:
            numbers = []
        if len(numbers) < need:
            if saw_data:
                logger.warning(
                    "%s: root-depth scaling table for %s is incomplete or malformed; "
                    "IWFM ignores it and uses scaling factors of 1.0",
                    self._source,
                    label,
                )
            return []

        rows: list[ElementCropRow] = []
        seen: set[int] = set()
        width = 1 + n_values
        for i in range(self.n_elements):
            chunk = numbers[i * width : (i + 1) * width]
            eid = int(chunk[0])
            if eid == 0 or eid < 0:
                raise FileFormatError(
                    f"{self._source}: Element ID {eid} listed for root depth spatial "
                    f"scaling factors for {label} is not in the model! (IE = 0 is not "
                    "allowed in this table)"
                )
            if eid in seen:
                raise FileFormatError(
                    f"{self._source}: Root depth spatial distribution factors for {label} "
                    f"at element {eid} are defined more than once!"
                )
            seen.add(eid)
            rows.append(ElementCropRow(element_id=eid, values=chunk[1:]))
        nonpos = [r.element_id for r in rows if any(v <= 0.0 for v in r.values)]
        if nonpos:
            logger.warning(
                "%s: root-depth scaling factor <= 0 for %s at %d element(s) (first: %d); "
                "IWFM gives these a zero root depth",
                self._source,
                label,
                len(nonpos),
                nonpos[0],
            )
        return rows

    def _check_curve_numbers(self, values: list[tuple[int, list[float]]], label: str) -> None:
        bad = [eid for eid, cns in values if any(cn < 0.0 or cn > 100.0 for cn in cns)]
        if bad:
            logger.warning(
                "%s: curve number(s) for %s outside 0-100 at %d element(s) (first: %d); "
                "IWFM 2026.0.1848 stops with an error",
                self._source,
                label,
                len(bad),
                bad[0],
            )
        zero = [eid for eid, cns in values if any(cn == 0.0 for cn in cns)]
        if zero:
            logger.warning(
                "%s: curve number 0 for %s at %d element(s) (first: %d); IWFM divides "
                "by the curve number",
                self._source,
                label,
                len(zero),
                zero[0],
            )


# =====================================================================
# Non-ponded crop reader (v4.x)
# =====================================================================


class NonPondedCropReaderV4x(_V4xReaderBase):
    """Reader for IWFM v4.x non-ponded agricultural crop sub-file.

    Reads the file produced by ``Class_NonPondedAgLandUse_v40/v41::New()``.
    """

    def read(
        self,
        filepath: Path | str,
        base_dir: Path | None = None,
    ) -> NonPondedCropConfigV4x:
        filepath = Path(filepath)
        if base_dir is None:
            base_dir = filepath.parent
        buf = self._make_buffer(filepath)
        cfg = NonPondedCropConfigV4x(version=self.version)
        label = "non-ponded crops"

        # 1. NCrops
        cfg.n_crops = int(buf.next_data())

        # 2. Demand-from-moisture flag
        cfg.demand_from_moisture_flag = int(buf.next_data())

        # 3. Crop codes (NCrops lines)
        for _ in range(cfg.n_crops):
            cfg.crop_codes.append(buf.next_data().strip())

        # 4. Area data file
        cfg.area_data_file = self._resolve_path(base_dir, buf.next_data())

        # 5. NBudgetCrops
        cfg.n_budget_crops = int(buf.next_data())

        # 6-8. Budget crop codes and files
        for _ in range(cfg.n_budget_crops):
            cfg.budget_crop_codes.append(buf.next_data().strip())
        # IWFM reads both budget file lines even when NBCROP = 0 (then
        # they are normally blank)
        cfg.lwu_budget_file = self._resolve_path(base_dir, buf.next_data_or_empty())
        cfg.rz_budget_file = self._resolve_path(base_dir, buf.next_data_or_empty())

        # 9. Root depth fractions file
        cfg.root_depth_fractions_file = self._resolve_path(base_dir, buf.next_data())

        # 10. Root depth factor
        cfg.root_depth_factor = float(buf.next_data())

        # 11. Root depth data (NCrops rows)
        for _ in range(cfg.n_crops):
            line = buf.next_data()
            parts = line.split()
            cfg.root_depth_data.append(
                RootDepthRow(
                    crop_index=int(parts[0]),
                    max_root_depth=float(parts[1]),
                    fractions_column=int(parts[2]),
                )
            )

        # 12. Curve numbers (NElements rows x NCrops+1 cols)
        cfg.curve_numbers = self._read_element_table(buf, cfg.n_crops)
        self._check_curve_numbers([(r.element_id, r.values) for r in cfg.curve_numbers], label)

        # 12a. Initial abstraction (v4.13, optional)
        if self._is_v413:
            cfg.initial_abstraction_flag, cfg.initial_abstraction = (
                self._read_ag_initial_abstraction(buf, cfg.n_crops, label)
            )

        # 13. ETc pointers
        cfg.etc_pointers = self._read_element_table(buf, cfg.n_crops)

        # 13a. Crop coefficient pointers (v4.13)
        if self._is_v413:
            cfg.crop_coeff_pointers = self._read_element_table(buf, cfg.n_crops)

        # 14. Water supply req pointers
        cfg.supply_req_pointers = self._read_element_table(buf, cfg.n_crops)

        # 15. Irrigation period pointers
        cfg.irrigation_pointers = self._read_element_table(buf, cfg.n_crops)

        # 16. Min soil moisture file
        cfg.min_soil_moisture_file = self._resolve_path(base_dir, buf.next_data())

        # 17. Min moisture pointers
        cfg.min_moisture_pointers = self._read_element_table(buf, cfg.n_crops)

        # 18. Target soil moisture file (optional)
        target_raw = buf.next_data_or_empty()
        cfg.target_soil_moisture_file = self._resolve_path(base_dir, target_raw)

        # 19. Target moisture pointers (if target file given)
        if cfg.target_soil_moisture_file is not None:
            cfg.target_moisture_pointers = self._read_element_table(buf, cfg.n_crops)

        # 20. Return flow fraction pointers
        cfg.return_flow_pointers = self._read_element_table(buf, cfg.n_crops)

        # 21. Reuse fraction pointers
        cfg.reuse_pointers = self._read_element_table(buf, cfg.n_crops)

        # 22. Leaching factors file (optional)
        leach_raw = buf.next_data_or_empty()
        cfg.leaching_factors_file = self._resolve_path(base_dir, leach_raw)

        # 23. Leaching factor pointers (if file given)
        if cfg.leaching_factors_file is not None:
            cfg.leaching_pointers = self._read_element_table(buf, cfg.n_crops)

        # 24. Initial conditions
        cfg.initial_conditions = self._read_ag_initial_conditions(buf, cfg.n_crops)

        # 25. Root-depth scaling factors (v4.1+, optional)
        cfg.root_depth_scaling = self._read_scaling_table(buf, cfg.n_crops, label)

        return cfg


# =====================================================================
# Ponded crop reader (v4.x)
# =====================================================================


class PondedCropReaderV4x(_V4xReaderBase):
    """Reader for IWFM v4.x ponded agricultural crop sub-file.

    v4.1-v4.12: fixed 5 crop types (3 rice + 2 refuge).  v4.13: NRICE and
    NREFUGE categories read from the file.
    """

    N_PONDED_CROPS = _N_PONDED_LEGACY

    def read(
        self,
        filepath: Path | str,
        base_dir: Path | None = None,
    ) -> PondedCropConfigV4x:
        filepath = Path(filepath)
        if base_dir is None:
            base_dir = filepath.parent
        buf = self._make_buffer(filepath)
        cfg = PondedCropConfigV4x(version=self.version)
        label = "ponded crops"

        # v4.13: NRICE, NREFUGE and crop codes
        if self._is_v413:
            cfg.n_rice = int(buf.next_data().split()[0])
            cfg.n_refuge = int(buf.next_data().split()[0])
            for _ in range(cfg.n_rice + cfg.n_refuge):
                cfg.crop_codes.append(buf.next_data().strip())
            nc = cfg.n_rice + cfg.n_refuge
        else:
            nc = self.N_PONDED_CROPS

        # Area data file
        cfg.area_data_file = self._resolve_path(base_dir, buf.next_data())

        # NBudgetCrops
        cfg.n_budget_crops = int(buf.next_data())

        # Budget crop codes and files
        for _ in range(cfg.n_budget_crops):
            cfg.budget_crop_codes.append(buf.next_data().strip())
        # IWFM reads both budget file lines even when NBCROP = 0 (then
        # they are normally blank)
        cfg.lwu_budget_file = self._resolve_path(base_dir, buf.next_data_or_empty())
        cfg.rz_budget_file = self._resolve_path(base_dir, buf.next_data_or_empty())

        # Root depth factor
        cfg.root_depth_factor = float(buf.next_data())

        # One root depth per crop
        for _ in range(nc):
            cfg.root_depths.append(float(buf.next_data().split()[0]))

        # Curve numbers
        cfg.curve_numbers = self._read_element_table(buf, nc)
        self._check_curve_numbers([(r.element_id, r.values) for r in cfg.curve_numbers], label)

        # Initial abstraction (v4.13, optional)
        if self._is_v413:
            cfg.initial_abstraction_flag, cfg.initial_abstraction = (
                self._read_ag_initial_abstraction(buf, nc, label)
            )

        # ETc pointers
        cfg.etc_pointers = self._read_element_table(buf, nc)

        # Crop/habitat coefficient pointers (v4.13)
        if self._is_v413:
            cfg.crop_coeff_pointers = self._read_element_table(buf, nc)

        # Supply req pointers
        cfg.supply_req_pointers = self._read_element_table(buf, nc)

        # Irrigation period pointers
        cfg.irrigation_pointers = self._read_element_table(buf, nc)

        # Ponding depth file
        cfg.ponding_depth_file = self._resolve_path(base_dir, buf.next_data())

        # Operations flow file
        cfg.operations_flow_file = self._resolve_path(base_dir, buf.next_data())

        # Ponding depth pointers
        cfg.ponding_depth_pointers = self._read_element_table(buf, nc)

        # v4.1-v4.12: non-flooded rice decomposition water (elem_id + 1
        # value, lReadNCrops=.FALSE.); v4.13: application water per crop
        cfg.decomp_water_pointers = self._read_element_table(buf, nc if self._is_v413 else 1)

        # Return flow pointers
        cfg.return_flow_pointers = self._read_element_table(buf, nc)

        # Reuse pointers
        cfg.reuse_pointers = self._read_element_table(buf, nc)

        # Initial conditions
        cfg.initial_conditions = self._read_ag_initial_conditions(buf, nc)

        # Root-depth scaling factors (v4.1+, optional)
        cfg.root_depth_scaling = self._read_scaling_table(buf, nc, label)

        return cfg


# =====================================================================
# Urban reader (v4.x)
# =====================================================================


class UrbanReaderV4x(_V4xReaderBase):
    """Reader for IWFM v4.x urban land-use sub-file."""

    def read(
        self,
        filepath: Path | str,
        base_dir: Path | None = None,
    ) -> UrbanConfigV4x:
        filepath = Path(filepath)
        if base_dir is None:
            base_dir = filepath.parent
        buf = self._make_buffer(filepath)
        cfg = UrbanConfigV4x(version=self.version)

        # Area data file
        cfg.area_data_file = self._resolve_path(base_dir, buf.next_data())

        # Root depth factor
        cfg.root_depth_factor = float(buf.next_data())

        # Root depth
        cfg.root_depth = float(buf.next_data())

        # Population file
        cfg.population_file = self._resolve_path(base_dir, buf.next_data())

        # Per-capita water use file
        cfg.per_capita_water_use_file = self._resolve_path(base_dir, buf.next_data())

        # Water use specs file
        cfg.water_use_specs_file = self._resolve_path(base_dir, buf.next_data())

        # Element data.  Columns (IA present if the first row has enough):
        #   IE PERV CNURB [IA] ICPOPUL ICWTRUSE FRACDM ICETURB [ICCFFURB]
        #   ICRTFURB ICRUFURB ICURBSPEC
        has_coeff = self._is_v413
        n_base = 9 + (1 if has_coeff else 0)
        pos = buf.tell()
        first = buf.next_data()
        buf.seek(pos)
        has_ia = self._is_v41x and _numeric_count(first) >= 1 + n_base + 1
        n_values = n_base + (1 if has_ia else 0)
        for parts in self._read_rows(buf, n_values):
            it = iter(parts[1:])
            perv = float(next(it))
            cn = float(next(it))
            ia = float(next(it)) if has_ia else None
            pop = int(next(it))
            percap = int(next(it))
            dem = float(next(it))
            etc = int(next(it))
            coeff = int(next(it)) if has_coeff else None
            cfg.element_data.append(
                UrbanElementRowV4x(
                    element_id=int(parts[0]),
                    pervious_fraction=perv,
                    curve_number=cn,
                    initial_abstraction=ia,
                    pop_column=pop,
                    per_cap_column=percap,
                    demand_fraction=dem,
                    etc_column=etc,
                    crop_coeff_column=coeff,
                    return_flow_column=int(next(it)),
                    reuse_column=int(next(it)),
                    water_use_column=int(next(it)),
                )
            )
        self._check_curve_numbers(
            [(r.element_id, [r.curve_number]) for r in cfg.element_data], "urban lands"
        )
        if has_ia:
            ignored = [
                r.element_id
                for r in cfg.element_data
                if r.initial_abstraction is not None and r.initial_abstraction <= 0.0
            ]
            if ignored:
                logger.warning(
                    "%s: urban initial abstraction <= 0 at %d element(s) (first: %d); "
                    "IWFM ignores it and uses %.1f",
                    self._source,
                    len(ignored),
                    ignored[0],
                    DEFAULT_INITIAL_ABSTRACTION,
                )

        # Initial conditions (NElements rows x 3 cols)
        for parts in self._read_rows(buf, 2):
            cfg.initial_conditions.append(
                UrbanInitialRowV4x(
                    element_id=int(parts[0]),
                    precip_fraction=float(parts[1]),
                    moisture_content=float(parts[2]),
                )
            )

        # Root-depth scaling factors (v4.1+, optional)
        cfg.root_depth_scaling = self._read_scaling_table(buf, 1, "urban lands")

        return cfg


# =====================================================================
# Native/riparian reader (v4.x)
# =====================================================================


class NativeRiparianReaderV4x(_V4xReaderBase):
    """Reader for IWFM v4.x native/riparian vegetation sub-file."""

    def read(
        self,
        filepath: Path | str,
        base_dir: Path | None = None,
    ) -> NativeRiparianConfigV4x:
        filepath = Path(filepath)
        if base_dir is None:
            base_dir = filepath.parent
        buf = self._make_buffer(filepath)
        cfg = NativeRiparianConfigV4x(version=self.version)
        label = "native & riparian vegetation"

        if self._is_v413:
            cfg.n_native = int(buf.next_data().split()[0])
            cfg.n_riparian = int(buf.next_data().split()[0])
            for _ in range(cfg.n_native + cfg.n_riparian):
                cfg.veg_codes.append(buf.next_data().strip())
            n_nv, n_rv = cfg.n_native, cfg.n_riparian
        else:
            n_nv, n_rv = 1, 1
        n = n_nv + n_rv

        # Area data file
        cfg.area_data_file = self._resolve_path(base_dir, buf.next_data())

        # Root depth factor
        cfg.root_depth_factor = float(buf.next_data())

        # Root depths (native then riparian; one per category in v4.13)
        depths = [float(buf.next_data().split()[0]) for _ in range(n)]
        if self._is_v413:
            cfg.root_depths = depths
        cfg.native_root_depth = depths[0]
        cfg.riparian_root_depth = depths[n_nv]

        # Element data.  Column groups: CN[n] [IA[n]] ICET[n] [ICCFF[n]] [ISTRMRV]
        has_coeff = self._is_v413
        pos = buf.tell()
        first = buf.next_data()
        buf.seek(pos)
        n_first = _numeric_count(first) - 1
        n_no_ia = 2 * n + (n if has_coeff else 0) + 1  # with ISTRMRV
        has_ia = self._is_v41x and n_first >= n_no_ia + n
        if self._is_v413 or has_ia:
            has_strm = True
        else:
            # v4.0: 5 columns; v4.1-v4.12: 6 (ISTRMRV)
            has_strm = n_first >= 2 * n + 1
        n_values = 2 * n + (n if has_ia else 0) + (n if has_coeff else 0) + (1 if has_strm else 0)

        for parts in self._read_rows(buf, n_values):
            vals = [float(v) for v in parts[1 : 1 + n_values]]
            if len(vals) < n_values - (1 if has_strm and not has_ia and not has_coeff else 0):
                raise FileFormatError(
                    f"{self._source}: native/riparian row for element {parts[0]} has too "
                    f"few columns (expected {1 + n_values})"
                )
            k = 0
            cns = vals[k : k + n]
            k += n
            ias: list[float] | None = None
            if has_ia:
                ias = vals[k : k + n]
                k += n
            etcs = [int(v) for v in vals[k : k + n]]
            k += n
            coeffs: list[int] = []
            if has_coeff:
                coeffs = [int(v) for v in vals[k : k + n]]
                k += n
            strm = int(vals[k]) if has_strm and k < len(vals) else 0
            cfg.element_data.append(
                NativeRiparianElementRowV4x(
                    element_id=int(parts[0]),
                    native_cn=cns[0],
                    riparian_cn=cns[n_nv],
                    native_etc_column=etcs[0],
                    riparian_etc_column=etcs[n_nv],
                    riparian_stream_node=strm,
                    native_ia=ias[0] if ias is not None else None,
                    riparian_ia=ias[n_nv] if ias is not None else None,
                    cns=cns if self._is_v413 else [],
                    ias=ias if self._is_v413 else None,
                    etc_columns=etcs if self._is_v413 else [],
                    coeff_columns=coeffs,
                )
            )
        self._check_curve_numbers(
            [(r.element_id, r.cns or [r.native_cn, r.riparian_cn]) for r in cfg.element_data],
            label,
        )
        if has_ia:
            neg = [
                r.element_id
                for r in cfg.element_data
                if any(
                    v < 0.0
                    for v in (
                        r.ias if r.ias is not None else [r.native_ia or 0.0, r.riparian_ia or 0.0]
                    )
                )
            ]
            if neg:
                logger.warning(
                    "%s: native/riparian initial abstraction < 0 at %d element(s) "
                    "(first: %d); IWFM uses %.1f",
                    self._source,
                    len(neg),
                    neg[0],
                    DEFAULT_INITIAL_ABSTRACTION,
                )

        # Initial conditions (IE + one moisture per category)
        for parts in self._read_rows(buf, n):
            mcs = [float(v) for v in parts[1 : 1 + n]]
            cfg.initial_conditions.append(
                NativeRiparianInitialRowV4x(
                    element_id=int(parts[0]),
                    native_moisture=mcs[0],
                    riparian_moisture=mcs[n_nv],
                    moistures=mcs if self._is_v413 else [],
                )
            )

        # Root-depth scaling factors (v4.1+, optional)
        cfg.root_depth_scaling = self._read_scaling_table(buf, n, label)

        return cfg


# =====================================================================
# Writers (v4.x)
# =====================================================================


class _V4xWriterBase:
    """Shared helpers for v4.x sub-file writers.

    The writers never emit blank lines inside the optional IA / scaling
    sections: IWFM 2026 treats blank lines as data there.
    """

    _write_comment = staticmethod(_write_comment)

    @staticmethod
    def _write_data(f: TextIO, value: str, desc: str = "") -> None:
        if desc:
            f.write(f"   {value:<40} / {desc}\n")
        else:
            f.write(f"   {value}\n")

    #: Directory file names are written relative to (see ``write``)
    _base_dir: Path | None = None

    def _write_path(self, f: TextIO, path: Path | None, desc: str = "") -> None:
        from pyiwfm.io.ascii.writer import format_iwfm_path

        base = self._base_dir or Path(getattr(f, "name", ".")).parent
        val = format_iwfm_path(path, base) if path else ""
        if desc:
            f.write(f"   {val:<40} / {desc}\n")
        else:
            f.write(f"   {val}\n")

    @staticmethod
    def _write_element_table(f: TextIO, rows: list[ElementCropRow], integer: bool = False) -> None:
        for row in rows:
            if integer:
                vals = " ".join(f"{int(round(v)):>6}" for v in row.values)
            else:
                vals = " ".join(f"{v:>10.4f}" for v in row.values)
            f.write(f"   {row.element_id:<6} {vals}\n")

    @staticmethod
    def _write_ag_initial_conditions(f: TextIO, rows: list[AgInitialConditionRow]) -> None:
        for row in rows:
            mcs = " ".join(f"{v:>10.6f}" for v in row.moisture_contents)
            f.write(f"   {row.element_id:<6} {row.precip_fraction:>10.4f} {mcs}\n")

    def _write_scaling(self, f: TextIO, rows: list[ElementCropRow]) -> None:
        if not rows:
            return
        self._write_comment(f, "Scaling factors for spatially varying root depths")
        self._write_comment(f, "IE  SCLFACT[...]")
        for row in rows:
            vals = " ".join(f"{v:>10.6g}" for v in row.values)
            f.write(f"   {row.element_id:<6} {vals}\n")

    def _write_ag_ia(
        self,
        f: TextIO,
        flag: int | None,
        rows: list[ElementCropRow],
        version: str,
    ) -> None:
        if flag is None:
            return
        if _version_tuple(version) is not None and not _is_v413_version(version):
            raise ValueError(
                "Initial abstraction for ag crops is read by IWFM only from v4.13 root "
                f"zone files (this file is v{version})"
            )
        self._write_comment(f, "Initial abstraction for rainfall runoff (FIA: 0=0.2, 1=table)")
        self._write_data(f, str(int(flag)), "FIA")
        if flag == 1:
            self._write_comment(f, "IE  IA[1..NCROP]")
            for row in rows:
                vals = " ".join(f"{v:>10.6g}" for v in row.values)
                f.write(f"   {row.element_id:<6} {vals}\n")


class NonPondedCropWriterV4x(_V4xWriterBase):
    """Writer for IWFM v4.x non-ponded agricultural crop sub-file."""

    def write(
        self, cfg: NonPondedCropConfigV4x, filepath: Path, base_dir: Path | None = None
    ) -> None:
        """Write *cfg* to *filepath*.

        *base_dir* is the directory IWFM resolves file names against (the
        Simulation main file's directory); absolute POSIX paths are written
        relative to it. Defaults to the directory of *filepath*.
        """
        filepath = Path(filepath)
        self._base_dir = Path(base_dir) if base_dir is not None else filepath.parent
        _ensure_parent_dir(filepath)
        with open(filepath, "w", encoding="utf-8") as f:
            self._write_comment(f, "Non-ponded agricultural crop file (v4.x)")
            self._write_comment(f, "Generated by pyiwfm")
            self._write_comment(f, "")

            # 1. NCrops
            self._write_data(f, str(cfg.n_crops), "NCROP")

            # 2. Demand-from-moisture flag
            self._write_data(f, str(cfg.demand_from_moisture_flag), "FLDMD")

            # 3. Crop codes
            self._write_comment(f, "Crop codes")
            for code in cfg.crop_codes:
                self._write_data(f, code)

            # 4. Area data file
            self._write_path(f, cfg.area_data_file, "AREA_FILE")

            # 5. NBudgetCrops
            self._write_data(f, str(cfg.n_budget_crops), "NBUDGETCROPS")

            # 6-8. Budget crop codes and files
            for code in cfg.budget_crop_codes[: cfg.n_budget_crops]:
                self._write_data(f, code)
            # Always written: IWFM reads both lines even when NBCROP = 0
            self._write_path(f, cfg.lwu_budget_file, "CLWUBUDFL")
            self._write_path(f, cfg.rz_budget_file, "CRZBUDFL")

            # 9. Root depth fractions file
            self._write_path(f, cfg.root_depth_fractions_file, "ROOT_DEPTH_FRAC_FILE")

            # 10. Root depth factor
            self._write_data(f, f"{cfg.root_depth_factor:.4f}", "ROOT_DEPTH_FACTOR")

            # 11. Root depth data
            self._write_comment(f, "Root depth data: index  max_depth  frac_col")
            for rd in cfg.root_depth_data:
                f.write(
                    f"   {rd.crop_index:<6} {rd.max_root_depth:>10.4f} {rd.fractions_column:>6}\n"
                )

            # 12. Curve numbers
            self._write_comment(f, "Curve numbers")
            self._write_element_table(f, cfg.curve_numbers)

            # 12a. Initial abstraction (v4.13)
            self._write_ag_ia(f, cfg.initial_abstraction_flag, cfg.initial_abstraction, cfg.version)

            # 13. ETc pointers
            self._write_comment(f, "ETc pointers")
            self._write_element_table(f, cfg.etc_pointers, integer=True)

            # 13a. Crop coefficient pointers (v4.13)
            if cfg.crop_coeff_pointers:
                self._write_comment(f, "Crop coefficient pointers")
                self._write_element_table(f, cfg.crop_coeff_pointers, integer=True)

            # 14. Supply req pointers
            self._write_comment(f, "Water supply requirement pointers")
            self._write_element_table(f, cfg.supply_req_pointers, integer=True)

            # 15. Irrigation period pointers
            self._write_comment(f, "Irrigation period pointers")
            self._write_element_table(f, cfg.irrigation_pointers, integer=True)

            # 16. Min soil moisture file
            self._write_path(f, cfg.min_soil_moisture_file, "MIN_SOIL_MOISTURE_FILE")

            # 17. Min moisture pointers
            self._write_comment(f, "Min moisture pointers")
            self._write_element_table(f, cfg.min_moisture_pointers, integer=True)

            # 18. Target soil moisture file
            self._write_path(f, cfg.target_soil_moisture_file, "TARGET_SOIL_MOISTURE_FILE")

            # 19. Target moisture pointers
            if cfg.target_soil_moisture_file is not None:
                self._write_comment(f, "Target moisture pointers")
                self._write_element_table(f, cfg.target_moisture_pointers, integer=True)

            # 20. Return flow pointers
            self._write_comment(f, "Return flow fraction pointers")
            self._write_element_table(f, cfg.return_flow_pointers, integer=True)

            # 21. Reuse pointers
            self._write_comment(f, "Reuse fraction pointers")
            self._write_element_table(f, cfg.reuse_pointers, integer=True)

            # 22. Leaching factors file
            self._write_path(f, cfg.leaching_factors_file, "LEACHING_FACTORS_FILE")

            # 23. Leaching factor pointers
            if cfg.leaching_factors_file is not None:
                self._write_comment(f, "Leaching factor pointers")
                self._write_element_table(f, cfg.leaching_pointers, integer=True)

            # 24. Initial conditions
            self._write_comment(f, "Initial conditions")
            self._write_ag_initial_conditions(f, cfg.initial_conditions)

            # 25. Root-depth scaling factors (v4.1+)
            self._write_scaling(f, cfg.root_depth_scaling)


class PondedCropWriterV4x(_V4xWriterBase):
    """Writer for IWFM v4.x ponded agricultural crop sub-file."""

    def write(self, cfg: PondedCropConfigV4x, filepath: Path, base_dir: Path | None = None) -> None:
        """Write *cfg* to *filepath*.

        *base_dir* is the directory IWFM resolves file names against (the
        Simulation main file's directory); absolute POSIX paths are written
        relative to it. Defaults to the directory of *filepath*.
        """
        filepath = Path(filepath)
        self._base_dir = Path(base_dir) if base_dir is not None else filepath.parent
        _ensure_parent_dir(filepath)
        v413 = bool(cfg.n_rice or cfg.n_refuge)
        with open(filepath, "w", encoding="utf-8") as f:
            self._write_comment(f, "Ponded agricultural crop file (v4.x)")
            self._write_comment(f, "Generated by pyiwfm")
            self._write_comment(f, "")

            if v413:
                self._write_data(f, str(cfg.n_rice), "NRICE")
                self._write_data(f, str(cfg.n_refuge), "NREFUGE")
                self._write_comment(f, "Crop codes (rice, then refuge)")
                for code in cfg.crop_codes:
                    self._write_data(f, code)

            # Area data file
            self._write_path(f, cfg.area_data_file, "AREA_FILE")

            # NBudgetCrops
            self._write_data(f, str(cfg.n_budget_crops), "NBUDGETCROPS")

            for code in cfg.budget_crop_codes[: cfg.n_budget_crops]:
                self._write_data(f, code)
            # Always written: IWFM reads both lines even when NBCROP = 0
            self._write_path(f, cfg.lwu_budget_file, "CLWUBUDFL")
            self._write_path(f, cfg.rz_budget_file, "CRZBUDFL")

            # Root depth factor
            self._write_data(f, f"{cfg.root_depth_factor:.4f}", "ROOT_DEPTH_FACTOR")

            # Root depths
            self._write_comment(f, "Root depths (one per ponded crop)")
            for rd in cfg.root_depths:
                self._write_data(f, f"{rd:.4f}")

            # Tables
            self._write_comment(f, "Curve numbers")
            self._write_element_table(f, cfg.curve_numbers)

            self._write_ag_ia(f, cfg.initial_abstraction_flag, cfg.initial_abstraction, cfg.version)

            self._write_comment(f, "ETc pointers")
            self._write_element_table(f, cfg.etc_pointers, integer=True)

            if cfg.crop_coeff_pointers:
                self._write_comment(f, "Crop/habitat coefficient pointers")
                self._write_element_table(f, cfg.crop_coeff_pointers, integer=True)

            self._write_comment(f, "Supply req pointers")
            self._write_element_table(f, cfg.supply_req_pointers, integer=True)

            self._write_comment(f, "Irrigation period pointers")
            self._write_element_table(f, cfg.irrigation_pointers, integer=True)

            # Ponding depth file
            self._write_path(f, cfg.ponding_depth_file, "PONDING_DEPTH_FILE")

            # Operations flow file
            self._write_path(f, cfg.operations_flow_file, "OPERATIONS_FLOW_FILE")

            # Ponding depth pointers
            self._write_comment(f, "Ponding depth pointers")
            self._write_element_table(f, cfg.ponding_depth_pointers, integer=True)

            # Decomposition / application water pointers
            self._write_comment(
                f,
                "Application water pointers" if v413 else "Decomposition water pointers",
            )
            self._write_element_table(f, cfg.decomp_water_pointers, integer=True)

            # Return flow pointers
            self._write_comment(f, "Return flow fraction pointers")
            self._write_element_table(f, cfg.return_flow_pointers, integer=True)

            # Reuse pointers
            self._write_comment(f, "Reuse fraction pointers")
            self._write_element_table(f, cfg.reuse_pointers, integer=True)

            # Initial conditions
            self._write_comment(f, "Initial conditions")
            self._write_ag_initial_conditions(f, cfg.initial_conditions)

            self._write_scaling(f, cfg.root_depth_scaling)


class UrbanWriterV4x(_V4xWriterBase):
    """Writer for IWFM v4.x urban land-use sub-file."""

    def write(self, cfg: UrbanConfigV4x, filepath: Path, base_dir: Path | None = None) -> None:
        """Write *cfg* to *filepath*.

        *base_dir* is the directory IWFM resolves file names against (the
        Simulation main file's directory); absolute POSIX paths are written
        relative to it. Defaults to the directory of *filepath*.
        """
        filepath = Path(filepath)
        self._base_dir = Path(base_dir) if base_dir is not None else filepath.parent
        _ensure_parent_dir(filepath)
        has_ia = any(r.initial_abstraction is not None for r in cfg.element_data)
        has_coeff = any(r.crop_coeff_column is not None for r in cfg.element_data)
        with open(filepath, "w", encoding="utf-8") as f:
            self._write_comment(f, "Urban land use file (v4.x)")
            self._write_comment(f, "Generated by pyiwfm")
            self._write_comment(f, "")

            self._write_path(f, cfg.area_data_file, "AREA_FILE")
            self._write_data(f, f"{cfg.root_depth_factor:.4f}", "ROOT_DEPTH_FACTOR")
            self._write_data(f, f"{cfg.root_depth:.4f}", "ROOT_DEPTH")
            self._write_path(f, cfg.population_file, "POPULATION_FILE")
            self._write_path(f, cfg.per_capita_water_use_file, "PER_CAPITA_WATER_USE_FILE")
            self._write_path(f, cfg.water_use_specs_file, "WATER_USE_SPECS_FILE")

            # Element data
            self._write_comment(
                f,
                "IE  PervFrac  CN"
                + ("  IA" if has_ia else "")
                + "  PopCol  PerCapCol  DemFrac  EtcCol"
                + ("  CoeffCol" if has_coeff else "")
                + "  RetFlowCol  ReuseCol  WaterUseCol",
            )
            for row in cfg.element_data:
                ia = (
                    f" {(row.initial_abstraction if row.initial_abstraction is not None else 0.0):>8.4f}"
                    if has_ia
                    else ""
                )
                coeff = f" {(row.crop_coeff_column or 0):>6}" if has_coeff else ""
                f.write(
                    f"   {row.element_id:<6}"
                    f" {row.pervious_fraction:>8.4f}"
                    f" {row.curve_number:>8.2f}"
                    f"{ia}"
                    f" {row.pop_column:>6}"
                    f" {row.per_cap_column:>6}"
                    f" {row.demand_fraction:>8.4f}"
                    f" {row.etc_column:>6}"
                    f"{coeff}"
                    f" {row.return_flow_column:>6}"
                    f" {row.reuse_column:>6}"
                    f" {row.water_use_column:>6}\n"
                )

            # Initial conditions
            self._write_comment(f, "Initial conditions: IE  PrecipFrac  MC")
            for ic_row in cfg.initial_conditions:
                f.write(
                    f"   {ic_row.element_id:<6}"
                    f" {ic_row.precip_fraction:>10.4f}"
                    f" {ic_row.moisture_content:>10.6f}\n"
                )

            self._write_scaling(f, cfg.root_depth_scaling)


class NativeRiparianWriterV4x(_V4xWriterBase):
    """Writer for IWFM v4.x native/riparian vegetation sub-file."""

    def write(
        self, cfg: NativeRiparianConfigV4x, filepath: Path, base_dir: Path | None = None
    ) -> None:
        """Write *cfg* to *filepath*.

        *base_dir* is the directory IWFM resolves file names against (the
        Simulation main file's directory); absolute POSIX paths are written
        relative to it. Defaults to the directory of *filepath*.
        """
        filepath = Path(filepath)
        self._base_dir = Path(base_dir) if base_dir is not None else filepath.parent
        _ensure_parent_dir(filepath)
        v413 = bool(cfg.n_native or cfg.n_riparian)
        with open(filepath, "w", encoding="utf-8") as f:
            self._write_comment(f, "Native/riparian vegetation file (v4.x)")
            self._write_comment(f, "Generated by pyiwfm")
            self._write_comment(f, "")

            if v413:
                self._write_data(f, str(cfg.n_native), "NNTV")
                self._write_data(f, str(cfg.n_riparian), "NRPN")
                self._write_comment(f, "Vegetation codes (native, then riparian)")
                for code in cfg.veg_codes:
                    self._write_data(f, code)

            self._write_path(f, cfg.area_data_file, "AREA_FILE")
            self._write_data(f, f"{cfg.root_depth_factor:.4f}", "ROOT_DEPTH_FACTOR")
            if v413:
                for i, rd in enumerate(cfg.root_depths):
                    self._write_data(f, f"{rd:.4f}", f"ROOT[{i + 1}]")
            else:
                self._write_data(f, f"{cfg.native_root_depth:.4f}", "NATIVE_ROOT_DEPTH")
                self._write_data(f, f"{cfg.riparian_root_depth:.4f}", "RIPARIAN_ROOT_DEPTH")

            if v413:
                self._write_comment(f, "IE  CN[..]  [IA[..]]  ICET[..]  ICCFF[..]  ISTRMRV")
                for row in cfg.element_data:
                    groups: list[str] = [f"{v:>8.2f}" for v in row.cns]
                    if row.ias is not None:
                        groups += [f"{v:>8.4f}" for v in row.ias]
                    groups += [f"{v:>6}" for v in row.etc_columns]
                    groups += [f"{v:>6}" for v in row.coeff_columns]
                    groups.append(f"{row.riparian_stream_node:>6}")
                    f.write(f"   {row.element_id:<6} {' '.join(groups)}\n")
            else:
                has_ia = any(
                    r.native_ia is not None and r.riparian_ia is not None for r in cfg.element_data
                )
                # ISTRMRV: every v4.1-v4.12 row has it (IWFM reads 6 columns,
                # or 8 with IA); v4.0/v4.01 rows have 5. Without a version,
                # write it when IA or a stream node is given.
                v40 = cfg.version.strip() in ("4.0", "4.01", "4", "40", "401")
                has_stream_node = has_ia or any(
                    row.riparian_stream_node != 0 for row in cfg.element_data
                )
                if cfg.version.strip() and not v40:
                    has_stream_node = True
                self._write_comment(
                    f,
                    "IE  NativeCN  RiparianCN"
                    + ("  NativeIA  RiparianIA" if has_ia else "")
                    + "  NativeEtcCol  RiparianEtcCol"
                    + ("  ISTRMRV" if has_stream_node else ""),
                )
                for row in cfg.element_data:
                    ia = (
                        f" {(row.native_ia or 0.0):>8.4f} {(row.riparian_ia or 0.0):>8.4f}"
                        if has_ia
                        else ""
                    )
                    strm = f" {row.riparian_stream_node:>6}" if has_stream_node else ""
                    f.write(
                        f"   {row.element_id:<6}"
                        f" {row.native_cn:>8.2f}"
                        f" {row.riparian_cn:>8.2f}"
                        f"{ia}"
                        f" {row.native_etc_column:>6}"
                        f" {row.riparian_etc_column:>6}"
                        f"{strm}\n"
                    )

            # Initial conditions
            self._write_comment(f, "Initial conditions: IE  moisture per category")
            for ic_row in cfg.initial_conditions:
                mcs = ic_row.moistures or [ic_row.native_moisture, ic_row.riparian_moisture]
                vals = " ".join(f"{v:>10.6f}" for v in mcs)
                f.write(f"   {ic_row.element_id:<6} {vals}\n")

            self._write_scaling(f, cfg.root_depth_scaling)


# =====================================================================
# Convenience functions
# =====================================================================


def read_nonponded_v4x(
    filepath: Path | str,
    base_dir: Path | None = None,
    n_elements: int = 0,
    version: str = "",
) -> NonPondedCropConfigV4x:
    """Read a v4.x non-ponded agricultural crop sub-file."""
    reader = NonPondedCropReaderV4x(n_elements=n_elements, version=version)
    return reader.read(filepath, base_dir)


def read_ponded_v4x(
    filepath: Path | str,
    base_dir: Path | None = None,
    n_elements: int = 0,
    version: str = "",
) -> PondedCropConfigV4x:
    """Read a v4.x ponded agricultural crop sub-file."""
    reader = PondedCropReaderV4x(n_elements=n_elements, version=version)
    return reader.read(filepath, base_dir)


def read_urban_v4x(
    filepath: Path | str,
    base_dir: Path | None = None,
    n_elements: int = 0,
    version: str = "",
) -> UrbanConfigV4x:
    """Read a v4.x urban land-use sub-file."""
    reader = UrbanReaderV4x(n_elements=n_elements, version=version)
    return reader.read(filepath, base_dir)


def read_native_riparian_v4x(
    filepath: Path | str,
    base_dir: Path | None = None,
    n_elements: int = 0,
    version: str = "",
) -> NativeRiparianConfigV4x:
    """Read a v4.x native/riparian vegetation sub-file."""
    reader = NativeRiparianReaderV4x(n_elements=n_elements, version=version)
    return reader.read(filepath, base_dir)
