"""
Groundwater Subsidence Reader for IWFM.

This module reads the IWFM subsidence parameter files, which define
compaction-related parameters for each aquifer node-layer. Four versions
are supported:

- Version 4.0: Basic subsidence with elastic/inelastic storage, interbed
  thickness, and pre-compaction head.
- Version 4.1: Same as 4.0 but adds AllSubsidenceAtAllNodes HDF5 output
  file path (read before IC filename).
- Version 5.0: Enhanced with vertical interbed conductivity, number of
  equivalent delay interbeds, and preferred discretization thickness.
- Version 5.1: Same as 5.0 but adds AllSubsidenceAtAllNodes HDF5 output
  file path (read before IC filename).
"""

from __future__ import annotations

import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from numpy.typing import NDArray

from pyiwfm.io.ascii.reader import (
    COMMENT_CHARS,
    ReaderMixin,
)
from pyiwfm.io.ascii.reader import (
    is_comment_line as _is_comment_line,
)
from pyiwfm.io.ascii.reader import (
    next_data_or_empty as _next_data_or_empty,
)
from pyiwfm.io.ascii.reader import (
    resolve_path as _resolve_path_f,
)
from pyiwfm.io.ascii.reader import (
    strip_inline_comment as _strip_comment,
)


@dataclass
class SubsidenceHydrographSpec:
    """Subsidence hydrograph output location.

    Attributes:
        id: Hydrograph output ID (1-based)
        hydtyp: Hydrograph type (0=x-y coord, 1=node number)
        layer: Output layer
        x: X coordinate (if hydtyp=0)
        y: Y coordinate (if hydtyp=0)
        name: Optional name/description
    """

    id: int = 0
    hydtyp: int = 0
    layer: int = 1
    x: float = 0.0
    y: float = 0.0
    name: str = ""


@dataclass
class SubsidenceNodeParams:
    """Subsidence parameters for one node across all layers.

    Attributes:
        node_id: GW node ID
        elastic_sc: Elastic storage coefficient per layer
        inelastic_sc: Inelastic storage coefficient per layer
        interbed_thick: Interbed thickness per layer
        interbed_thick_min: Minimum interbed thickness per layer
        precompact_head: Pre-compaction head per layer
        kv_sub: Vertical conductivity of interbeds per layer (v5.0 only)
        n_eq: Number of equivalent delay interbeds per layer (v5.0 only)
    """

    node_id: int = 0
    elastic_sc: list[float] = field(default_factory=list)
    inelastic_sc: list[float] = field(default_factory=list)
    interbed_thick: list[float] = field(default_factory=list)
    interbed_thick_min: list[float] = field(default_factory=list)
    precompact_head: list[float] = field(default_factory=list)
    kv_sub: list[float] = field(default_factory=list)  # v5.0 only
    n_eq: list[float] = field(default_factory=list)  # v5.0 only


@dataclass
class ParametricSubsidenceData:
    """Raw parametric grid data for subsidence parameters.

    Attributes:
        node_range_str: Original node range string (e.g. ``"1-441"``).
        n_nodes: Number of parametric grid nodes.
        n_elements: Number of parametric grid elements.
        elements: Element vertex index tuples (0-based into node arrays).
        node_coords: Parametric node coordinates, shape (n_nodes, 2).
        node_values: Parameter values per node, shape (n_nodes, n_layers, n_params).
            The 5 params are: ElasticSC, InelasticSC, InterbedThick, InterbedThickMin,
            PreCompactHead.
    """

    node_range_str: str
    n_nodes: int
    n_elements: int
    elements: list[tuple[int, ...]]
    node_coords: NDArray[np.float64]
    node_values: NDArray[np.float64]


@dataclass
class SubsidenceConfig:
    """Complete subsidence configuration.

    Attributes:
        version: File format version (4.0, 4.1, 5.0, or 5.1)
        all_subs_out_file: Path to AllSubsidenceAtAllNodes HDF5 output (v4.1/v5.1 only)
        ic_file: Path to initial conditions file
        tecplot_file: Path to Tecplot output file
        final_subs_file: Path to end-of-simulation output file
        output_factor: Output unit conversion factor
        output_unit: Output unit string
        interbed_dz: Preferred interbed discretization thickness (v5.0 only)
        n_parametric_grids: Number of parametric grids (0 = direct input)
        conversion_factors: Conversion factor array (6 for v4.0, 7 for v5.0)

        node_params: List of SubsidenceNodeParams (one per node)
        n_nodes: Number of nodes with subsidence data
        n_layers: Number of aquifer layers

        ic_factor: IC file conversion factor
        ic_interbed_thick: IC interbed thickness array (n_nodes, n_layers)
        ic_precompact_head: IC pre-compaction head array (n_nodes, n_layers)
    """

    version: str = ""
    all_subs_out_file: Path | None = None  # v4.1/v5.1: AllSubsidenceAtAllNodes HDF5
    ic_file: Path | None = None
    tecplot_file: Path | None = None
    final_subs_file: Path | None = None
    output_factor: float = 1.0
    output_unit: str = "FEET"
    interbed_dz: float = 0.0  # v5.0 only
    n_parametric_grids: int = 0
    conversion_factors: list[float] = field(default_factory=list)
    # v5.0, IWFM fork 2026.0.1848.rev only: time unit of the interbed Kv
    # (optional TUNITKV line after the conversion factors). Blank: Kv is
    # per simulation time step, the only form DWR's IWFM reads. Kv values
    # are kept in this unit, not converted.
    kv_time_unit: str = ""

    # Hydrograph output section (NOUTS)
    n_hydrograph_outputs: int = 0
    hydrograph_coord_factor: float = 1.0
    hydrograph_output_file: Path | None = None
    hydrograph_specs: list[SubsidenceHydrographSpec] = field(default_factory=list)

    # Raw path strings for roundtrip fidelity
    _raw_all_subs_out_file: str = ""
    _raw_ic_file: str = ""
    _raw_tecplot_file: str = ""
    _raw_final_subs_file: str = ""
    _raw_hydrograph_output_file: str = ""

    parametric_grids: list[ParametricSubsidenceData] = field(default_factory=list)

    node_params: list[SubsidenceNodeParams] = field(default_factory=list)
    n_nodes: int = 0
    n_layers: int = 0

    # Initial conditions
    ic_factor: float = 1.0
    ic_interbed_thick: NDArray[np.float64] | None = None
    ic_precompact_head: NDArray[np.float64] | None = None

    # v5.0 initial interbed heads (optional block after the parameters);
    # row i is node ID i + 1. None: IWFM starts the interbeds at the
    # initial groundwater heads.
    initial_heads_factor: float = 1.0
    initial_heads: NDArray[np.float64] | None = None
    # v5.0 interbed heads in the IC file (override ``initial_heads``)
    ic_initial_heads_factor: float = 1.0
    ic_initial_heads: NDArray[np.float64] | None = None


# Time intervals IWFM recognizes (TimeSeriesUtilities' IsTimeIntervalValid)
IWFM_TIME_UNITS = frozenset(
    {
        *(f"{n}MIN" for n in (1, 2, 3, 4, 5, 10, 15, 20, 30)),
        *(f"{n}HOUR" for n in (1, 2, 3, 4, 6, 8, 12)),
        "1DAY",
        "1WEEK",
        "1MON",
        "1YEAR",
    }
)


def _read_optional_time_unit(f: io.StringIO) -> str:
    """Consume the next data line if its first token is an IWFM time unit
    (the fork's optional TUNITKV line) and return it; otherwise leave the
    line unread and return ``""``."""
    pos = f.tell()
    tokens = _next_data_or_empty(f).split()
    if tokens and tokens[0].upper() in IWFM_TIME_UNITS:
        return tokens[0].upper()
    f.seek(pos)
    return ""


class SubsidenceReader(ReaderMixin):
    """Reader for IWFM subsidence parameter files.

    Supports versions 4.0, 4.1, 5.0, and 5.1. Version is auto-detected
    from the file header. Versions 4.1 and 5.1 add an AllSubsidenceAtAllNodes
    HDF5 output file path before the IC filename.
    """

    def __init__(self) -> None:
        self._line_num = 0

    def read(
        self,
        filepath: Path | str,
        base_dir: Path | None = None,
        n_nodes: int = 0,
        n_layers: int = 0,
    ) -> SubsidenceConfig:
        """Read subsidence parameter file.

        Args:
            filepath: Path to the subsidence file
            base_dir: Base directory for resolving relative paths
            n_nodes: Number of GW nodes (needed for reading parameters)
            n_layers: Number of aquifer layers

        Returns:
            SubsidenceConfig with all subsidence data
        """
        filepath = Path(filepath)
        if base_dir is None:
            base_dir = filepath.parent

        config = SubsidenceConfig()
        config.n_nodes = n_nodes
        config.n_layers = n_layers
        self._line_num = 0

        # In memory, so the optional TUNITKV line can be looked ahead at
        with io.StringIO(filepath.read_text(encoding="utf-8")) as f:
            # Version header
            config.version = self._read_version(f)

            # v4.1/v5.1: AllSubsidenceAtAllNodes HDF5 output (before IC)
            is_v41 = config.version in ("4.1", "4_1")
            is_v51 = config.version in ("5.1", "5_1")
            if is_v41 or is_v51:
                all_subs_path = _next_data_or_empty(f)
                if all_subs_path:
                    config._raw_all_subs_out_file = all_subs_path
                    config.all_subs_out_file = _resolve_path_f(base_dir, all_subs_path)

            # IC file
            ic_path = _next_data_or_empty(f)
            if ic_path:
                config._raw_ic_file = ic_path
                config.ic_file = _resolve_path_f(base_dir, ic_path)

            # Tecplot output file
            tec_path = _next_data_or_empty(f)
            if tec_path:
                config._raw_tecplot_file = tec_path
                config.tecplot_file = _resolve_path_f(base_dir, tec_path)

            # Final subsidence output file
            final_path = _next_data_or_empty(f)
            if final_path:
                config._raw_final_subs_file = final_path
                config.final_subs_file = _resolve_path_f(base_dir, final_path)

            # Output conversion factor
            factor_str = _next_data_or_empty(f)
            if factor_str:
                config.output_factor = float(factor_str)

            # Output unit
            config.output_unit = _next_data_or_empty(f)

            # v5.0/v5.1: interbed DZ comes right after the output unit, before
            # the hydrograph section (Class_AppSubsidence_v50 reads it there)
            is_v50 = config.version.startswith("5")
            if is_v50:
                dz_str = _next_data_or_empty(f)
                if dz_str:
                    config.interbed_dz = float(dz_str)

            # Hydrograph output section: NOUTS, then if NOUTS>0: FACTXY, SUBHYDOUTFL, rows
            nouts_str = _next_data_or_empty(f)
            if nouts_str:
                try:
                    config.n_hydrograph_outputs = int(nouts_str)
                except ValueError:
                    config.n_hydrograph_outputs = 0

            if config.n_hydrograph_outputs > 0:
                # FACTXY (coordinate conversion factor)
                factxy_str = _next_data_or_empty(f)
                if factxy_str:
                    try:
                        config.hydrograph_coord_factor = float(factxy_str)
                    except ValueError:
                        pass

                # SUBHYDOUTFL (output file path)
                hydout_path = _next_data_or_empty(f)
                if hydout_path:
                    config._raw_hydrograph_output_file = hydout_path
                    config.hydrograph_output_file = _resolve_path_f(base_dir, hydout_path)

                # Read NOUTS rows:
                #   SUBTYP=0: ID SUBTYP IOUTSL X Y NAME
                #   SUBTYP=1: ID SUBTYP IOUTSL IOUTS NAME
                for _ in range(config.n_hydrograph_outputs):
                    line = self._next_data_line(f)
                    parts = line.split()
                    if len(parts) < 4:
                        continue
                    hydtyp = int(float(parts[1]))
                    spec = SubsidenceHydrographSpec(
                        id=int(float(parts[0])),
                        hydtyp=hydtyp,
                        layer=int(float(parts[2])),
                    )
                    if hydtyp == 0 and len(parts) >= 5:
                        # X-Y coordinate format
                        spec.x = float(parts[3]) * config.hydrograph_coord_factor
                        spec.y = float(parts[4]) * config.hydrograph_coord_factor
                        if len(parts) > 5:
                            spec.name = " ".join(parts[5:])
                    else:
                        # Node number format (SUBTYP=1)
                        spec.x = float(parts[3])  # node ID stored as x
                        if len(parts) > 4:
                            spec.name = " ".join(parts[4:])
                    # Name from / delimiter overrides
                    if "/" in line:
                        name_start = line.index("/") + 1
                        spec.name = line[name_start:].strip()
                    config.hydrograph_specs.append(spec)
            # When NOUTS=0, Fortran does NOT read FACTXY/SUBHYDOUTFL

            # Number of parametric grids
            ngroup_str = _next_data_or_empty(f)
            if ngroup_str:
                config.n_parametric_grids = int(ngroup_str)

            # Conversion factors (6 for v4.0, 7 for v5.0)
            n_factors = 7 if is_v50 else 6
            factors_str = _next_data_or_empty(f)
            if factors_str:
                config.conversion_factors = [float(x) for x in factors_str.split()]
                # If not enough on one line, read more
                while len(config.conversion_factors) < n_factors:
                    more = _next_data_or_empty(f)
                    if more:
                        config.conversion_factors.extend(float(x) for x in more.split())

            # v5.0 (IWFM fork): optional time unit of the interbed Kv
            if is_v50:
                config.kv_time_unit = _read_optional_time_unit(f)

            # Read parameter data
            if config.n_parametric_grids == 0 and n_nodes > 0 and n_layers > 0:
                self._read_direct_params(f, config, is_v50)
            elif config.n_parametric_grids > 0:
                config.parametric_grids = self._read_parametric_params(
                    f, config.n_parametric_grids, config.conversion_factors
                )

            # v5.0: optional initial interbed heads (factor, then one row
            # per node: ID and a head per layer)
            if is_v50 and n_nodes > 0 and n_layers > 0:
                self._read_initial_heads(f, config)

        # Read initial conditions file
        if config.ic_file and config.ic_file.exists() and n_nodes > 0:
            self._read_ic_file(config.ic_file, config)

        return config

    def _read_initial_heads(self, f: TextIO, config: SubsidenceConfig) -> None:
        """Read the optional v5.0 initial interbed heads block."""
        block = self._read_heads_block(f, config.n_nodes, config.n_layers)
        if block is not None:
            config.initial_heads_factor, config.initial_heads = block

    def _read_heads_block(
        self, f: TextIO, n_nodes: int, n_layers: int
    ) -> tuple[float, NDArray[np.float64]] | None:
        """Factor line, then one row per node (ID and a head per layer);
        None when the file ends first (the block is optional)."""
        factor_str = _next_data_or_empty(f)
        if not factor_str:
            return None
        factor = float(factor_str.split()[0])
        heads = np.zeros((n_nodes, n_layers))
        for _ in range(n_nodes):
            parts = self._next_data_line(f).split()
            node_id = int(float(parts[0]))
            heads[node_id - 1, :] = [float(v) * factor for v in parts[1 : 1 + n_layers]]
        return factor, heads

    def _read_direct_params(self, f: TextIO, config: SubsidenceConfig, is_v50: bool) -> None:
        """Read direct parameter input (NGroup == 0).

        For each node, reads n_layers rows of subsidence parameters.
        First layer row includes node ID; subsequent layers have params only.
        """
        n_nodes = config.n_nodes
        n_layers = config.n_layers
        factors = config.conversion_factors

        for _ in range(n_nodes):
            node_params = SubsidenceNodeParams()

            for layer_idx in range(n_layers):
                line = self._next_data_line(f)
                parts = line.split()

                if layer_idx == 0:
                    # First layer includes node ID
                    node_params.node_id = int(float(parts[0]))
                    offset = 1
                else:
                    offset = 0

                if is_v50:
                    # v5.0: ElasticSC, InelasticSC, InterbedThick, InterbedThickMin,
                    #        PreCompactHead, Kvsub, NEQ
                    elastic = float(parts[offset]) * (factors[1] if len(factors) > 1 else 1.0)
                    inelastic = float(parts[offset + 1]) * (factors[2] if len(factors) > 2 else 1.0)
                    thick = float(parts[offset + 2]) * (factors[3] if len(factors) > 3 else 1.0)
                    thick_min = float(parts[offset + 3]) * (factors[4] if len(factors) > 4 else 1.0)
                    precompact = float(parts[offset + 4]) * (
                        factors[5] if len(factors) > 5 else 1.0
                    )
                    kv = float(parts[offset + 5]) * (factors[6] if len(factors) > 6 else 1.0)
                    neq = float(parts[offset + 6])

                    node_params.elastic_sc.append(elastic)
                    node_params.inelastic_sc.append(inelastic)
                    node_params.interbed_thick.append(thick)
                    node_params.interbed_thick_min.append(thick_min)
                    node_params.precompact_head.append(precompact)
                    node_params.kv_sub.append(kv)
                    node_params.n_eq.append(neq)
                else:
                    # v4.0: ElasticSC, InelasticSC, InterbedThick, InterbedThickMin,
                    #        PreCompactHead
                    elastic = float(parts[offset]) * (factors[1] if len(factors) > 1 else 1.0)
                    inelastic = float(parts[offset + 1]) * (factors[2] if len(factors) > 2 else 1.0)
                    thick = float(parts[offset + 2]) * (factors[3] if len(factors) > 3 else 1.0)
                    thick_min = float(parts[offset + 3]) * (factors[4] if len(factors) > 4 else 1.0)
                    precompact = float(parts[offset + 4]) * (
                        factors[5] if len(factors) > 5 else 1.0
                    )

                    node_params.elastic_sc.append(elastic)
                    node_params.inelastic_sc.append(inelastic)
                    node_params.interbed_thick.append(thick)
                    node_params.interbed_thick_min.append(thick_min)
                    node_params.precompact_head.append(precompact)

            config.node_params.append(node_params)

    def _read_parametric_params(
        self,
        f: TextIO,
        ngroup: int,
        factors: list[float],
    ) -> list[ParametricSubsidenceData]:
        """Read NGROUP parametric grid definitions for subsidence.

        Each parametric grid group contains:
        1. Node range string (e.g., "1-441")
        2. NDP (number of parametric nodes)
        3. NEP (number of parametric elements)
        4. NEP element definition lines (if NEP > 0)
        5. NDP node data lines with continuation rows per layer

        The 5 subsidence params per layer are:
        ElasticSC, InelasticSC, InterbedThick, InterbedThickMin, PreCompactHead.
        """
        # Conversion factors: [0]=FX, [1..5]=param factors
        fx = factors[0] if len(factors) > 0 else 1.0
        param_factors = [factors[i] if i < len(factors) else 1.0 for i in range(1, 6)]

        grids: list[ParametricSubsidenceData] = []

        for _ in range(ngroup):
            # Node range string
            node_range_str = _next_data_or_empty(f)
            if not node_range_str:
                break

            # NDP
            ndp_str = _next_data_or_empty(f)
            if not ndp_str:
                break
            try:
                ndp = int(ndp_str)
            except ValueError:
                break

            # NEP
            nep_str = _next_data_or_empty(f)
            if not nep_str:
                break
            try:
                nep = int(nep_str)
            except ValueError:
                break

            # Read NEP element definitions
            elements: list[tuple[int, ...]] = []
            if nep > 0:
                elem_count = 0
                for line in f:
                    self._line_num += 1
                    if _is_comment_line(line):
                        continue
                    value, _ = _strip_comment(line)
                    eparts = value.split()
                    if len(eparts) < 4:
                        break
                    try:
                        verts = [int(p) - 1 for p in eparts[1:]]
                        verts = [v for v in verts if v >= 0]
                        elements.append(tuple(verts))
                    except ValueError:
                        break
                    elem_count += 1
                    if elem_count >= nep:
                        break

            # Read NDP parametric node data lines
            # First line per node: NodeID X Y P1_L1 P2_L1 P3_L1 P4_L1 P5_L1 (8+ tokens)
            # Continuation lines (layers 2..NL): P1 P2 P3 P4 P5 (5 tokens)
            node_coords = np.zeros((ndp, 2), dtype=np.float64)
            all_raw_values: list[list[float]] = []
            node_count = 0

            for line in f:
                self._line_num += 1
                if _is_comment_line(line):
                    if node_count >= ndp:
                        break
                    continue
                value, _ = _strip_comment(line)
                nparts = value.split()
                if not nparts:
                    continue

                # Detect new node line vs continuation line
                is_new_node = False
                if node_count < ndp and len(nparts) >= 8:
                    try:
                        int(nparts[0])
                        float(nparts[1])
                        float(nparts[2])
                        is_new_node = True
                    except (ValueError, IndexError):
                        pass

                if is_new_node:
                    node_coords[node_count, 0] = float(nparts[1]) * fx
                    node_coords[node_count, 1] = float(nparts[2]) * fx
                    raw_vals = [float(v) for v in nparts[3:]]
                    all_raw_values.append(raw_vals)
                    node_count += 1
                elif len(nparts) == 5 and all_raw_values:
                    try:
                        cont_vals = [float(v) for v in nparts]
                        all_raw_values[-1].extend(cont_vals)
                    except ValueError:
                        break
                else:
                    break

            if not all_raw_values:
                continue

            # Determine n_layers from value count (5 params * n_layers)
            n_values = len(all_raw_values[0])
            n_layers = n_values // 5 if n_values >= 5 else 1

            # Build node_values array: shape (ndp, n_layers, 5)
            node_values = np.zeros((ndp, n_layers, 5), dtype=np.float64)
            for i, raw in enumerate(all_raw_values):
                for lay in range(n_layers):
                    for p in range(5):
                        idx = lay * 5 + p
                        if idx < len(raw):
                            node_values[i, lay, p] = raw[idx] * param_factors[p]

            grids.append(
                ParametricSubsidenceData(
                    node_range_str=node_range_str,
                    n_nodes=node_count,
                    n_elements=nep,
                    elements=elements,
                    node_coords=node_coords[:node_count],
                    node_values=node_values[:node_count],
                )
            )

        return grids

    def _read_ic_file(self, filepath: Path, config: SubsidenceConfig) -> None:
        """Read subsidence initial conditions file.

        Format:
            Line 1: Conversion factor
            Per node: ID, InterbedThick_L1..Ln, PreCompactHead_L1..Ln
        """
        n_nodes = config.n_nodes
        n_layers = config.n_layers
        self._line_num = 0

        config.ic_interbed_thick = np.zeros((n_nodes, n_layers))
        config.ic_precompact_head = np.zeros((n_nodes, n_layers))

        with open(filepath, encoding="utf-8") as f:
            # Conversion factor
            factor_str = _next_data_or_empty(f)
            config.ic_factor = float(factor_str) if factor_str else 1.0

            # Per node: ID + InterbedThick(NLayers) + PreCompactHead(NLayers)
            for i in range(n_nodes):
                line = self._next_data_line(f)
                parts = line.split()

                # Expected: ID + n_layers interbed thicknesses + n_layers precompact heads
                expected = 1 + 2 * n_layers
                if len(parts) < expected:
                    continue

                # node_id = int(float(parts[0]))  # 1-based
                for layer in range(n_layers):
                    config.ic_interbed_thick[i, layer] = float(parts[1 + layer]) * config.ic_factor
                    config.ic_precompact_head[i, layer] = (
                        float(parts[1 + n_layers + layer]) * config.ic_factor
                    )

            # v5.0: optional interbed heads after the thickness/head rows
            if config.version.startswith("5"):
                block = self._read_heads_block(f, n_nodes, n_layers)
                if block is not None:
                    config.ic_initial_heads_factor, config.ic_initial_heads = block

    def _read_version(self, f: TextIO) -> str:
        """Read the version header."""
        for line in f:
            self._line_num += 1
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                return stripped[1:].strip()
            if line[0] in COMMENT_CHARS:
                continue
            break
        return ""


def read_gw_subsidence(
    filepath: Path | str,
    base_dir: Path | None = None,
    n_nodes: int = 0,
    n_layers: int = 0,
) -> SubsidenceConfig:
    """Read IWFM GW subsidence parameter file.

    Args:
        filepath: Path to the subsidence file
        base_dir: Base directory for resolving relative paths
        n_nodes: Number of GW nodes
        n_layers: Number of aquifer layers

    Returns:
        SubsidenceConfig with all subsidence data
    """
    reader = SubsidenceReader()
    return reader.read(filepath, base_dir, n_nodes, n_layers)


def subsidence_config_from_nodes(
    nodes: Iterable[Any],
    *,
    version: str | None = None,
    interbed_dz: float | None = None,
    output_unit: str = "FEET",
    output_factor: float = 1.0,
    hydrograph_specs: Sequence[SubsidenceHydrographSpec] = (),
    hydrograph_output_file: str = "",
    initial_heads: NDArray[np.float64] | None = None,
    kv_time_unit: str = "",
) -> SubsidenceConfig:
    """Build a direct-input (non-parametric) :class:`SubsidenceConfig`.

    Parameters
    ----------
    nodes : iterable
        Per-node parameters with the attributes of
        :class:`~pyiwfm.components.groundwater.NodeSubsidence` (``node_id``,
        ``elastic_sc``, ``inelastic_sc``, ``interbed_thick``,
        ``interbed_thick_min``, ``precompact_head`` and, for v5.0,
        ``kv_sub`` and ``n_eq``), one value per layer. Storage
        coefficients are per unit interbed thickness (1/L).
    version : str, optional
        ``"4.0"`` or ``"5.0"``. Default: ``"5.0"`` when any node gives
        ``kv_sub`` (delay interbeds), else ``"4.0"``.
    interbed_dz : float, optional
        v5.0 preferred thickness of the interbed sub-layers. IWFM splits
        an interbed of thickness ``b`` into ``NN = round((b/dz + 1)/2)``
        (at least 2) sub-layers of ``b/(2 NN - 1)`` for each half. Default:
        the thickest interbed / 19, i.e. 10 sub-layers.
    output_unit, output_factor : str, float
        Unit label and factor for subsidence output.
    hydrograph_specs : sequence of SubsidenceHydrographSpec
        Cumulative subsidence hydrograph locations (``hydtyp=1``: ``x``
        holds the node ID).
    hydrograph_output_file : str
        Path of the hydrograph output file, as written in the input file
        (relative to the simulation working directory). Required when
        *hydrograph_specs* is given.
    initial_heads : ndarray, optional
        v5.0 initial interbed heads, shape ``(n_nodes, n_layers)``, row
        ``i`` for node ID ``i + 1``. Default: IWFM starts the interbeds at
        the initial groundwater heads (after specified-head boundary
        conditions are applied to them).
    kv_time_unit : str, optional
        v5.0 time unit of ``kv_sub`` (e.g. ``"1DAY"``), written as the
        TUNITKV line. Only the IWFM fork (2026.0.1848.rev, from commit
        918a192) reads it; DWR's IWFM stops at it. Default: none.

    Notes
    -----
    Without *kv_time_unit*, IWFM v5.0 uses the interbed vertical
    conductivity ``kv_sub`` as length per *simulation time step*: unlike
    the aquifer parameters it has no time unit and is not converted.
    """
    params = [
        SubsidenceNodeParams(
            node_id=int(n.node_id),
            elastic_sc=[float(v) for v in n.elastic_sc],
            inelastic_sc=[float(v) for v in n.inelastic_sc],
            interbed_thick=[float(v) for v in n.interbed_thick],
            interbed_thick_min=[float(v) for v in n.interbed_thick_min],
            precompact_head=[float(v) for v in n.precompact_head],
            kv_sub=[float(v) for v in getattr(n, "kv_sub", [])],
            n_eq=[float(v) for v in getattr(n, "n_eq", [])],
        )
        for n in nodes
    ]
    if version is None:
        version = "5.0" if any(p.kv_sub for p in params) else "4.0"
    is_v5 = version.startswith("5")
    n_layers = max((len(p.elastic_sc) for p in params), default=0)
    if is_v5:
        for p in params:
            if len(p.kv_sub) != len(p.elastic_sc):
                raise ValueError(f"node {p.node_id}: v5.0 needs kv_sub for every layer")
            if not p.n_eq:
                p.n_eq = [1.0] * len(p.elastic_sc)
        if interbed_dz is None:
            thickest = max((max(p.interbed_thick) for p in params if p.interbed_thick), default=0)
            interbed_dz = thickest / 19.0 if thickest > 0 else 1.0
    if initial_heads is not None:
        if not is_v5:
            raise ValueError("initial interbed heads need subsidence version 5.0")
        if np.shape(initial_heads) != (len(params), n_layers):
            raise ValueError(
                f"initial_heads must have shape ({len(params)}, {n_layers}), "
                f"got {np.shape(initial_heads)}"
            )
    kv_time_unit = kv_time_unit.strip().upper()
    if kv_time_unit:
        if not is_v5:
            raise ValueError("kv_time_unit needs subsidence version 5.0")
        if kv_time_unit not in IWFM_TIME_UNITS:
            raise ValueError(f"kv_time_unit {kv_time_unit!r} is not an IWFM time unit")
    if hydrograph_specs and not hydrograph_output_file:
        raise ValueError("hydrograph_output_file is required with hydrograph_specs")
    if "/" in hydrograph_output_file:
        raise ValueError("IWFM ends a value at '/': use '\\' in hydrograph_output_file")

    return SubsidenceConfig(
        version=version,
        output_factor=output_factor,
        output_unit=output_unit,
        interbed_dz=float(interbed_dz) if is_v5 and interbed_dz is not None else 0.0,
        n_parametric_grids=0,
        conversion_factors=[1.0] * (7 if is_v5 else 6),
        kv_time_unit=kv_time_unit,
        n_hydrograph_outputs=len(hydrograph_specs),
        _raw_hydrograph_output_file=hydrograph_output_file,
        hydrograph_specs=list(hydrograph_specs),
        node_params=params,
        n_nodes=len(params),
        n_layers=n_layers,
        initial_heads=None if initial_heads is None else np.asarray(initial_heads, dtype=float),
    )
