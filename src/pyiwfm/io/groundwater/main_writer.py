"""
IWFM-format Groundwater Main File Writer.

Writes the GW component main file from a GWMainFileConfig, preserving
all sections (sub-file paths, output paths, hydrograph locations, face flow
specs, aquifer parameters, Kh anomalies, and initial heads).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import numpy as np

from pyiwfm.io.ascii.writer import (
    ensure_parent_dir as _ensure_parent_dir,
)
from pyiwfm.io.ascii.writer import format_iwfm_path
from pyiwfm.io.ascii.writer import (
    write_comment as _write_comment,
)
from pyiwfm.io.ascii.writer import (
    write_value as _write_value,
)
from pyiwfm.io.groundwater.main_reader import GWMainFileConfig
from pyiwfm.io.groundwater.reader import FaceFlowSpec, KhAnomalyEntry

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from pyiwfm.components.groundwater import AquiferParameters


def _write_path(f: TextIO, base: Path, path: Path | None, description: str = "") -> None:
    """Write a file path line (or blank if None); see :func:`format_iwfm_path`."""
    _write_value(f, format_iwfm_path(path, base), description)


def _format_aquifer_params_block(params: AquiferParameters) -> str:
    """Format the aquifer-parameter rows as a single string.

    Output is byte-identical to the previous per-cell ``f.write`` loop:
    layer 0 rows carry the 1-based node ID, continuation rows are indented.
    Columns are IWFM's ``PKH PS PN PV PL``: Kh, Ss, Sy, aquitard Kv, aquifer Kv.
    Coalescing avoids ``n_nodes * n_layers`` write syscalls on large models.
    """
    n_nodes = params.n_nodes
    n_layers = params.n_layers
    zero = np.zeros((n_nodes, n_layers), dtype=np.float64)
    kh = params.kh if params.kh is not None else zero
    kv = params.kv if params.kv is not None else zero
    ss = params.specific_storage if params.specific_storage is not None else zero
    sy = params.specific_yield if params.specific_yield is not None else zero
    akv = params.aquitard_kv if params.aquitard_kv is not None else zero

    parts: list[str] = []
    append = parts.append
    for i in range(n_nodes):
        for layer in range(n_layers):
            if layer == 0:
                append(f"     {i + 1:>6d}  ")
            else:
                append("             ")
            append(
                f"{kh[i, layer]:>12.6g}  {ss[i, layer]:>12.6g}  "
                f"{sy[i, layer]:>12.6g}  {akv[i, layer]:>12.6g}  "
                f"{kv[i, layer]:>12.6g}\n"
            )
    return "".join(parts)


def _format_initial_heads_block(heads: NDArray[np.float64]) -> str:
    """Format initial-head rows as a single string. Byte-identical to the
    previous per-node ``f.write`` loop."""
    n_nodes, n_layers = heads.shape
    parts: list[str] = []
    for i in range(n_nodes):
        vals = "  ".join(f"{heads[i, j]:>12.4f}" for j in range(n_layers))
        parts.append(f"     {i + 1:>6d}  {vals}\n")
    return "".join(parts)


def return_flow_rows(config: Any) -> tuple[int, list[tuple[int, int, int]]]:
    """IFLAGRF and its destination rows (one per node when IFLAGRF = 1).

    IWFM reads a destination row for every node after IFLAGRF = 1; without
    them the flag is written as 0 so that the file stays readable.
    """
    flag = getattr(config, "return_flow_flag", 0)
    flag = flag if isinstance(flag, int) else 0
    destinations = getattr(config, "return_flow_destinations", None)
    destinations = list(destinations) if isinstance(destinations, list) else []
    if flag == 1 and not destinations:
        logger.warning(
            "GW return flow flag IFLAGRF = 1 but no destinations are given; writing IFLAGRF = 0"
        )
        return 0, []
    return flag, destinations if flag == 1 else []


def write_gw_main_file(
    config: GWMainFileConfig, filepath: Path | str, base_dir: Path | str | None = None
) -> Path:
    """Write an IWFM-format GW main file from config.

    Args:
        config: Parsed GW main file configuration
        filepath: Output file path
        base_dir: Directory IWFM resolves the file names against (the
            Simulation main file's directory); absolute POSIX paths are
            written relative to it. Defaults to the directory of *filepath*.

    Returns:
        Path to written file
    """
    filepath = Path(filepath)
    base = Path(base_dir) if base_dir is not None else filepath.parent
    _ensure_parent_dir(filepath)

    with open(filepath, "w", encoding="utf-8") as f:
        _write_comment(f, "IWFM Groundwater Component Main File")
        _write_comment(f, "Written by pyiwfm GWMainFileWriter")
        _write_comment(f, "")

        # Version header
        if config.version:
            f.write(f"#{config.version}\n")

        # Sub-file paths
        _write_path(f, base, config.bc_file, "BCFL - Boundary conditions file")
        _write_path(f, base, config.tile_drain_file, "TDFL - Tile drain file")
        _write_path(f, base, config.pumping_file, "PUMPFL - Pumping file")
        _write_path(f, base, config.subsidence_file, "SUBSFL - Subsidence file")
        _write_path(f, base, config.overwrite_file, "OVRWRTFL - Overwrite file")

        # Output conversion factors and units
        _write_value(f, config.head_output_factor, "FACTLTOU")
        _write_value(f, config.head_output_unit, "UNITLTOU")
        _write_value(f, config.volume_output_factor, "FACTVLOU")
        _write_value(f, config.volume_output_unit, "UNITVLOU")
        _write_value(f, config.velocity_output_factor, "FACTVROU")
        _write_value(f, config.velocity_output_unit, "UNITVROU")

        # Output files
        _write_path(f, base, config.velocity_output_file, "VELOUTFL")
        _write_path(f, base, config.vertical_flow_output_file, "VFLOWOUTFL")
        _write_path(f, base, config.head_all_output_file, "GWALLOUTFL")
        _write_path(f, base, config.head_tecplot_file, "HTPOUTFL")
        _write_path(f, base, config.velocity_tecplot_file, "VTPOUTFL")
        _write_path(f, base, config.budget_output_file, "GWBUDFL")
        _write_path(f, base, config.zbudget_output_file, "ZBUDFL")
        _write_path(f, base, config.final_heads_file, "FNGWFL")

        # Debug flag
        _write_value(f, config.debug_flag, "KDEB")

        # Hydrograph output section (coordinates are stored with FACTXY applied)
        factxy = config.coord_factor or 1.0
        _write_value(f, len(config.hydrograph_locations), "NOUTH")
        _write_value(f, config.coord_factor, "FACTXY")
        _write_path(f, base, config.hydrograph_output_file, "GWHYDOUTFL")

        for hid, loc in enumerate(config.hydrograph_locations, start=1):
            name = loc.name or ""
            if loc.node_id == 0:
                # HYDTYP 0: ID  0  IOUTHL  X  Y  NAME
                f.write(
                    f"     {hid:>6d}  0  {loc.layer:>3d}  "
                    f"{loc.x / factxy:>15.4f}  {loc.y / factxy:>15.4f}  {name}\n"
                )
            else:
                # HYDTYP 1: ID  1  IOUTHL  IOUTH  NAME
                f.write(f"     {hid:>6d}  1  {loc.layer:>3d}  {loc.node_id:>8d}  {name}\n")

        # Face flow output section
        _write_value(f, len(config.face_flow_specs), "NOUTF")
        _write_path(f, base, config.face_flow_output_file, "FCHYDOUTFL")
        for spec in config.face_flow_specs:
            if isinstance(spec, FaceFlowSpec):
                f.write(
                    f"     {spec.id}  {spec.layer}  {spec.node_a}  {spec.node_b}  {spec.name}\n"
                )
            else:
                f.write(f"     {spec}\n")

        # Aquifer parameters section (node values, conversions already applied)
        if config.aquifer_params is not None:
            _write_comment(f, "Aquifer Parameter Data")
            _write_value(f, 0, "NGROUP")
            f.write("     1.0  1.0  1.0  1.0  1.0  1.0  / FX FKH FS FN FV FL\n")
            _write_value(f, config.aq_time_unit_kh or "1DAY", "TUNITKH")
            _write_value(f, config.aq_time_unit_v or "1DAY", "TUNITV")
            _write_value(f, config.aq_time_unit_l or "1DAY", "TUNITL")
            # Coalesced into a single f.write to avoid n_nodes * n_layers
            # syscalls on large models (~120k for C2VSimFG).
            f.write(_format_aquifer_params_block(config.aquifer_params))

        # Kh anomalies: IC IEBK BK[1..NL]; values already include the source FACT
        # A comment line ends the per-node parameter block (as in IWFM files)
        _write_comment(f, "Kh Anomaly Data")
        _write_value(f, len(config.kh_anomalies), "NEBK")
        _write_value(f, 1.0, "FACT")
        _write_value(f, config.kh_anomaly_time_unit or "1DAY", "TUNITH")
        for ic, anomaly in enumerate(config.kh_anomalies, start=1):
            if isinstance(anomaly, KhAnomalyEntry):
                bk = "  ".join(f"{v:.8g}" for v in anomaly.kh_per_layer)
                f.write(f"     {ic}  {anomaly.element_id}  {bk}\n")
            else:
                f.write(f"     {anomaly}\n")

        # Return flows (IFLAGRF, then a destination row per node when 1)
        flag, destinations = return_flow_rows(config)
        _write_comment(f, "GW Return Flows")
        _write_value(f, flag, "IFLAGRF")
        for node_id, dest_type, dest_id in destinations:
            f.write(f"     {node_id:>6d}  {dest_type:>3d}  {dest_id:>7d}\n")

        # Initial heads
        if config.initial_heads is not None:
            _write_comment(f, "Initial Groundwater Heads")
            _write_value(f, 1.0, "FACTHP")
            f.write(_format_initial_heads_block(config.initial_heads))

    return filepath
