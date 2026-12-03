"""
IWFM-format Pumping Writer.

Writes the 3-tier pumping file system from a PumpingConfig:
- Main pumping file (dispatcher)
- Well specification file
- Element pumping specification file
"""

from __future__ import annotations

from pathlib import Path

from pyiwfm.io.ascii.writer import format_iwfm_path as _iwfm_name
from pyiwfm.io.ascii.writer import open_iwfm_file as _open_iwfm_file
from pyiwfm.io.ascii.writer import write_element_group as _write_element_group
from pyiwfm.io.ascii.writer import write_value as _write_value
from pyiwfm.io.groundwater.pumping import PumpingConfig


def write_pumping_main(
    config: PumpingConfig, filepath: Path | str, base_dir: Path | str | None = None
) -> Path:
    """Write the pumping main file (dispatcher).

    Args:
        config: Pumping configuration
        filepath: Output file path
        base_dir: Directory the file names are written relative to: the
            directory IWFM resolves them against (the Simulation main
            file's directory). Defaults to the directory of *filepath*,
            matching :class:`PumpingReader`'s default.

    Returns:
        Path to written file
    """
    filepath = Path(filepath)
    base = Path(base_dir) if base_dir is not None else filepath.parent
    with _open_iwfm_file(filepath, "IWFM Pumping Main File") as f:
        if config.version:
            f.write(f"#{config.version}\n")

        _write_value(f, _iwfm_name(config.well_file, base), "Well specification file")
        _write_value(f, _iwfm_name(config.elem_pump_file, base), "Element pumping file")
        _write_value(f, _iwfm_name(config.ts_data_file, base), "Time series data file")
        _write_value(f, _iwfm_name(config.output_file, base), "Output file")
        if config.pump_dist_option is not None:
            _write_value(f, config.pump_dist_option, "PUMPDIST")
            _write_value(f, _iwfm_name(config.pump_dist_file, base), "PUMPDISTFL")
    return filepath


def write_well_spec_file(config: PumpingConfig, filepath: Path | str) -> Path:
    """Write the well specification file.

    Args:
        config: Pumping configuration with well specs
        filepath: Output file path

    Returns:
        Path to written file
    """
    filepath = Path(filepath)
    with _open_iwfm_file(filepath, "IWFM Well Specification File") as f:
        _write_value(f, len(config.well_specs), "NWELL")
        _write_value(f, config.factor_xy, "FACTXY")
        _write_value(f, config.factor_radius, "FACTR")
        _write_value(f, config.factor_length, "FACTLT")

        # Well structural data (raw values — divide by factor to recover file values)
        for ws in config.well_specs:
            x = ws.x / config.factor_xy if config.factor_xy else ws.x
            y = ws.y / config.factor_xy if config.factor_xy else ws.y
            # Radius was stored as diameter/2 * factor, write back as diameter
            diameter = (
                ws.radius * 2.0 / config.factor_radius if config.factor_radius else ws.radius * 2.0
            )
            pt = ws.perf_top / config.factor_length if config.factor_length else ws.perf_top
            pb = ws.perf_bottom / config.factor_length if config.factor_length else ws.perf_bottom
            name_part = f"  / {ws.name}" if ws.name else ""
            f.write(
                f"     {ws.id:>6d}  {x:>16.8g}  {y:>16.8g}  "
                f"{diameter:>12.8g}  {pt:>14.8g}  {pb:>14.8g}{name_part}\n"
            )

        # Pumping specifications
        for wps in config.well_pumping_specs:
            f.write(
                f"     {wps.well_id:>6d}  {wps.pump_column:>4d}  "
                f"{wps.pump_fraction:>12.8g}  {wps.dist_method:>3d}  "
                f"{wps.dest_type:>3d}  {wps.dest_id:>6d}  "
                f"{wps.irig_frac_column:>4d}  {wps.adjust_column:>4d}  "
                f"{wps.pump_max_column:>4d}  {wps.pump_max_fraction:>12.8g}\n"
            )

        # Element groups
        _write_value(f, len(config.well_groups), "NGROUPS")
        for grp in config.well_groups:
            _write_element_group(f, grp.id, grp.elements)
    return filepath


def write_elem_pump_file(config: PumpingConfig, filepath: Path | str, n_layers: int = 1) -> Path:
    """Write the element pumping specification file.

    Args:
        config: Pumping configuration with element pump specs
        filepath: Output file path
        n_layers: Number of aquifer layers

    Returns:
        Path to written file
    """
    filepath = Path(filepath)
    with _open_iwfm_file(filepath, "IWFM Element Pumping Specification File") as f:
        _write_value(f, len(config.elem_pumping_specs), "NSINK")

        for eps in config.elem_pumping_specs:
            layer_str = "  ".join(f"{lf:>12.8g}" for lf in eps.layer_factors)
            f.write(
                f"     {eps.element_id:>6d}  {eps.pump_column:>4d}  "
                f"{eps.pump_fraction:>12.8g}  {eps.dist_method:>3d}  "
                f"{layer_str}  "
                f"{eps.dest_type:>3d}  {eps.dest_id:>6d}  "
                f"{eps.irig_frac_column:>4d}  {eps.adjust_column:>4d}  "
                f"{eps.pump_max_column:>4d}  {eps.pump_max_fraction:>12.8g}\n"
            )

        # Element groups
        _write_value(f, len(config.elem_groups), "NGROUPS")
        for grp in config.elem_groups:
            _write_element_group(f, grp.id, grp.elements)
    return filepath
