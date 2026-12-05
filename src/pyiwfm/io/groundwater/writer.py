"""
Groundwater Component Writer for IWFM models.

This module provides the main writer for IWFM groundwater component files,
orchestrating the writing of all groundwater-related input files including:
- Main groundwater control file (GW_MAIN.dat)
- Boundary conditions (BC_MAIN.dat, SpecHeadBC.dat, SpecFlowBC.dat)
- Pumping files (Pump_MAIN.dat, ElemPump.dat, WellSpec.dat, TSPumping.dat)
- Tile drains (TileDrain.dat)
- Subsidence parameters (Subsidence.dat)
- Aquifer parameters (included in GW_MAIN.dat or separate file)
- Hydrograph specifications
- Face flow output
- Kh anomaly section
- GW return flows
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from numpy.typing import NDArray

from pyiwfm.io.writer_base import TemplateWriter
from pyiwfm.io.writer_config_base import BaseComponentWriterConfig
from pyiwfm.templates.engine import TemplateEngine

if TYPE_CHECKING:
    import numpy as np

    from pyiwfm.components.groundwater import AppGW, ElementPumping, Well
    from pyiwfm.core.model import IWFMModel

logger = logging.getLogger(__name__)


def _bc_node_values(bc: Any) -> list[tuple[int, float]]:
    """(node, value) for each node of a boundary condition; one value may
    apply to all nodes."""
    values = list(bc.values) or [0.0]
    if len(values) == 1:
        values = values * len(bc.nodes)
    return list(zip(bc.nodes, values, strict=False))


def pumping_records(
    gw: AppGW, metadata: dict[str, Any]
) -> tuple[list[datetime], NDArray[np.float64]]:
    """Times and per-record volumes of the pumping data file of a model
    built in Python (constant rates).

    Each column's value is the sum of the ``pump_rate`` (volume per day;
    positive pumps, negative recharges) of the wells and element pumping
    on that column; IWFM shares it out with their FRACSK / IOPTSK. IWFM
    reads pumping as negative and recharge as positive values, as the volume
    per data interval (``AdjustRateTypeData``), so rates are written with
    the opposite sign and multiplied by the interval: one record per
    simulation time step from the metadata's start to end date.

    Returns
    -------
    times, volumes
        ``volumes`` has shape (n_times, n_columns).
    """
    import numpy as np

    from pyiwfm.io.streams.writer import _period_days, _simulation_step

    sinks: list[Well | ElementPumping] = [*gw.wells.values(), *gw.element_pumping]
    n_cols = max((s.pump_column for s in sinks), default=0)
    if n_cols <= 0:
        raise ValueError("wells and element pumping need pump_column >= 1 for a pumping file")
    totals = np.zeros(n_cols)
    for sink in sinks:
        if sink.pump_column > 0:
            totals[sink.pump_column - 1] += sink.pump_rate
    try:
        start = datetime.fromisoformat(str(metadata["start_date"]))
        end = datetime.fromisoformat(str(metadata["end_date"]))
        step = _simulation_step(metadata["time_step_length"], metadata["time_step_unit"])
    except KeyError as exc:
        raise ValueError(f"pumping needs the model's {exc.args[0]} in metadata") from None
    times: list[datetime] = []
    t = start + step
    while t <= end:
        times.append(t)
        t = t + step
    if len(times) < 2:  # the interval is taken from the first two records
        times.append(times[-1] + step if times else start + step)
    days = _period_days(times)
    return times, -np.outer(days, totals)


@dataclass
class GWWriterConfig(BaseComponentWriterConfig):
    """
    Configuration for groundwater component file writing.

    Attributes
    ----------
    output_dir : Path
        Base output directory for groundwater files
    gw_subdir : str
        Subdirectory name for groundwater files (default: "GW")
    version : str
        IWFM groundwater component version
    """

    gw_subdir: str = "GW"

    def _get_subdir(self) -> str:
        return self.gw_subdir

    def _get_main_file(self) -> str:
        return self.main_file

    # File names
    main_file: str = "GW_MAIN.dat"
    bc_main_file: str = "BC_MAIN.dat"
    pump_main_file: str = "Pump_MAIN.dat"
    tile_drain_file: str = "TileDrain.dat"
    subsidence_file: str = "Subsidence.dat"
    elem_pump_file: str = "ElemPump.dat"
    well_spec_file: str = "WellSpec.dat"
    ts_pumping_file: str = "TSPumping.dat"
    spec_head_bc_file: str = "SpecHeadBC.dat"
    spec_flow_bc_file: str = "SpecFlowBC.dat"
    gen_head_bc_file: str = "GenHeadBC.dat"
    constrained_gh_bc_file: str = "ConstrainedGHBC.dat"
    bound_tsd_file: str = "BoundTSD.dat"

    # Output files (optional)
    gw_budget_file: str = "..\\Results\\GW.hdf"
    gw_zbudget_file: str = "..\\Results\\GW_ZBud.hdf"
    gw_head_file: str = "..\\Results\\GWHeadAll.out"
    gw_hyd_file: str = "..\\Results\\GWHyd.out"
    gw_velocity_file: str = "..\\Results\\GWVelocities.out"
    vertical_flow_file: str = "..\\Results\\VerticalFlow.out"
    final_heads_file: str = "..\\Results\\FinalGWHeads.out"
    tecplot_head_file: str = "..\\Results\\TecPlotGW.out"
    pump_output_file: str = "..\\Results\\Pumping.out"
    pump_dist_option: int | None = None  # PUMPDIST (IWFM fork); None = omit
    pump_dist_file: str = ""  # PUMPDISTFL
    face_flow_file: str = "..\\Results\\FaceFlows.out"
    td_output_file: str = "..\\Results\\TileDrainHyd.out"
    bc_output_file: str = "..\\Results\\BCOutput.out"

    # Unit conversions
    length_factor: float = 1.0
    length_unit: str = "ft."
    volume_factor: float = 2.29568e-5  # cu.ft. -> ac.ft.
    volume_unit: str = "ac.ft."
    velocity_factor: float = 1.0
    velocity_unit: str = "fpd"
    # Time unit of Kh, aquitard Kv and Kv (TUNITKH/TUNITV/TUNITL) for
    # models built in Python; IWFM needs a count, e.g. "1DAY"
    aq_time_unit: str = "1DAY"

    @property
    def gw_dir(self) -> Path:
        """Get the groundwater subdirectory path."""
        return self.component_dir

    @property
    def bc_main_path(self) -> Path:
        """Get the boundary conditions main file path."""
        return self.gw_dir / self.bc_main_file

    @property
    def pump_main_path(self) -> Path:
        """Get the pumping main file path."""
        return self.gw_dir / self.pump_main_file


class GWComponentWriter(TemplateWriter):
    """
    Writer for IWFM Groundwater Component files.

    Writes all groundwater-related input files for IWFM simulation.

    Example
    -------
    >>> from pyiwfm.io.groundwater.writer import GWComponentWriter, GWWriterConfig
    >>> config = GWWriterConfig(output_dir=Path("model/Simulation"))
    >>> writer = GWComponentWriter(model, config)
    >>> files = writer.write_all()
    """

    def __init__(
        self,
        model: IWFMModel,
        config: GWWriterConfig,
        template_engine: TemplateEngine | None = None,
    ) -> None:
        """
        Initialize the groundwater component writer.

        Parameters
        ----------
        model : IWFMModel
            Model to write
        config : GWWriterConfig
            Output file configuration
        template_engine : TemplateEngine, optional
            Custom template engine
        """
        super().__init__(config.output_dir, template_engine)
        self.model = model
        self.config = config

    @property
    def format(self) -> str:
        return "iwfm_groundwater"

    def write(self, data: Any = None) -> None:
        """Write all groundwater files."""
        self.write_all()

    def write_all(self, write_defaults: bool = True) -> dict[str, Path]:
        """
        Write all groundwater component files.

        Parameters
        ----------
        write_defaults : bool
            If True, write default files even when no groundwater component
            is loaded (useful for generating simulation skeleton)

        Returns
        -------
        dict[str, Path]
            Mapping of file type to output path
        """
        logger.info(f"Writing groundwater files to {self.config.gw_dir}")

        # Ensure output directory exists
        self.config.gw_dir.mkdir(parents=True, exist_ok=True)

        results: dict[str, Path] = {}

        # Get groundwater component
        gw = self.model.groundwater

        # Write component files if data exists
        if gw is not None:
            if gw.boundary_conditions:
                results["bc_main"] = self.write_bc_main()
                spec_head = [bc for bc in gw.boundary_conditions if bc.bc_type == "specified_head"]
                spec_flow = [bc for bc in gw.boundary_conditions if bc.bc_type == "specified_flow"]
                if spec_head:
                    results["spec_head_bc"] = self.write_spec_head_bc()
                if spec_flow:
                    results["spec_flow_bc"] = self.write_spec_flow_bc()
                if any(bc.bc_type == "general_head" for bc in gw.boundary_conditions):
                    results["gen_head_bc"] = self.write_gen_head_bc()
                if any(bc.bc_type == "constrained_general_head" for bc in gw.boundary_conditions):
                    results["constrained_gh_bc"] = self.write_constrained_gh_bc()
                ts_path = self.write_bc_ts_data()
                if ts_path:
                    results["bc_ts_data"] = ts_path

            if gw.wells or gw.element_pumping:
                results["pump_main"] = self.write_pump_main()
                if gw.wells:
                    results["well_specs"] = self.write_well_specs()
                if gw.element_pumping:
                    results["elem_pump_specs"] = self.write_elem_pump_specs()
                # A model built in Python has no pumping data file to copy
                if not (getattr(self.model, "source_files", None) or {}).get("gw_pumping_ts"):
                    try:
                        results["ts_pumping"] = self.write_pumping_ts_from_model()
                    except (ValueError, AttributeError) as exc:
                        logger.warning("Pumping data file not written: %s", exc)

            if gw.tile_drains:
                results["tile_drains"] = self.write_tile_drains()

            if _has_subsidence(gw):
                results["subsidence"] = self.write_subsidence()

        # Always write main file (contains aquifer params and initial heads)
        if write_defaults or gw is not None:
            results["main"] = self.write_main()

        logger.info(f"Wrote {len(results)} groundwater files")
        return results

    def write_main(self) -> Path:
        """
        Write the main groundwater control file.

        Returns
        -------
        Path
            Path to written file
        """
        output_path = self.config.main_path
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        strat = self.model.stratigraphy
        assert strat is not None, "Stratigraphy must be loaded to write GW main file"
        n_layers = strat.n_layers
        n_nodes = self.model.n_nodes

        # Use roundtrip path when gw_main_config is available (from reader)
        from pyiwfm.io.groundwater.main_reader import GWMainFileConfig

        gw_main_cfg = getattr(gw, "gw_main_config", None) if gw else None
        if not isinstance(gw_main_cfg, GWMainFileConfig):
            # A model built in Python: the same layout with default settings
            gw_main_cfg = self._default_gw_main_config(gw, n_layers, n_nodes)
        content = self._render_gw_main_roundtrip(gw_main_cfg, gw, n_layers, n_nodes)

        output_path.write_text(content)
        logger.info(f"Wrote GW main file: {output_path}")
        return output_path

    def _render_gw_main_roundtrip(
        self,
        cfg: Any,
        gw: AppGW | None,
        n_layers: int,
        n_nodes: int,
    ) -> str:
        """Render GW_MAIN.dat from stored GWMainFileConfig for roundtrip fidelity.

        Generates all data lines to match the original file format exactly.
        Comment lines are decorative and don't affect data comparison.
        """
        subdir = self.config.gw_subdir
        prefix = (subdir.replace("/", "\\") + "\\") if subdir else ""
        raw = cfg.raw_paths

        # Helper to pad a value line
        def _val(v: str, desc: str = "") -> str:
            v_str = str(v) if v else ""
            if desc:
                return f"          {v_str:<40} / {desc}"
            return f"          {v_str}"

        bar = "C" + "*" * 79
        lines: list[str] = [
            bar,
            "C",
            "C                  INTEGRATED WATER FLOW MODEL (IWFM)",
            "C                GROUNDWATER COMPONENT MAIN DATA FILE",
            "C                        Generated by pyiwfm",
            "C",
            bar,
        ]

        # Version header
        lines.append(f"#{cfg.version}")

        # Sub-file paths
        has_bc = bool(gw is not None and gw.boundary_conditions)
        has_pumping = bool(gw is not None and (gw.wells or gw.element_pumping))
        has_td = bool(gw is not None and gw.tile_drains)
        has_subs = cfg.subsidence_file is not None

        bc_ref = f"{prefix}{self.config.bc_main_file}" if has_bc else ""
        td_ref = f"{prefix}{self.config.tile_drain_file}" if has_td else ""
        pump_ref = f"{prefix}{self.config.pump_main_file}" if has_pumping else ""
        subs_ref = f"{prefix}{self.config.subsidence_file}" if has_subs else ""

        lines.append(_val(bc_ref, "BCFL"))
        lines.append(_val(td_ref, "TDFL"))
        lines.append(_val(pump_ref, "PUMPFL"))
        lines.append(_val(subs_ref, "SUBSFL"))
        lines.append(_val("", "OVRWRTFL"))

        # Conversion factors and units
        lines.append(_val(str(cfg.head_output_factor), "FACTLTOU"))
        lines.append(_val(cfg.head_output_unit, "UNITLTOU"))
        lines.append(_val(str(cfg.volume_output_factor), "FACTVLOU"))
        lines.append(_val(cfg.volume_output_unit, "UNITVLOU"))
        lines.append(_val(str(cfg.velocity_output_factor), "FACTVROU"))
        lines.append(_val(cfg.velocity_output_unit, "UNITVROU"))

        # Output file paths (use raw paths from reader for roundtrip fidelity)
        lines.append(_val(raw.get("velocity", ""), "VELOUTFL"))
        lines.append(_val(raw.get("vflow", ""), "VFLOWOUTFL"))
        lines.append(_val(raw.get("headall", ""), "GWALLOUTFL"))
        lines.append(_val(raw.get("tecplot", ""), "HTPOUTFL"))
        lines.append(_val(raw.get("vtk", ""), "VTPOUTFL"))
        lines.append(_val(raw.get("budget", ""), "GWBUDFL"))
        lines.append(_val(raw.get("zbudget", ""), "ZBUDFL"))
        lines.append(_val(raw.get("final_heads", ""), "FNGWFL"))

        # ITECPLOTFLAG
        lines.append(_val(str(cfg.tecplot_print_flag), "ITECPLOTFLAG"))

        # Debug flag
        lines.append(f"    {cfg.debug_flag}                           / KDEB")

        # ── Hydrograph output ──────────────────────────────
        # The live list (so add/remove_observation_well() persist) when it is
        # populated or groundwater was edited; otherwise the file's list.
        live_locs = getattr(gw, "hydrograph_locations", None) if gw is not None else None
        edited = "groundwater" in getattr(self.model, "_dirty", set())
        if isinstance(live_locs, list) and (bool(live_locs) or edited):
            hyd_locs = list(live_locs)
        else:
            hyd_locs = cfg.hydrograph_locations
        lines.append(f"    {len(hyd_locs)}                          / NOUTH")
        lines.append(f"    {cfg.coord_factor}                      / FACTXY")
        lines.append(_val(raw.get("hydout", ""), "GWHYDOUTFL"))

        # Write hydrograph location data with correct HYDTYP format
        for i, loc in enumerate(hyd_locs):
            hid = i + 1
            # Infer HYDTYP: 0=x-y coords (node_id==0), 1=node number
            if loc.node_id == 0:
                # HYDTYP=0: ID  0  IOUTHL  X  Y  NAME
                # Divide x,y by coord_factor to recover original raw values
                x_raw = loc.x / cfg.coord_factor if cfg.coord_factor else loc.x
                y_raw = loc.y / cfg.coord_factor if cfg.coord_factor else loc.y
                lines.append(
                    f"     {hid:<5} 0  {loc.layer:>8}"
                    f"     {x_raw:>12.1f}  {y_raw:>12.1f}"
                    f"              {loc.name}"
                )
            else:
                # HYDTYP=1: ID  1  IOUTHL  [blanks]  IOUTH  NAME
                lines.append(
                    f"     {hid:<5} 1  {loc.layer:>8}"
                    f"                                  {loc.node_id:<8} {loc.name}"
                )

        # ── Face flow output ──────────────────────────────
        ff_specs = cfg.face_flow_specs
        lines.append(f"    {len(ff_specs)}                           / NOUTF")
        lines.append(_val(raw.get("faceflow", ""), "FCHYDOUTFL"))

        for ff in ff_specs:
            lines.append(
                f"    {ff.id:<5}  {ff.layer:>4}  {ff.node_a:>9}  {ff.node_b:>9}      {ff.name}"
            )

        # ── Aquifer parameters ────────────────────────────
        lines += [bar, "C                       Aquifer Parameter Data", bar]
        # Replay the source's parametric grid only while the parameters are
        # unchanged; after set_aquifer_parameter*() write the node values.
        # Node values are stored with FKH/FS/... already applied, so the
        # per-node form is written with unit conversion factors.
        params_changed = "aquifer_params" in getattr(self.model, "_dirty", set())
        use_parametric = (
            cfg.n_param_groups > 0 and bool(cfg.parametric_grids) and not params_changed
        )
        ngroup = cfg.n_param_groups if use_parametric else 0
        lines.append(f"         {ngroup}                      / NGROUP")

        # Conversion factors (single line with 6 values: FX FKH FS FN FV FL)
        if use_parametric:
            lines.append(f"  {cfg.aq_factors_line}")
        else:
            lines.append("  1.0      1.0      1.0      1.0      1.0      1.0")

        # Time units
        lines.append(f"    {cfg.aq_time_unit_kh:<24}/ TUNITKH")
        lines.append(f"    {cfg.aq_time_unit_v:<24}/ TUNITV")
        lines.append(f"    {cfg.aq_time_unit_l:<24}/ TUNITL")

        if use_parametric:
            # Parametric grid format: replay raw data
            for grid in cfg.parametric_grids:
                lines.append(f"   {grid.node_range_str}")
                # IWFM's ReadCharacterUntilComment reads data lines until
                # it hits a comment line (C/c/*). Without this separator,
                # the NDP/NEP lines would be parsed as node range data.
                lines.append("C")
                lines.append(f"     {grid.n_nodes}                          / NDP")
                lines.append(f"     {grid.n_elements}                          / NEP")

                # Element definitions (if NEP > 0)
                for elem in grid.elements:
                    parts = "  ".join(str(v + 1) for v in elem)
                    lines.append(f"     {parts}")

                # Parametric node data (raw lines for roundtrip fidelity)
                for raw_line in grid.raw_node_lines:
                    lines.append(f"    {raw_line}")
        else:
            # Per-node format: NGROUP=0
            if gw and gw.aquifer_params:
                params = gw.aquifer_params
                for node_idx in range(n_nodes):
                    node_id = node_idx + 1
                    for layer in range(n_layers):
                        kh = params.kh[node_idx, layer] if params.kh is not None else 1.0
                        ss = (
                            params.specific_storage[node_idx, layer]
                            if params.specific_storage is not None
                            else 1e-6
                        )
                        sy = (
                            params.specific_yield[node_idx, layer]
                            if params.specific_yield is not None
                            else 0.1
                        )
                        akv = (
                            params.aquitard_kv[node_idx, layer]
                            if params.aquitard_kv is not None
                            else 0.1
                        )
                        kv = params.kv[node_idx, layer] if params.kv is not None else 0.1
                        # IWFM per-node layout: 'ID PKH PS PN PV PL' for
                        # layer 1, then 'PKH PS PN PV PL' per further layer
                        prefix = f"    {node_id:<5}" if layer == 0 else "         "
                        lines.append(
                            f"{prefix}  {kh:14.8g}  {ss:14.8g}  {sy:14.8g}  {akv:14.8g}  {kv:14.8g}"
                        )
            else:
                # No parameters set: IWFM still needs a row per node and layer
                # (Kh 1, Ss 1e-6, Sy 0.1, aquitard Kv 0.1, Kv 0.1)
                for node_idx in range(n_nodes):
                    for layer in range(n_layers):
                        prefix = f"    {node_idx + 1:<5}" if layer == 0 else "         "
                        lines.append(
                            f"{prefix}  {1.0:14.8g}  {1e-6:14.8g}  {0.1:14.8g}"
                            f"  {0.1:14.8g}  {0.1:14.8g}"
                        )

        # ── Kh anomaly ────────────────────────────────────
        lines += [bar, "C                       Kh Anomaly Data", bar]
        n_kh = len(cfg.kh_anomalies)
        lines.append(f"     {n_kh}                          / NEBK")
        # The stored values already include the source's FACT
        lines.append("     1.0                        / FACT")
        lines.append(f"     {cfg.kh_anomaly_time_unit or '1DAY':<24}/ TUNITH")

        # IWFM rows: IC IEBK BK[1] ... BK[NL]
        for ic, entry in enumerate(cfg.kh_anomalies, start=1):
            bk_str = "  ".join(f"{v:.8g}" for v in entry.kh_per_layer)
            lines.append(f"     {ic}  {entry.element_id}  {bk_str}")

        # ── Return flows ──────────────────────────────────
        lines += [bar, "C                       GW Return Flows", bar]
        from pyiwfm.io.groundwater.main_writer import return_flow_rows

        flag, destinations = return_flow_rows(cfg)
        lines.append(f"    {flag}                           / IFLAGRF")
        for node_id, dest_type, dest_id in destinations:
            lines.append(f"    {node_id:<7}  {dest_type:>3}  {dest_id:>7}")

        # ── Initial heads ─────────────────────────────────
        lines += [bar, "C                       Initial Groundwater Heads", bar]
        lines.append("    1.0                         / FACTHP")

        if gw and gw.heads is not None:
            for node_idx in range(n_nodes):
                node_id = node_idx + 1
                line_str = f"    {node_id:<5}"
                for layer in range(n_layers):
                    head = gw.heads[node_idx, layer]
                    line_str += f"  {head:12.4f}"
                lines.append(line_str)
        elif cfg.initial_heads is not None:
            heads = cfg.initial_heads
            for node_idx in range(heads.shape[0]):
                node_id = node_idx + 1
                line_str = f"    {node_id:<5}"
                for layer in range(heads.shape[1]):
                    line_str += f"  {heads[node_idx, layer]:12.4f}"
                lines.append(line_str)

        return "\n".join(lines) + "\n"

    def _default_gw_main_config(self, gw: AppGW | None, n_layers: int, n_nodes: int) -> Any:
        """GW main settings for a model that was not read from IWFM files."""
        from pyiwfm.io.groundwater.main_reader import GWMainFileConfig

        c = self.config
        cfg = GWMainFileConfig(
            version=c.version,
            head_output_factor=c.length_factor,
            head_output_unit=c.length_unit,
            volume_output_factor=c.volume_factor,
            volume_output_unit=c.volume_unit,
            velocity_output_factor=c.velocity_factor,
            velocity_output_unit=c.velocity_unit,
            debug_flag=0,
            coord_factor=1.0,
            aq_time_unit_kh=c.aq_time_unit,
            aq_time_unit_v=c.aq_time_unit,
            aq_time_unit_l=c.aq_time_unit,
            kh_anomaly_time_unit=c.aq_time_unit,
        )
        cfg.subsidence_file = Path(c.subsidence_file) if _has_subsidence(gw) else None
        cfg.raw_paths.update(
            {
                "velocity": c.gw_velocity_file,
                "vflow": c.vertical_flow_file if n_layers > 1 else "",
                "headall": c.gw_head_file,
                "tecplot": c.tecplot_head_file,
                "budget": c.gw_budget_file,
                "zbudget": c.gw_zbudget_file,
                "final_heads": c.final_heads_file,
                "hydout": c.gw_hyd_file,
                "faceflow": "",
            }
        )
        if gw is None or gw.heads is None:
            strat = self.model.stratigraphy
            assert strat is not None, "Stratigraphy must be loaded to write initial heads"
            # Mid-layer heads when the model has none
            cfg.initial_heads = (strat.top_elev + strat.bottom_elev) / 2.0
        return cfg

    def write_bc_main(self) -> Path:
        """
        Write the boundary conditions main file.

        Returns
        -------
        Path
            Path to written file
        """
        output_path = self.config.bc_main_path
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        bcs = gw.boundary_conditions if gw else []

        # Group BCs by type
        spec_head = [bc for bc in bcs if bc.bc_type == "specified_head"]
        spec_flow = [bc for bc in bcs if bc.bc_type == "specified_flow"]
        gen_head = [bc for bc in bcs if bc.bc_type == "general_head"]
        cgh = [bc for bc in bcs if bc.bc_type == "constrained_general_head"]

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subdir = self.config.gw_subdir
        prefix = (subdir.replace("/", "\\") + "\\") if subdir else ""

        # Get NOUTB data from model's GW component
        n_bc_output_nodes = getattr(gw, "n_bc_output_nodes", 0) if gw else 0
        bc_output_specs = getattr(gw, "bc_output_specs", []) if gw else []
        # Use raw (unresolved) path from original file for roundtrip fidelity
        bc_output_file_val = getattr(gw, "bc_output_file_raw", "") if gw else ""
        if not bc_output_file_val and n_bc_output_nodes > 0:
            bc_output_file_val = self.config.bc_output_file

        context = {
            "generation_time": generation_time,
            # The IWFM BC main file reads 5 file paths first, then NOUTB.
            # File order: SpecFlow, SpecHead, GenHead, ConstrainedGH, TS data.
            "spec_flow_bc_file": f"{prefix}{self.config.spec_flow_bc_file}" if spec_flow else "",
            "spec_head_bc_file": f"{prefix}{self.config.spec_head_bc_file}" if spec_head else "",
            "gen_head_bc_file": f"{prefix}{self.config.gen_head_bc_file}" if gen_head else "",
            "constrained_gh_bc_file": (
                f"{prefix}{self.config.constrained_gh_bc_file}" if cgh else ""
            ),
            "ts_data_file": f"{prefix}{self.config.bound_tsd_file}"
            if self._has_bc_ts_data(bcs)
            else "",
            "n_bc_output_nodes": n_bc_output_nodes,
            "bc_output_file": bc_output_file_val,
            "bc_output_nodes": bc_output_specs,
        }

        content = self._engine.render_template("groundwater/bc_main.j2", **context)

        output_path.write_text(content)
        logger.info(f"Wrote BC main file: {output_path}")
        return output_path

    def write_pump_main(self) -> Path:
        """
        Write the pumping main file.

        Returns
        -------
        Path
            Path to written file
        """
        output_path = self.config.pump_main_path
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        has_wells = gw is not None and gw.wells
        has_elem_pump = gw is not None and gw.element_pumping

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        subdir = self.config.gw_subdir
        prefix = (subdir.replace("/", "\\") + "\\") if subdir else ""

        context = {
            "generation_time": generation_time,
            "well_spec_file": f"{prefix}{self.config.well_spec_file}" if has_wells else "",
            "elem_pump_file": f"{prefix}{self.config.elem_pump_file}" if has_elem_pump else "",
            "ts_pumping_file": f"{prefix}{self.config.ts_pumping_file}",
            "pump_output_file": self.config.pump_output_file,
            "pump_dist_option": self.config.pump_dist_option,
            "pump_dist_file": self.config.pump_dist_file,
        }

        content = self._engine.render_template("groundwater/pump_main.j2", **context)

        output_path.write_text(content)
        logger.info(f"Wrote pump main file: {output_path}")
        return output_path

    def write_tile_drains(self) -> Path:
        """
        Write the tile drains file.

        Returns
        -------
        Path
            Path to written file
        """
        output_path = self.config.gw_dir / self.config.tile_drain_file
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        drains = gw.tile_drains if gw else {}

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Get conversion factors from model or use defaults
        td_elev_factor = getattr(gw, "td_elev_factor", 1.0) if gw else 1.0
        td_cond_factor = getattr(gw, "td_cond_factor", 1.0) if gw else 1.0
        td_time_unit = getattr(gw, "td_time_unit", "1DAY") if gw else "1DAY"

        # Build drain data for template.
        # The reader multiplies raw values by the factor, so we divide here
        # to recover the raw values that IWFM expects in the file.
        drain_data = []
        for drain_id in sorted(drains.keys()):
            drain = drains[drain_id]
            # Map destination type to integer (IWFM: 0=outside, 1=stream node)
            dest_type_raw = getattr(drain, "destination_type", "outside")
            if isinstance(dest_type_raw, str):
                dest_type_val = 1 if dest_type_raw.lower() == "stream" else 0
            elif isinstance(dest_type_raw, (int, float)):
                dest_type_val = int(dest_type_raw)
            else:
                dest_type_val = 0
            elev = drain.elevation
            cond = drain.conductance
            if td_elev_factor != 0.0 and td_elev_factor != 1.0:
                elev = elev / td_elev_factor
            if td_cond_factor != 0.0 and td_cond_factor != 1.0:
                cond = cond / td_cond_factor
            drain_data.append(
                {
                    "id": drain.id,
                    "gw_node": getattr(drain, "gw_node", getattr(drain, "element", 0)),
                    "elevation": elev,
                    "conductance": cond,
                    "dest_type": int(dest_type_val),
                    "dest_id": getattr(drain, "destination_id", getattr(drain, "dest_id", 0)) or 0,
                }
            )

        # Build sub-irrigation data
        si_elev_factor = getattr(gw, "si_elev_factor", 1.0) if gw else 1.0
        si_cond_factor = getattr(gw, "si_cond_factor", 1.0) if gw else 1.0
        si_time_unit = getattr(gw, "si_time_unit", "1MON") if gw else "1MON"
        sub_irrigations = getattr(gw, "sub_irrigations", []) if gw else []
        si_data = []
        for si in sub_irrigations:
            elev = si.elevation
            cond = si.conductance
            if si_elev_factor != 0.0 and si_elev_factor != 1.0:
                elev = elev / si_elev_factor
            if si_cond_factor != 0.0 and si_cond_factor != 1.0:
                cond = cond / si_cond_factor
            si_data.append(
                {
                    "id": si.id,
                    "gw_node": si.gw_node,
                    "elevation": elev,
                    "conductance": cond,
                }
            )

        # Get hydrograph output data from model's GW component
        n_td_hydro = getattr(gw, "td_n_hydro", 0) if gw else 0
        td_hydro_volume_factor = getattr(gw, "td_hydro_volume_factor", 1.0) if gw else 1.0
        td_hydro_volume_unit = getattr(gw, "td_hydro_volume_unit", "") if gw else ""
        td_hydro_specs = getattr(gw, "td_hydro_specs", []) if gw else []

        # Resolve the td_output_file path
        td_output_file_val = getattr(gw, "td_output_file_raw", "") if gw else ""
        if not td_output_file_val:
            td_output_file_val = self.config.td_output_file

        context = {
            "generation_time": generation_time,
            "n_drains": len(drains),
            "td_elev_factor": td_elev_factor,
            "td_cond_factor": td_cond_factor,
            "td_time_unit": td_time_unit,
            "drains": drain_data,
            "n_subirrig": len(si_data),
            "si_elev_factor": si_elev_factor,
            "si_cond_factor": si_cond_factor,
            "si_time_unit": si_time_unit,
            "sub_irrigation": si_data,
            "n_td_hydro": n_td_hydro,
            "td_hydro_volume_factor": td_hydro_volume_factor,
            "td_hydro_volume_unit": td_hydro_volume_unit,
            "td_output_file": td_output_file_val,
            "td_hydro_locations": td_hydro_specs,
        }

        content = self._engine.render_template("groundwater/tile_drain.j2", **context)

        output_path.write_text(content)
        logger.info(f"Wrote tile drains file: {output_path}")
        return output_path

    def write_subsidence(self) -> Path:
        """
        Write the subsidence parameters file.

        Returns
        -------
        Path
            Path to written file
        """
        output_path = self.config.gw_dir / self.config.subsidence_file
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        subs_config = getattr(gw, "subsidence_config", None) if gw else None

        from pyiwfm.io.groundwater.subsidence import (
            SubsidenceConfig,
            subsidence_config_from_nodes,
        )
        from pyiwfm.io.groundwater.subsidence_writer import write_subsidence_main

        if not isinstance(subs_config, SubsidenceConfig):
            # Model built in Python: per-node parameters, or the per-layer
            # Subsidence records grouped by node
            nodes = list(gw.node_subsidence) if gw else []
            if not nodes and gw is not None and gw.subsidence:
                nodes = _nodes_from_layer_records(gw.subsidence)
            subs_config = subsidence_config_from_nodes(nodes)

        if subs_config.ic_interbed_thick is not None and subs_config.ic_precompact_head is not None:
            # The IC file is named in the main file: write it next to the
            # main file (the source model's path may lie outside the output)
            # and point the main file at it, relative to the simulation dir.
            import dataclasses

            from pyiwfm.io.groundwater.subsidence_writer import write_subsidence_ic

            raw = subs_config._raw_ic_file or str(subs_config.ic_file or "")
            name = Path(raw.replace("\\", "/")).name or "SubsidenceIC.dat"
            subdir = self.config.gw_subdir
            subs_config = dataclasses.replace(
                subs_config,
                _raw_ic_file=(subdir.replace("/", "\\") + "\\" if subdir else "") + name,
            )
            write_subsidence_ic(subs_config, self.config.gw_dir / name)
        elif subs_config._raw_ic_file or subs_config.ic_file:
            logger.warning(
                "Subsidence IC file %s is named but its data were not read; it is not written",
                subs_config._raw_ic_file or subs_config.ic_file,
            )

        result = write_subsidence_main(subs_config, output_path)
        logger.info(f"Wrote subsidence file: {output_path}")
        return result

    def write_spec_head_bc(self) -> Path:
        """Write the specified head boundary condition data file."""
        output_path = self.config.gw_dir / self.config.spec_head_bc_file
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        bcs = gw.boundary_conditions if gw else []
        spec_head = [bc for bc in bcs if bc.bc_type == "specified_head"]

        # Use bc_config factor if available
        bc_config = getattr(gw, "bc_config", None)
        factor = bc_config.sp_head_factor if bc_config else 1.0

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "C*******************************************************************************",
            "C                  SPECIFIED HEAD BOUNDARY CONDITION DATA",
            "C",
            "C             Generated by pyiwfm",
            f"C             {generation_time}",
            "C*******************************************************************************",
            f"    {sum(len(bc.nodes) for bc in spec_head):<10}                         / NHB",
            f"    {factor:<14}               / FACT",
            "C   INODE    ILAYER   ITSCOL        BH",
        ]
        for bc in spec_head:
            for node, head_val in _bc_node_values(bc):
                lines.append(
                    f"    {node:>5}    {bc.layer:>5}    {bc.ts_column:>5}    {head_val:>14.8g}"
                )

        output_path.write_text("\n".join(lines) + "\n")
        logger.info(f"Wrote spec head BC file: {output_path}")
        return output_path

    def _boundary_config(self) -> Any:
        """General-head and constrained general-head BCs of the model as a
        :class:`~pyiwfm.io.groundwater.boundary.GWBoundaryConfig`. Factors
        and time units come from the BC files the model was read from (the
        model holds converted values), else 1 and 1DAY: conductances per day."""
        from pyiwfm.io.groundwater.boundary import (
            ConstrainedGeneralHeadBC,
            GeneralHeadBC,
            GWBoundaryConfig,
        )

        gw = self.model.groundwater
        src = getattr(gw, "bc_config", None)
        cfg = GWBoundaryConfig()
        if isinstance(src, GWBoundaryConfig):
            for name in (
                "gh_head_factor",
                "gh_conductance_factor",
                "gh_time_unit",
                "cgh_head_factor",
                "cgh_max_flow_factor",
                "cgh_head_time_unit",
                "cgh_conductance_factor",
                "cgh_conductance_time_unit",
            ):
                setattr(cfg, name, getattr(src, name))
        for name in ("gh_time_unit", "cgh_head_time_unit", "cgh_conductance_time_unit"):
            if not getattr(cfg, name):
                setattr(cfg, name, "1DAY")
        for bc in gw.boundary_conditions if gw else []:
            for k, node in enumerate(bc.nodes):
                value = bc.values[k] if k < len(bc.values) else bc.values[-1]
                cond = (
                    bc.conductance[k]
                    if k < len(bc.conductance)
                    else (bc.conductance[-1] if bc.conductance else 0.0)
                )
                if bc.bc_type == "general_head":
                    cfg.general_head_bcs.append(
                        GeneralHeadBC(
                            node_id=node,
                            layer=bc.layer,
                            ts_column=bc.ts_column,
                            external_head=value,
                            conductance=cond,
                        )
                    )
                elif bc.bc_type == "constrained_general_head":
                    cfg.constrained_gh_bcs.append(
                        ConstrainedGeneralHeadBC(
                            node_id=node,
                            layer=bc.layer,
                            ts_column=bc.ts_column,
                            external_head=value,
                            conductance=cond,
                            constraining_head=bc.constraining_head,
                            max_flow_ts_column=bc.max_flow_ts_column,
                            max_flow=bc.max_flow,
                        )
                    )
        return cfg

    def write_gen_head_bc(self) -> Path:
        """Write the general-head boundary condition file (``NGB FACTH
        FACTC TUNITC``, then ``INODE ILAYER ITSCOL BH BC`` per node)."""
        from pyiwfm.io.groundwater.boundary_writer import write_general_head_bc

        output_path = self.config.gw_dir / self.config.gen_head_bc_file
        self._ensure_dir(output_path)
        return write_general_head_bc(self._boundary_config(), output_path)

    def write_constrained_gh_bc(self) -> Path:
        """Write the constrained general-head boundary condition file."""
        from pyiwfm.io.groundwater.boundary_writer import write_constrained_gh_bc

        output_path = self.config.gw_dir / self.config.constrained_gh_bc_file
        self._ensure_dir(output_path)
        return write_constrained_gh_bc(self._boundary_config(), output_path)

    def _has_bc_ts_data(self, bcs: list[Any]) -> bool:
        """Whether the BC time-series file is needed (TSBCDATAFL)."""
        gw = self.model.groundwater
        src = getattr(gw, "bc_ts_file", None) if gw else None
        if src and Path(src).exists():
            return True
        return any(
            getattr(bc, "ts_column", 0) > 0 or getattr(bc, "max_flow_ts_column", 0) > 0
            for bc in bcs
        )

    def write_spec_flow_bc(self) -> Path:
        """Write the specified flow boundary condition data file."""
        output_path = self.config.gw_dir / self.config.spec_flow_bc_file
        self._ensure_dir(output_path)

        gw = self.model.groundwater
        bcs = gw.boundary_conditions if gw else []
        spec_flow = [bc for bc in bcs if bc.bc_type == "specified_flow"]

        bc_config = getattr(gw, "bc_config", None)
        factor = bc_config.sp_flow_factor if bc_config else 1.0
        # IWFM requires the time unit of the flows (e.g. 1DAY)
        time_unit = (bc_config.sp_flow_time_unit if bc_config else "") or self.config.aq_time_unit

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        lines = [
            "C*******************************************************************************",
            "C                  SPECIFIED FLOW BOUNDARY CONDITION DATA",
            "C",
            "C             Generated by pyiwfm",
            f"C             {generation_time}",
            "C*******************************************************************************",
            f"    {sum(len(bc.nodes) for bc in spec_flow):<10}                         / NQB",
            f"    {factor:<14}               / FACT",
        ]
        lines.append(f"    {time_unit:<24}/ TUNIT")
        lines.append("C   INODE    ILAYER   ITSCOL   BASEFLOW")
        for bc in spec_flow:
            for node, flow_val in _bc_node_values(bc):
                lines.append(
                    f"    {node:>5}    {bc.layer:>5}    {bc.ts_column:>5}    {flow_val:>14.8g}"
                )

        output_path.write_text("\n".join(lines) + "\n")
        logger.info(f"Wrote spec flow BC file: {output_path}")
        return output_path

    def write_bc_ts_data(self) -> Path | None:
        """Copy the BC time series data file from source if it exists, or
        write it from ``gw.bc_time_series`` (a model built in Python)."""
        import shutil

        gw = self.model.groundwater
        if not gw:
            return None
        src = getattr(gw, "bc_ts_file", None)
        if not src or not Path(src).exists():
            from pyiwfm.components.groundwater import BCTimeSeries

            if isinstance(getattr(gw, "bc_time_series", None), BCTimeSeries):
                return self.write_bc_ts_from_model()
            return None
        output_path = self.config.gw_dir / self.config.bound_tsd_file
        self._ensure_dir(output_path)
        shutil.copy2(str(src), str(output_path))
        logger.info(f"Copied BC time series file: {output_path}")
        return output_path

    def write_bc_ts_from_model(self) -> Path:
        """Write ``BoundTSD.dat`` from ``gw.bc_time_series``.

        Head columns are written as they are; columns used by
        specified-flow boundary conditions are rates per day, written as
        the volume per data interval (IWFM reads them as rate-type data).
        """
        import numpy as np

        from pyiwfm.io.streams.writer import _period_days
        from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp

        gw = self.model.groundwater
        assert gw is not None and gw.bc_time_series is not None
        series = gw.bc_time_series
        values = np.array(series.values, dtype=float)
        flow_cols = {
            bc.ts_column
            for bc in gw.boundary_conditions
            if bc.bc_type == "specified_flow" and bc.ts_column > 0
        }
        if flow_cols:
            days = _period_days(list(series.times))
            for col in flow_cols:
                if col > series.n_columns:
                    raise ValueError(f"ts_column {col} beyond the {series.n_columns} BC columns")
                values[:, col - 1] *= days

        output_path = self.config.gw_dir / self.config.bound_tsd_file
        self._ensure_dir(output_path)
        lines = [
            "C*******************************************************************************",
            "C                  TIME SERIES BOUNDARY CONDITION DATA",
            "C             Generated by pyiwfm",
            "C*******************************************************************************",
            f"     {series.n_columns:<26}/ NBTSD",
            "     1.0                       / FACTHTS",
            "     1.0                       / FACTQTS",
            "     1                         / NSPHTS",
            "     0                         / NFQHTS",
            "                               / DSSFL",
            "C   ITHTS              HQTS(1)  HQTS(2) ...",
        ]
        for t, row in zip(series.times, values, strict=True):
            lines.append(f"    {format_iwfm_timestamp(t)}" + "".join(f"  {v:18.10g}" for v in row))
        output_path.write_text("\n".join(lines) + "\n")
        logger.info(f"Wrote BC time series file: {output_path}")
        return output_path

    def _pumping_config(self) -> Any:
        """The model's wells, element pumping and pumping element groups as
        a :class:`~pyiwfm.io.groundwater.pumping.PumpingConfig` (values in
        model units: conversion factors 1)."""
        from pyiwfm.io.groundwater.pumping import (
            ElementGroup,
            ElementPumpingSpec,
            PumpingConfig,
            WellPumpingSpec,
            WellSpec,
        )

        gw = self.model.groundwater
        cfg = PumpingConfig()
        if gw is None:
            return cfg
        for wid in sorted(gw.wells):
            w = gw.wells[wid]
            cfg.well_specs.append(
                WellSpec(
                    id=w.id,
                    x=w.x,
                    y=w.y,
                    radius=getattr(w, "radius", 0.0),
                    perf_top=getattr(w, "top_screen", 0.0),
                    perf_bottom=getattr(w, "bottom_screen", 0.0),
                    name=getattr(w, "name", "") or "",
                )
            )
            cfg.well_pumping_specs.append(
                WellPumpingSpec(
                    well_id=w.id,
                    pump_column=getattr(w, "pump_column", 0),
                    pump_fraction=getattr(w, "pump_fraction", 1.0),
                    dist_method=getattr(w, "dist_method", 0),
                    dest_type=getattr(w, "dest_type", -1),
                    dest_id=getattr(w, "dest_id", 0),
                    irig_frac_column=getattr(w, "irig_frac_column", 0),
                    adjust_column=getattr(w, "adjust_column", 0),
                    pump_max_column=getattr(w, "pump_max_column", 0),
                    pump_max_fraction=getattr(w, "pump_max_fraction", 0.0),
                )
            )
        for ep in gw.element_pumping:
            cfg.elem_pumping_specs.append(
                ElementPumpingSpec(
                    element_id=ep.element_id,
                    pump_column=ep.pump_column,
                    pump_fraction=ep.pump_fraction,
                    dist_method=ep.dist_method,
                    layer_factors=list(ep.layer_factors),
                    dest_type=ep.dest_type,
                    dest_id=ep.dest_id,
                    irig_frac_column=ep.irig_frac_column,
                    adjust_column=ep.adjust_column,
                    pump_max_column=ep.pump_max_column,
                    pump_max_fraction=ep.pump_max_fraction,
                )
            )
        well_groups = getattr(gw, "well_element_groups", None) or {}
        elem_groups = getattr(gw, "element_pumping_groups", None) or {}
        if isinstance(well_groups, dict):
            cfg.well_groups = [ElementGroup(id=k, elements=list(v)) for k, v in well_groups.items()]
        if isinstance(elem_groups, dict):
            cfg.elem_groups = [ElementGroup(id=k, elements=list(v)) for k, v in elem_groups.items()]
        return cfg

    def write_well_specs(self) -> Path:
        """
        Write the well specification file in IWFM's layout: NWELL, FACTXY,
        FACTR, FACTLT; ``ID X Y DIAMETER PERFTOP PERFBOTTOM`` per well; the
        pumping settings per well (``ID ICOLWL FRACWL IOPTWL TYPDSTWL DSTWL
        ICFIRIGWL ICADJWL ICWLMAX FWLMAX``); then the element groups.

        Returns
        -------
        Path
            Path to written file
        """
        from pyiwfm.io.groundwater.pumping_writer import write_well_spec_file

        output_path = self.config.gw_dir / self.config.well_spec_file
        self._ensure_dir(output_path)
        write_well_spec_file(self._pumping_config(), output_path)
        logger.info(f"Wrote well spec file: {output_path}")
        return output_path

    def write_elem_pump_specs(self) -> Path:
        """
        Write the element pumping specification file (``ELEM ICOL FRAC
        IOPT LF1..LFn TYPDST DST ICFIRIG ICADJ ICMAX FMAX`` per element,
        then the element groups).

        Returns
        -------
        Path
            Path to written file
        """
        from pyiwfm.io.groundwater.pumping_writer import write_elem_pump_file

        output_path = self.config.gw_dir / self.config.elem_pump_file
        self._ensure_dir(output_path)
        n_layers = self.model.stratigraphy.n_layers if self.model.stratigraphy else 1
        write_elem_pump_file(self._pumping_config(), output_path, n_layers=n_layers)
        logger.info(f"Wrote elem pump spec file: {output_path}")
        return output_path

    def write_pumping_ts_from_model(self) -> Path:
        """Write the pumping data file from the rates of the model's wells
        and element pumping (:func:`pumping_records`)."""
        from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp

        gw = self.model.groundwater
        assert gw is not None
        times, volumes = pumping_records(gw, dict(self.model.metadata or {}))
        return self.write_ts_pumping(
            dates=[format_iwfm_timestamp(t) for t in times],
            data=volumes,
            ncol=volumes.shape[1],
        )

    def write_ts_pumping(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
        ncol: int | None = None,
    ) -> Path:
        """
        Write the pumping time series data file using IWFMTimeSeriesDataWriter.

        Parameters
        ----------
        dates : list[str], optional
            IWFM timestamps
        data : NDArray[np.float64], optional
            Pumping data array (n_times, n_cols)

        Returns
        -------
        Path
            Path to written file
        """
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_pumping_ts_config,
        )

        gw = self.model.groundwater
        n_cols = 0
        if ncol is not None:
            n_cols = ncol
        elif gw is not None:
            n_cols = len(gw.wells) + len(gw.element_pumping)

        ts_config = make_pumping_ts_config(
            ncol=n_cols,
            dates=dates,
            data=data,
            data_fmt="%18.10g",
        )

        output_path = self.config.gw_dir / self.config.ts_pumping_file
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_hydrograph_specs(self) -> Path:
        """
        Write groundwater hydrograph output locations.

        This is typically embedded in the main file, but can also
        be called standalone for verification.

        Returns
        -------
        Path
            Path to main file (hydrograph specs are part of GW_MAIN)
        """
        return self.write_main()

    def write_face_flow_specs(self) -> Path:
        """
        Write face flow output specifications.

        This is typically embedded in the main file.

        Returns
        -------
        Path
            Path to main file (face flow specs are part of GW_MAIN)
        """
        return self.write_main()


def write_gw_component(
    model: IWFMModel,
    output_dir: Path | str,
    config: GWWriterConfig | None = None,
) -> dict[str, Path]:
    """
    Write groundwater component files for a model.

    Parameters
    ----------
    model : IWFMModel
        Model to write
    output_dir : Path or str
        Output directory
    config : GWWriterConfig, optional
        File configuration

    Returns
    -------
    dict[str, Path]
        Mapping of file type to output path
    """
    output_dir = Path(output_dir)

    if config is None:
        config = GWWriterConfig(output_dir=output_dir)
    else:
        config.output_dir = output_dir

    writer = GWComponentWriter(model, config)
    return writer.write_all()


def _has_subsidence(gw: Any) -> bool:
    """Whether *gw* defines subsidence in any of its three forms."""
    if gw is None:
        return False
    from pyiwfm.io.groundwater.subsidence import SubsidenceConfig

    if isinstance(getattr(gw, "subsidence_config", None), SubsidenceConfig):
        return True
    return any(
        isinstance(items, list) and len(items) > 0
        for items in (getattr(gw, "node_subsidence", None), getattr(gw, "subsidence", None))
    )


def _nodes_from_layer_records(records: Any) -> list[Any]:
    """Group per-(node, layer) ``Subsidence`` records into per-node data."""
    from pyiwfm.components.groundwater import NodeSubsidence

    by_node: dict[int, dict[int, Any]] = {}
    for rec in records:
        by_node.setdefault(int(rec.element), {})[int(rec.layer)] = rec
    nodes = []
    for node_id in sorted(by_node):
        layers = [by_node[node_id][k] for k in sorted(by_node[node_id])]
        nodes.append(
            NodeSubsidence(
                node_id=node_id,
                elastic_sc=[r.elastic_storage for r in layers],
                inelastic_sc=[r.inelastic_storage for r in layers],
                interbed_thick=[r.interbed_thick for r in layers],
                interbed_thick_min=[r.interbed_thick_min for r in layers],
                precompact_head=[r.preconsolidation_head for r in layers],
            )
        )
    return nodes
