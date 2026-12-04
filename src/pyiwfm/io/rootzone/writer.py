"""
Root Zone Component Writer for IWFM models.

This module provides the main writer for IWFM root zone component files,
orchestrating the writing of all root zone-related input files including:
- Main root zone control file (RootZone_MAIN.dat)
- Soil parameters for each element
- Return flow fractions
- Irrigation periods
"""

from __future__ import annotations

import logging
import os
import shutil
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

    from pyiwfm.components.rootzone import RootZone as AppRootZone
    from pyiwfm.core.model import IWFMModel

logger = logging.getLogger(__name__)


# model.source_files key of each land-use sub-file
_SOURCE_KEYS = {
    "nonponded": "rootzone_nonponded",
    "ponded": "rootzone_ponded",
    "urban": "rootzone_urban",
    "native_riparian": "rootzone_native",
}


@dataclass
class RootZoneWriterConfig(BaseComponentWriterConfig):
    """
    Configuration for root zone component file writing.

    Attributes
    ----------
    output_dir : Path
        Base output directory for root zone files
    rootzone_subdir : str
        Subdirectory name for root zone files (default: "RootZone")
    version : str
        IWFM root zone component version
    """

    rootzone_subdir: str = "RootZone"
    version: str = "4.12"

    def _get_subdir(self) -> str:
        return self.rootzone_subdir

    def _get_main_file(self) -> str:
        return self.main_file

    # File names
    main_file: str = "RootZone_MAIN.dat"
    return_flow_file: str = "ReturnFlowFrac.dat"
    reuse_file: str = "ReuseFrac.dat"
    irig_period_file: str = "IrigPeriod.dat"
    surface_flow_dest_file: str = "SurfaceFlowDest.dat"

    # Output files
    lwu_budget_file: str = "..\\Results\\LWU.hdf"
    rz_budget_file: str = "..\\Results\\RootZone.hdf"
    lwu_zbudget_file: str = "..\\Results\\LWU_ZBud.hdf"
    rz_zbudget_file: str = "..\\Results\\RootZone_ZBud.hdf"

    # Simulation parameters
    convergence: float = 0.001
    max_iterations: int = 150
    inch_to_length_factor: float = 0.0833333  # inches to feet
    gw_uptake: int = 0  # 0 = disabled

    # Soil parameter defaults
    wilting_point: float = 0.0
    field_capacity: float = 0.20
    total_porosity: float = 0.45
    pore_size_index: float = 0.62
    hydraulic_conductivity: float = 2.60
    k_ponded: float = -1.0  # -1.0 means same as K
    rhc_method: int = 2  # 1=Campbell, 2=van Genuchten-Mualem
    capillary_rise: float = 0.0

    # Unit conversions
    k_factor: float = 0.03281  # cm to ft
    cprise_factor: float = 1.0  # FACTEXDTH (v4.1+)
    k_time_unit: str = "1hour"

    # End-of-simulation moisture output
    final_moisture_file: str = ""
    # Optional inputs and output named in the main file (relative to the
    # Simulation folder): MSRCFL, AGWDFL, ARSCLFL
    generic_moisture_file: str = ""
    ag_water_demand_file: str = ""
    area_scale_file: str = ""

    @property
    def rootzone_dir(self) -> Path:
        """Get the root zone subdirectory path."""
        return self.component_dir


def _sp_val(obj: object, attr: str, default: float | int, alt: str | None = None) -> float | int:
    """Get a numeric attribute from *obj*, trying *attr* first then *alt*.

    Returns *default* if neither attribute yields a real numeric value
    (handles ``MagicMock`` objects that produce non-numeric surrogates).
    """
    for name in (attr, alt):
        if name is None:
            continue
        val = getattr(obj, name, None)
        if isinstance(val, (int, float)):
            return val
    return default


class RootZoneComponentWriter(TemplateWriter):
    """
    Writer for IWFM Root Zone Component files.

    Writes all root zone-related input files for IWFM simulation.

    Example
    -------
    >>> from pyiwfm.io.rootzone.writer import RootZoneComponentWriter, RootZoneWriterConfig
    >>> config = RootZoneWriterConfig(output_dir=Path("model/Simulation"))
    >>> writer = RootZoneComponentWriter(model, config)
    >>> files = writer.write_all()
    """

    def __init__(
        self,
        model: IWFMModel,
        config: RootZoneWriterConfig,
        template_engine: TemplateEngine | None = None,
    ) -> None:
        """
        Initialize the root zone component writer.

        Parameters
        ----------
        model : IWFMModel
            Model to write
        config : RootZoneWriterConfig
            Output file configuration
        template_engine : TemplateEngine, optional
            Custom template engine
        """
        super().__init__(config.output_dir, template_engine)
        self.model = model
        self.config = config

    @property
    def format(self) -> str:
        return "iwfm_rootzone"

    def write(self, data: Any = None) -> None:
        """Write all root zone files."""
        self.write_all()

    def write_all(self, write_defaults: bool = True) -> dict[str, Path]:
        """
        Write all root zone component files.

        Parameters
        ----------
        write_defaults : bool
            If True, write default files even when no root zone component
            is loaded (useful for generating simulation skeleton)

        Returns
        -------
        dict[str, Path]
            Mapping of file type to output path
        """
        logger.info(f"Writing root zone files to {self.config.rootzone_dir}")

        # Ensure output directory exists
        self.config.rootzone_dir.mkdir(parents=True, exist_ok=True)

        results: dict[str, Path] = {}

        # Get root zone component
        rootzone = self.model.rootzone

        if rootzone is None and not write_defaults:
            logger.warning("No root zone component in model and write_defaults=False")
            return results

        # v4x sub-files first, so the main file can name the ones written
        if rootzone is not None:
            results.update(self._write_subfiles(rootzone))

        results["main"] = self.write_main(written=results)
        if "surface_flow_dest" not in results and self._writes_default_dest_file():
            results["surface_flow_dest"] = self.write_default_surface_flow_dest()

        logger.info(f"Wrote {len(results)} root zone files")
        return results

    def _is_python_built(self) -> bool:
        """No root zone main file was read: the model was built in Python."""
        source = getattr(self.model, "source_files", None)
        return not (isinstance(source, dict) and source.get("rootzone_main"))

    def _writes_default_dest_file(self) -> bool:
        from pyiwfm.io.rootzone import version_ge

        return (
            self.model.rootzone is not None
            and self._is_python_built()
            and version_ge(self.config.version, (4, 12))
        )

    def write_default_surface_flow_dest(self) -> Path:
        """Write a surface flow destinations file with one column: outside
        the model (type 0). Element rows point every land use at column 1."""
        path = self.config.rootzone_dir / self.config.surface_flow_dest_file
        self._ensure_dir(path)
        path.write_text(
            "C  Surface flow destinations - generated by pyiwfm\n"
            "C  (destination type, ID) per column; type 0 = outside the model\n"
            "          1                                         / NDSTN\n"
            "          1                                         / NSPDSTN\n"
            "          0                                         / NFQDSTN\n"
            "   12/31/2500_24:00  (0,0)\n"
        )
        return path

    def _write_subfiles(self, rootzone: AppRootZone) -> dict[str, Path]:
        """Write the land-use sub-files the model holds (and the
        native/riparian area file of a model built in Python)."""
        import dataclasses

        from pyiwfm.components.rootzone import LandUseAreaSeries
        from pyiwfm.io.rootzone.v4x import (
            NativeRiparianWriterV4x,
            NonPondedCropWriterV4x,
            PondedCropWriterV4x,
            UrbanWriterV4x,
        )

        results: dict[str, Path] = {}
        rz_dir = self.config.rootzone_dir
        # IWFM resolves file names from the Simulation main file's folder
        base = self.config.output_dir
        writers: list[tuple[str, str, Any, Any]] = [
            ("nonponded", "NonPondedAg.dat", rootzone.nonponded_config, NonPondedCropWriterV4x),
            ("ponded", "PondedAg.dat", rootzone.ponded_config, PondedCropWriterV4x),
            ("urban", "UrbanLandUse.dat", rootzone.urban_config, UrbanWriterV4x),
            (
                "native_riparian",
                "NativeRiparian.dat",
                rootzone.native_riparian_config,
                NativeRiparianWriterV4x,
            ),
        ]
        for key, name, cfg, writer_cls in writers:
            if cfg is None:
                continue
            try:
                if dataclasses.is_dataclass(cfg) and not isinstance(cfg, type):
                    cfg = dataclasses.replace(cfg)
                    if not getattr(cfg, "version", ""):
                        setattr(cfg, "version", self.config.version)  # noqa: B010
                areas = getattr(rootzone, "native_riparian_areas", None)
                if key == "native_riparian" and isinstance(areas, LandUseAreaSeries):
                    area_path = rz_dir / "NativeRiparianArea.dat"
                    write_land_use_area_file(areas, area_path)
                    results["native_riparian_area"] = area_path
                    # relative to the Simulation folder: the model stays portable
                    cfg.area_data_file = Path(os.path.relpath(area_path, base))
                source_path = self._source_named_path(key)
                if source_path is not None:
                    # Read from IWFM files: the sub-file keeps its source name,
                    # and the data files it names are copied into this model
                    # (budget outputs are only renamed into it)
                    cfg = self._relocate_data_files(cfg)
                    src_sub = Path(str(self.model.source_files[_SOURCE_KEYS[key]]))
                    if not self._rootzone_edited() and src_sub.is_file():
                        # unchanged: the source file verbatim
                        source_path.parent.mkdir(parents=True, exist_ok=True)
                        if src_sub.resolve() != source_path.resolve():
                            shutil.copy2(src_sub, source_path)
                        results[key] = source_path
                        continue
                path = source_path or rz_dir / name
                path.parent.mkdir(parents=True, exist_ok=True)
                writer_cls().write(cfg, path, base_dir=base)
                results[key] = path
            except Exception as e:  # keep writing the rest of the model
                logger.warning(f"Root zone sub-file {name} not written: {e}")
        return results

    def _rootzone_edited(self) -> bool:
        return "rootzone" in getattr(self.model, "_dirty", set())

    def _source_sim_dir(self) -> Path | None:
        """Simulation folder of the source model (IWFM resolves the root zone
        file names from it); None for a model built in Python."""
        if self.model.source_files.get("rootzone_main") is None:
            return None
        sim_main = self.model.source_files.get("simulation_main")
        if sim_main is not None:
            return Path(str(sim_main)).parent
        return Path(str(self.model.source_files["rootzone_main"])).parent.parent

    def _relocate_data_files(self, cfg: Any) -> Any:
        """A copy of a sub-file config naming files of this model: each file
        the source names (relative to its Simulation folder) is copied to the
        same place here; budget outputs are renamed only. Files outside the
        source model's folder (another drive, an absolute path) stay."""
        import dataclasses

        source_sim_dir = self._source_sim_dir()
        if source_sim_dir is None or not dataclasses.is_dataclass(cfg) or isinstance(cfg, type):
            return cfg
        cfg = dataclasses.replace(cfg)
        model_root = source_sim_dir.parent.resolve()
        for f in dataclasses.fields(cfg):
            value = getattr(cfg, f.name)
            if not isinstance(value, Path):
                continue
            src = Path(os.path.normpath(value if value.is_absolute() else source_sim_dir / value))
            if not src.resolve().is_relative_to(model_root):
                continue
            target = Path(
                os.path.normpath(self.config.output_dir / os.path.relpath(src, source_sim_dir))
            )
            if "budget" not in f.name and src.is_file() and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
            setattr(cfg, f.name, target)
        return cfg

    def _source_named_path(self, key: str) -> Path | None:
        """Where a sub-file of a model read from IWFM files goes: the path
        the source model gives it, relative to the Simulation folder (so the
        main file keeps the source names). None for a model built in Python
        or a sub-file outside the source Simulation folder."""
        src_path = self.model.source_files.get(_SOURCE_KEYS[key])
        source_sim_dir = self._source_sim_dir()
        if src_path is None or source_sim_dir is None:
            return None
        try:
            rel = os.path.relpath(str(src_path), str(source_sim_dir))
        except ValueError:  # another drive
            return None
        rel = rel.replace("\\", "/")
        if rel.startswith("..") or os.path.isabs(rel):
            return None
        return self.config.output_dir / rel

    def write_main(self, written: dict[str, Path] | None = None) -> Path:
        """
        Write the main root zone control file.

        Parameters
        ----------
        written : dict, optional
            Sub-files written for this model (``write_all``): a model built
            in Python names them in the main file.

        Returns
        -------
        Path
            Path to written file
        """
        self._written = dict(written or {})
        output_path = self.config.main_path
        self._ensure_dir(output_path)

        rootzone = self.model.rootzone
        if rootzone is None:
            from pyiwfm.components.rootzone import RootZone

            rootzone = RootZone(n_elements=0, n_layers=1)

        # Get element IDs from mesh
        if self.model.grid is not None:
            element_ids = sorted(self.model.grid.elements.keys())
            n_elements = len(element_ids)
        else:
            element_ids = []
            n_elements = 0

        content = self._render_rootzone_main(
            rootzone=rootzone,
            element_ids=element_ids,
            n_elements=n_elements,
        )

        output_path.write_text(content)
        logger.info(f"Wrote root zone main file: {output_path}")
        return output_path

    def _render_rootzone_main(
        self,
        rootzone: AppRootZone,
        element_ids: list[int],
        n_elements: int,
    ) -> str:
        """Render the main root zone file using inline template.

        Generates version-aware output:
        - v4.0/v4.01: 12-13 col soil params, no GWUPTK, no zone budgets
        - v4.1/v4.11: adds capillary rise, GWUPTK, zone budgets
        - v4.12/v4.13: adds per-landuse surface flow destinations (16 cols)
        """
        from pyiwfm.io.rootzone import version_ge

        generation_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ver = self.config.version
        is_v41 = version_ge(ver, (4, 1))
        is_v411 = version_ge(ver, (4, 11))
        is_v412 = version_ge(ver, (4, 12))

        import os

        # Build file paths
        rz_subdir = self.config.rootzone_subdir
        prefix = (rz_subdir.replace("/", "\\") + "\\") if rz_subdir else ""
        rf_file = f"{prefix}{self.config.return_flow_file}"
        ru_file = f"{prefix}{self.config.reuse_file}"
        ip_file = f"{prefix}{self.config.irig_period_file}"
        dest_file = f"{prefix}{self.config.surface_flow_dest_file}"

        # Compute land use sub-file paths from source_files metadata.
        # The reader stores the absolute paths; we compute relative paths
        # from the original simulation dir so the written rootzone_main
        # references the same relative paths as the original.
        nonponded_file = ""
        ponded_file = ""
        urban_file = ""
        native_riparian_file = ""
        from pyiwfm.io.ascii.writer import to_iwfm_path

        written = getattr(self, "_written", {})

        def _written_rel(key: str) -> str:
            path = written.get(key)
            if path is None:
                return ""
            return to_iwfm_path(os.path.relpath(str(path), str(self.config.output_dir)))

        # A sub-file written for this model is named as written; otherwise
        # (not regenerated) the source model's name is kept
        source_rz_main = self.model.source_files.get("rootzone_main")
        names: dict[str, str] = {}
        for key, var_name in [
            ("rootzone_nonponded", "nonponded"),
            ("rootzone_ponded", "ponded"),
            ("rootzone_urban", "urban"),
            ("rootzone_native", "native_riparian"),
        ]:
            names[var_name] = _written_rel(var_name)
            src_path = self.model.source_files.get(key)
            if not names[var_name] and src_path is not None and source_rz_main is not None:
                source_sim_dir = Path(source_rz_main).parent.parent
                try:
                    names[var_name] = to_iwfm_path(
                        os.path.relpath(str(src_path), str(source_sim_dir))
                    )
                except ValueError:
                    pass
        nonponded_file = names["nonponded"]
        ponded_file = names["ponded"]
        urban_file = names["urban"]
        native_riparian_file = names["native_riparian"]
        if source_rz_main is None and not (nonponded_file or ponded_file or urban_file):
            # Built in Python without ag or urban land: return flow, reuse
            # and irrigation period data are not needed (IWFM takes blanks)
            rf_file = ru_file = ip_file = ""

        # Column header depends on version
        if is_v412:
            col_header = "C  IE      WP      FC      TN      LAMBDA     K   KPonded   RHC  CPRISE  IRNE  FRNE  IMSRC  ICDSTAG  ICDSTURBIN  ICDSTURBOUT  ICDSTNVRV"
        elif is_v41:
            col_header = "C  IE      WP      FC      TN      LAMBDA     K   RHC  CPRISE  IRNE  FRNE  IMSRC  IDEST_TYPE  IDEST  [KPonded]"
        else:
            col_header = "C  IE      WP      FC      TN      LAMBDA     K   RHC  IRNE  FRNE  IMSRC  IDEST_TYPE  IDEST  [KPonded]"

        # Render header via Jinja2 template
        context = {
            "version": ver,
            "generation_time": generation_time,
            "convergence": self.config.convergence,
            "max_iterations": self.config.max_iterations,
            "inch_to_length": self.config.inch_to_length_factor,
            "is_v41": is_v41,
            "is_v411": is_v411,
            "is_v412": is_v412,
            "gw_uptake": self.config.gw_uptake,
            "nonponded_file": nonponded_file,
            "ponded_file": ponded_file,
            "urban_file": urban_file,
            "native_riparian_file": native_riparian_file,
            "return_flow_file": rf_file,
            "reuse_file": ru_file,
            "irig_period_file": ip_file,
            "moisture_src_file": self.config.generic_moisture_file,
            "ag_water_demand_file": self.config.ag_water_demand_file,
            "lwu_budget_file": self.config.lwu_budget_file,
            "rz_budget_file": self.config.rz_budget_file,
            "lwu_zbudget_file": self.config.lwu_zbudget_file,
            "rz_zbudget_file": self.config.rz_zbudget_file,
            "area_scale_file": self.config.area_scale_file,
            "final_moisture_file": self.config.final_moisture_file,
            "k_factor": self.config.k_factor,
            "cprise_factor": self.config.cprise_factor,
            "k_time_unit": self.config.k_time_unit,
            "dest_file": dest_file,
            "column_header": col_header,
        }

        header = self._engine.render_template("rootzone/rootzone_main.j2", **context)

        lines: list[str] = [header.rstrip()]

        # Add soil parameters for each element
        for elem_id in element_ids:
            sp = None
            if rootzone is not None and hasattr(rootzone, "soil_params") and rootzone.soil_params:
                sp = rootzone.soil_params.get(elem_id, None)

            # Use _sp_val helper to support both real SoilParameters
            # and legacy mocks (which may use old attribute names)
            if sp:
                wp = _sp_val(sp, "wilting_point", self.config.wilting_point)
                fc = _sp_val(sp, "field_capacity", self.config.field_capacity)
                tn = _sp_val(sp, "porosity", self.config.total_porosity, alt="total_porosity")
                lam = _sp_val(
                    sp, "lambda_param", self.config.pore_size_index, alt="pore_size_index"
                )
                k = _sp_val(
                    sp,
                    "saturated_kv",
                    self.config.hydraulic_conductivity,
                    alt="hydraulic_conductivity",
                )
                # Reverse k_factor: reader multiplied raw K by k_factor,
                # so divide to recover the original file value.
                k_factor = self.config.k_factor
                if k_factor and k_factor != 0 and k_factor != 1.0:
                    k = k / k_factor
                kp = _sp_val(sp, "k_ponded", self.config.k_ponded)
                rhc = _sp_val(sp, "kunsat_method", self.config.rhc_method, alt="rhc_method")
                cprise = _sp_val(sp, "capillary_rise", self.config.capillary_rise)
                # Reverse cprise_factor: reader multiplied raw capillary
                # rise by k_exdth_factor (FACTEXDTH).
                cprise_factor = self.config.cprise_factor
                if cprise_factor and cprise_factor != 0 and cprise_factor != 1.0:
                    cprise = cprise / cprise_factor
                irne = _sp_val(sp, "precip_column", 1)
                frne = _sp_val(sp, "precip_factor", 1.0)
                imsrc = _sp_val(sp, "generic_moisture_column", 0)
            else:
                wp = self.config.wilting_point
                fc = self.config.field_capacity
                tn = self.config.total_porosity
                lam = self.config.pore_size_index
                k = self.config.hydraulic_conductivity
                kp = self.config.k_ponded
                rhc = self.config.rhc_method
                cprise = self.config.capillary_rise
                irne = 1
                frne = 1.0
                imsrc = 0

            if is_v412:
                # Get per-landuse destinations (use getattr for mock compat)
                _dest_ag = getattr(rootzone, "surface_flow_dest_ag", {}) if rootzone else {}
                _dest_ui = getattr(rootzone, "surface_flow_dest_urban_in", {}) if rootzone else {}
                _dest_uo = getattr(rootzone, "surface_flow_dest_urban_out", {}) if rootzone else {}
                _dest_nv = getattr(rootzone, "surface_flow_dest_nvrv", {}) if rootzone else {}
                # Guard against non-dict (e.g. MagicMock)
                dests_ag = _dest_ag.get(elem_id, (1, 0)) if isinstance(_dest_ag, dict) else (1, 0)
                dests_ui = _dest_ui.get(elem_id, (1, 0)) if isinstance(_dest_ui, dict) else (1, 0)
                dests_uo = _dest_uo.get(elem_id, (1, 0)) if isinstance(_dest_uo, dict) else (1, 0)
                dests_nv = _dest_nv.get(elem_id, (1, 0)) if isinstance(_dest_nv, dict) else (1, 0)
                lines.append(
                    f"   {elem_id:<6} {wp:>10.6g}     {fc:>10.6g}    {tn:>10.6g}"
                    f"     {lam:>10.6g}      {k:>12.8g}  {kp:>12.8g}"
                    f"    {rhc}     {cprise:>10.6g}     {irne}    {frne:.8g}"
                    f"     {imsrc}       {dests_ag[0]}        {dests_ui[0]}"
                    f"           {dests_uo[0]}            {dests_nv[0]}"
                )
            elif is_v41:
                _dests = getattr(rootzone, "surface_flow_destinations", {}) if rootzone else {}
                dests = _dests.get(elem_id, (0, 0)) if isinstance(_dests, dict) else (0, 0)
                lines.append(
                    f"   {elem_id:<6} {wp:>10.6g}     {fc:>10.6g}    {tn:>10.6g}"
                    f"     {lam:>10.6g}      {k:>12.8g}    {rhc}"
                    f"     {cprise:>10.6g}     {irne}    {frne:.8g}"
                    f"     {imsrc}       {dests[0]}        {dests[1]}"
                )
            else:
                _dests = getattr(rootzone, "surface_flow_destinations", {}) if rootzone else {}
                dests = _dests.get(elem_id, (0, 0)) if isinstance(_dests, dict) else (0, 0)
                lines.append(
                    f"   {elem_id:<6} {wp:>10.6g}     {fc:>10.6g}    {tn:>10.6g}"
                    f"     {lam:>10.6g}      {k:>12.8g}    {rhc}"
                    f"     {irne}    {frne:.8g}     {imsrc}"
                    f"       {dests[0]}        {dests[1]}"
                )

        return "\n".join(lines) + "\n"

    def write_precip_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write precipitation time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_precip_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_precip_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / "Precip.dat"
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_et_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write evapotranspiration time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_et_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_et_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / "ET.dat"
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_crop_coeff_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write crop coefficient time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_crop_coeff_ts_config,
        )

        n_cols = 1  # Placeholder; caller should specify
        ts_config = make_crop_coeff_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / "CropCoeff.dat"
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_return_flow_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write return flow fraction time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_return_flow_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_return_flow_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / self.config.return_flow_file
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_reuse_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write reuse fraction time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_reuse_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_reuse_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / self.config.reuse_file
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_irig_period_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write irrigation period time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_irig_period_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_irig_period_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / self.config.irig_period_file
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)

    def write_ag_water_demand_ts(
        self,
        dates: list[str] | None = None,
        data: NDArray[np.float64] | None = None,
    ) -> Path:
        """Write agricultural water demand time series data file."""
        from pyiwfm.io.timeseries.writer import (
            IWFMTimeSeriesDataWriter,
            make_ag_water_demand_ts_config,
        )

        n_cols = len(self.model.grid.elements) if self.model.grid else 0
        ts_config = make_ag_water_demand_ts_config(ncol=n_cols, dates=dates, data=data)
        output_path = self.config.rootzone_dir / "AgWaterDemand.dat"
        writer = IWFMTimeSeriesDataWriter(self._engine)
        return writer.write(ts_config, output_path)


def write_rootzone_component(
    model: IWFMModel,
    output_dir: Path | str,
    config: RootZoneWriterConfig | None = None,
) -> dict[str, Path]:
    """
    Write root zone component files for a model.

    Parameters
    ----------
    model : IWFMModel
        Model to write
    output_dir : Path or str
        Output directory
    config : RootZoneWriterConfig, optional
        File configuration

    Returns
    -------
    dict[str, Path]
        Mapping of file type to output path
    """
    output_dir = Path(output_dir)

    if config is None:
        config = RootZoneWriterConfig(output_dir=output_dir)
    else:
        config.output_dir = output_dir

    writer = RootZoneComponentWriter(model, config)
    return writer.write_all()


def write_land_use_area_file(series: Any, path: Path, factor: float = 1.0) -> Path:
    """Write a land-use area file (e.g. native/riparian areas) from a
    :class:`~pyiwfm.components.rootzone.LandUseAreaSeries`: FACT, NSP, NFQ
    and DSSFL, then one block per time stamp with a row per element
    (``IE  A1 .. An``, the time stamp on the block's first row)."""
    from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "C  Land use areas - generated by pyiwfm",
        f"     {factor:<14.8g}                            / FACTLN",
        "     1                                         / NSPLN",
        "     0                                         / NFQLN",
        "                                               / DSSFL",
        "C   ITLN              IE     A(1) ...",
    ]
    for t, block in zip(series.times, series.areas, strict=True):
        stamp = format_iwfm_timestamp(t)
        for k, (eid, row) in enumerate(zip(series.element_ids, block, strict=True)):
            lead = f"   {stamp}" if k == 0 else " " * (3 + len(stamp))
            lines.append(f"{lead}  {int(eid):>6}" + "".join(f"  {v:16.10g}" for v in row))
    path.write_text("\n".join(lines) + "\n")
    return path


_CLIMATE_TAGS = {
    "precipitation": ("PRECIPITATION DATA", "NRAIN", "FACTRN", "NSPRN", "NFQRN"),
    "et": ("EVAPOTRANSPIRATION DATA", "NCOLET", "FACTET", "NSPET", "NFQET"),
}


def write_climate_file(series: Any, path: Path, kind: str) -> Path:
    """Write the Simulation's precipitation (``kind="precipitation"``) or
    ET (``kind="et"``) data file from a
    :class:`~pyiwfm.components.rootzone.ClimateSeries`.

    The series holds rates per day; IWFM reads rate-type data as the depth
    of each data interval (taken from the first two time stamps), so each
    record is written times its period in days.
    """
    import numpy as np

    from pyiwfm.io.streams.writer import _period_days
    from pyiwfm.io.timeseries.ascii import format_iwfm_timestamp

    title, ncol, fact, nsp, nfq = _CLIMATE_TAGS[kind]
    values = np.asarray(series.values, dtype=float) * _period_days(list(series.times))[:, None]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"C  {title} - generated by pyiwfm (depth per data interval)",
        f"     {series.n_columns:<26}/ {ncol}",
        f"     1.0                       / {fact}",
        f"     1                         / {nsp}",
        f"     0                         / {nfq}",
        "                               / DSSFL",
    ]
    for t, row in zip(series.times, values, strict=True):
        lines.append(f"    {format_iwfm_timestamp(t)}" + "".join(f"  {v:18.10g}" for v in row))
    path.write_text("\n".join(lines) + "\n")
    return path
