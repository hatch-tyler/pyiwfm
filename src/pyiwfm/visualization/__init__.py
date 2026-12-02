"""
Visualization tools for IWFM models.

This package provides visualization tools for IWFM model data including:

- **Mesh plotting**: Finite element mesh visualization with matplotlib
- **GIS export**: Export to GeoPackage, Shapefile, GeoJSON formats
- **VTK export**: 3D visualization for ParaView
- **Web viewer**: Interactive web viewer with FastAPI backend and vtk.js/deck.gl frontend
- **Time series charts**: Line charts for temporal data
- **Budget charts**: Bar, stacked area, and pie charts for water budgets
"""

from __future__ import annotations

# Optional imports - these may fail if libraries not installed
try:
    from pyiwfm.visualization.gis_export import GISExporter
except ImportError:
    GISExporter = None  # type: ignore

try:
    from pyiwfm.visualization.vtk_export import VTKExporter
except ImportError:
    VTKExporter = None  # type: ignore

try:
    from pyiwfm.visualization.plotting import (
        # Budget plotting
        BudgetPlotter,
        # Mesh plotting
        MeshPlotter,
        plot_boundary,
        plot_budget_bar,
        plot_budget_horizontal_bars,
        plot_budget_pie,
        plot_budget_stacked,
        plot_budget_timeseries,
        plot_dual_axis,
        plot_elements,
        plot_lakes,
        plot_mesh,
        plot_nodes,
        # Calibration plotting
        plot_one_to_one,
        plot_scalar_field,
        plot_spatial_bias,
        plot_streamflow_hydrograph,
        plot_streams,
        plot_streams_colored,
        # Time series plotting
        plot_timeseries,
        plot_timeseries_collection,
        plot_timeseries_comparison,
        plot_timeseries_statistics,
        plot_water_balance,
        plot_zbudget,
    )
except ImportError:
    # Mesh plotting
    MeshPlotter = None  # type: ignore
    plot_mesh = None  # type: ignore
    plot_nodes = None  # type: ignore
    plot_elements = None  # type: ignore
    plot_lakes = None  # type: ignore
    plot_scalar_field = None  # type: ignore
    plot_streams = None  # type: ignore
    plot_streams_colored = None  # type: ignore
    plot_boundary = None  # type: ignore
    # Time series plotting
    plot_timeseries = None  # type: ignore
    plot_timeseries_comparison = None  # type: ignore
    plot_timeseries_collection = None  # type: ignore
    plot_timeseries_statistics = None  # type: ignore
    plot_dual_axis = None  # type: ignore
    plot_streamflow_hydrograph = None  # type: ignore
    # Budget plotting
    BudgetPlotter = None  # type: ignore
    plot_budget_bar = None  # type: ignore
    plot_budget_horizontal_bars = None  # type: ignore
    plot_budget_stacked = None  # type: ignore
    plot_budget_pie = None  # type: ignore
    plot_water_balance = None  # type: ignore
    plot_zbudget = None  # type: ignore
    plot_budget_timeseries = None  # type: ignore
    # Calibration plotting
    plot_one_to_one = None  # type: ignore
    plot_spatial_bias = None  # type: ignore

try:
    from pyiwfm.visualization.plot_budget import plot_budget_balance_check
    from pyiwfm.visualization.plot_rootzone import (
        plot_rootzone_parameter_map,
        rootzone_element_values,
    )
    from pyiwfm.visualization.plot_transport import (
        plot_concentration_map,
        plot_concentration_timeseries,
        plot_particle_paths,
        plot_transport_setup,
    )
except ImportError:
    plot_budget_balance_check = None  # type: ignore
    plot_rootzone_parameter_map = None  # type: ignore
    rootzone_element_values = None  # type: ignore
    plot_concentration_map = None  # type: ignore
    plot_concentration_timeseries = None  # type: ignore
    plot_particle_paths = None  # type: ignore
    plot_transport_setup = None  # type: ignore

from pyiwfm.visualization.report import (
    HATCH_PATTERNS,
    PageMargins,
    ReportBuilder,
    ReportConfig,
    ReportPage,
    TableStyle,
    add_alt_text,
    apply_hatches,
    check_contrast,
    draw_stats_panel,
    draw_table,
    draw_title_page,
    ensure_contrast,
    validate_font_sizes,
)

__all__ = [
    # Export classes
    "GISExporter",
    "VTKExporter",
    # Mesh plotting
    "MeshPlotter",
    "plot_mesh",
    "plot_nodes",
    "plot_elements",
    "plot_scalar_field",
    "plot_streams",
    "plot_lakes",
    "plot_streams_colored",
    "plot_boundary",
    # Time series plotting
    "plot_timeseries",
    "plot_timeseries_comparison",
    "plot_timeseries_collection",
    "plot_timeseries_statistics",
    "plot_dual_axis",
    "plot_streamflow_hydrograph",
    # Budget plotting
    "BudgetPlotter",
    "plot_budget_bar",
    "plot_budget_horizontal_bars",
    "plot_budget_stacked",
    "plot_budget_pie",
    "plot_water_balance",
    "plot_zbudget",
    "plot_budget_timeseries",
    "plot_budget_balance_check",
    # Root zone (IWFM 2026: initial abstraction, root-depth scaling)
    "plot_rootzone_parameter_map",
    "rootzone_element_values",
    # Transport (IWFM 2026.0.1848+)
    "plot_concentration_map",
    "plot_concentration_timeseries",
    "plot_particle_paths",
    "plot_transport_setup",
    # Calibration plotting
    "plot_one_to_one",
    "plot_spatial_bias",
    # Report framework
    "ReportBuilder",
    "ReportConfig",
    "ReportPage",
    "PageMargins",
    "TableStyle",
    "draw_table",
    "draw_stats_panel",
    "draw_title_page",
    "check_contrast",
    "ensure_contrast",
    "validate_font_sizes",
    "HATCH_PATTERNS",
    "apply_hatches",
    "add_alt_text",
]
