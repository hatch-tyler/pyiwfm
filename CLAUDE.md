# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

pyiwfm is a Python package for working with IWFM (Integrated Water Flow Model) models developed by the California Department of Water Resources. It provides tools for reading/writing IWFM model files (ASCII, binary, HDF5, HEC-DSS formats), mesh manipulation, simulation execution, PEST++ parameter estimation, and interactive web visualization.

## Commands

### Installation
```bash
pip install -e .              # Basic install (includes matplotlib, geopandas, shapely)
pip install -e ".[dev]"       # Development (pytest, mypy, ruff)
pip install -e ".[webapi]"    # Web viewer (FastAPI + vtk.js + deck.gl)
pip install -e ".[all]"       # All optional dependencies
```

### Testing
```bash
pytest tests/unit/                     # Run unit tests (what CI runs on every push)
pytest tests/unit/test_mesh.py -v      # Single test file
pytest tests/ --cov=pyiwfm             # With coverage
pytest tests/ -m slow                  # Run slow-marked tests
pytest tests/ -m integration           # Run integration tests (need model data, see below)
pytest tests/ -m roundtrip             # Run roundtrip read→write→read tests
pytest tests/ -m property              # Run property-based (Hypothesis) tests
```

Integration tests require model data via environment variables:
- `IWFM_SAMPLE_MODEL_DIR` — path to IWFM Sample Model dir. If unset, DWR's unmodified sample zip is downloaded from the `hatch-tyler/iwfm-test-models` GitHub release (pinned SHA-256), falling back to CNRA; see `tests/integration/conftest.py`
- `C2VSIMCG_DIR` — path to C2VSimCG model dir (required for C2VSimCG-specific tests)
- `C2VSIMFG_DIR` — path to C2VSimFG model dir (enables fine-grid tests such as `tests/integration/test_stratigraphy_roundtrip.py` and `tests/integration/test_calibration_c2vsimfg.py`)
- `IWFM_BENCHMARK_BIN` — folder with another IWFM build (e.g. the fork) to run `test_benchmarks.py` with. IWFM bugs the benchmarks found are in `KNOWN_IWFM_BUGS` there: strict xfails with the official exes (a fixed official build gives XPASS(strict) — remove the marker), non-strict with `IWFM_BENCHMARK_BIN` (run `-rxX`; a fixed bug shows as XPASS)
- `IWFM_BENCHMARK_TIMEOUT_SCALE` — factor on the benchmark run timeouts (PreProcessor 300 s, Simulation 900 s) for slow debug/coverage builds of IWFM
- `IWFM_FORK_BIN` + `IWFM_FORK_SAMPLE_DIR` — opt-in runs of the IWFM fork (2026.0.1848.rev) in `tests/integration/test_iwfm_fork_runs.py` (PUMPDIST, KOPTDV 110/111, exit status). The fork reads DSS-7 only, so the sample dir must hold DSS-7 time series.

Tests that run IWFM use the official executables shipped in the sample's `Bin/` (Windows; no official Linux 2026 build, so they skip on Linux). `tests/integration/test_iwfm2026_runs.py` cuts the sample to 2 years (`iwfm_run_helpers.py`, session fixtures `short_sample` / `short_flow_run`) and checks budgets, root zone v4.13, transport and runner behaviour against IWFM in ~2 minutes.

Verification benchmarks (`pytest -m verification`, `tests/integration/test_benchmarks.py`) build models with pyiwfm's API (`benchmark_models.py`), write them, run IWFM and compare with analytical solutions (`analytical.py`, no SciPy). IWFM specifics that matter when building such models: a layer whose top equals the ground surface is always unconfined (storage = Sy), so a confined layer needs a confining unit above it; and IWFM's results degrade badly on elongated elements (a graded tensor mesh with aspect ratios to ~140 gave drawdowns 80–90% low), so use near-square elements. A specified-head BC on every node of a layer is very slow in IWFM 2026 (26,000 nodes: ~190 s instead of ~20 s), so the Hantush–Jacob source bed is a layer with a huge Sy instead. `set_benchmark_gw_outputs` blanks the large unused GW outputs and reports volumes in cu.ft (ac.ft with two decimals hides hourly flows). Stream inflows are set with `AppStream.add_inflow(StreamInflow(node, rates_per_day, times=None))`; IWFM reads rate-type time series as the volume per data interval (taken from the first two time stamps; a single record means per simulation step), so the stream writer (`inflow_records`) scales each record by its period. The rating table has its own TUNIT (`metadata["stream_rating_factors"]`, default `1MIN`). Transport benchmark (IWFM 2026.0.1848 bugs, all in IWFM): nodal GW velocities are 2x the Darcy flux at interior nodes of a quad mesh (strict xfail `test_transport_velocity_is_darcy_flux`); `Get_LP_Layer` never returns the bottom layer (use ≥2 layers, solute in an upper layer); parcels dispersed past the mesh edge abort the step's parcel loop (extend the mesh one element beyond the transport domain); dispersivity ratios must be non-zero; keep Lagrangian DX = DY (IWFM swaps them when counting cells). The fork (ac66ffa) fixes those four, multiplies saved heads by FACTHD (official uses it only on the velocity cap; write 1.0) and reads option-2 (per node) tables as one value per layer-2..NL row where official reads two and drops the first: the writer gives the value twice, which both read (`test_transport_node_tables_read_as_written`). IWFM sources inject mass (CONC/1000 × Q per day), so compare with the continuous-injection solution, not Ogata–Banks. Terzaghi benchmark (subsidence v5.0): build with `subsidence_config_from_nodes(..., initial_heads=...)` and set `gw.subsidence_config`; IWFM applies specified heads to the initial heads, so the interbed heads before the drop must be given explicitly; the interbed Kv is length per *simulation time step* (no time unit); NEQ > 1 thins the interbed NEQ times too fast (IWFM bug, strict xfail), so the benchmark uses NEQ = 1 at 0.1% strain and reads compaction from the GW budget's CUM_SUBSIDENCE (the hydrograph file has 3 significant digits). v5.0 SUBDZ comes right after UNITLTOU, before NOUTS. The fork (918a192) adds an optional TUNITKV line after the conversion factors (`SubsidenceConfig.kv_time_unit`, written only when set; DWR's IWFM cannot read it; `test_terzaghi_kv_time_unit` runs only with `IWFM_BENCHMARK_BIN`). Official IWFM ends any value at the first `/` — never write `/` in a path (this includes the file name typed at IWFM's opening prompt: `IWFMRunner._prompt_name` sends the bare name of a file in the working directory): write file names through `io.ascii.writer.to_iwfm_path` / `format_iwfm_path` (or `ModelWriteConfig.get_relative_path`), which give `\` on every OS; never `str(Path(...))` or a bare `os.path.relpath`, which give `/` on Linux. Linux-only problems can be checked locally in Docker (`python:3.12`). IWFM caps a specified outflow or pumping at a node to (head − bottom) × Sy × nodal area per time step, even in confined full layers (bug `outflow-storage-cap`, strict xfail): keep benchmark wells below it (short steps, larger cells). Areal recharge = `ElementPumping` with a negative `pump_rate`, one shared `pump_column`, `dist_method=1` (by area), `dest_type=0`; wells/element pumping get `TSPumping.dat` from `pump_rate` (`pumping_records`), and time-varying BCs come from `AppGW.bc_time_series` (`BCTimeSeries`; flow columns are rates per day). IWFM's implicit stepping damps periodic signals at first order in Δt (Ferris benchmark: 5-minute steps). A time-series specified flow is wrong in time step 1 (converted twice from the BC file's TUNIT; bug `ts-flow-bc-first-step`): start time-series pumping with the second step. Unconfined layers (top = GSE) reproduce Dupuit exactly; tile drains are `TileDrain(element=<GW node>)` (IWFM's NODEDR), and the budget's `TILE_DRAINS` is positive for drain outflow. Stream v5.0 (`write_model(..., stream_version="5.0")`): the preprocessor stream file has no rating tables, INTRCTYPE is the 4th line of the bed-parameter block, IWFM's Manning is `Q = A R^(2/3) S^(1/2) / n` (n in the model's length unit and seconds; FACTN is a length factor, n x FACTN^(-1/3)), the node storage is flow area x node length, and IHSQR = 1 prints flow depths; official 2026.0.1848 doubles every v5.0 bed slope (bug `stream-v50-slope`, fixed in the fork). Stream bed-parameter rows differ by version: v4.0 `IR CSTRM DSTRM WETPR`; v4.1/v5.0 `IR CSTRM DSTRM`; v4.2 `IR WETPR IRGW CSTRM DSTRM`; v4.21 `IR IGW CSTRM DSTRM`, then `IGW CSTRM DSTRM` for each further GW node of the stream node (`test_stream_versions_give_the_same_exchange`). A stream bed conductivity of 0 is written as the default (10): use a tiny value to cut a stream off. `build_terzaghi_model(case, heads=..., precompact_head=..., delay=False)` gives time-varying aquifer heads (daily BC time series), elastic interbeds and v4.0 no-delay interbeds; keep the first daily head at h0 (IWFM applies the first record to the initial heads). Particles captured by a well stop where the discrete velocity vanishes (~0.9 cell downstream of the well node), and IWFM's doubled velocity leaves streamlines unchanged. Root zone from Python (`build_native_rootzone_model`): native/riparian only, root zone v4.12; `RootZone.precipitation`/`evapotranspiration` (`ClimateSeries`, ft/day) and `native_riparian_areas` (`LandUseAreaSeries`); IWFM's SCS runoff uses the HELP modification (`analytical.scs_runoff`), ET is reduced linearly below (FC+WP)/2 (FAO-56 p = 0.5), and its unsaturated K uses a fast exp (bug `fast-exp-kunsat`, fixed in the fork): Campbell up to 6.1% high (`analytical.campbell_conductivity(fast=True)` reproduces it), van Genuchten ~40% low below field capacity (`analytical.van_genuchten_conductivity(fast=True)`). IWFM's unsaturated zone reaches from the ground surface to the water table (its last layer stretches to it); hold the water table with specified heads, or recharge lifts a confined head through it. With several subregions, budget location 0 is subregion 1, not the whole model (use the last location). IWFM shares a well's pumping equally among the nodes of the element the well is in (a well exactly on a node goes to one neighbouring element), so put benchmark wells at element centres; the GW budget's PUMPING is positive for extraction. To check writers against IWFM on a real model, `test_regenerated_sample_matches` marks every component dirty (`model.mark_dirty`) so `save_complete_model` regenerates them instead of copying the source files, then compares budgets with the original run. IWFM reads an element/node range in a parametric grid as a block up to the next comment line, and a parametric node's values as one list that may span lines. Small watershed FACTCN scales SMAX, not CN; a watershed's baseflow node must be on the model boundary, and its aquifer is an explicit linear reservoir (`S (1 - c dt)` a step). Lakes (`build_lake_model`): IWFM's lake storage is area x depth over the nodes' ground elevations; lake-GW flow is `(K'/b') x vertex area x (E - h)`, with the ground elevation in place of a head below it; lake ET comes from the elevation at the start of the step and is limited to the water there plus rain; v5.0 lakes need an outflow rating table (last point = maximum elevation, which must be within 10 ft above the highest lake ground); IWFM caps confined storage `Ss b` at Sy. IWFM's GMRES reports a fatal "break-down" when the system is solved exactly in one Krylov step (e.g. every GW node a specified head and one lake, or a lake cut off from a still aquifer): couple the lake to an aquifer that moves. Laplace-domain solutions need K0 to ~1e-15 for Stehfest (`analytical.bessel_k0`, trapezoid on the integral form; polynomial approximations are not enough). The fork's concentration output labels ROW/COLUMN the other way round and writes cell centres; `read_concentrations` ranks the coordinates.
- `C2VSIMFG_SUBS_HDF` — explicit path to the C2VSimFG `SubsidenceAll.hdf`; alternatively `C2VSIMFG_DIR` is searched for `Results/C2VSimFG_SubsidenceAll.hdf` (unskips the 3 tests in `tests/unit/test_results_extraction_subsidence.py`)

The `[dev]` extra depends on `[mesh]`, so `pip install -e ".[dev]"` gives a full test env (triangle + gmsh wrappers run). `pytest-benchmark` and `hypothesis` are also in `[dev]`; lean installs that skip `[dev]` still collect the rest of the suite cleanly via `pytest.importorskip` guards.

### Code Quality
```bash
ruff format src/ tests/                # Format code
ruff check src/ tests/ --fix           # Lint with auto-fix
mypy src/pyiwfm/                       # Type checking
pre-commit run --all-files             # Run all pre-commit hooks
```

### Documentation
```bash
sphinx-build docs docs/_build          # Build Sphinx docs (requires .[docs] extra)
```

### CLI
```bash
pyiwfm viewer --model-dir /path/to/model   # Launch the web viewer
pyiwfm export --model-dir /path/to/model   # Export to VTK/GeoPackage
pyiwfm budget <control_file>               # Export budgets to Excel
pyiwfm zbudget <control_file>              # Export zone budgets to Excel
pyiwfm iwfm2obs --obs o.smp --sim s.smp --output out.smp   # Explicit SMP interpolation
pyiwfm iwfm2obs --model C2VSimFG.in --obs-gw o.smp --output-gw out.smp  # Model discovery mode
pyiwfm iwfm2obs --config iwfm2obs.in       # Run an IWFM2OBS input file (paths from the current dir)
pyiwfm calctyphyd --water-levels wl.smp --weights w.txt --output typhyd.smp  # Typical hydrographs
pyiwfm calctyphyd --config CalcTypeHyd.in  # Fortran config mode with PEST output
pyiwfm depletion <baseline_dir> <scenario_dir> [--output report.xlsx --plot all --map]  # Stream depletion analysis (reach or --node-level)
pyiwfm drawdown <model_dir> --mode {timeseries,snapshot,max} [--locations 1,1;42,2 | --timestep N] [--output ... --map]  # Drawdown analysis
pyiwfm package --model-dir /path/to/model --output model.zip  # Package model dir into a ZIP
pyiwfm run --model-dir /path/to/model --download-executables  # Generate run scripts (.bat/.ps1/.sh)
pyiwfm pest <subcommand>                   # PEST++ parameter-estimation workflow
```

### Frontend
```bash
cd frontend && npm install && npm run build   # Build React frontend to webapi/static/
cd frontend && npm run dev                    # Vite dev server with hot reload
cd frontend && npm run lint                   # ESLint check
```

### Docker
```bash
docker-compose up --build               # Build and start web viewer
docker run -p 8080:8080 -v /path/to/model:/model pyiwfm  # Run with model mounted
docker build -f dss-build/Dockerfile -t pyiwfm-dss .      # Full image with HEC-DSS support
docker-compose --profile dss up --build viewer-dss        # Compose with HEC-DSS
```
See `DOCKER.md` for full configuration (env vars: PORT, TITLE, MODE, MODEL_PATH).

## Architecture

### Source Layout
```
src/pyiwfm/
├── core/              # Mesh, Stratigraphy, TimeSeries, IWFMModel, BaseComponent ABC, model_factory
├── components/        # Groundwater, Stream, Lake, RootZone, SmallWatershed, UnsaturatedZone (all inherit BaseComponent)
├── io/                # 15 subpackages (4 format-primitive + 11 domain) replacing
│                      # 84 flat modules from v1.x. v1.x flat paths are gone.
│                      # See docs/MIGRATION_v1_to_v2.md § 10 for the full mapping.
│   ├── ascii/         #   format-primitive: line/comment helpers, comment metadata
│   ├── binary/        #   format-primitive: Fortran binary + preprocessor binary
│   ├── hdf5/          #   format-primitive: HDF5 archive (HDF5ModelReader/Writer)
│   ├── dss/           #   format-primitive: HEC-DSS time-series (existing)
│   ├── groundwater/   #   domain: reader/main_reader/writer + boundary/pumping/subsidence/tiledrain pairs
│   ├── streams/       #   domain: reader/main_reader/writer/spec + bypass/diversion/inflow pairs + depletion
│   ├── timeseries/    #   domain: reader/ascii/writer/lazy/compat (LazyNodalLoader, LazyTabularLoader, TimeSeriesCache)
│   ├── budget/        #   domain: reader/zone_reader/checks/control/zone_control/excel/zone_excel/pest/_utils
│   ├── rootzone/      #   domain: reader/writer/_base/area/native/nonponded/ponded/urban/v4x
│   ├── preprocessor/  #   domain: reader/writer/mesh (canonical nodes/elements/stratigraphy)
│   ├── simulation/    #   domain: reader/writer/messages
│   ├── lakes/         #   domain: reader/writer
│   ├── small_watershed/   # domain: reader/writer
│   ├── unsaturated_zone/  # domain: reader/writer
│   ├── transport/     #   domain: reader/writer/config/results (IWFM 2026 solute transport + particle tracking)
│   └── # cross-cutting flat modules (no clean cluster): base.py, writer_base.py,
│       # writer_config_base.py, config.py, model_loader.py, model_writer.py,
│       # model_packager.py, hydrograph_reader.py, drawdown.py, properties.py,
│       # slicing.py, parametric_grid.py, smp.py, supply_adjust.py, zones.py,
│       # cache_builder.py, cache_loader.py, cache_paths.py, area_loader.py,
│       # area_converter.py
├── calibration/       # IWFM2OBS interpolation, model file discovery, obs well spec,
│                      # multi-layer T-weighted averaging, CalcTypHyd, fuzzy c-means clustering
├── runner/            # IWFMRunner (subprocess execution), PEST++ integration, Scenario manager
├── visualization/
│   ├── webapi/        # FastAPI viewer: config.py, server.py, routes/, services/, static/
│   ├── vtk_export.py  # VTKExporter (2D/3D mesh, PyVista)
│   └── ...            # Matplotlib plots, GIS export
├── templates/         # Jinja2 templates for IWFM file generation
│   ├── engine.py      # Hybrid Jinja2 + NumPy template engine
│   ├── filters.py     # Custom Jinja2 filters (fortran_float, fortran_int, etc.)
│   └── iwfm/          # Subdirs per component: groundwater, streams, lakes, rootzone, etc.
├── roundtrip/         # Read→write→read verification pipeline (config, differ, script generator)
├── mesh_generation/   # Triangle and Gmsh wrappers
├── comparison/        # Model diffing and metrics
└── cli/               # CLI entry points + _model_finder.py, _model_loader.py helpers

frontend/              # React + TypeScript + vtk.js + deck.gl (builds to webapi/static/)
```

### Key Classes
- **AppGrid**: Main mesh container with nodes, elements, faces, subregions (mirrors IWFM's Class_AppGrid). `element_centroids` is a cached `(n_elements, 2)` array built in one vectorized pass; `get_element_centroid(element_id)` is an O(1) lookup after first use. `_invalidate_cache()` resets the centroid cache along with the existing x/y/vertex caches.
- **IWFMModel**: Orchestrates all components (grid, stratigraphy, groundwater, streams, lakes, rootzone, small watersheds, unsaturated zone). Construction helpers live in `core/model_factory.py`.
- **Stratigraphy** (`core/stratigraphy.py`): aquifer elevations **and** aquitard thicknesses. Use `get_aquitard_thickness(k)`, `get_all_aquitard_thicknesses()`, `get_node_aquitards(node_idx)`, and the `n_aquitards` property instead of hand-subtracting elevation arrays. To build programmatically from thickness arrays, use `Stratigraphy.from_thicknesses(gs_elev, aquitard_thicknesses, aquifer_thicknesses)` — `read_stratigraphy` and the writer already delegate to the same math. IWFM convention: aquitard `k` sits above aquifer layer `k`; aquitard `0` is between ground surface and aquifer layer 0.
- **AquiferParameters** (`components/groundwater.py`): five parameter arrays (Kh, Kv, specific_storage, specific_yield, aquitard_kv) are reachable via a short-name dispatcher: `get_array("kh")`, `get_layer("kh", layer)`, `get_at("kh", node_idx, layer)`. Existing `get_layer_kh`/`get_layer_kv` are thin shims. Unknown names raise `KeyError`; unset arrays raise `ValueError`.
- **AppStream** (`components/stream.py`): `get_nodes_in_reach(reach_id)` returns stream nodes; `get_gw_nodes_in_reach(reach_id)` returns `list[int | None]` of linked groundwater node IDs in upstream-to-downstream order.
- **IWFMSimulationReader** (`io/simulation/reader.py`): `read()` is a short orchestrator that calls `_read_titles` / `_read_input_files` / `_read_time_settings` / `_read_processing_options` / `_read_solver_settings` (+ `_read_convergence_tail`). The 11 fixed input-file slots are table-driven via `_INPUT_FILE_FIELDS`. Section methods take a `TextIO` + `SimulationConfig` so they can be driven directly in unit tests via `io.StringIO`.
- **BaseComponent**: ABC in `core/base_component.py` — all 6 component classes inherit from it (`validate()`, `n_items`)
- **BaseReader/BaseWriter**: Abstract I/O classes in `io/base.py` and `io/writer_base.py`
- **BaseComponentWriterConfig**: Shared config base in `io/writer_config_base.py` — inherited by all 6 component writer configs
- **CommentAwareReader/CommentAwareWriter**: Extended base classes for roundtrip comment preservation
- **DSSFile** (`io/dss/wrapper.py`): `mode` is advisory (HEC-DSS 7's `zopenExtended` takes no mode arg); constructor validates it's one of `"r"`, `"w"`, `"rw"` and raises `ValueError` otherwise.

### I/O System
The `io/` module handles 50+ IWFM file formats. Key patterns:
- **`io/ascii/reader.py`** (imported as `pyiwfm.io.ascii`) is the central module for all IWFM line-reading utilities. It provides: `COMMENT_CHARS`, `is_comment_line()`, `strip_inline_comment()`, `next_data_value()`, `next_data_line()`, `next_data_or_empty()`, `resolve_path()`, `parse_version()`, `version_ge()`, and `LineBuffer`. All io/ readers import from this module — never duplicate these helpers.
- Readers parse IWFM ASCII/binary files into Python objects
- Writers use Jinja2 templates via `templates/engine.py` (hybrid Jinja2 headers + NumPy array output)
- Comment preservation during roundtrip (read → write) via `io/ascii/comment_extractor.py` and `io/ascii/comment_writer.py`
- `load_complete_model()` (`io/model_loader.py`) / `save_complete_model()` (`io/preprocessor/reader.py`) for full model I/O. Saving a model read from files copies each unchanged component's source files verbatim (with the data files they name); a component marked dirty (`model.mark_dirty`) is regenerated. Root-zone sub-files keep their source names, and no saved file may reference the source model (`test_saved_sample_matches` checks this and compares IWFM budgets)
- `CompleteModelLoader` / `CompleteModelWriter` for advanced loading (in `io/model_loader.py` / `io/model_writer.py`)
- Each component (groundwater, streams, lakes, rootzone, etc.) has dedicated reader and writer modules
- `io/__init__.py` uses PEP 562 `__getattr__` for lazy submodule access; add new public classes/functions to its `__all__` and import blocks
- v2.0: `head_loader`, `head_all_converter`, `hydrograph_loader`, and `hydrograph_converter` were consolidated into `io/timeseries/` (`lazy.py`: see `LazyNodalLoader`, `LazyTabularLoader`, `TimeSeriesCache`). The text-only `IWFMHydrographReader` stays in `io/hydrograph_reader.py`. See `docs/MIGRATION_v1_to_v2.md`.

### Web Viewer Architecture
The viewer is a FastAPI backend + React SPA frontend with 6 tabs: Overview, 3D Mesh (vtk.js), Results Map (deck.gl + MapLibre), Budgets (Plotly), Z-Budgets, and Diagnostics.

**Backend** (`visualization/webapi/`):
- `config.py` — `ModelState` singleton that holds the loaded `IWFMModel` and provides lazy getters for head data, subsidence surface data, budget data, stream reach boundaries, etc. Caches `node_id_to_idx`, `elem_id_to_idx`, and hydrograph locations for performance.
- `server.py` — FastAPI app creation with CRS configuration and static file serving
- `routes/` — 17 route modules: model (+ comparison), mesh, results (+ drawdown pagination, statistics, subsidence surface), groundwater, streams, lakes, rootzone, small_watersheds, unsaturated_zone, transport, budgets, zbudgets, diagnostics, export (+ GeoPackage, matplotlib plots), observations, slices, properties
- Data loaders (`io/timeseries/` (formerly the head/hydrograph cluster), `hydrograph_reader`, `area_loader`, `cache_builder`, `cache_loader`) now live in `io/`; no shims in `webapi/` — see `docs/MIGRATION_v1_to_v2.md` for the rename map
- v2.0 PR 4: `webapi/slicing.py` and `webapi/properties.py` (full implementations, not shims) were moved to `io/slicing.py` and `io/properties.py` respectively. They have no web-only dependency. Importers were updated; the old paths no longer exist (no shim).
- Frontend features that exist and may not be obvious from a quick grep: cross-section drawing (click-to-draw on the Results Map → `ResultsMapView.tsx` + `CrossSectionPanel.tsx` + `CrossSectionChart.tsx`); Z-Budget zone upload (`ZBudgetDashboard/ZoneUploadDialog.tsx`, two-step shapefile/GeoJSON dialog); model comparison (`Overview/ModelComparison.tsx` calling `compareModels`)
- Coordinate reprojection: server-side via `pyproj` (model CRS → WGS84), `--crs` CLI flag

**Frontend** (`frontend/`):
- State management: Zustand store in `stores/viewerStore.ts`
- API client: `api/client.ts` (typed fetch wrappers)
- 3D rendering: vtk.js in `components/Viewer3D/`
- 2D map: deck.gl + MapLibre in `components/ResultsMap/`
- Charts: Plotly in `components/BudgetDashboard/`
- UI: MUI (Material UI) components
- URL hash routing for tab navigation (#overview, #3d, #results, #budgets)
- Builds to `src/pyiwfm/visualization/webapi/static/` via Vite
- Path alias: `@` → `frontend/src/` (configured in `vite.config.ts`)
- Dev proxy: `/api` → `http://localhost:8080` (backend must be running separately)

### Test Fixtures
`tests/conftest.py` provides shared fixtures and helpers:
- `make_simple_grid()` — creates a 2x2 quad AppGrid (9 nodes, 4 elements) for unit tests
- `make_simple_stratigraphy()` — creates uniform-layer Stratigraphy for unit tests
- `fixtures_path` / `small_model_path` — paths to test fixture data in `tests/fixtures/`
- `mock_model_dir` — temp directory with Simulation/ and Preprocessor/ subdirs
- Integration tests (roundtrip, preprocessor/simulation runs) live in `tests/integration/`

### Calibration Pipeline
`calibration/` modules provide IWFM2OBS and CalcTypHyd functionality:
- `model_file_discovery.py` — `discover_hydrograph_files()` parses simulation main file → component main files → `.out` file paths and hydrograph metadata (bore IDs, layers, coordinates). Uses `iwfm_reader` utilities.
- `obs_well_spec.py` — `read_obs_well_spec()` reads multi-layer well specification files (name, x, y, element, screen top/bottom).
- `iwfm2obs.py` — Core interpolation (`interpolate_to_obs_times`, `interpolate_batch`, `compute_multilayer_weights`, `compute_composite_head`, `iwfm2obs`), plus integrated workflow (`iwfm2obs_from_model`) that auto-discovers `.out` files, reads them via `IWFMHydrographReader`, interpolates, and writes multi-layer outputs (`write_multilayer_output`, `write_multilayer_pest_ins`). Follows the IWFM fork's IWFM2OBS (d36a63f): a multi-layer well is one hydrograph line per layer with the same NAME (or former `NAME%k`) → series `NAME%k` (`hydrograph_series_ids`); subsidence layers of a name are summed per time step; a weighted layer without a hydrograph is an error; `read_iwfm2obs_config` reads the new multi-layer block (well file + FACTXY) and the former one (elements/nodes/strat/GW main); ResultsExtract input files can replace GW/subsidence hydrographs (`results_extract_inputs`). Model values are dated by the date of their `.out` time stamp (`IWFMHydrographReader.dates`: `09/30/1974_24:00` → 09/30/1974), as the fork's IWFM2OBS does; never count steps from the start date (the first GW row is the initial state). Relative paths in an IWFM2OBS input file are taken from the current directory (`read_iwfm2obs_config(base_dir=)`); with the former multi-layer layout FACTXY is the node file's FACT. Checked against the fork's IWFM2OBS on C2VSimFG (all 820,672 shared values agree). Layer expansion via `expand_obs_to_layers`, deduplication via `deduplicate_smp`.
- `calctyphyd.py` — Typical hydrograph computation by cluster. Config file parsing (`read_calctyphyd_config`, `CalcTypHydFileConfig`), Fortran-matching time-series output (`compute_typical_hydrographs_timeseries`), PEST `.out`/`.ins` writer (`write_pest_output`), date-range filtering, header-aware `read_cluster_weights(n_clusters=)`.
- `clustering.py` — Fuzzy c-means clustering of observation wells.
- `io/hydrograph_reader.py` — `IWFMHydrographReader` reads IWFM `.out` files. `get_columns_as_smp_dict()` bridges `.out` data to the interpolation pipeline as `SMPTimeSeries` dicts.
- `cli/iwfm2obs.py` — CLI subcommand with explicit SMP mode (`--obs/--sim/--output`), model-discovery mode (`--model`, `--obs-gw/--output-gw`, `--obs-stream/--output-stream`, `--well-spec`, `--well-factxy`, `--results-extract-gw`, `--multilayer-out/--multilayer-ins`), IWFM2OBS input file mode (`--config iwfm2obs.in`), and `--deduplicate-smp` mode.

### PEST++ Integration
`runner/pest*.py` modules provide parameter estimation workflow:
- Template/instruction file generation
- Parameter bounds and groups
- Observation management
- Ensemble methods (prior/posterior)

## Versioning and Build

Version is derived from git tags via [hatch-vcs](https://github.com/ofek/hatch-vcs) — no hardcoded version string. `src/pyiwfm/_version.py` is auto-generated and gitignored.

- Tagged commit `v1.0.4` → version `1.0.4`
- 3 commits after tag → `1.0.5.dev3+gabcdef1`
- Release: `git tag -a v1.0.4 -m "Release v1.0.4" && git push && git push origin v1.0.4`

`hatch_build.py` is a custom build hook that auto-builds the React frontend during `hatch build` (requires npm; falls back to pre-built assets).

## CI/CD Pipeline

CI runs on every push/PR to `master` and `next` (`next` is the v2.0 development branch; see `.github/workflows/ci.yml`):
1. **Lint** — `ruff check` and `ruff format --check` (Python 3.12)
2. **Typecheck** — `mypy src/pyiwfm/` (Python 3.12)
3. **Test** — `pytest tests/unit/` on Ubuntu/Windows × Python 3.10–3.14; coverage on 3.12/Ubuntu (coverage `fail_under = 70`)
4. **Docs** — Sphinx build; **webapi-smoke** — `tests/unit/test_webapi_smoke.py` on Ubuntu/Windows × 3.10–3.14
5. **Integration** — `pytest tests/integration/` with `.[all,dev]` on Ubuntu and Windows (caches the IWFM sample model and executables). Windows runs IWFM (`-m "not roundtrip"`; the 30-year roundtrip is left to local `pytest -m roundtrip`); on Linux the IWFM runs skip

**Publish** (`publish.yml`): triggered by `v*` tags — builds with `hatch build`, publishes to PyPI, and pushes Docker image to Docker Hub.

All lint, typecheck, and unit test jobs must pass before merge. Run `ruff check src/ tests/ && ruff format --check src/ tests/ && mypy src/pyiwfm/ && pytest tests/unit/` locally to verify before pushing.

## Code Style

- Python 3.10+ with type hints required (mypy strict mode)
- Line length: 100 characters
- NumPy-style docstrings
- Uses 1-based IDs to match IWFM Fortran conventions
- Pre-commit hooks: trailing whitespace, end-of-file-fixer, check-yaml, check-toml, check-added-large-files, ruff lint/format, mypy
- Ruff rules: E, W, F, I (isort), B (bugbear), C4 (comprehensions), UP (pyupgrade), NPY

## IWFM Domain Conventions

- All node/element/reach IDs are 1-based (Fortran convention)
- Datetime format in IWFM files: `MM/DD/YYYY_HH:MM` (note `_24:00` means end of day → next day 00:00)
- C2VSimFG CRS: UTM Zone 10N, NAD83, US survey feet (`+proj=utm +zone=10 +datum=NAD83 +units=us-ft +no_defs`). This is NOT EPSG:2227.
- Monthly budget timesteps (`1MON`) vary 28–31 days; use `dateutil.relativedelta`
- Stream `StrmNode` often has `x=0, y=0`; look up coordinates via `node.gw_node` → `grid.nodes[gw_node].x/y`

## TypeScript / Frontend Notes

- TypeScript strict mode enabled: unused imports/variables cause build failures (TS6133)
- Target is ES2020 — `new Map<K,V>()` with generics may not work; use `Record<string, T>` for caches
- Plotly title objects must use `{ text: 'Title' }` format, not bare strings
- All API responses should be typed; see existing patterns in `api/client.ts`
- Build step is `tsc && vite build` — TypeScript errors block the build

## Optional Dependencies

Core dependencies include matplotlib, geopandas, shapely, and pyogrio (always installed). The following extras have optional imports — handle ImportError gracefully:
- `mesh`: triangle, gmsh
- `viz`: vtk
- `webapi`: fastapi, uvicorn, pydantic, pyvista, vtk, pyproj, python-multipart
- `dss`: bundled HEC-DSS 7 C library (`io/dss/lib/hecdss.dll`) with ctypes wrapper. On Linux, build `libhecdss.so` from source via `dss-build/` (see `dss-build/build_hecdss.py`). Set `HECDSS_LIB` env var to override library path.
- `pest`: scipy
