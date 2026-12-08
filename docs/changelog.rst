Changelog
=========

All notable changes to pyiwfm will be documented in this file.

The format is based on `Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_,
and this project adheres to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_.

[Unreleased]
------------

Added
~~~~~

- **Eleven more verification benchmarks**, run against IWFM 2026.0.1848
  and the IWFM fork (2bf9da9); every one agrees with its analytical
  solution on both builds, to round-off where IWFM's time stepping is
  exact for the problem:

  - Lakes (v4.0 and v5.0, built in Python): lake-aquifer exchange through
    the bed (two linear reservoirs), a perched lake draining to its bed,
    rain, evaporation and drying, spill above the v4.0 maximum elevation,
    and a v5.0 linear outflow rating (a linear reservoir).
  - Confined to unconfined storage under uniform pumping (IWFM caps the
    confined storage ``Ss b`` at Sy).
  - Method of manufactured solutions: second-order convergence of the
    steady head with mesh spacing.
  - Campbell gravity drainage of the root zone (closed form; IWFM
    2026.0.1848's fast exp makes it 1.4% off, the known
    ``fast-exp-kunsat`` bug).
  - Linear-reservoir recession of a small watershed's aquifer.

Fixed
~~~~~

- **Lake files of a model built in Python run in IWFM.** The preprocessor
  lake file always said ``#4.0`` (IWFM stops unless it matches the
  simulation's lake version); v4.0 lakes got no maximum lake elevation
  file (``LakeComponentWriter`` now writes one record of each lake's
  ``max_elevation``); the v5.0 lake main file was written in a layout
  IWFM cannot read (rating-table factors before the lake parameters, a
  rating-point count among them). It now follows DWR's template, and a
  v5.0 lake without an outflow rating table is an error.
- **Lake bed conductivity and thickness keep their digits** (they were
  written with one decimal: 0.04 became 0.0).
- **The v5.0 lake main file is read as IWFM reads it**: no maximum
  elevation file line and no ICHLMAX column (the reader shifted every
  value by one line and lost the lake parameters). Outflow rating tables
  are kept on each ``Lake`` when a model is loaded.

[2.0.0b1] - 2026-12-03
----------------------

Added
~~~~~

- **Five more verification benchmarks** (``pytest -m verification``), run
  against IWFM 2026.0.1848 and the IWFM fork (56b83ef):

  - Neuman & Witherspoon (1969) / Hantush (1967): two confined aquifers
    coupled through an aquitard, one pumped; drawdown in both and the
    leakage through the aquitard.
  - Hantush (1967): the head mound under recharge over a rectangle.
  - Ferris (1951): a sinusoidal boundary head damps and lags into the
    aquifer (from rest; IWFM's time stepping damps it at first order in
    the step, so the benchmark uses 5-minute steps).
  - Hall & Moench (1972): a step rise in stream stage through a streambed
    of finite conductance; heads and the stream's loss.
  - Bear & Jacob (1965): particle travel time to a well in steady radial
    flow. IWFM's particles travel twice as fast (the known nodal-velocity
    bug, strict xfail).

  All but the last agree with the analytical solutions on both builds.
  The analytical solutions (``tests/integration/analytical.py``: K0 to
  ~1e-15, Stehfest inversion, the two-aquifer modes in closed form) have
  their own fast tests (``tests/unit/test_benchmark_analytical.py``).
- **Root zone from Python.** A model built in Python can now carry a
  complete native/riparian root zone that IWFM runs (v4.12 and later):

  - ``RootZone.precipitation`` and ``RootZone.evapotranspiration``
    (``ClimateSeries``, rates per day, written as the Simulation's
    ``Precip.dat`` and ``ET.dat`` as depths per data interval).
  - ``RootZone.native_riparian_areas`` (``LandUseAreaSeries``, written as
    the native/riparian area file).
  - The root zone main file names the land-use files written for the model
    (before, only files copied from a source model), leaves the return
    flow, reuse and irrigation period files blank without ag or urban land,
    and gets a surface flow destinations file (outside the model).
  - Model metadata ``rootzone_convergence`` and ``rootzone_max_iterations``
    set the root zone solver.
  - An unsaturated zone built in Python is now named in the Simulation main
    file (it was written but not referenced).

- **Verification benchmarks: root zone and unsaturated zone**, on
  2026.0.1848 and the fork, with root zones built in Python:

  - SCS curve number with the HELP soil-moisture modification: storm runoff
    for two curve numbers, two initial abstraction ratios and a wet soil,
    exact to 1e-9.
  - FAO-56 soil water depletion (p = 0.5, IWFM's ET reduction): within
    0.5% of the water above the wilting point with hourly steps; daily
    steps lag by ~11% (first order in the step).
  - Kinematic wave in the unsaturated zone: a step in percolation through
    100 ft of vadose zone; the column stores ``(theta2 - theta1) L`` (to
    1e-6) and the front arrives at ``L dtheta / dq``.

- **Verification benchmarks: subsidence and solute plumes**, run on
  2026.0.1848 and the fork:

  - Helm (1975): a delay interbed under a head declining for 100 days
    (inelastic; compaction lags the decline) and under a 50-day head
    oscillation (elastic, damped and lagged): Terzaghi responses superposed
    on IWFM's daily heads, within 0.6% of the final compaction and 2% of
    the elastic amplitude.
  - Leake & Prudic (1991) IBS1 (subsidence v4.0, no-delay interbeds):
    decline, recovery and further decline past the preconsolidation head,
    within 0.2%.
  - Javandel & Tsang (1986): the capture zone of a well in uniform flow
    with IWFM particle tracking. Particles inside the capture boundary end
    at the well, those outside pass it, and paths keep their stream
    function (within 2.4 ft of a 435 ft half-width). The travel time is a
    strict xfail on 2026.0.1848 (``nodal-velocity``: particles twice as
    fast; streamlines are unaffected).
  - Wilson & Miller (1978) / Wexler (1992): the 2-D plume from a
    continuous point source (longitudinal and transverse dispersion),
    within ~1% rms of the peak at IWFM's velocity; mass conserved.

- **Verification benchmarks 6-13** (steady flow, boundaries and
  streams), run on 2026.0.1848 and the fork:

  - Thiem (1906): steady radial flow to a well, the edges held at the
    Thiem head.
  - Dupuit-Forchheimer: steady unconfined flow between two heads, with and
    without recharge (IWFM's saturated-thickness transmissivity gives the
    parabola to the output's three decimals).
  - Image wells: a well 500 ft from a no-flow edge and from a fixed-head
    line (Theis superposition, within 1.8%).
  - Theis recovery (Cooper & Jacob 1946): drawdown and residual drawdown
    with a time-series specified flow switched on and off.
  - Hooghoudt / Donnan: the water table between parallel tile drains on
    the impervious base under recharge, raised at the drain by its
    conductance; drain outflow equals recharge.
  - Glover & Balmer (1954): stream depletion by a well next to a fully
    connected stream (Hunt's solution without streambed resistance).
  - Cooper & Rorabaugh (1963): bank storage from a flood wave in stream
    stage, through a streambed of finite conductance; heads and the
    stream's loss and gain.
  - Manning channel (stream v5.0): steady flow at Manning's normal depth,
    and the storage a step in inflow takes up (the kinematic wave's travel
    time). Official 2026.0.1848 doubles every v5.0 bed slope (strict xfail
    ``stream-v50-slope``); the fork fixed it in 1e0cc80 and passes.

- **Pumping and time-series boundary conditions from Python.** A model
  built in Python had no pumping data file (``TSPumping.dat``) and no BC
  time-series file (``BoundTSD.dat``): both were only copied from a
  source model. Wells and element pumping now get a pumping file from
  their ``pump_rate`` and ``pump_column`` (constant rates; pumping
  positive, recharge negative; ``pumping_records``), and
  ``AppGW.bc_time_series`` (``BCTimeSeries``: heads, or flow rates per
  day) is written as ``BoundTSD.dat``. Rates are written as volumes per
  data interval, as IWFM reads them.
- **IWFM2OBS input of the IWFM fork** (integrated-water-flow-model
  2026.0.1848.rev, commit d36a63f):

  - A well printed in several layers is one hydrograph line per layer
    with the same NAME; ``NAME%k`` still works. pyiwfm used to keep only
    the last layer of such a name. ``hydrograph_series_ids`` gives the
    series IDs (``NAME%k``, or ``NAME`` for a name in one layer).
  - Subsidence hydrographs of one name are summed over the layers at
    every model time step, so observations named ``NAME`` match.
  - ``read_iwfm2obs_config`` reads the new multi-layer block (observation
    well file, then FACTXY) as well as the former one (element, node,
    stratigraphy and GW main files). It also records whether a block's
    hydrograph line is ``AUTO`` or a ResultsExtract input file.
  - ``iwfm2obs_from_model`` takes ``well_coord_factor`` (FACTXY) and
    ``results_extract_inputs`` (ResultsExtract output in place of the
    model's GW or subsidence hydrographs; ``read_results_extract_input``).
    It loads the grid, stratigraphy and Kh from the model when a well
    file is given and they are not passed (``preprocessor_file``, or the
    preprocessor main file found next to the simulation folder; checked
    on C2VSimFG with its 15,927-well file). CLI: ``--well-factxy``,
    ``--results-extract-gw``.
  - ``pyiwfm iwfm2obs --config iwfm2obs.in`` runs an IWFM2OBS input file:
    each hydrograph block with its threshold (``AUTO``, a ResultsExtract
    input or a model SMP file), and the multi-layer target with the
    file's well file and FACTXY. Relative paths are taken from the current
    directory, as IWFM2OBS takes them (``read_iwfm2obs_config(base_dir=)``).
    Head differences and PEST instruction / PCF files are not produced.
  - With the former multi-layer layout, FACTXY is the FACT of its node
    file: the former IWFM2OBS used the node coordinates without FACT, so
    the well X, Y are in those units.
  - Checked against the fork's IWFM2OBS on C2VSimFG (12,208 wells,
    577 monthly steps): all 820,672 values both write agree to the
    output's two decimals. pyiwfm also writes 1,000 observations whose
    time and value run together in the SMP file (``00:00:0084.478``),
    which pyiwfm reads by column and the fork skips.
- **Interbed Kv time unit (TUNITKV)** for subsidence v5.0, read and
  written as the IWFM fork does from commit 918a192: an optional line
  after the conversion factors. ``SubsidenceConfig.kv_time_unit``,
  ``subsidence_config_from_nodes(kv_time_unit=...)``. It is written only
  when set, because DWR's IWFM cannot read it. Before this change, reading
  a fork file that had the line failed with ``ValueError``.
- **Stream inflows from Python** (``StreamInflow``, ``AppStream.inflows``,
  ``AppStream.add_inflow``). A model built in Python had no way to give a
  stream an inflow: the Stream main file only named an inflow file copied
  from a source model. Inflows are now set as rates per day, constant or
  as a series, and ``write_model`` writes the inflow file. IWFM reads each
  value as the volume for the data interval ending at its time stamp
  (or, with a single record, per simulation time step), so the writer
  scales each record by its period, calendar months included, and writes
  constant inflows as one record per simulation time step. Series must be
  evenly spaced at an interval IWFM recognizes; anything else is rejected.
  Inflows set on the model take precedence over a source inflow file.
- **IWFM 2026.0.1848 Simulation main file support** (P0 of the IWFM 2026
  work). The file-name block is now counted the way IWFM counts it, so 11,
  12 or 13 lines are accepted. Slot 13 is the transport component main
  file, read into ``SimulationConfig.transport_file``. Before this change
  every 2026 main file failed with ``ValueError`` because the blank slot 13
  was read as BDT. The writer and template emit slot 12 (KC) and slot 13
  only when they are set, so files stay readable by IWFM 2025 executables.
- **RESTART = 2** (start at BDT using the restart binary file as initial
  conditions) is accepted. RESTART is validated against {0, 1, 2}, as
  IWFM 2026 does.
- **KOPTDV 110 / 111** (hold short diversions while pumping is adjusted,
  integrated-water-flow-model fork 2026.0.1848.rev) are accepted.
  KOPTDV is validated against {0, 1, 10, 11, 110, 111}, and 100 / 101 are
  rejected with "use 110 or 111".
- **Full IWFM budget column titles.** ``BudgetReader.get_column_titles()``
  returns the titles IWFM prints in its budget tables, with the balance
  markers ``(+)``, ``(-)`` and ``(=)``. ``get_column_headers()`` still
  returns the short DSS names (``BEGIN_STORAGE``, ``AG_BGN_MS_STOR``).
- **Storage Change charts for more budgets** in the viewer: each root zone
  land use (soil moisture plus pond storage, reported separately since
  IWFM 2026), lakes and the unsaturated zone. Previously only the
  groundwater budget had one.
- ``pyiwfm.io.budget.build_water_balance`` builds the model-wide flows
  between components that the viewer's Sankey diagram draws.
- **Web viewer support for the IWFM 2026 features:**

  - Overview: an "IWFM Version Features" card. It shows which 2026 and
    fork inputs the model uses and where each is set (for example the
    Simulation main file's 13th input file for transport), the minimum IWFM
    build it needs (``/api/model/iwfm-features``) and compatibility
    warnings. Overview cards in a row now share its height.
  - Results Map, transport overlay: domains, sources, a concentration
    layer with layer selector, linear/log scale and a fixed colour scale,
    and particle paths (``/api/transport/*``). IWFM records no
    concentration unit (the output is the input unit times FACTCONC), so
    the legend shows a unit label typed in the controls, kept between
    visits.
  - Results Map: one time slider (and play button) for heads, drawdown,
    subsidence, concentrations and particle paths. Each shows its latest
    output at or before the slider's date, concentrations none before
    their first output, and particles their path so far with a dot where
    each is.
  - Results Map: a "Root Zone Parameter" colouring for initial
    abstraction, root-depth scaling and curve numbers
    (``/api/rootzone/parameter-map``).
  - Diagnostics: a "Supply adjustment" section listing the steps that hit
    MXITERSP with demand unmet, and the held-diversions note.
  - Fixed: a missing hook dependency could leave the subsidence colouring
    stale.
- **Web viewer on narrow screens and phones:** below 900 px the page tabs
  become a hamburger menu that lists the pages vertically (Overview could
  scroll out of reach), and wider screens get scrollable tabs. The control
  panels of the 3D Mesh, Results Map, Budgets (with its location map) and
  Z-Budgets tabs collapse to a thin strip, remembered per panel; on narrow
  screens they open as a bottom sheet from a floating button. Charts get a
  compact layout there (no floating toolbar, smaller fonts), the detail
  drawers fill the screen width, and the 3D view now redraws when its panel
  is collapsed or opened.
- **Plots for the IWFM 2026 features** (``pyiwfm.visualization``):

  - ``plot_transport_setup``: mesh, transport domains and solute/particle
    sources, for checking input;
  - ``plot_concentration_map``: one layer at one time, linear or log
    scale;
  - ``plot_concentration_timeseries``: the grid point nearest a location;
  - ``plot_particle_paths``;
  - ``plot_rootzone_parameter_map`` / ``rootzone_element_values``: element
    maps of initial abstraction, root-depth scaling or curve number, as
    the values IWFM actually uses;
  - ``plot_budget_balance_check``: percent mass-balance error over time
    from ``check_budget_balance``.
- **IWFM fork 2026.0.1848.rev features** (P3), supported as normal
  features:

  - ``PUMPDIST`` / ``PUMPDISTFL`` after ``PUMPOUTFL`` in the pumping main
    file. They select the heads used to split pumping among element nodes
    and are read, preserved and written only when present.
  - ``pyiwfm.io.groundwater.pump_dist`` reads and writes the
    pumping-distribution heads file.
  - The simulation messages parser reports the fork's MXITERSP
    supply-adjustment warnings
    (``SimulationMessagesResult.supply_adjustment_limits``: step, date,
    shortage count and total) and the hold-diversions note
    (``diversions_held``).
- **Runner success detection.** Official IWFM exits with status 0 even
  after a fatal error (the fork exits 1). ``IWFMRunner`` results now fail
  when the messages file has a ``* FATAL:`` block, and list the fatal
  messages first in ``errors``. A messages file left by an earlier run is
  ignored.
- Loading a root zone v5.0 model with more elements than subregions records
  a warning (``metadata["iwfm_compat_warnings"]``): official IWFM
  2026.0.1848 reads its element-keyed area files with subregion IDs and
  stops at the first time step. The fork reads them correctly, and pyiwfm
  reads them by element.
- **Transport component** (P2 of the IWFM 2026 work): new
  ``pyiwfm.io.transport`` package. It reads and writes all 8 transport
  input files (``read_transport`` / ``write_transport``):

  - transport main;
  - common data, including saved-flow settings;
  - porosity, dispersivity and initial concentration (option 1 or 2);
  - solute main;
  - Lagrangian solute;
  - particle tracking.

  It also reads the outputs:

  - ``read_concentrations`` (``.grid(t)`` gives (layer, row, column)
    arrays);
  - ``read_particle_paths``;
  - the groundwater Tecplot velocity file used as saved flow
    (``read_tecplot_velocities`` / ``iter_tecplot_velocities``).

  ``lagrangian_grid`` computes the concentration grid as IWFM builds it.

  The model loader fills ``IWFMModel.transport`` from Simulation slot 13,
  and ``CompleteModelWriter`` writes the component. Saved-flow and output
  file names keep their location relative to the source model. IWFM
  2026.0.1848 run on pyiwfm-written versions of the sample's Case 1
  (backward particle tracking) and Case 2 (solute transport) produces
  byte-identical outputs.

  The readers reproduce how IWFM reads these files and warn about its
  quirks (where the IWFM fork, ac66ffa, reads a file differently, the
  warning says which build does what):

  - option-2 (per node) layer rows: 2026.0.1848 reads two values and drops
    the first, the fork reads one; the writer gives the value twice, which
    both read the same way (benchmark
    ``test_transport_node_tables_read_as_written``), and the reader accepts
    both layouts;
  - DX/DY are swapped in the grid counts (2026.0.1848; the fork uses them
    as given and writes cell centres);
  - FACTHD: 2026.0.1848 does not scale the heads and uses FACTHD only for
    the velocity cap and as the ft/m flag of its log labels; the fork
    multiplies the saved heads by it and refuses FACTHD <= 0 (write 1.0,
    which both read the same);
  - in 2026.0.1848 only (fixed in the fork): the ROW/COLUMN header labels
    are swapped, a zero dispersivity ratio closes the solute file, the
    source Z check re-tests X, and the transport BDT only sets the step
    count;
  - in both builds: tokens are truncated to 16 characters, and TRACKTYPE
    is case-sensitive and cut to 8 characters;
  - 2026.0.1848 cuts names at the first ``/``; the fork refuses a name
    that starts with ``/``.

  Where IWFM itself stops, pyiwfm raises ``FileFormatError`` with IWFM's
  message.
- **Root zone v4.13 land-use files** (P1 of the IWFM 2026 work). Before
  this, pyiwfm could not read v4.13 non-ponded, ponded, urban or
  native/riparian files. The v4.x readers and writers now handle:

  - ponded NRICE / NREFUGE with their crop codes;
  - native/riparian NNTV / NRPN with codes and per-category root depths,
    curve numbers and pointers;
  - crop/habitat coefficient (ICCFF) column pointers;
  - ponded application water with one column per crop.
- **Initial abstraction** (the SCS curve-number lambda, IWFM default 0.2):

  - the optional FIA section of v4.13 ag files;
  - the urban and native/riparian IA columns, which IWFM detects from the
    column count for v4.1–v4.13.

  ``effective_*_initial_abstraction`` return the values IWFM actually
  uses: urban IA ≤ 0 and native IA < 0 fall back to 0.2.
- **Root-depth scaling factors** (v4.1–v4.13) in all four land-use files.
  As in IWFM, a missing, short or malformed table means no scaling, and
  ``IE = 0`` or a duplicate element is an error.
- Warnings for inputs IWFM accepts but that are probably mistakes:

  - IA outside [0, 1);
  - scaling factors ≤ 0;
  - FIA other than 0 or 1;
  - curve numbers outside 0–100 (IWFM 2026 rejects these);
  - a curve number of 0.

  The model loader passes the root zone version to the land-use readers.
  ``LineBuffer`` gains ``tell()`` / ``seek()``.

- **Numba JIT kernel for the calibration FE-interpolation hot path**.
  New ``pyiwfm.calibration._kernels`` module hosts both a pure-numpy
  fallback (always available) and a ``@numba.njit(cache=True)`` JIT
  kernel that activates when ``numba`` is installed. ``ResultsExtractor``
  and ``HeadAllExtractor`` route through the kernel automatically;
  no caller code change is needed. Synthetic benchmark on a
  5,000-location workload: pure-numpy 32 ms/frame → Numba 78 μs/frame
  (~400× speedup). Closes most of the gap to the Fortran
  ``ResultsExtract.exe`` reference implementation for the heaviest
  pyiwfm-native workloads. Opt-in via ``pip install pyiwfm[fast-calib]``
  (the ~50MB ``numba`` install is not in the default install path so
  users who never run results_extraction don't pay the cost).
  Numerical equivalence between numpy and Numba paths is verified by
  ``tests/unit/test_calibration_kernels.py``. See
  ``docs/user_guide/calibration.rst`` § Performance for the
  three-engine story (pure-numpy / Numba / FortranBackend).

Fixed
~~~~~

- **IWFMRunner answers IWFM's file prompt with a bare name**: IWFM reads the
  main (or budget) file name list-directed, where ``/`` ends the value, so an
  absolute Unix path came back blank and every run failed on Linux. A file in
  the working directory is now sent by its name alone, any other file by its
  path relative to the working directory (the IWFM fork refuses a name that
  starts with ``/``). Benchmark timeouts can be stretched with
  ``IWFM_BENCHMARK_TIMEOUT_SCALE`` (debug/coverage builds).

- **Groundwater main file: return flows and Kh anomalies.**

  - The return-flow section is optional in IWFM, which probes for it. The
    reader took the line after the Kh anomalies as IFLAGRF in every file,
    so in a file without it FACTHP became the flag and the initial heads
    were misread. It now tells the section apart as IWFM does (an integer
    flag, then FACTHP and a heads line; ``1.0`` is not a flag), and reads
    the per-node destinations that follow IFLAGRF = 1
    (``GWMainFileConfig.return_flow_destinations``). The writers write
    them back; IFLAGRF = 1 without destinations is written as 0.
  - Kh anomaly rows are written as IWFM reads them, ``IC IEBK BK[1..NL]``
    (the IC column was missing), with FACT 1.0, since the stored values
    already include the source's FACT (it was applied twice).
  - ``write_gw_main_file`` wrote files IWFM could not read. It swapped the
    aquitard and aquifer Kv columns, wrote one time unit where IWFM reads
    three, and left out the anomaly FACT/TUNITH lines and IFLAGRF. It also
    applied FACTXY to hydrograph coordinates twice, wrote node-number
    hydrographs as x-y ones, and wrote no comment line to end the
    per-node parameter block. Its output now reads back unchanged
    (``tests/unit/test_gw_return_flow.py``).

- **CalcTypHyd output header**: the file label is right-justified in 40
  columns, as the Fortran ``(A14,A12,A40)`` writes it. The docstring of
  ``write_pest_output`` now says that the ``.ins`` files are pyiwfm's
  addition (the Fortran program writes only ``.out`` files).

- **Models written on Linux could not be read by IWFM.** File names were
  written with the OS separator (``ModelWriteConfig.get_relative_path``,
  ``format_iwfm_path``, the ``iwfm_path`` template filter,
  ``write_file_reference``, and file names read from a source model), so
  on Linux they held ``/``, where IWFM ends a value. File names are now
  written with ``\`` on every OS (``io.ascii.writer.to_iwfm_path``); on
  Windows nothing changes except that ``write_file_reference`` and the
  ``iwfm_path`` filter no longer turn ``\`` into ``/``.
- **Concentration output of the IWFM fork.** The fork (56b83ef) labels
  the transport grid's x index ``COLUMN`` (2026.0.1848: ``ROW``) and writes
  cell centres instead of corners; ``read_concentrations`` read its grid
  transposed. Grid indices now come from the coordinates.
- **IWFM bug found by the benchmarks** (``KNOWN_IWFM_BUGS``,
  ``outflow-storage-cap``): IWFM caps a specified outflow, and pumping, at
  a node to the node's storage, (head - bottom) x Sy x area, every time
  step, even in a confined, full layer that its neighbours resupply. The
  delivered rate then depends on the step length and on Sy (a well on a
  100 ft mesh with daily steps delivers 100,000 of 1,000,000 cu.ft/day),
  silently for boundary conditions. Official 2026.0.1848 and the fork.
- **IWFM bug found by the benchmarks** (``ts-flow-bc-first-step``): the
  first time step of a time-series specified flow is converted twice from
  the BC file's time unit (1/24 of the record with ``TUNIT`` 1DAY and
  hourly steps): IWFM applies the first record at start-up and then
  converts all specified flows to the time step. Official 2026.0.1848 and
  the fork.
- **A model read from IWFM files and written back with every component
  regenerated now runs and reproduces its results.** The sample model,
  rewritten by pyiwfm from the loaded data (nothing copied but time
  series), gives every budget of the original run within 2e-6 (new test
  ``test_regenerated_sample_matches``). Fixed on the way:

  - Lakes: the lake main file was not read when the preprocessor already
    defined the lakes, so its bed parameters, columns, maximum-elevation
    file and initial elevations were lost (the regenerated model named a
    maximum-elevation file that was never written). Lake initial
    conditions are now read (they were never parsed) and written at full
    precision (1 decimal before).
  - Root zone: the land-use sub-files (non-ponded, ponded, urban,
    native/riparian) keep the source model's names. An unchanged root zone
    gets them copied verbatim; an edited one gets them regenerated. Either
    way the data files they name (areas, root depth fractions, population,
    ...) are copied into the saved model. Regenerated sub-files used to name
    those files, and their budget outputs, by absolute path inside the
    source model, so running a saved copy wrote into the source model's
    Results folder. The generic moisture and ag water demand files and the
    area scaling output were written blank (the ag demand file was copied
    over the surface flow destinations file); each is now copied and named.
  - Small watersheds: the budget and final results outputs were named by
    absolute path inside the source model; they are now relative to the
    Simulation folder.
  - New test ``test_saved_sample_matches``: the sample saved unchanged runs
    and matches. Neither it nor the regenerated model may name the source
    model's folder in any input file.
- **fast-exp-kunsat (IWFM bug) is much larger for van Genuchten soils**:
  IWFM's FEXP makes Campbell's conductivity up to 6% high, but in van
  Genuchten's ``1 - (1 - r^(1/m))^m`` the cancellation amplifies it:
  conductivity is ~40% low up to field capacity (sample soil: x0.56-0.59 at
  moisture 0.05-0.20, x0.71 at 0.30). Found by the IWFM fork (exact EXP).
  New benchmark ``test_unsaturated_conductivity_is_van_genuchten`` (strict
  xfail on 2026.0.1848: steady moisture 0.293 instead of 0.277) and
  ``analytical.van_genuchten_conductivity`` / ``van_genuchten_moisture``.
- **Small watersheds**: a watershed built in Python is named in the
  Simulation main file. Curve numbers were multiplied by FACTCN on reading
  and divided on writing (FACTCN scales IWFM's retention, not the curve
  number), so loaded watersheds reported CN/12 and Python-built ones were
  written with CN x 12 (negative retention, negative runoff); all values
  keep their precision (4 decimals before). New benchmark: SCS runoff of a
  watershed reaching the stream.
- **Stream v4.1, v4.2 and v4.21**: the preprocessor stream file always
  said ``#4.0`` (IWFM picks the stream class from it); v4.1 bed parameter
  rows were written in the v4.2 layout (IWFM read them shifted) and v4.21
  rows (``IR IGW CSTRM DSTRM``) in the v4.2 layout; the wetted perimeter
  column of v4.1/v4.21 rating tables was dropped
  (``StreamRating.wetted_perimeters``). All four versions now give the v4.0
  results (new benchmark).
- **Unsaturated zone parametric grids** (NGROUP > 0) are kept and written
  back (the grid data and initial conditions were lost). Official IWFM
  2026.0.1848 cannot run parametric unsaturated zone input (3 conversion
  factors passed where 6 are needed; fixed in the fork, c59fd94).
- **PreProcessor main file**: titles, KOUT, KDEB and the output units are
  read and written back (``read_preprocessor_settings``); they were
  hard-coded.
- **Models with wells could not be run.** The model writer wrote the well
  file in a layout IWFM does not read (one factor instead of FACTXY, FACTR
  and FACTLT; ``ID ELEM X Y RBOT RTOP ICOL NAME`` rows) and without the
  wells' pumping settings, and both pumping files without their element
  groups (pumping delivered to an element group pointed at nothing). Both
  files are now written in IWFM's layout with the per-well settings and the
  groups (``AppGW.well_element_groups`` / ``element_pumping_groups``, now
  kept when a model is read); fractions and layer factors keep their
  precision (4 decimals before). New benchmark: the Theis well as an IWFM
  well.
- **General-head and constrained general-head boundary conditions were
  dropped on writing.** Their files were never written and the BC main file
  named neither; a general-head BC's time-series column was lost on
  reading. Both are written now (factors and time units of the source
  model, or 1 and 1DAY), heads and flows at full precision. New benchmark:
  steady flow through a general-head boundary and a constrained one whose
  cap binds.
- **Subsidence v4.1 and v5.1 (IWFM fork) files were shifted by a line**:
  the subsidence-at-all-nodes output line after the version was not
  written, so IWFM read every later value one line off.
- **Texture2Par could not write its files.** ``write_groundwater_file``,
  ``write_subsidence_file``, ``write_unsaturated_file``,
  ``write_rootzone_file``, ``write_streams_file`` and
  ``write_small_watersheds_file`` called readers and writers with arguments
  they do not take (and a reader that does not exist), hidden by
  ``type: ignore``. Each now copies the template file and replaces only its
  parameter table, as the Fortran Texture2Par does: aquifer Kh, Ss, Sy, Kv
  and aquitard Kv per node and layer; subsidence SCE/SCI (v4.0 and v5.0);
  unsaturated zone porosity, pore size index and K; root zone WP, FC, K and
  ponded K (v4.0 to v4.13); streambed conductivity times a per-reach
  multiplier (v4.0 to v5.0); small watershed SWKS/GWKS. Values are written
  as the file holds them (before its conversion factors); a table that is
  not found (e.g. parametric grids) raises ``ValueError``.
- **IWFM bug found by the benchmarks** (``fast-exp-kunsat``): IWFM
  evaluates the unsaturated hydraulic conductivity (Campbell and van
  Genuchten, root zone and unsaturated zone) with a bit-level exp
  approximation that is never low and up to 6.1% high, so percolation is
  up to ~6% too high for a given moisture. Official 2026.0.1848 and the
  fork.
- **Native/riparian vegetation files without IA.** Element rows of a v4.1
  to v4.12 file were written with 5 columns (no ISTRMRV) unless IA or a
  stream node was given; IWFM reads 6. Rows now follow the version (5
  columns for v4.0/v4.01 only). Land-use sub-files name their area files
  relative to the Simulation folder, where IWFM resolves them (before:
  relative to the sub-file's folder).
- **Unsaturated zone parameters lost precision**: layer thickness,
  porosity, pore size index and initial moisture were written with 4
  decimals and the conductivity with 6 (1e-7 became 0).
- **Stream v5.0 models written by pyiwfm could not be run.** The
  preprocessor's stream file was always written in the v4.0 layout (with
  rating tables), and in the v5.0 stream main file INTRCTYPE was its own
  section after the bed parameter rows, where IWFM reads FACTN: IWFM read
  the cross sections shifted. The preprocessor stream file now follows
  ``stream_version`` (v5.0: no rating tables), INTRCTYPE is the 4th line of
  the bed parameter block, and the reader reads IWFM's v5.0 layout (it took
  FACTN for INTRCTYPE). Cross sections and initial conditions keep their
  precision (bottom elevations had 2 decimals; IWFM takes the bed slope from
  them), and the initial-condition time unit of a model is written.
- **Stream hydrograph type.** ``IHSQR`` was always written as 0 (flow), so a
  model printing stage hydrographs lost them on writing.
  ``AppStream.hydrograph_output_type`` (0 flow, 1 stage, 2 both) is read
  and written.
- **Tile-drain file with subsurface irrigation.** Each subsurface
  irrigation row was written as a Python dict, so IWFM could not read the
  file; tile-drain and subsurface-irrigation conductances were written
  with six decimals (``1.5e-7`` became ``0.000000``). Rows are now
  ``ID NODE ELEV COND`` and conductances keep their precision.
- **A run failed when IWFM printed non-UTF-8 text.** The runner decoded
  the executables' screen output as UTF-8 (Linux) or cp1252 (Windows), and
  IWFM's Windows opening banner is CP437 box drawing, so a run of an IWFM
  build that prints it on Linux stopped with ``UnicodeDecodeError`` before
  the model ran. Output is now decoded as UTF-8 with undecodable bytes
  replaced (``IWFMRunner``, the executable check and ResultsExtract).
- ``find_iwfm_executables`` also finds debug builds (``PreProcessor_d``,
  ``Simulation_d``, ``*_x64_D``), after the release names.
- **CI integration tests:** the pytest-xdist workers downloaded and
  unpacked the sample model into one cache at the same time, and one
  deleted the zip while others read it (``WinError 32``); they now take
  turns under a lock file and unpack into a folder that is renamed into
  place. The mutation round-trip tests looked for ``PreProcessor*.in``
  case-sensitively (pyiwfm writes ``Preprocessor.in``), and the sample
  model's full round-trip pipeline now skips where there is no IWFM build
  (Linux).
- **IWFM2OBS model values were dated one time step late.**
  ``iwfm2obs_from_model`` dated row ``i`` of a hydrograph file as the
  start date plus ``i`` steps (from an early version of the fork's
  IWFM2OBS), but the first row of a GW hydrograph file is the initial
  state at the start date. Each simulated value was compared with
  observations one step (C2VSimFG: one month) later. Rows are now dated
  by their time stamp (``09/30/1974_24:00`` is 09/30/1974), as the fork's
  IWFM2OBS has done since April 2026; ``IWFMHydrographReader.dates``.
  ``_compute_model_dates`` and ``_replace_timestamps`` are removed.
- **IWFM2OBS multi-layer target** (the same bugs were fixed in the fork's
  Fortran IWFM2OBS):

  - Observation wells whose names start with C (``C_349836N...``) were
    read as comments and dropped. The well file has no comment lines.
  - The well file's LAYER column (``k``: layer ``k`` only) was ignored by
    ``iwfm2obs_from_model``.
  - A layer a well screens but has no hydrograph for counted as a head of
    0. It is now an error naming the well and the layer. A name used
    twice for one layer, a duplicated well, a LAYER of 0 and a short row
    are errors too.
  - A screen with no transmissive overlap (e.g. in an aquitard) went to
    layer 1. It now goes to the layer nearest its mid point.
  - The CLI's ``--well-spec`` never averaged layers because it did not
    pass the grid, stratigraphy or Kh.
  - Observations whose hydrograph has a plain name (one layer) were
    dropped when other hydrographs used ``NAME%k``.
- **Root zone soil parameters lost precision when written**, for models
  read from files as well as built in Python: wilting point to one
  decimal (0.12 became ``0.1``), field capacity, porosity, pore size
  index and conductivity to two (a K of 0.0045 became ``0.00``), ponded
  conductivity, capillary rise and the precipitation factor to one. Tile
  drain, sub-irrigation and general-head conductances (six decimals) and
  Kh anomalies (four) had the same problem with small values. All are
  now written in full. The sample model's soil values are round
  numbers, which is why the round-trip tests did not catch it.
- **The subsidence initial-conditions file was not written.** The
  subsidence main file still named it, so IWFM failed to open it. It is
  now written next to the main file, and the main file points to it.
- **Subsidence v5.0 files were misread by IWFM.** pyiwfm read and wrote
  the interbed discretization length (SUBDZ) after the hydrograph output
  section; IWFM, and its manual, put it right after the output unit, so
  IWFM took NOUTS as SUBDZ and failed or misread the rest of the file.
  Both now follow IWFM. Subsidence parameters, parametric-grid values
  and initial conditions were written with fixed decimals (storage
  coefficients of 1e-6 as ``0.000001`` or, on parametric grids, ``0.0``);
  they are now written in full.
- **Stream bed parameters lost precision when written.** The Stream main
  writer rounded the bed thickness (and v4.0/v4.2 wetted perimeter) to a
  whole number and the conductivity to three decimals, so a 0.5 ft bed
  was written as ``0`` and a conductivity of 2e-4 as ``0.000``. They are
  now written in full. Found by the stream-depletion benchmark.
- **Models built in Python could not be run by IWFM.** Found by the new
  Theis benchmark, which writes a model assembled with pyiwfm's API and
  runs the official executables (models read from IWFM files took other
  code paths and were not affected, except where noted):

  - The Simulation main file referenced stream, root zone, irrigation
    fraction, precipitation and ET files for models without them. Those
    slots are now left blank when the file was not written.
  - ``Results/`` was not created; IWFM does not create folders for its
    outputs.
  - Default output names were written as ``../Results/...``. Official
    IWFM ends a value at the first ``/``, so it read ``..``. All writers
    now default to ``..\Results\...`` (stream, lake, root zone, small
    watershed and unsaturated zone writers too).
  - The GW main file was written from a template whose aquifer-parameter
    section IWFM and pyiwfm's own reader misread: six factor lines instead
    of IWFM's one ``FX FKH FS FN FV FL`` line, columns ordered Kh, Kv, Ss,
    Sy (so Ss was read as Sy), the aquitard Kv fixed at 0.1, all layers on
    one line, and ``DAY`` for ``1DAY``. It now uses the same layout as
    models read from files (time unit ``GWWriterConfig.aq_time_unit``,
    default ``1DAY``); the template is removed.
  - The specified-flow BC file had no time unit. Specified-flow and
    specified-head files wrote only the first node of each
    ``BoundaryCondition`` (all models) and rounded values to 0.1.
  - The BC main file omitted the ``BHYDOUTFL`` line when ``NOUTB`` = 0
    (IWFM always reads it) and named ``BoundTSD.dat`` without writing it;
    it is now named only when a boundary condition uses a time-series
    column or the model has the file.
- **Budget times were shifted by the computer's UTC offset**
  (``BudgetReader`` / ``ZBudgetReader`` ``get_values``, ``get_dataframe``
  and everything built on them, e.g. 8 hours in California). Naive
  date-times were converted with the local time zone and read back as UTC.
  CI runs in UTC, so tests did not notice. Times are now UTC epoch seconds
  (``pyiwfm.io.budget._utils.epoch_seconds``), and the viewer's
  diagnostics route reads them as UTC.
- **``PreprocessorBinaryReader`` could not read real IWFM
  ``PreProcessor.bin`` files** (it hit ``EOFError`` in the stream
  section). The layout now follows the IWFM Fortran writers section by
  section: element vertices are always ``Vertex(4, NElements)``; face
  records are interleaved per face (nodes, elements, length, boundary
  flag); the stream-lake connector's 2nd/3rd blocks are bypass→lake and
  lake→stream; the stream-GW connector includes ``rFractionForGW`` and
  the per-stream-node lists of versions 4.2/4.21; the lake-GW connector is
  per lake element (``NGWNode``, element, GW nodes, layers); lakes carry
  ``NElements``, ``NNodes``, area, outflow type/destination, nodes, node
  areas and an elevation-storage table (no max elevation); streams carry
  ``lRouted``, the 6-character rating-table time unit, per node ID,
  length, bottom elevation, rating table and upstream nodes, and per reach
  a 20-character name, end nodes, ``OutflowDestType`` + ``OutflowDest``
  and upstream reaches, for stream versions 4.0, 4.1, 4.2, 4.21 and 5.0;
  the matrix section is the component list, ``NJD``, ``iIndexDiag`` and
  ``JND``. Reach end nodes are returned as stream node IDs (raw indices
  kept), and ``IWFMModel.from_preprocessor_binary`` now uses the node,
  element and stream node IDs from the file instead of positions. The
  whole IWFM 2026.0.1848 sample binary now reads to EOF and matches the
  text model.
- ``CompleteModelWriter`` now preserves RESTART, ISTRT and the KC file
  (slot 12) on read → write. Before, the KC slot was never written and
  RESTART / ISTRT were reset to 0. The transport slot is omitted with a
  warning until the transport component writer lands.
- The keyword ``SimulationReader`` mapped both ``RESTART`` and ``ISTRT`` to
  ``restart_flag``. ``ISTRT`` now sets ``restart_output_flag``.
- ``roundtrip.config`` main-file discovery is case-insensitive and
  deterministic, and finds the 2026 sample's ``Simulation_Monthly_MAIN.IN``.
- Integration tests use the IWFM 2026.0.1848 sample model: new CNRA
  download, nested/any-depth archive layout, the official executables in
  ``SampleModel/Bin``, and a ``sample_simulation_main`` fixture.
- **IWFM's PreProcessor could not read models saved by pyiwfm that have
  streams or lakes.** The preprocessor writer used its own layouts:
  ``NREACH`` / ``UPNODE`` instead of IWFM's StreamsSpec, which has
  ``NRH``, ``NRTB``, the reach node table, the rating tables and
  ``NSTRPINT``; and ``LAKEID`` instead of ``ID TYPDST DST NELAKE
  IELAKE``. It also omitted the ``#4.0`` version line.

  - Unchanged models now get the original stream and lake files copied
    verbatim.
  - Edited or programmatically built models are written in IWFM's v4.0
    layout.
  - Reach outflow destinations (stream node or lake) and the rating-table
    factors (FACTLT, FACTQ, TUNIT) are now kept on load.
  - A loop bug that added only the first reach from the spec file is
    fixed.
- **Aquifer parameter edits were lost on save.** Models with a parametric
  grid kept writing the original grid after ``set_aquifer_parameter``. The
  edited node values are now written. The per-node layout used one line
  per node where IWFM expects ``ID PKH PS PN PV PL`` followed by one row
  per extra layer. Node values were also written next to the source's
  conversion factors, which would have scaled them twice; unit factors
  are now written.
- ``add_observation_well`` / ``remove_observation_well`` now persist: the
  groundwater writer writes the live hydrograph list, not the list
  captured at load.
- Subsidence parametric grids were written without the comment line IWFM
  needs after the node range, so IWFM stopped with "Node ID number 0".
- Saved models now include the DSS file their text time-series files refer
  to (DSSFL, e.g. ``TSDATA_IN.DSS``).
- Roundtrip pipeline: it uses the executables shipped in
  ``SampleModel/Bin``, and creates ``Results/`` in the baseline copy so
  IWFM can write its outputs.
- Budget column widths (``iColWidth``) with the wrong length or garbage
  values are dropped. Official IWFM 2026.0.1848 writes such lists for
  several tables, e.g. ``-1609490463`` in ``LWU_TO.hdf``.
- **v4.x non-ponded and ponded ag files written by pyiwfm could not be
  read by IWFM** when NBCROP = 0. IWFM always reads the two budget-file
  lines (``CLWUBUDFL``, ``CRZBUDFL``), and the writer left them out. The
  reader now consumes them as IWFM does, and the writer always writes them.
  Column pointer tables are written as integers.
- **Budget HDF attributes were partly ignored.** IWFM writes
  ``LocationData1%``-prefixed keys even when a file has a single
  location-data block, and the reader only looked for the prefix when there
  were several. Column types and widths were therefore never read from IWFM
  budget files. As a result ``get_dataframe(area_factor=...)`` scaled area
  columns (``AG_AREA``) by the volume factor. Both are now read.
- **Budget mass-balance check** (``check_budget_balance``, the viewer's
  sanity check):

  - It now uses IWFM's ``(+)``/``(-)``/``(=)`` markers and reproduces
    IWFM's own Discrepancy column to round-off for every budget. Before,
    ``Beginning Storage`` and ``Ending Storage`` matched no Begin/End
    pattern and were summed rather than differenced. Only one storage pair
    was supported, which broke the root zone budget with its several pairs.
  - ``Diversion Spills`` is counted as an inflow; it was taken as an
    outflow.
  - Budgets that are not mass balances (land & water use, diversion
    details) report ``method="none"`` instead of 100 % errors.
  - The keyword fallback handles any number of storage pairs.
- **Water balance Sankey** (``/api/budgets/water-balance``):

  - It reads each budget's sign markers and draws every flow between two
    components once, from the receiving budget. Negative net terms are
    drawn in reverse.
  - It uses the model-wide location (``ENTIRE MODEL AREA``) or sums all
    locations. Before, it used the first subregion only.
  - ``GW Return Flow`` is no longer matched as ``Return Flow``, and
    diversion spills flow into the streams.
  - Areas, storage, discrepancy and other non-flow columns are no longer
    drawn as flows.

Changed
~~~~~~~

- **Caches go to a ``pyiwfm_cache/`` folder** under the results directory
  (``model_cache.db``, ``*.head_cache.hdf``, ``*.hydrograph_cache.hdf``,
  ``*_area_cache.hdf``) instead of next to the source files. Override with
  ``--cache-dir`` or ``PYIWFM_CACHE_DIR``; caches in the old place are
  moved on first launch; ``pyiwfm cache clear`` removes them.
- **File names written on Linux are read back.**

  - Official IWFM ends a value at the first ``/``, and the fork (and
    pyiwfm's readers) at a ``/`` preceded by whitespace, so an absolute
    POSIX path (``/data/model/heads.bin``) came back blank.
  - The pumping main, groundwater main and root zone v4.x writers now
    write such paths relative to ``base_dir``, a new optional argument
    (the directory IWFM resolves names against). The shared helper is
    ``pyiwfm.io.ascii.format_iwfm_path``.
  - Relative paths and Windows absolute paths are written unchanged.
  - Readers also accept Windows separators on Linux
    (``Transport\TransportMain.dat``).
- **Type-checks with current numpy, pandas and matplotlib stubs**, as CI
  installs them.
- **Integration tests that run IWFM.**

  - ``tests/integration/test_iwfm2026_runs.py`` runs the official
    2026.0.1848 executables on a 2-year copy of the sample (about 2
    minutes). It checks:

    - budget balances against IWFM's Discrepancy columns;
    - that pyiwfm-written root zone v4.13 files reproduce v4.12 exactly,
      and change results when IA or scaling change;
    - byte-identical transport outputs from pyiwfm-written files;
    - the coupled transport Case 3;
    - the output readers;
    - that a fatal input error counts as a failed run.
  - ``tests/integration/test_iwfm_fork_runs.py`` (opt-in) runs the IWFM
    fork: PUMPDIST record and replay, KOPTDV 111 and exit status 1.
  - The full-length sample run now runs the PreProcessor first and
    requires a successful run. Before, it passed without running anything.
  - CI runs the integration tests on Windows too, where the official
    executables exist.
  - The sample model is downloaded from the ``iwfm-test-models`` GitHub
    release (DWR's zip, unmodified, checked against its SHA-256), with
    the CNRA portal as fallback.
- **Verification benchmarks** (``tests/integration/test_benchmarks.py``,
  marker ``verification``): models built with pyiwfm's API are written,
  run with IWFM and read back, and the results are compared with
  analytical solutions. First: Theis (1935) on a uniform 100 ft mesh,
  within 2.5 % of the analytical drawdown from 200 to 2000 ft, plus the
  hydrograph output and the hourly budget (about 20 s). Second:
  Hantush–Jacob (1955) leaky aquifer, two layers with a 10 ft aquitard
  (leakage factor 1000 ft), within 3 % of the analytical drawdown from
  200 to 3000 ft over 1–5 days, with the share of pumping taken from
  storage (``VerticalFlow.out``) within 0.005 of ``exp(-Tt/SB²)``
  (about 20 s). Third: Hunt (1999) stream depletion, a well 500 ft from
  a stream with streambed conductance 10 ft/day (stream v4.0); the
  depletion in the GW budget is within 0.005 of Hunt's solution from
  6 h to 5 days, and the stream reach budget shows the same exchange
  (about 20 s). Fourth: 1-D advection-dispersion with IWFM's Lagrangian
  solute transport (about 30 s). All released mass is on the
  concentration grid, and the profiles match the continuous-injection
  solution (Ogata–Banks with its second term's sign flipped, the exact
  counterpart of IWFM's mass-rate sources) within ~1.5 % rms *for the
  velocity IWFM computes*. That velocity is wrong, which a strict xfail
  records (see the IWFM issues below). Fifth: Terzaghi (1925)
  consolidation of a doubly drained 20 ft delay interbed (subsidence
  v5.0) after a 10 ft drop of the aquifer head; the compaction in the GW
  budget is within 1 % of ``U(cv t/H²)·Ss·b·Δh`` from day 5 (0.3 % rms),
  the released water leaves through the specified heads, and the
  subsidence hydrograph agrees with the budget (about 5 s).
- **Re-running the benchmarks against other IWFM builds.** The IWFM bugs
  the benchmarks found are listed in ``KNOWN_IWFM_BUGS`` and marked as
  expected failures, strict with the official executables (a fixed
  official build makes the test fail with ``XPASS(strict)``).
  ``IWFM_BENCHMARK_BIN`` runs the benchmarks with another build, for
  example the fork, with non-strict markers that report a fixed bug as
  ``XPASS``.
- **Subsidence from Python** (``subsidence_config_from_nodes``,
  ``AppGW.node_subsidence``). ``write_model`` now writes subsidence
  defined in Python, ``NodeSubsidence`` per node or the per-layer
  ``Subsidence`` records, in IWFM's v4.0 format, or v5.0 (delay
  interbeds) when ``kv_sub`` is given. It previously wrote a format IWFM
  cannot read, and only for ``AppGW.subsidence``. v5.0 initial interbed
  heads are read and written, in the main file (``initial_heads``) and in
  the initial-conditions file (``ic_initial_heads``); before, they were
  dropped.
- **IWFM 2026.0.1848 issues found by the transport benchmark** (in IWFM,
  not pyiwfm; recorded in tests and in write-time warnings):

  - Nodal groundwater velocities are twice the Darcy flux at interior
    nodes of a regular quad mesh and equal to it at boundary nodes
    (``ComputeVelocity`` in ``Class_GWZBudget.f90`` adds the full flux of
    the faces on both sides of a node). Solute transport, particle
    tracking and the velocity outputs use them.
  - The parcel layer search (``Get_LP_Layer``) never returns the bottom
    layer: in a one-layer model every parcel is "outside the transport
    domain" and, because the error is dropped, each step keeps one parcel;
    parcels in the bottom layer of a deeper model are counted in the
    layer above. ``write_model`` now warns about both cases.
  - A parcel dispersed past the edge of the mesh is looked up before it is
    reflected; the failed lookup ends the step for every later parcel
    (neither moved nor counted), silently losing most of the mass.
  - A zero dispersivity ratio closes the solute file without an error,
    and the run stops with "An unopened file is being accessed".
    ``write_transport`` now refuses to write one.
- **IWFM 2026.0.1848 issues found by the Terzaghi benchmark** (subsidence
  v5.0, in IWFM):

  - With ``NEQ`` equivalent interbeds the representative interbed is
    thinned by the compaction of all ``NEQ`` of them
    (``InterbedThick = InterbedThick_P - Subsidence`` after
    ``Subsidence`` was multiplied by ``NEQ``), so it loses thickness
    ``NEQ`` times too fast and compaction is underestimated: by 0.5 % for
    ``NEQ = 10`` at 0.1 % strain, by 2.4 % for ``NEQ = 50``. Recorded in a
    strict xfail.
  - The interbed vertical conductivity has no time unit and is not
    converted: IWFM uses it as length per simulation time step, so
    changing the time step changes the result (hourly steps consolidate
    24 times faster than daily ones for the same input). The user's
    manual gives its unit as [L/T] only.
  - Specified heads are applied to the initial heads, so interbeds that
    take their initial heads from the aquifer start at the specified head:
    a specified-head drop at time zero never reaches them. Give the
    initial interbed heads explicitly.
- **Executable downloads default to official IWFM 2026.0.1848.**

  - ``IWFMExecutableManager`` (and ``pyiwfm run --download-executables``)
    accepts both release layouts on the fork's GitHub: archives under
    ``iwfm-<version>`` or ``v<version>`` tags, and loose executables
    (DWR's official 2026 build).
  - No official Linux build exists, so Linux reports how to use the
    fork's build instead: ``IWFM_VERSION=2026.0.1848-rev1``, which reads
    DSS-7 files only.
- The viewer's transport summary reports the particle-tracking NUMPAR as
  ``max_particles`` (a limit). ``/api/rootzone/parameter-options`` lists
  the land uses that have root zone parameter data.

- **Vectorised the calibration FE-interpolation hot paths** in
  ``calibration/results_extraction.py``,
  ``calibration/headall_extraction.py``, and
  ``calibration/iwfm2obs.py``. The triple-nested
  ``for ti in timesteps: for spec: for layer: np.dot(coeffs, vals)``
  loop was replaced with one matrix-vector product per
  (location, timestep) that computes all layers at once
  (``coeffs @ frame[node_indices, :]``). The per-timestep
  ``_aggregate_layers`` T-weighted/sum loops were replaced with
  broadcasted numpy expressions. The ``iwfm2obs_from_model``
  composite-head computation was reduced from a triple-nested
  Python loop with per-(timestep, layer) f-string + dict lookup to
  one batched matrix-vector product per well. The
  ``compute_multilayer_weights`` per-layer dict-build for FE
  interpolation of layer top/bottom elevations and hydraulic
  conductivity was replaced with array slicing + matrix-vector
  products. Numerical results are bit-identical to the loop
  versions; benchmarks show ~3× per frame on FE interpolation,
  ~80× on aggregation, ~5× on composite-head, ~2-3× on
  multilayer-weights. See ``docs/user_guide/calibration.rst``
  Performance section.

[2.0.0a1] - 2026-05-01
----------------------

First v2.0 alpha release. Cuts the line between the v1.x series (which
remains supported on ``master``) and the v2.0 series on ``next``. Every
entry below was previously labelled ``[Unreleased]``; reclassified to
``[2.0.0a1]`` at tag-cut time. See ``docs/MIGRATION_v1_to_v2.md`` for
the full guide to upgrading.

Added
~~~~~

- ``IWFMModel.load_errors`` (returns ``list[ComponentLoadError]``) and
  ``IWFMModel.has_load_errors`` properties for introspecting partial
  loads. Populated by the ``from_*`` loaders when ``strict=False`` (the
  default) or when ``strict="collect"`` recorded errors before its
  finalize raise. Backward-compatible: the existing scalar
  ``metadata['{component}_load_error']`` keys still get set.

- ``strict="collect"`` mode for ``IWFMModel.from_preprocessor`` and
  ``from_simulation_with_preprocessor`` (and their underlying
  ``load_from_*`` functions). Loads every component, then raises a
  single ``ValidationError`` at the end enumerating every component
  that failed — best UX for one-shot CLI / Web API surfaces. Existing
  ``strict=False`` (lenient) and ``strict=True`` (fail-fast) modes are
  unchanged.

- ``pyiwfm.cli._model_loader.warn_if_partial_load(model)`` helper:
  prints a one-line stderr banner when a CLI load succeeded with
  ``--allow-partial-load`` but some components still failed.

- ``pyiwfm.io.preprocessor.mesh.write_nodes`` / ``write_elements`` / ``write_stratigraphy``
  gained keyword-only parameters for the canonical preprocessor format:
  ``factor=`` (FACTXY for nodes, FACTEL for stratigraphy) and, for
  ``write_elements``, ``subregion_names=`` / ``n_subregions=`` (the latter
  is inferred from element ``.subregion`` values when omitted). All three
  emit the IWFM-conventional ASCII-art title block by default and use the
  ``AQT_L*/AQF_L*`` column legend.

Changed
~~~~~~~

- **``pyiwfm.io.groundwater.reader``** split: ``GWMainFileReader`` /
  ``GWMainFileConfig`` moved to a new ``groundwater/main_reader.py``
  (~1075 LOC). The package ``__init__.py`` re-exports both symbols so
  callers that import from ``pyiwfm.io.groundwater`` are unaffected.
  Two intra-package importers (``main_writer.py``, ``writer.py``)
  updated to point at the new submodule for ``GWMainFileConfig``.
  ``groundwater/reader.py`` drops from 1876 to ~837 LOC. Internal-only
  follow-up to the io restructure (no migration-guide entry needed).

- **``pyiwfm.io.streams.reader``** split: ``StreamMainFileReader`` /
  ``StreamMainFileConfig`` moved to a new ``streams/main_reader.py``
  (~590 LOC), and ``StreamSpecReader`` / ``StreamReachSpec`` moved to
  a new ``streams/spec.py`` (~325 LOC). The package ``__init__.py``
  re-exports every symbol unchanged, so callers that import from
  ``pyiwfm.io.streams`` are unaffected. ``streams/reader.py`` drops
  from 1503 to ~666 LOC. Internal-only follow-up to the io
  restructure (no migration-guide entry needed).

- **``pyiwfm.io.groundwater``** is now a package (was a module),
  the largest cluster in the io restructure. Eleven flat
  modules (``groundwater.py``, ``gw_writer.py``, ``gw_main_writer.py``,
  ``gw_boundary[_writer].py``, ``gw_pumping[_writer].py``,
  ``gw_subsidence[_writer].py``, ``gw_tiledrain[_writer].py``)
  collapse into one subpackage. The naming inconsistency between the
  long-form ``groundwater.py`` reader and the short-form ``gw_*.py``
  siblings dissolves: the directory carries the full name, and
  submodules inside drop the redundant ``gw_`` prefix
  (e.g. ``gw_boundary.py`` → ``groundwater/boundary.py``,
  ``gw_writer.py`` → ``groundwater/writer.py``). The package
  ``__init__.py`` re-exports every public symbol; reader imports
  (``from pyiwfm.io.groundwater import GroundwaterReader``) keep
  working unchanged. The ten v1.x sibling paths are **gone** in
  v2.0 — update imports and ``mock.patch`` strings. This is the
  thirteenth and final PR of the io restructure plan; the eight
  format-primitive and domain packages
  (``ascii``, ``binary``, ``hdf5``, plus ``unsaturated_zone``,
  ``small_watershed``, ``lakes``, ``simulation``, ``preprocessor``,
  ``rootzone``, ``budget``, ``timeseries``, ``streams``,
  ``groundwater``) replace 84 flat modules with 13 cohesive
  subpackages plus the cross-cutting flat helpers. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.streams``** is now a package (was a module),
  collapsing the nine flat stream modules (``streams.py``,
  ``stream_writer.py``, ``stream_bypass.py`` /
  ``stream_bypass_writer.py``, ``stream_diversion.py`` /
  ``stream_diversion_writer.py``, ``stream_inflow.py`` /
  ``stream_inflow_writer.py``, ``stream_depletion.py``) into one
  subpackage. The plural/singular asymmetry between ``streams.py`` and
  the ``stream_*.py`` siblings dissolves: ``pyiwfm/io/streams/`` carries
  the plural, submodules inside drop the redundant ``stream_`` prefix
  (e.g. ``stream_bypass.py`` → ``streams/bypass.py``). The package
  ``__init__.py`` re-exports every public symbol; reader imports keep
  working unchanged. The eight v1.x sibling paths are **gone** in
  v2.0 — update imports and ``mock.patch`` strings. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.timeseries``** is now a package (was a module),
  collapsing five flat modules (``timeseries.py``,
  ``timeseries_ascii.py``, ``timeseries_writer.py``,
  ``timeseries_io.py``, ``timeseries_reader.py``) into one subpackage:
  ``pyiwfm/io/timeseries/{reader,ascii,writer,lazy,compat}.py``. The
  package ``__init__.py`` re-exports every public symbol. The four
  v1.x sibling paths (``pyiwfm.io.timeseries_ascii``,
  ``pyiwfm.io.timeseries_writer``, ``pyiwfm.io.timeseries_io``,
  ``pyiwfm.io.timeseries_reader``) are **gone** in v2.0 — update
  imports and ``mock.patch`` strings (e.g. the ``h5py.File`` patch
  target moved from ``pyiwfm.io.timeseries.h5py.File`` to
  ``pyiwfm.io.timeseries.reader.h5py.File``). See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.budget``** is now a package (was a module),
  collapsing the nine flat budget / zone-budget modules (``budget.py``,
  ``zbudget.py``, ``budget_checks.py``, ``budget_control.py``,
  ``zbudget_control.py``, ``budget_excel.py``, ``zbudget_excel.py``,
  ``budget_pest.py``, ``budget_utils.py``) into one subpackage with
  consistent naming (e.g. ``zbudget.py`` → ``budget/zone_reader.py``).
  The package ``__init__.py`` re-exports every public symbol —
  including the leaky ``parse_iwfm_datetime`` / ``iwfm_date_to_iso``
  re-exports that callers had been importing from the flat
  ``pyiwfm.io.budget``. The eight v1.x sibling paths
  (``pyiwfm.io.zbudget``, ``pyiwfm.io.budget_checks``, etc.) are
  **gone** in v2.0 — update imports and ``mock.patch`` strings. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.rootzone``** is now a package (was a module),
  collapsing the nine flat root-zone modules (``rootzone.py``,
  ``rootzone_writer.py``, ``_rootzone_base.py``, ``rootzone_area.py``,
  ``rootzone_native.py``, ``rootzone_nonponded.py``,
  ``rootzone_ponded.py``, ``rootzone_urban.py``, ``rootzone_v4x.py``)
  into one subpackage:
  ``pyiwfm/io/rootzone/{reader,writer,_base,area,native,nonponded,
  ponded,urban,v4x}.py``. The package ``__init__.py`` re-exports
  every public symbol; reader imports
  (``from pyiwfm.io.rootzone import RootZoneReader``) keep working
  unchanged. The eight v1.x flat sibling paths
  (``pyiwfm.io.rootzone_writer``, ``pyiwfm.io.rootzone_native``, …)
  are **gone** in v2.0 — update imports and ``mock.patch`` strings.
  See ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.preprocessor``** is now a package (was a module),
  collapsing ``preprocessor.py`` (main-file reader),
  ``preprocessor_writer.py`` (Jinja2 writer), and ``mesh.py`` (the
  canonical nodes/elements/stratigraphy reader-writer pair, renamed
  from ``ascii.py`` earlier in v2.0) into one subpackage:
  ``pyiwfm/io/preprocessor/{reader,writer,mesh}.py``. The package
  ``__init__.py`` re-exports all three submodules' public API. The
  preprocessor *binary* format remains a separate module under
  ``pyiwfm.io.binary.preprocessor`` (PR β). The
  ``pyiwfm.io.preprocessor_writer`` and ``pyiwfm.io.mesh`` paths are
  **gone** in v2.0 — update imports and ``mock.patch`` strings. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.simulation``** is now a package (was a module),
  collapsing ``simulation.py`` (reader), ``simulation_writer.py``
  (Jinja2 writer), and ``simulation_messages.py`` (``Message.out``
  parser) into one subpackage:
  ``pyiwfm/io/simulation/{reader,writer,messages}.py``. The package
  ``__init__.py`` re-exports all three submodules' public API; reader
  imports (``from pyiwfm.io.simulation import IWFMSimulationReader``)
  keep working unchanged. Writer imports moved from
  ``pyiwfm.io.simulation_writer`` and message-log imports from
  ``pyiwfm.io.simulation_messages`` to ``pyiwfm.io.simulation`` (or
  the deeper ``pyiwfm.io.simulation.writer`` /
  ``pyiwfm.io.simulation.messages``); the v1.x flat paths are
  **gone** in v2.0. See ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.lakes``** is now a package (was a module). The
  plural/singular mismatch between ``lakes.py`` (reader) and
  ``lake_writer.py`` (writer) dissolves: both are now submodules of
  ``pyiwfm/io/lakes/`` (``reader.py`` and ``writer.py``). Reader
  imports (``from pyiwfm.io.lakes import LakeReader``) keep working
  unchanged because the package re-exports those names. Writer imports
  moved from ``pyiwfm.io.lake_writer`` to ``pyiwfm.io.lakes`` (or the
  deeper ``pyiwfm.io.lakes.writer``); the v1.x flat path is **gone**
  in v2.0. See ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.small_watershed``** is now a package (was a module),
  collapsing ``pyiwfm/io/small_watershed.py`` and
  ``pyiwfm/io/small_watershed_writer.py`` into one subpackage:
  ``pyiwfm/io/small_watershed/reader.py`` and
  ``pyiwfm/io/small_watershed/writer.py``. The package ``__init__.py``
  re-exports both submodules' public API; reader imports
  (``from pyiwfm.io.small_watershed import SmallWatershedMainReader``)
  keep working unchanged. The ``from pyiwfm.io.small_watershed_writer
  import …`` path is **gone** in v2.0 — update imports and
  ``mock.patch`` strings. See ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.unsaturated_zone``** is now a package (was a module),
  collapsing ``pyiwfm/io/unsaturated_zone.py`` and
  ``pyiwfm/io/unsaturated_zone_writer.py`` into one subpackage:
  ``pyiwfm/io/unsaturated_zone/reader.py`` (was ``unsaturated_zone.py``)
  and ``pyiwfm/io/unsaturated_zone/writer.py`` (was
  ``unsaturated_zone_writer.py``). The package ``__init__.py``
  re-exports both submodules' public API so every reader and writer
  symbol is now importable from ``pyiwfm.io.unsaturated_zone``. The
  ``from pyiwfm.io.unsaturated_zone_writer import …`` path is **gone**
  in v2.0 — update imports and ``mock.patch`` strings. First domain
  package in the io restructure plan; ``small_watershed/``, ``lakes/``,
  etc. follow. See ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.ascii``** is now a format-primitive package collecting
  every IWFM ASCII helper. ``pyiwfm/io/iwfm_reader.py`` →
  ``pyiwfm/io/ascii/reader.py``, ``pyiwfm/io/iwfm_writer.py`` →
  ``pyiwfm/io/ascii/writer.py``, and the comment cluster
  (``comment_extractor.py``, ``comment_metadata.py``,
  ``comment_writer.py``) moved into ``pyiwfm/io/ascii/`` as well. The
  package ``__init__.py`` re-exports the full public API surface, so
  ``from pyiwfm.io.ascii import parse_int, write_comment,
  CommentExtractor`` works regardless of which submodule each symbol
  lives in. The five v1.x paths
  (``pyiwfm.io.iwfm_reader``/``iwfm_writer``/``comment_extractor``/
  ``comment_metadata``/``comment_writer``) are **gone** in v2.0 — update
  imports and ``mock.patch`` strings. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.binary``** is now a package (was a module). The file
  ``pyiwfm/io/binary.py`` moved to ``pyiwfm/io/binary/fortran.py``
  (Fortran unformatted-sequential primitives), and
  ``pyiwfm/io/preprocessor_binary.py`` moved to
  ``pyiwfm/io/binary/preprocessor.py`` (IWFM preprocessor binary
  format). The package ``__init__.py`` re-exports both submodules'
  public API so ``from pyiwfm.io.binary import X`` works for either.
  The ``from pyiwfm.io.preprocessor_binary import …`` path is **gone**
  in v2.0 — update imports and ``mock.patch`` strings. See
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **``pyiwfm.io.hdf5``** is now a package (was a module): the file moved
  to ``pyiwfm/io/hdf5/model.py`` with the package ``__init__.py``
  re-exporting the public API. Top-level callers
  (``from pyiwfm.io import HDF5ModelReader``) and direct-submodule
  callers (``from pyiwfm.io.hdf5 import HDF5ModelReader``) are
  unaffected. Optional new direct path:
  ``from pyiwfm.io.hdf5.model import HDF5ModelReader``. First step of
  a broader io restructure into format-primitive
  (``ascii/``/``binary/``/``hdf5/``/``dss/``) and domain
  (``groundwater/``/``streams/``/…) subpackages — see
  ``docs/MIGRATION_v1_to_v2.md`` § 10.

- **All text-mode file I/O across the codebase now uses explicit
  ``encoding="utf-8"``** (183 sites). Previously, ``open(path)``,
  ``Path.read_text()``, and ``Path.write_text()`` calls inherited the
  platform-default encoding (``cp1252`` on Windows, ``utf-8`` elsewhere),
  so an IWFM file with non-ASCII characters (e.g. Spanish-language
  subregion names, °, smart quotes) would hit silent decoder errors on
  Windows that surfaced as confusing format-error tracebacks. UTF-8 is
  a strict superset of ASCII, so existing fixtures are unaffected.
  The Pylint ``PLW1514`` rule (preview) is now enabled in ruff to
  prevent regression.

- **CLI** subcommands ``viewer`` and ``export`` now load IWFM models
  with ``strict="collect"`` by default. A model with broken or missing
  component files now produces a single ``ValidationError`` listing
  every failed component and exits with code 1, instead of silently
  starting up with a partially-loaded model. Pass ``--allow-partial-load``
  to opt back into the historical permissive behaviour; a stderr banner
  is printed on startup so you're aware you're running degraded.

- **Renamed** ``pyiwfm.io.ascii`` → ``pyiwfm.io.preprocessor.mesh``. The module
  contained only the six mesh + stratigraphy preprocessor-subfile
  functions (``read_nodes``, ``read_elements``, ``read_stratigraphy``,
  and the ``write_*`` counterparts), not generic ASCII utilities; the
  generic-reader role is filled by ``pyiwfm.io.ascii.reader``. All
  re-exports through ``pyiwfm.io`` keep the same names, so callers that
  use ``from pyiwfm.io import read_nodes`` are unaffected. Direct
  submodule imports must update ``from pyiwfm.io.ascii import ...`` →
  ``from pyiwfm.io.preprocessor.mesh import ...``.

- **Unified the IWFM ASCII writer for nodes / elements / stratigraphy**
  on a single canonical implementation in ``pyiwfm.io.preprocessor.mesh``. The three
  parallel writer surfaces that previously coexisted (``mesh.write_*``,
  ``PreProcessorWriter.write_nodes/_elements/_stratigraphy``,
  ``preprocessor_writer.write_*_file``) are now collapsed:
  ``PreProcessorWriter`` mesh methods are thin orchestration delegates,
  and the standalone array-shape functions are removed (see *Removed*
  below). The canonical format always emits FACTXY/FACTEL factor lines,
  uses the ``AQT_L*/AQF_L*`` column legend, and renders the IWFM
  ASCII-art title block; ``header=`` continues to override.

Removed
~~~~~~~

- ``pyiwfm.utils`` package — was empty (`__all__ = []`) and had no
  candidate helpers to populate it after a codebase audit. The
  empty package was creating discoverability confusion.

- ``pyiwfm.io.preprocessor.writer.write_nodes_file`` /
  ``write_elements_file`` / ``write_stratigraphy_file`` (and their
  ``pyiwfm.io`` re-exports) — replaced by the unified
  ``pyiwfm.io.preprocessor.mesh.write_nodes`` / ``write_elements`` /
  ``write_stratigraphy`` taking the canonical ``dict[int, Node]`` /
  ``dict[int, Element]`` / ``Stratigraphy`` domain types. Callers
  holding raw NumPy arrays should construct the domain objects (see
  the migration guide).

Fixed
~~~~~

[1.3.0] - 2026-04-26
--------------------

Quick-win patch series surfaced by a fresh post-v1.2.0 audit. All
non-breaking; bigger refactors (Phase 3 + 4.B) bundle into v2.0 on the
``next`` branch.

Changed
~~~~~~~

- **Vectorize webapi route hot paths.** Three ``for i in range(...)``
  loops over NumPy arrays were pure overhead in the webapi serving path:

  - ``GET /api/results/head-diff`` (``routes/results.py:110``) now
    rounds and masks dry cells in one ``np.round`` + list comprehension
    over Python primitives instead of indexing element-by-element.
  - ``GET /api/budgets/{type}/summary`` (``routes/budgets.py:486``)
    computes per-column totals and means via ``axis=0`` reductions
    instead of looping with ``np.nansum`` / ``np.nanmean`` per column.
  - ``GET /api/export/budget-csv`` and ``GET /api/export/timeseries/budget``
    pre-round the entire matrix once with ``np.round`` and zip rows
    instead of rounding each cell inside two nested Python loops.

  Added a byte-for-byte equivalence test (``test_diff_values_match_legacy_per_index_formula``)
  asserting the new ``head-diff`` rounds identically to the legacy
  ``round(float(diff[i]), 3)`` formula on banker's-rounding ties and
  dry-cell edge cases.

- **Replace ``"No model loaded"`` boilerplate with ``ModelState`` methods.**
  Add ``ModelState.require_loaded()`` and ``ModelState.require_model()``
  methods that pair with the existing module-level ``require_model()``
  helper but resolve through the *caller's* ``model_state`` binding (so
  ``patch("...routes.foo.model_state", state)`` tests substitute their
  fixture transparently). Replace 23 instances of the two-line
  ``if not model_state.is_loaded: raise HTTPException(...)`` pattern
  across results / budgets / zbudgets / export / mesh / model /
  observations / properties routes; net –74/+59 lines.

- **Consolidate ``_make_config_v40`` and ``_make_config_v50`` test
  fixtures** in ``test_io_gw_subsidence_writer.py`` into a single
  version-parameterized factory. The two original helpers shared 22 of
  25 default fields verbatim.

- **Extract ``cli/_parsers.py::add_control_file_subcommand``** for the
  shared ``budget`` / ``zbudget`` parser-registration pattern.

Notes
~~~~~

- ``@cached_property`` audit found no conversions are warranted in
  v1.3.x: the expensive properties (``AppGrid.x``, ``y``, ``vertex``,
  ``element_centroids``) are already hand-cached with explicit
  ``_invalidate_cache()`` hooks that the test suite asserts directly.
  ``n_*`` count properties cannot safely be cached because the underlying
  collections are mutated by the v1.2.0 mutation helpers. The remaining
  ``@property`` declarations are trivial accessors where caching adds
  bookkeeping overhead exceeding the saved work.

- Cross-test-file fixture consolidation (broader than the within-file
  v40/v50 case above) was rejected after audit: each ``_make_config``
  helper across ``test_io_*_writer.py`` builds a different writer-config
  dataclass with unique defaults, so moving them to a shared
  ``_writer_fixtures.py`` would relocate lines rather than delete them.

[1.2.0] - 2026-04-25
--------------------

Major minor release from a comprehensive code review (see
``docs/V2_ROADMAP.md`` for what's deferred to v2.0). Non-breaking;
existing v1.1.x code keeps working without modification.

Added
~~~~~

**Python API for editing loaded models** (``pyiwfm.core.model.IWFMModel``)

- ``IWFMModel.set_aquifer_parameter(param, layer, values)`` — replace
  an aquifer-parameter array (``"kh"``, ``"kv"``, ``"ss"``, ``"sy"``,
  ``"aquitard_kv"``) for a single layer.
- ``IWFMModel.set_aquifer_parameter_at(param, node_id, layer, value)`` —
  set a single ``(node, layer)`` cell.
- ``IWFMModel.set_stratigraphy_from_thicknesses(gs_elev,
  aquitard_thicknesses, aquifer_thicknesses, active_node=None)`` —
  rebuild stratigraphy from thickness arrays with mesh-consistency check.
- ``IWFMModel.add_observation_well(node_id, layer, x, y, name="")``
  and ``remove_observation_well(name)`` — manage groundwater hydrograph
  output locations.
- ``IWFMModel.mark_dirty(component_name)`` plus internal ``_dirty: set[str]``
  field — track which components have been mutated since the last load/save.
- New user guide page ``docs/user_guide/mutating_models.rst`` walks
  through the calibration workflow.

**Stream depletion analysis suite** (``pyiwfm.io.streams.depletion``,
``pyiwfm.visualization.{plot,map}_depletion``, ``pyiwfm depletion`` CLI)

- ``BudgetOutputMissingError`` raised when a model required for
  comparative analysis didn't declare or didn't produce a stream
  reach/node budget; message tells the operator which IWFM input line
  to fix (``STRMRCHBUDFL`` / ``STNDBUDFL``).
- ``compute_stream_depletion_from_models(baseline_model,
  scenario_model, *, reach_ids=None, sa_column=...)`` — model-driven
  reach-level depletion; resolves budget paths from
  ``model.metadata['stream_budget_file']``.
- ``compute_stream_node_depletion(baseline_model, scenario_model, *,
  node_ids=None, sa_column=...)`` and
  ``StreamNodeDepletionResult`` / ``StreamNodeDepletionReport`` —
  per-stream-node analysis using the stream node budget HDF.
- ``DEFAULT_SA_COLUMN`` constant (``"Stream-Aquifer Interaction Within Model"``,
  the IWFM v5+ canonical column name); override via ``sa_column=...``
  for older models that emit ``"Gain from GW (+)"``.
- Tabular writers: ``write_stream_depletion_csv`` /
  ``write_stream_depletion_json`` / ``write_stream_depletion_excel``,
  plus ``StreamDepletionReport.write(path, format=None)`` dispatcher.
- Time-series plots in ``pyiwfm.visualization.plot_depletion``:
  ``plot_cumulative_depletion`` (with optional ``pumping_timeseries``
  overlay), ``plot_depletion_timeseries``, ``plot_depletion_summary_bar``.
- Spatial maps in ``pyiwfm.visualization.map_depletion``:
  ``plot_depletion_map`` (reach-level color polylines),
  ``plot_stream_node_depletion_map`` (per-node scatter),
  ``plot_depletion_along_reach`` (longitudinal profile),
  ``export_depletion_geojson`` and
  ``export_stream_node_depletion_geojson``.
- ``pyiwfm depletion <baseline> <scenario>`` CLI subcommand wires the
  above together: ``--output``, ``--plot``, ``--map``, ``--node-level``,
  ``--metric``, ``--reach-ids`` / ``--node-ids``, ``--sa-column``,
  ``--crs``.

**Drawdown analysis suite** (``pyiwfm.io.drawdown``,
``pyiwfm.visualization.{plot,map}_drawdown``, ``pyiwfm drawdown`` CLI)

- ``DrawdownAtLocation`` / ``DrawdownTimeSeriesReport`` — drawdown vs
  time at a chosen set of ``(node, layer)`` locations.
- ``DrawdownSnapshot`` — per-node drawdown at a single timestep
  (``kind="single"``) or per-node max across all timesteps
  (``kind="max"``).
- ``DrawdownComputer.build_timeseries_report(locations,
  reference_timestep)``, ``build_snapshot(timestep, layer,
  reference_timestep)``, ``build_max_snapshot(layer, reference_timestep)``.
- Tabular writers: ``write_drawdown_timeseries_csv`` / ``_json`` /
  ``_excel`` plus ``DrawdownTimeSeriesReport.write()`` dispatcher.
- Plots in ``pyiwfm.visualization.plot_drawdown``:
  ``plot_drawdown_timeseries``, ``plot_drawdown_summary_bar``.
- Maps in ``pyiwfm.visualization.map_drawdown``: ``plot_drawdown_map``
  (cone-of-depression scatter), ``export_drawdown_geojson``.
- ``pyiwfm drawdown <model_dir>`` CLI subcommand with
  ``--mode {timeseries,snapshot,max}``, ``--locations 1,1;42,2``,
  ``--reference-timestep``, ``--output``, ``--plot``, ``--no-map``,
  ``--crs``, ``--heads-hdf``.

**Documentation: editable inputs vs. computed outputs**

- New user guide page ``docs/user_guide/inputs_vs_outputs.rst``
  enumerates every model component (with its writer module and the
  Phase 2.1 mutation helper) versus every read-only analysis module
  (heads, hydrographs, subsidence, budgets, etc.).
- "Read-only by design" docstring annotations on ``head_loader``,
  ``hydrograph_loader``, ``hydrograph_reader``, ``area_loader``,
  ``budget``, ``zbudget``, ``simulation_messages``, ``drawdown``,
  ``stream_depletion``.

**Structured exception handling for model loading** (``pyiwfm.core.exceptions``,
``pyiwfm.core.model``)

- New ``ComponentLoadError(component_name, source_file, cause)`` —
  raised by ``IWFMModel.from_preprocessor`` and
  ``from_simulation_with_preprocessor`` when called with the new
  ``strict=True`` kwarg and a component fails to parse.
- ``IWFMModel.from_preprocessor(..., *, strict=False)`` and
  ``IWFMModel.from_simulation_with_preprocessor(..., *, strict=False)``
  — pass ``strict=True`` from calibration / analysis pipelines that
  require a complete model. The default lenient mode (``strict=False``)
  preserves the historical behavior: log a structured warning, record
  the error in ``model.metadata``, and continue with whatever components
  loaded.
- ``_COMPONENT_LOAD_EXCEPTIONS`` tuple replaces the previous
  ``except Exception`` catch-all at every component-load boundary in
  ``core/model.py`` (47 sites: 2 in ``from_preprocessor``, 35 in
  ``from_simulation_with_preprocessor``, plus the inner format-
  detection fallbacks). Programmer errors (``TypeError``,
  ``AttributeError``, ``NameError``, ``RuntimeError``) now bubble up
  instead of being silently swallowed.

**Centralized 1-based ID validation** (``pyiwfm.core.ids``)

- New ``to_index(one_based_id, n_items, *, kind="id") -> int`` and
  ``to_indices(one_based_ids, n_items, *, kind="id") -> NDArray[int64]``
  helpers replace inline ``id - 1`` arithmetic. Both validate bounds
  and raise ``ValueError`` with a self-documenting message that
  includes ``kind`` (``"element"`` / ``"node"`` / ``"reach"``) and the
  offending value(s).
- Adopted in ``core/zones.py`` (4 sites) and ``core/aggregation.py``,
  closing a class of silent-overwrite bugs where invalid IDs would
  write past the end of preallocated arrays.

**Frontend error containment** (``frontend/src/components/common/ErrorBoundary.tsx``)

- New React class component wraps each viewer tab body in
  ``frontend/src/App.tsx`` so a render-time crash in one tab
  (Plotly, vtk.js, deck.gl) leaves the other tabs usable. Renders a
  fallback UI with a "Try again" button.

**CI hardening** (``.github/workflows/ci.yml``)

- ``mypy src/pyiwfm/`` now runs across the full Python 3.10–3.14 ×
  Ubuntu/Windows test matrix instead of only Python 3.12 / Ubuntu.
- New ``docs`` job runs ``sphinx-build -W docs docs/_build`` so
  documentation rot (broken refs, missing modules, malformed RST)
  fails CI instead of silently shipping.

Changed
~~~~~~~

- ``pyiwfm.io.streams.depletion._extract_stream_flow`` now requires an
  exact column-name match (default ``"Stream-Aquifer Interaction
  Within Model"``). The previous substring matching against
  ``"gain from gw"`` / ``"stream-aquifer"`` and the ``(+)/(-)`` column
  sum-fallback were removed because they could silently misclassify
  columns. Older models that emit ``"Gain from GW (+)"`` should pass
  ``sa_column="Gain from GW (+)"`` explicitly.

Fixed
~~~~~

- ``pyiwfm.io.groundwater.main_writer.write_gw_main_file`` now coalesces the
  per-cell ``f.write`` loop for aquifer parameters (and similarly for
  initial heads) into a single write per block. On a C2VSimFG-class
  model (~30k nodes × 4 layers) this collapses ~120k syscalls into one,
  making ``save_complete_model`` substantially faster. Output is
  byte-identical to v1.1.x; locked in by ``tests/unit/test_gw_writer_vectorized.py``.
- Same coalescing applied to ``gw_subsidence_writer``'s parametric grid
  block.
- ``pyiwfm.visualization.webapi.routes.export`` — five ``json.dumps``
  call sites (mesh GeoJSON export, model report, three records-export
  endpoints) now use a shared ``_json_default`` callable that handles
  ``np.integer``, ``np.floating`` (NaN → null), ``np.ndarray``,
  ``pd.Timestamp``, and ``bytes``. Mesh GeoJSON exports no longer fail
  with ``TypeError: Object of type int64 is not JSON serializable``
  on models with NumPy ``int64`` element indices.
- ``docs/user_guide/io.rst`` — example code uses ``model.mesh.n_nodes``
  instead of the alias ``model.grid.n_nodes`` (``mesh`` is the canonical
  attribute per CLAUDE.md).
- ``CLAUDE.md`` line 141 — corrected stale comment claiming
  ``webapi/slicing.py`` and ``webapi/properties.py`` are shims (they
  are 600-line full implementations imported by ``routes/slices.py``
  and ``_mesh_state.py`` respectively).

[1.1.3] - 2026-04-23
--------------------

Added
~~~~~

- Python 3.14 support: CI now tests Ubuntu + Windows × 3.14, and
  ``Programming Language :: Python :: 3.14`` added to the classifiers.

Fixed
~~~~~

- Tighten ``[viz]`` and ``[webapi]`` extras to ``vtk>=9.6`` and
  (for ``[webapi]``) ``pyvista>=0.47``. vtk 9.6.0 is the first
  version with Python 3.14 wheels, so the previous ``vtk>=9.0`` pin
  let pip backtrack through older vtk versions during resolution and
  emit a misleading ResolutionImpossible error in some user
  environments on Python 3.14. The new minimums keep pip on vtk
  versions that have 3.14 wheels and align with pyvista 0.47's
  transitive ``vtk>=9.2.2,<9.7.0`` constraint.

[1.1.2] - 2026-04-23
--------------------

Added
~~~~~

**Stratigraphy Aquitard Accessors and Builder** (``pyiwfm.core.stratigraphy``)

- ``Stratigraphy.n_aquitards`` property (equals ``n_layers``)
- ``Stratigraphy.get_aquitard_thickness(aquitard)`` — single aquitard
  thickness at every node (aquitard 0 = top aquitard above aquifer layer 0;
  aquitard *k* = between layer *k-1* bottom and layer *k* top)
- ``Stratigraphy.get_all_aquitard_thicknesses()`` — vectorised
  ``(n_nodes, n_aquitards)`` array
- ``Stratigraphy.get_node_aquitards(node_idx)`` — list of aquitard thicknesses
  at a specific node, mirroring ``get_node_elevations``
- ``Stratigraphy.from_thicknesses(gs_elev, aquitard_thicknesses,
  aquifer_thicknesses, active_node=None)`` classmethod — construct a
  Stratigraphy directly from per-layer aquitard + aquifer thickness
  arrays (vectorised via ``np.cumsum``). Matches the IWFM file-format
  convention so users no longer need to hand-roll cumulative elevation
  math when programmatically generating stratigraphies with aquitards.
- The stratigraphy writer and ``read_stratigraphy`` now both delegate
  the aquitard math to these helpers so it has a single owner.

**AquiferParameters Dispatcher** (``pyiwfm.components.groundwater``)

- ``AquiferParameters.get_array(param)`` / ``.get_layer(param, layer)`` /
  ``.get_at(param, node_idx, layer)`` — unified accessors keyed by short
  parameter names (``"kh"``, ``"kv"``, ``"ss"``, ``"sy"``, ``"aquitard_kv"``);
  unknown names raise ``KeyError``, unset arrays raise ``ValueError``
- Existing ``get_layer_kh`` / ``get_layer_kv`` are now thin shims over the
  dispatcher (no breaking change)

**Stream Reach → Groundwater Node Mapping** (``pyiwfm.components.stream``)

- ``AppStream.get_gw_nodes_in_reach(reach_id)`` returns
  ``list[int | None]`` of gw node IDs in upstream-to-downstream order

**Element Centroid Cache** (``pyiwfm.core.mesh``)

- ``AppGrid.element_centroids`` lazy property — vectorised
  ``(n_elements, 2)`` array built in a single pass, cached until mesh
  mutation invalidates
- ``AppGrid.get_element_centroid(element_id)`` now an O(1) dict + array
  lookup after first call (previously re-computed per call)

**Observation Upload Format Expansion**

- Web viewer observation upload now supports CSV, TSV, SMP, and generic
  whitespace-delimited text files (previously CSV only)
- Automatic delimiter detection (comma, tab, whitespace) from file content
- Content-based SMP format sniffing — SMP data is recognized regardless of
  file extension (``.txt``, ``.dat``, ``.smp``, etc.)
- Frontend upload wizard auto-detects format and skips column mapping for SMP
- File extensions ``.csv``, ``.tsv``, ``.txt``, ``.dat``, ``.smp`` all accepted
- Normalized upload API response shape for consistent frontend handling

**Calibration Enhancements**

- ``compute_composite_continuous()``: T-weighted composite heads at all
  simulation timesteps (full temporal resolution for CalcTypHyd)
- ``average_to_seasonal()``: Aggregate continuous monthly series to seasonal
  window averages for sim/obs comparison
- ``compute_obs_type_hydrographs()``: Convenience wrapper for observed type
  hydrograph computation with PEST output
- ``BIANNUAL_SEASONS``: Spring/Fall seasonal period definitions for clustering

Changed
~~~~~~~

- Budget plot colors: improved contrast for Ice Blue and Cream palette entries
- Budget table: colored squares before component names, adjusted column widths,
  moved discrepancy percentage to its own row

**Simulation Reader Refactor**

- ``IWFMSimulationReader.read()`` split into focused section methods
  (``_read_titles``, ``_read_input_files``, ``_read_time_settings``,
  ``_read_processing_options``, ``_read_solver_settings``,
  ``_read_convergence_tail``) for easier piecewise testing. No behavior
  change; 11 fixed input-file slots now driven by the
  ``_INPUT_FILE_FIELDS`` table.

**Test & Dev-Env Improvements**

- ``[dev]`` extra now pulls in ``[mesh]`` so ``pip install -e ".[dev]"``
  yields a full test environment (mesh-wrapper unit tests no longer silently
  skip); triangle pin relaxed to ``>=20200424`` with a Python 3.14 compat
  marker.
- Graceful module-/class-level ``importorskip`` guards for ``hypothesis``
  property-test files and ``pytest-benchmark``-dependent classes.
- ``tests/unit/test_results_extraction_subsidence.py`` resolves the C2VSimFG
  subsidence HDF5 via ``C2VSIMFG_SUBS_HDF`` or ``C2VSIMFG_DIR`` env vars
  (previously hard-coded) so CI and contributors can unskip those 3 tests
  by configuring the existing data location.
- New integration test ``tests/integration/test_stratigraphy_roundtrip.py``
  exercises aquitard helpers and read → write → read against the IWFM
  Sample Model and C2VSimFG.

Fixed
~~~~~

- Release workflow now uses ``python -m build`` instead of
  ``hatch build``, so the wheel is built from the sdist (isolated)
  rather than from the source tree. This prevents the sdist-then-wheel
  version-mismatch that affected v1.1.0 and v1.1.1, where
  ``hatch_build.py``'s ``npm run build`` could dirty tracked files
  between packaging steps and cause hatch-vcs to bump the wheel to the
  next dev version. The workflow also pins the version from the git
  tag via ``SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYIWFM`` and asserts
  sdist/wheel filenames match before uploading, as a safety net.
- ``pyiwfm.io.ascii.read_stratigraphy`` now correctly handles stratigraphy
  files whose node IDs are not 1-based contiguous. The previous dead-code
  ``idx = node_id - 1`` branch silently scrambled row assignments; now
  builds a ``node_id → row`` mapping from the file and raises
  ``FileFormatError`` on duplicate IDs.
- ``DSSFile.__init__`` validates the ``mode`` argument (raises
  ``ValueError`` for anything other than ``"r"`` / ``"w"`` / ``"rw"``) and
  the three dead ``pass``-only mode-dispatch branches in ``open()`` have
  been removed — HEC-DSS 7's ``zopenExtended`` does not expose per-mode
  open semantics, so the branches had no effect.
- ``pyiwfm.io.supply_adjust`` now imports ``COMMENT_CHARS`` and
  ``strip_inline_comment`` from ``pyiwfm.io.ascii.reader`` instead of
  duplicating them locally (per CLAUDE.md's "never duplicate these
  helpers" rule). Blank-line-as-data semantics for the DSSFL slot are
  preserved via a small local ``_is_fortran_comment`` wrapper.

[1.1.0] - 2026-03-13
--------------------

Drawdown, Diagnostics, Stream Depletion, Mesh Quality, Budget Checks, and PEST++ CLI

Added
~~~~~

**Drawdown Analysis** (``pyiwfm.io.drawdown``)

- ``DrawdownComputer``: Compute per-node and per-element drawdown relative to
  a reference timestep
- ``compute_drawdown_range()``: Robust min/max (2nd–98th percentile) for
  consistent color scaling across animation frames
- ``compute_max_drawdown_map()``: Maximum drawdown at each node across all
  timesteps
- Web viewer: *Color By: Drawdown* mode in Results Map with diverging color
  scale and reference timestep slider

**Stream Depletion** (``pyiwfm.io.streams.depletion``)

- ``compute_stream_depletion()``: Compare baseline and pumping-scenario model
  runs to quantify per-reach stream flow depletion
- ``StreamDepletionResult``: Per-reach timeseries (baseline, scenario,
  depletion, cumulative, max, total)
- ``StreamDepletionReport``: Aggregate report across multiple reaches

**Budget Checks** (``pyiwfm.io.budget.checks``)

- ``check_budget_balance()``: Per-location mass balance sanity check with
  configurable tolerance
- ``check_all_budgets()``: Check mass balance across all available budget types
- ``BudgetSanityReport``: Summary of violations, max/mean percent error

**Mesh Quality** (``pyiwfm.core.mesh_quality``)

- ``compute_mesh_quality()``: Element-level quality metrics (aspect ratio,
  skewness, min/max angle, area) with aggregate statistics
- ``MeshQualityReport``: Summary with poor-quality element count and
  serialization to dict for API responses
- Web viewer: Mesh quality card on Overview tab

**Simulation Diagnostics** (``pyiwfm.visualization.webapi.routes.diagnostics``)

- ``/api/diagnostics/messages``: Paginated messages with severity filtering
- ``/api/diagnostics/convergence``: Iteration count timeseries
- ``/api/diagnostics/mass-balance``: Per-component mass balance error
- ``/api/diagnostics/summary``: Combined diagnostics summary
- ``/api/diagnostics/spatial-summary``: Spatial message counts for map overlay
- Web viewer: Diagnostics tab with interactive charts and message table

**Unsaturated Zone Routes** (``pyiwfm.visualization.webapi.routes.unsaturated_zone``)

- ``/api/unsaturated-zone/``: Component info endpoint
- ``/api/unsaturated-zone/summary``: Parameter summary endpoint

**PEST++ CLI** (``pyiwfm.cli.pest``)

- ``pyiwfm pest setup``: Generate PEST++ control, template, and instruction
  files from an IWFM model directory
- ``pyiwfm pest run``: Execute PEST++ with configurable executable and workers
- ``pyiwfm pest analyze``: Post-process results in text or JSON format

**Web Viewer Enhancements**

- Subsidence surface visualization on Results Map
- Model comparison dialog with mesh/stratigraphy diff
- HTML/JSON report export endpoints
- Small watersheds and unsaturated zone API routes

**Documentation**

- New tutorials: Drawdown Analysis, Stream Depletion, Simulation Diagnostics,
  Mesh Quality
- New gallery pages: Mesh Quality, Drawdown Maps, Convergence
- Updated API reference with new modules
- Updated web viewer guide with 6-tab layout and new features
- PEST++ CLI section in user guide
- Diagnostics user guide

[1.0.4] - 2026-03-04
--------------------

IWFM2OBS Timestamp Alignment and CalcTypHyd Fortran-Matching Features

Added
~~~~~

**IWFM2OBS Timestamp Alignment** (``pyiwfm.calibration.iwfm2obs``)

- ``_compute_model_dates()``: Replicate Fortran ``ComputeDate`` for 1MON/1DAY/1WEEK/1YEAR
- ``_replace_timestamps()``: Replace parsed ``.out`` timestamps with computed dates
- ``expand_obs_to_layers()``: Auto-expand base observation IDs to per-layer variants
- ``deduplicate_smp()``: Strip ``%N`` layer suffixes from SMP files
- CLI: ``--deduplicate-smp`` mode
- Verified: max ``|diff|`` = 0.000060 ft vs Fortran on C2VSimFG (48,816 GW bore IDs)

**CalcTypHyd Fortran-Matching Features** (``pyiwfm.calibration.calctyphyd``)

- ``read_calctyphyd_config()`` / ``CalcTypHydFileConfig``: Parse Fortran ``.in`` config files
- ``compute_typical_hydrographs_timeseries()``: Per-period-year output matching Fortran
  algorithm (period-year slot averaging, mean from slot averages)
- ``write_pest_output()``: Write PEST ``.out``/``.ins`` files with exact Fortran column format
- ``read_cluster_weights(n_clusters=)``: Header detection and column limiting
- ``CalcTypHydConfig.start_date/end_date``: Date-range filtering
- CLI: ``--config`` mode for Fortran ``.in`` files, ``--output-dir`` for PEST files
- Verified: byte-identical output vs Fortran on C2VSimFG (6 clusters × 62 entries)

[1.0.2] - 2026-02-27
--------------------

IWFM2OBS Model Discovery and Multi-Layer Output

Added
~~~~~

**Model File Discovery** (``pyiwfm.calibration.model_file_discovery``)

- ``discover_hydrograph_files()``: Parse IWFM simulation main file to auto-discover
  GW and stream hydrograph ``.out`` file paths and hydrograph metadata (bore IDs,
  layers, coordinates)
- ``HydrographFileInfo``: Dataclass with discovered paths, hydrograph locations,
  start date, and time unit

**Observation Well Specification** (``pyiwfm.calibration.obs_well_spec``)

- ``read_obs_well_spec()``: Read observation well specification files for multi-layer
  target processing (name, coordinates, element, screen top/bottom)
- ``ObsWellSpec``: Dataclass for multi-layer well screen geometry

**IWFM2OBS Model-Discovery Mode** (``pyiwfm.calibration.iwfm2obs``)

- ``iwfm2obs_from_model()``: Full IWFM2OBS workflow that reads ``.out`` files directly
  via simulation main file discovery — combines the old Fortran IWFM2OBS's direct
  file reading with the new multi-layer T-weighted averaging
- ``IWFM2OBSConfig``: Configuration dataclass for the integrated workflow
- ``write_multilayer_output()``: Write ``GW_MultiLayer.out`` format (Name, Date, Time,
  Simulated, T1-T4, NewTOS, NewBOS)
- ``write_multilayer_pest_ins()``: Write PEST instruction file with ``WLT{well:05d}_{timestep:05d}``
  naming at columns 50:60

**Hydrograph Reader Enhancement** (``pyiwfm.io.hydrograph_reader``)

- ``IWFMHydrographReader.get_columns_as_smp_dict()``: Extract ``.out`` columns as
  ``SMPTimeSeries`` dict, bridging the hydrograph reader to the interpolation pipeline

**CLI Model-Discovery Mode** (``pyiwfm.cli.iwfm2obs``)

- ``--model`` flag for automatic model file discovery from simulation main file
- ``--obs-gw``, ``--output-gw``, ``--obs-stream``, ``--output-stream`` for per-type
  observation/output SMP paths
- ``--well-spec``, ``--multilayer-out``, ``--multilayer-ins`` for multi-layer processing

[1.0.0] - 2026-02-24
--------------------

Calibration Tools, Clustering, and Publication-Quality Plotting

Added
~~~~~

**SMP Observation File I/O** (``pyiwfm.io.smp``)

- ``SMPReader`` / ``SMPWriter``: Read and write IWFM SMP (Sample/Bore) observation files
- ``SMPRecord``, ``SMPTimeSeries``: Typed containers for bore ID, datetime, value, exclusion flag
- Fixed-width parsing with sentinel value (NaN) handling

**SimulationMessages.out Parser** (``pyiwfm.io.simulation.messages``)

- ``SimulationMessagesReader``: Parse IWFM simulation diagnostic output files
- ``SimulationMessage``: Structured message with severity, procedure, spatial IDs
- Regex-based extraction of node, element, reach, and layer IDs
- ``to_geodataframe()``: Map messages to spatial locations for GIS analysis

**IWFM2OBS Time Interpolation** (``pyiwfm.calibration.iwfm2obs``)

- ``interpolate_to_obs_times()``: Linear/nearest interpolation of simulated to observed times
- ``compute_multilayer_weights()``: Transmissivity-weighted averaging for multi-layer wells
- ``compute_composite_head()``: Composite head from layer heads using T-weights
- ``iwfm2obs()``: Complete workflow function matching Fortran IWFM2OBS utility

**Typical Hydrograph Computation** (``pyiwfm.calibration.calctyphyd``)

- ``compute_typical_hydrographs()``: Seasonal averaging + de-meaning + weighted combination
- ``compute_seasonal_averages()``: Per-well seasonal period averaging
- ``read_cluster_weights()``: Parse cluster weight files for CalcTypHyd input

**Fuzzy C-Means Clustering** (``pyiwfm.calibration.clustering``)

- ``fuzzy_cmeans_cluster()``: NumPy-only fuzzy c-means with spatial + temporal features
- ``ClusteringResult``: Membership matrix, cluster centers, fuzzy partition coefficient
- ``to_weights_file()``: Export weights in CalcTypHyd-compatible format
- Feature extraction: cross-correlation, amplitude, trend, seasonal strength

**Calibration Plots** (``pyiwfm.visualization.calibration_plots``)

- ``plot_calibration_summary()``: Multi-panel publication figure (1:1, spatial bias, histogram, metrics)
- ``plot_hydrograph_panel()``: Grid of observed vs simulated hydrographs
- ``plot_metrics_table()``: Matplotlib table of per-well statistics
- ``plot_residual_histogram()``: Residual distribution with optional normal fit
- ``plot_water_budget_summary()`` / ``plot_zbudget_summary()``: Stacked bar budget charts
- ``plot_cluster_map()``: Spatial cluster membership visualization
- ``plot_typical_hydrographs()``: Overlay of typical hydrographs by cluster

**New Plot Functions** (``pyiwfm.visualization.plotting``)

- ``plot_one_to_one()``: Scatter with 1:1 line, regression, and metrics text box
- ``plot_spatial_bias()``: Diverging colormap of observation bias on mesh background

**Publication Matplotlib Style** (``visualization/styles/pyiwfm-publication.mplstyle``)

- Journal-quality defaults: serif fonts, no top/right spines, 300 DPI, constrained layout

**Scaled RMSE Metric** (``pyiwfm.comparison.metrics``)

- ``scaled_rmse()``: Dimensionless RMSE / (max - min) for cross-site comparison
- Added ``scaled_rmse`` field to ``ComparisonMetrics`` dataclass

**CLI Subcommands**

- ``pyiwfm iwfm2obs``: Time interpolation of simulated to observed SMP times
- ``pyiwfm calctyphyd``: Compute typical hydrographs from clustered observation wells

[0.4.0] - 2026-01-15
--------------------

Supplemental Package Support and Web Viewer Enhancements

Fixed
~~~~~

**Root Zone Version-Dependent Parsing Bugs**

- Fixed ARSCLFL (land use area scaling) version guard: only read for v4.12+, not v4.11+
- Fixed FinalMoistureOutFile (FMFL) read: skip for v4.12+ where it was removed
- Fixed root zone soil parameter table parsing when ``n_elements`` is known

Changed
~~~~~~~

**I/O Reader Deduplication** (``pyiwfm.io.ascii.reader``)

- Centralized ``resolve_path()``, ``next_data_or_empty()``, ``parse_version()``,
  and ``version_ge()`` into ``iwfm_reader.py`` — the canonical module for all
  IWFM file-reading utilities
- Replaced 14 identical ``_next_data_or_empty`` method copies across reader modules
  with thin wrappers delegating to the central function
- Replaced 11 identical ``_resolve_path`` copies (10 methods + 1 module-level function
  in ``preprocessor.py``) with delegations to ``iwfm_reader.resolve_path()``
- Unified version parsing: ``rootzone.parse_version`` and ``streams.parse_stream_version``
  merged into ``iwfm_reader.parse_version()`` (handles both ``.`` and ``-`` separators)
- Net reduction of ~42 lines across 16 files with no behavior changes

Added
~~~~~

**Small Watershed Component** (``pyiwfm.components.small_watershed``)

- ``AppSmallWatershed``: Container for small watershed model units
- ``WatershedUnit``: Individual watershed with root zone and aquifer parameters
- ``WatershedGWNode``: Groundwater node connection with percolation rates
- ``from_config()``: Build component from reader config
- ``validate()``: Check areas, stream node references, GW node connectivity

**Unsaturated Zone Component** (``pyiwfm.components.unsaturated_zone``)

- ``AppUnsatZone``: Container for unsaturated zone elements
- ``UnsatZoneElement``: Per-element layer data with initial soil moisture
- ``UnsatZoneLayer``: Layer-level soil hydraulic properties
- ``from_config()``: Build component from reader config
- ``validate()``: Check layer counts and element consistency

**Small Watershed Writer** (``pyiwfm.io.small_watershed.writer``)

- ``SmallWatershedComponentWriter``: Template-based writer for small watershed files
- ``SmallWatershedWriterConfig``: Writer configuration with output paths
- Jinja2 template for IWFM v4.0 format with geospatial, root zone, and aquifer sections

**Unsaturated Zone Writer** (``pyiwfm.io.unsaturated_zone.writer``)

- ``UnsatZoneComponentWriter``: Template-based writer for unsaturated zone files
- ``UnsatZoneWriterConfig``: Writer configuration with output paths
- Jinja2 template for IWFM v4.0 format with element data and initial moisture sections

**Model Integration**

- ``IWFMModel.small_watersheds``: Optional small watershed component attribute
- ``IWFMModel.unsaturated_zone``: Optional unsaturated zone component attribute
- ``CompleteModelWriter``: Dedicated writers replace passthrough file copy for both packages
- Full roundtrip support for small watershed and unsaturated zone files

**BaseComponent ABC** (``pyiwfm.core.base_component``)

- ``BaseComponent``: Abstract base class with ``validate()`` and ``n_items`` interface
- All 6 components (AppGW, AppStream, AppLake, RootZone, AppSmallWatershed,
  AppUnsatZone) inherit from ``BaseComponent``

**Model Factory Extraction** (``pyiwfm.core.model_factory``)

- Extracted 6 helper functions (~420 lines) from ``IWFMModel`` to reduce
  the God Object pattern
- Public functions: ``build_reaches_from_node_reach_ids``,
  ``apply_kh_anomalies``, ``apply_parametric_grids``,
  ``apply_parametric_subsidence``, ``binary_data_to_model``,
  ``resolve_stream_node_coordinates``
- ``IWFMModel`` classmethods delegate to factory functions (backward compatible)

**Writer Config Consolidation** (``pyiwfm.io.writer_config_base``)

- ``BaseComponentWriterConfig``: Shared base dataclass for all 6 component
  writer configs (common fields: output_dir, version, length/volume
  factors/units, subdir)

**I/O Reader Deduplication**

- Consolidated ``_resolve_path()`` and ``_parse_version()`` duplicates across
  readers to use canonical implementations from ``iwfm_reader.py``
- Consolidated Fortran binary record I/O between ``base.py`` and ``binary.py``

**Web Viewer Performance Improvements**

- Cached ``node_id_to_idx`` and ``elem_id_to_idx`` mappings in ``ModelState``
  instead of rebuilding per request
- Cached hydrograph location data (GW and stream) in ``ModelState``
- Drawdown endpoint now supports pagination: ``offset``, ``limit``, ``skip``
  parameters for frame-by-frame animation playback

**New Web Viewer API Endpoints**

- ``GET /api/export/geopackage``: Download multi-layer GeoPackage (nodes,
  elements, streams, subregions, boundary) via ``GISExporter``
- ``GET /api/export/plot/{plot_type}``: Generate publication-quality matplotlib
  figures (mesh, elements, streams, heads) as PNG or SVG
- ``POST /api/model/compare``: Load a second model and compare meshes/stratigraphy
  via ``ModelDiffer``
- ``GET /api/results/statistics``: Time-aggregated head statistics
  (min, max, mean, std per node across all timesteps)

**FastAPI Web Viewer Enhancements** (2026-02)

- Results Map tab with deck.gl + MapLibre GL for head contour visualization
- Budgets tab with Plotly charts for GW, stream, and other budget types
- Hydrograph overlay with observed vs simulated data
- Server-side coordinate reprojection via pyproj (model CRS to WGS84)
- Stream node z elevation from stratigraphy ground surface
- Monthly budget timestep support using ``relativedelta``
- Budget units populated from column type codes
- CRS default corrected to proj string for C2VSimFG

**Component Exports**

- Top-level ``pyiwfm`` package now exports AppGW, AppStream, AppLake, RootZone,
  AppSmallWatershed, AppUnsatZone for convenient ``from pyiwfm import AppGW``

**Budget & Zone Budget Excel Export** (``pyiwfm.io.budget.excel``, ``pyiwfm.io.budget.zone_excel``)

- ``budget_to_excel()``: Export budget HDF5 data to formatted Excel workbooks
  (one sheet per location, bold titles/headers, auto-fit columns)
- ``zbudget_to_excel()``: Same for zone budget data (one sheet per zone)
- ``budget_control_to_excel()`` / ``zbudget_control_to_excel()``: Batch export
  from control file configuration (one ``.xlsx`` per budget spec)
- Unit conversion factors (FACTLTOU/FACTAROU/FACTVLOU) applied per column type
  using codes from ``Budget_Parameters.f90``

**Budget & Zone Budget Control File Parsers** (``pyiwfm.io.budget.control``, ``pyiwfm.io.budget.zone_control``)

- ``read_budget_control()``: Parse IWFM budget post-processor control files
  (FACTLTOU, UNITLTOU, FACTAROU, UNITAROU, FACTVLOU, UNITVLOU, dates,
  per-budget HDF5 paths, output paths, location IDs)
- ``read_zbudget_control()``: Parse IWFM zone budget control files
  (same pattern with zone definition file support)
- ``BudgetControlConfig`` / ``ZBudgetControlConfig``: Typed dataclasses

**Budget Utilities** (``pyiwfm.io.budget._utils``)

- ``apply_unit_conversion()``: Apply IWFM conversion factors per column type
- ``format_title_lines()``: Substitute ``@UNITVL@``, ``@UNITAR@``, ``@LOCNAME@``,
  ``@AREA@`` markers in title templates
- ``filter_time_range()``: Filter DataFrames by IWFM date range

**Budget CLI Commands** (``pyiwfm.cli.budget``, ``pyiwfm.cli.zbudget``)

- ``pyiwfm budget <control_file>``: Export budgets to Excel from control file
- ``pyiwfm zbudget <control_file>``: Export zone budgets to Excel from control file
- ``--output-dir`` flag to override output directory

**Budget Unit Conversion in Readers**

- ``BudgetReader.get_dataframe()`` now accepts keyword-only ``length_factor``,
  ``area_factor``, ``volume_factor`` for on-the-fly unit conversion
- ``ZBudgetReader.get_dataframe()`` now accepts keyword-only ``volume_factor``
- Backward compatible: all factors default to 1.0

**Budget Excel Download Endpoints**

- ``GET /api/budgets/{budget_type}/excel``: Download formatted budget workbook
- ``GET /api/export/budget-excel``: Download budget Excel from the export routes

**Documentation**

- Added ~30 missing module entries to API docs (``docs/api/io.rst``)
- Added Small Watershed and Unsaturated Zone to component docs
- Reorganized I/O docs into logical sections (Core, GW, Stream, Lake, RZ, Supplemental, etc.)
- Added BaseComponent and model_factory to core API docs
- Added writer_config_base to I/O API docs
- Added API routes summary to visualization docs

[0.2.0] - 2025-06-01
--------------------

Complete IWFM File Writers Implementation

Added
~~~~~

**IWFMModel Class Methods**

- ``IWFMModel.from_preprocessor(pp_file)``: Load from preprocessor input files (mesh, stratigraphy, geometry)
- ``IWFMModel.from_preprocessor_binary(binary_file)``: Load from native IWFM preprocessor binary (``ACCESS='STREAM'``)
- ``IWFMModel.from_simulation(sim_file)``: Load complete model from simulation input file
- ``IWFMModel.from_simulation_with_preprocessor(sim_file, pp_file)``: Load using both files
- ``IWFMModel.from_hdf5(hdf5_file)``: Load from HDF5 file
- ``model.to_preprocessor(output_dir)``: Save to preprocessor input files
- ``model.to_simulation(output_dir)``: Save complete model to simulation files
- ``model.to_hdf5(output_file)``: Save to HDF5 format
- ``model.to_binary(output_file)``: Save mesh/stratigraphy to binary format
- ``model.grid`` property: Alias for ``mesh`` for compatibility

**Complete Model I/O**

- ``pyiwfm.io.load_complete_model``: Load complete IWFM model from simulation main file
- ``pyiwfm.io.save_complete_model``: Save complete IWFM model to all input files
- Full roundtrip support for reading, modifying, and writing IWFM models

**Time Series ASCII I/O**

- ``pyiwfm.io.timeseries.ascii``: ASCII time series reader/writer module
- ``TimeSeriesWriter``: Write IWFM ASCII time series files with 21-char timestamp format
- ``TimeSeriesReader``: Read IWFM ASCII time series files
- ``format_iwfm_timestamp``: Format datetime to IWFM 21-character timestamp
- ``parse_iwfm_timestamp``: Parse IWFM timestamp string to datetime

**Groundwater Component I/O**

- ``pyiwfm.io.groundwater``: Complete groundwater component file I/O
- ``GroundwaterWriter``: Write wells, pumping, boundary conditions, aquifer parameters
- ``GroundwaterReader``: Read groundwater component files
- ``GWFileConfig``: Configuration for groundwater file paths

**Stream Component I/O**

- ``pyiwfm.io.streams``: Complete stream network component file I/O
- ``StreamWriter``: Write stream nodes, reaches, diversions, bypasses, rating curves
- ``StreamReader``: Read stream component files
- ``StreamFileConfig``: Configuration for stream file paths

**Lake Component I/O**

- ``pyiwfm.io.lakes``: Complete lake component file I/O
- ``LakeWriter``: Write lake definitions, elements, rating curves, outflows
- ``LakeReader``: Read lake component files
- ``LakeFileConfig``: Configuration for lake file paths

**Root Zone Component I/O**

- ``pyiwfm.io.rootzone``: Complete root zone component file I/O
- ``RootZoneWriter``: Write crop types, soil parameters, land use
- ``RootZoneReader``: Read root zone component files
- ``RootZoneFileConfig``: Configuration for root zone file paths

**Simulation Control I/O**

- ``pyiwfm.io.simulation``: Simulation control file I/O
- ``SimulationWriter``: Write simulation main control file
- ``SimulationReader``: Read simulation control file
- ``SimulationConfig``: Simulation configuration dataclass

**HEC-DSS 7 Support**

- ``pyiwfm.io.dss``: Complete HEC-DSS 7 time series I/O package
- ``DSSFile``: Context manager for DSS file operations using ctypes
- ``DSSPathname``: DSS pathname representation (/A/B/C/D/E/F/)
- ``DSSPathnameTemplate``: Template for generating pathnames
- ``DSSTimeSeriesWriter``: High-level time series writer
- ``DSSTimeSeriesReader``: High-level time series reader
- ``write_timeseries_to_dss``: Convenience function for single time series
- ``read_timeseries_from_dss``: Convenience function for reading time series
- ``write_collection_to_dss``: Write TimeSeriesCollection to DSS
- ``HAS_DSS_LIBRARY``: Flag indicating DSS library availability

**Template Engine Updates**

- ``iwfm_timestamp`` filter: Format datetime for IWFM files
- ``dss_pathname`` filter: Format DSS pathnames
- ``timeseries_ref`` filter: Reference time series files
- ``iwfm_array_row`` filter: Format array rows for IWFM files

Changed
~~~~~~~

- Updated ``pyiwfm.io.__init__.py`` with all new exports
- Extended ``pyiwfm.io.preprocessor`` with ``load_complete_model()`` and ``save_complete_model()``

[0.3.0] - 2025-10-01
--------------------

PEST++ Calibration Interface, Multi-Scale Viewing, and Subprocess Runner

Added
~~~~~

**Subprocess Runner** (``pyiwfm.runner``)

- ``IWFMRunner``: Run IWFM executables (Preprocessor, Simulation, Budget, ZBudget) via subprocess
- ``IWFMExecutables``: Locate and manage IWFM executable paths
- ``find_iwfm_executables()``: Auto-detect executables in PATH or specified directories
- ``RunResult``, ``PreprocessorResult``, ``SimulationResult``, ``BudgetResult``, ``ZBudgetResult``: Typed result classes

**Scenario Management** (``pyiwfm.runner.scenario``)

- ``Scenario``: Define named model scenarios with parameter overrides
- ``ScenarioManager``: Manage, run, and compare multiple scenarios
- ``ScenarioResult``: Collect and compare scenario outputs

**PEST++ Integration** (``pyiwfm.runner.pest``)

- ``PESTInterface``: Low-level PEST++ control file interface
- ``TemplateFile``, ``InstructionFile``: PEST++ template/instruction file management
- ``ObservationGroup``: Observation group definitions
- ``write_pest_control_file()``: Generate PEST++ control files (.pst)

**PEST++ Parameter Management** (``pyiwfm.runner.pest_params``)

- ``IWFMParameterType``: Enum of all IWFM parameter types (aquifer, stream, lake, rootzone, flux multipliers)
- ``ParameterTransform``: Log/none/tied/fixed transform types
- ``ParameterGroup``, ``Parameter``: Parameter definitions with bounds and transforms
- Parameterization strategies: ``ZoneParameterization``, ``MultiplierParameterization``,
  ``PilotPointParameterization``, ``DirectParameterization``, ``StreamParameterization``,
  ``RootZoneParameterization``
- ``IWFMParameterManager``: Central parameter registry and management

**PEST++ Observation Management** (``pyiwfm.runner.pest_observations``)

- ``IWFMObservationType``: Enum of observation types (head, drawdown, flow, stage, etc.)
- ``IWFMObservation``, ``IWFMObservationGroup``: Observation definitions with weights
- ``ObservationLocation``: Spatial location for observations
- ``WeightStrategy``: Equal, inverse variance, decay, and group contribution weighting
- ``DerivedObservation``: Computed observations (gradients, differences)
- ``IWFMObservationManager``: Central observation registry
- ``WellInfo``, ``GageInfo``: Monitoring point metadata

**PEST++ Template/Instruction Generation** (``pyiwfm.runner.pest_templates``, ``pest_instructions``)

- ``IWFMTemplateManager``: Generate PEST++ template files (.tpl) from IWFM input files
- ``TemplateMarker``: Define parameter marker locations in templates
- ``IWFMFileSection``: Track file sections for template generation
- ``IWFMInstructionManager``: Generate PEST++ instruction files (.ins) from IWFM output
- ``OutputFileFormat``: Define output file parsing rules
- ``IWFM_OUTPUT_FORMATS``: Predefined formats for standard IWFM outputs

**Geostatistics** (``pyiwfm.runner.pest_geostat``)

- ``VariogramType``: Spherical, exponential, Gaussian, power variogram models
- ``Variogram``: Variogram definition with nugget, sill, range parameters
- ``GeostatManager``: Manage spatial correlation structures and pilot point kriging
- ``compute_empirical_variogram()``: Compute empirical variograms from spatial data

**Main PEST++ Helper Interface** (``pyiwfm.runner.pest_helper``)

- ``IWFMPestHelper``: High-level interface coordinating all PEST++ components
- Convenience methods: ``add_zone_parameters()``, ``add_multiplier()``, ``add_pilot_points()``,
  ``add_stream_parameters()``, ``add_rootzone_parameters()``
- ``add_head_observations()``, ``add_streamflow_observations()``
- ``set_svd()``, ``set_regularization()``, ``set_model_command()``, ``set_pestpp_options()``
- ``build()``: Generate complete PEST++ setup (control file, templates, instructions, scripts)
- ``run_pestpp()``: Execute PEST++ from within Python
- ``SVDConfig``, ``RegularizationConfig``, ``RegularizationType``: Configuration classes

**Ensemble Management** (``pyiwfm.runner.pest_ensemble``)

- ``IWFMEnsembleManager``: Prior/posterior ensemble generation for pestpp-ies
- ``EnsembleStatistics``: Statistical analysis of parameter ensembles
- Latin Hypercube Sampling and geostatistical realization generation
- CSV I/O compatible with PEST++ ensemble format
- Uncertainty reduction analysis between prior and posterior ensembles

**Post-Processing** (``pyiwfm.runner.pest_postprocessor``)

- ``PestPostProcessor``: Load and analyze PEST++ output files (.rei, .sen, .iobj, .par)
- ``CalibrationResults``: Container for all calibration output data
- ``ResidualData``: Observation residual analysis with weighted statistics and group phi
- ``SensitivityData``: Parameter sensitivity rankings
- Fit statistics: RMSE, MAE, R-squared, Nash-Sutcliffe efficiency, bias, percent bias
- Parameter identifiability analysis
- Summary report generation
- Export to CSV and PEST format

**Zone Management** (``pyiwfm.core.zones``)

- ``Zone``: Dataclass for zone definition with id, name, elements, area
- ``ZoneDefinition``: Element-to-zone mapping with query and validation
- Factory methods: ``from_subregions()``, ``from_element_list()``
- Zone CRUD operations (add, remove, rename)

**Data Aggregation** (``pyiwfm.core.aggregation``)

- ``DataAggregator``: Spatial aggregation engine with 6 methods
- ``AggregationMethod``: Enum (sum, mean, area_weighted_mean, min, max, median)
- ``aggregate_to_array()``: Expand zone values back to elements for visualization
- ``aggregate_timeseries()``: Multi-timestep aggregation
- ``create_aggregator_from_grid()``: Factory from AppGrid

**Model Query API** (``pyiwfm.core.query``)

- ``ModelQueryAPI``: High-level unified query interface for multi-scale data access
- ``get_values()``: Fetch data at any spatial scale with configurable aggregation
- ``get_timeseries()``: Retrieve temporal data for locations or zones
- ``export_to_dataframe()``, ``export_to_csv()``: Data export to Pandas and CSV
- Dynamic variable and scale discovery

**Zone File I/O** (``pyiwfm.io.zones``)

- ``read_iwfm_zone_file()``, ``write_iwfm_zone_file()``: IWFM ZBudget zone format
- ``read_geojson_zones()``, ``write_geojson_zones()``: GeoJSON with geometry
- ``read_zone_file()``, ``write_zone_file()``: Auto-detecting universal I/O
- ``auto_detect_zone_file()``: Format detection by extension and content

**Interactive Web Viewer** (``pyiwfm.visualization.webapi``)

- FastAPI backend + React SPA frontend with 4 tabs (Overview, 3D Mesh, Results Map, Budgets)
- ``ModelState`` singleton for lazy model and results loading
- vtk.js-based 3D mesh rendering with layer visibility, cross-section slicing, and z-exaggeration
- deck.gl + MapLibre Results Map with head contours and hydrograph markers
- Plotly budget charts with location/column selection
- Stream network overlay on both 3D and 2D views
- Server-side coordinate reprojection via ``pyproj``
- ``pyiwfm viewer`` CLI launcher with ``--model-dir``, ``--crs``, ``--port`` options
- Auto-detection of preprocessor and simulation files
- Graceful degradation for missing components

[0.1.0] - 2024-07-01
--------------------

Initial release of pyiwfm.

Added
~~~~~

**Core Modules**

- ``pyiwfm.core.mesh``: AppGrid, Node, Element, Face classes for mesh representation
- ``pyiwfm.core.stratigraphy``: Stratigraphy class for layer structure
- ``pyiwfm.core.timeseries``: TimeSeries and TimeSeriesCollection classes

**Component Modules**

- ``pyiwfm.components.groundwater``: AppGW, AquiferParameters, Well classes
- ``pyiwfm.components.stream``: AppStream, StrmNode, StrmReach classes
- ``pyiwfm.components.lake``: AppLake, Lake, LakeElement classes
- ``pyiwfm.components.rootzone``: RootZone, LandUse, Crop classes
- ``pyiwfm.components.connectors``: StreamGWConnector, LakeGWConnector

**I/O Modules**

- ``pyiwfm.io.ascii``: ASCII file readers and writers
- ``pyiwfm.io.binary``: Fortran binary file handlers
- ``pyiwfm.io.hdf5``: HDF5 file handlers

**Mesh Generation**

- ``pyiwfm.mesh_generation.generators``: MeshGenerator ABC and MeshResult
- ``pyiwfm.mesh_generation.constraints``: BoundaryConstraint, LineConstraint, PointConstraint, RefinementZone
- ``pyiwfm.mesh_generation.triangle_wrapper``: TriangleMeshGenerator
- ``pyiwfm.mesh_generation.gmsh_wrapper``: GmshMeshGenerator

**Visualization**

- ``pyiwfm.visualization.gis_export``: GISExporter for GeoPackage, Shapefile, GeoJSON
- ``pyiwfm.visualization.vtk_export``: VTKExporter for 2D and 3D VTK files
- ``pyiwfm.visualization.plotting``: matplotlib-based visualization functions

**Comparison**

- ``pyiwfm.comparison.differ``: ModelDiffer, MeshDiff, StratigraphyDiff
- ``pyiwfm.comparison.metrics``: ComparisonMetrics, TimeSeriesComparison, SpatialComparison
- ``pyiwfm.comparison.report``: ReportGenerator with text, JSON, and HTML output

Documentation
~~~~~~~~~~~~~

- Comprehensive Sphinx documentation with PyData theme
- User guide with installation, quickstart, and detailed guides
- Tutorials for mesh generation, visualization, and model comparison
- Full API reference with examples
