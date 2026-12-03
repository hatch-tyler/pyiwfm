"""
CLI subcommand for IWFM2OBS time interpolation.

Usage::

    # Explicit SMP mode (original)
    pyiwfm iwfm2obs --obs obs.smp --sim sim.smp --output interp.smp [--threshold 30]

    # Model discovery mode (auto-discovers .out files)
    pyiwfm iwfm2obs --model C2VSimFG.in --obs-gw gw_obs.smp --output-gw gw_out.smp
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyiwfm.calibration.iwfm2obs import InterpolationConfig


def add_iwfm2obs_parser(subparsers: argparse._SubParsersAction) -> None:  # type: ignore[type-arg]
    """Register the ``pyiwfm iwfm2obs`` subcommand."""
    p = subparsers.add_parser(
        "iwfm2obs",
        help="Interpolate simulated heads to observation times (IWFM2OBS)",
    )

    # Explicit SMP mode (original arguments)
    p.add_argument("--obs", type=str, help="Observed data SMP file (explicit mode)")
    p.add_argument("--sim", type=str, help="Simulated data SMP file (explicit mode)")
    p.add_argument("--output", type=str, help="Output interpolated SMP file (explicit mode)")

    # Model discovery mode
    p.add_argument(
        "--model",
        type=str,
        help="IWFM simulation main file (auto-discovers .out files)",
    )
    p.add_argument("--obs-gw", type=str, help="GW observation SMP file")
    p.add_argument("--output-gw", type=str, help="GW output SMP file")
    p.add_argument("--obs-stream", type=str, help="Stream observation SMP file")
    p.add_argument("--output-stream", type=str, help="Stream output SMP file")

    # Multi-layer options
    p.add_argument(
        "--config",
        type=str,
        metavar="IWFM2OBS_IN",
        help="Run an IWFM2OBS input file (iwfm2obs_template.in format)",
    )
    p.add_argument("--well-spec", type=str, help="Multi-layer well specification file")
    p.add_argument("--multilayer-out", type=str, help="Multi-layer output file path")
    p.add_argument("--multilayer-ins", type=str, help="Multi-layer PEST .ins file path")
    p.add_argument(
        "--well-factxy",
        type=float,
        default=1.0,
        help="Factor converting the well file's X, Y to model coordinates (FACTXY)",
    )
    p.add_argument(
        "--results-extract-gw",
        type=str,
        help="ResultsExtract input file whose output replaces the model's GW hydrographs",
    )

    # SMP deduplication
    p.add_argument(
        "--deduplicate-smp",
        type=str,
        metavar="SMP_FILE",
        help="Deduplicate per-layer SMP file (strip %%N suffixes)",
    )

    # Shared options
    p.add_argument(
        "--threshold",
        type=int,
        default=30,
        help="Max extrapolation days (default: 30)",
    )
    p.set_defaults(func=run_iwfm2obs)


def run_iwfm2obs(args: argparse.Namespace) -> int:
    """Execute IWFM2OBS interpolation."""
    from datetime import timedelta

    from pyiwfm.calibration.iwfm2obs import InterpolationConfig, iwfm2obs

    # SMP deduplication mode
    if getattr(args, "deduplicate_smp", None):
        return _run_deduplicate(args)

    # IWFM2OBS input file mode
    if getattr(args, "config", None):
        return _run_config_mode(args)

    interp_config = InterpolationConfig(max_extrapolation_time=timedelta(days=args.threshold))

    # Model discovery mode
    if getattr(args, "model", None):
        return _run_model_mode(args, interp_config)

    # Explicit SMP mode (original behavior)
    if not args.obs or not args.sim or not args.output:
        print(
            "Error: --obs, --sim, --output are required in explicit mode.\n"
            "Use --model for auto-discovery mode.",
            file=sys.stderr,
        )
        return 1

    obs_path = Path(args.obs)
    sim_path = Path(args.sim)
    out_path = Path(args.output)

    if not obs_path.exists():
        print(f"Error: observed file not found: {obs_path}", file=sys.stderr)
        return 1
    if not sim_path.exists():
        print(f"Error: simulated file not found: {sim_path}", file=sys.stderr)
        return 1

    result = iwfm2obs(obs_path, sim_path, out_path, config=interp_config)

    print(f"Interpolated {len(result)} bore(s) to: {out_path}")
    return 0


def _run_model_mode(
    args: argparse.Namespace,
    interp_config: InterpolationConfig,
) -> int:
    """Execute IWFM2OBS in model discovery mode."""
    from pyiwfm.calibration.iwfm2obs import IWFM2OBSConfig, iwfm2obs_from_model

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    # Build obs/output path maps
    obs_paths: dict[str, Path] = {}
    out_paths: dict[str, Path] = {}

    if args.obs_gw and args.output_gw:
        obs_paths["gw"] = Path(args.obs_gw)
        out_paths["gw"] = Path(args.output_gw)
    if args.obs_stream and args.output_stream:
        obs_paths["stream"] = Path(args.obs_stream)
        out_paths["stream"] = Path(args.output_stream)

    if not obs_paths:
        print(
            "Error: at least one observation/output pair required (e.g. --obs-gw and --output-gw)",
            file=sys.stderr,
        )
        return 1

    config = IWFM2OBSConfig(interpolation=interp_config)

    well_spec_path = Path(args.well_spec) if args.well_spec else None
    ml_out_path = Path(args.multilayer_out) if args.multilayer_out else None
    ml_ins_path = Path(args.multilayer_ins) if args.multilayer_ins else None

    results = iwfm2obs_from_model(
        simulation_main_file=model_path,
        obs_smp_paths=obs_paths,
        output_paths=out_paths,
        config=config,
        obs_well_spec_path=well_spec_path,
        multilayer_output_path=ml_out_path,
        well_coord_factor=getattr(args, "well_factxy", 1.0),
        results_extract_inputs=(
            {"gw": Path(args.results_extract_gw)}
            if getattr(args, "results_extract_gw", None)
            else None
        ),
    )

    # Generate PEST instruction file for multi-layer output if requested
    if ml_ins_path and ml_out_path and ml_out_path.exists():
        from pyiwfm.calibration.pest_files import generate_multilayer_ins

        n_obs = generate_multilayer_ins(ml_out_path, ml_ins_path)
        print(f"Generated multilayer INS file with {n_obs} observations: {ml_ins_path}")

    total = sum(len(v) for v in results.values())
    print(f"Interpolated {total} bore(s) across {len(results)} type(s)")
    return 0


def _run_config_mode(args: argparse.Namespace) -> int:
    """Run the hydrograph blocks of an IWFM2OBS input file.

    Relative paths are taken from the current directory, as IWFM2OBS
    takes them. A block whose model hydrographs are ``AUTO`` or a
    ResultsExtract input file reads the model's output (the multi-layer
    target, with the file's well file and FACTXY, applies to the GW
    block); a block with a model SMP file is interpolated as it is. Head differences and PEST instruction / PCF
    files of the input file are not produced.
    """
    from datetime import timedelta

    from pyiwfm.calibration.iwfm2obs import (
        InterpolationConfig,
        IWFM2OBSConfig,
        iwfm2obs,
        iwfm2obs_from_model,
        read_iwfm2obs_config,
    )

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        print(f"Error: IWFM2OBS input file not found: {cfg_path}", file=sys.stderr)
        return 1
    base = Path.cwd()
    cfg = read_iwfm2obs_config(cfg_path, base)

    if cfg.head_diff_enabled:
        print("Warning: head differences are not computed by pyiwfm", file=sys.stderr)

    blocks = (
        ("gw", cfg.gw),
        ("stream", cfg.stream),
        ("tiledrain", cfg.tiledrain),
        ("subsidence", cfg.subsidence),
    )
    n_blocks = 0
    for key, block in blocks:
        if not (block.model_smp and block.obs_smp and block.output_smp):
            continue
        n_blocks += 1
        if block.ins_file or block.pcf_file:
            print(f"Warning: {key}: PEST instruction / PCF files are not written", file=sys.stderr)
        interp = InterpolationConfig(max_extrapolation_time=timedelta(days=block.threshold))
        out_path = base / block.output_smp
        if block.is_auto or block.results_extract:
            if not cfg.simulation_main_file:
                print(
                    f"Error: {key}: AUTO or a ResultsExtract input needs the simulation "
                    "main file on the first data line",
                    file=sys.stderr,
                )
                return 1
            multilayer = key == "gw" and cfg.multilayer_enabled
            try:
                results = iwfm2obs_from_model(
                    simulation_main_file=base / cfg.simulation_main_file,
                    obs_smp_paths={key: base / block.obs_smp},
                    output_paths={key: out_path},
                    config=IWFM2OBSConfig(interpolation=interp, date_format=cfg.date_format),
                    obs_well_spec_path=base / cfg.multilayer_obs_well_file if multilayer else None,
                    multilayer_output_path=(
                        out_path.with_name("GW_MultiLayer.out") if multilayer else None
                    ),
                    well_coord_factor=cfg.multilayer_factxy,
                    results_extract_inputs=(
                        {key: base / block.model_smp} if block.results_extract else None
                    ),
                )
            except (ValueError, RuntimeError, OSError) as exc:
                print(f"Error: {key}: {exc}", file=sys.stderr)
                return 1
            n = len(results.get(key, {}))
        else:
            n = len(iwfm2obs(base / block.obs_smp, base / block.model_smp, out_path, config=interp))
        print(f"{key}: interpolated {n} series to {out_path}")

    if n_blocks == 0:
        print("Error: no hydrograph block has model, observation and output files", file=sys.stderr)
        return 1
    return 0


def _run_deduplicate(args: argparse.Namespace) -> int:
    """Deduplicate a per-layer SMP file."""
    from pyiwfm.calibration.iwfm2obs import deduplicate_smp

    input_path = Path(args.deduplicate_smp)
    if not input_path.exists():
        print(f"Error: SMP file not found: {input_path}", file=sys.stderr)
        return 1

    output_path = (
        Path(args.output) if args.output else input_path.with_stem(input_path.stem + "_dedup")
    )

    original, deduped = deduplicate_smp(input_path, output_path)
    print(f"Deduplicated {original} bore IDs to {deduped} base IDs: {output_path}")
    return 0
