"""Detect IWFM 2026.0.1848 / fork features used by a loaded model.

Feeds the Overview tab's "IWFM features" card: which newer inputs the model
uses (and so which IWFM build it needs), plus compatibility warnings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


def _feature(
    key: str,
    label: str,
    detected: bool,
    detail: str = "",
    requires: str = "2026.0.1848",
    where: str = "",
) -> dict[str, Any]:
    """One feature row; *where* names the input that turns the feature on."""
    return {
        "key": key,
        "label": label,
        "detected": bool(detected),
        "detail": detail,
        "requires": requires,
        "where": where,
    }


def detect_iwfm_features(model: Any) -> dict[str, Any]:
    """Features of IWFM 2026.0.1848 and the IWFM fork that *model* uses."""
    meta = getattr(model, "metadata", {}) or {}
    feats: list[dict[str, Any]] = []
    fork = "IWFM fork 2026.0.1848.rev"

    restart = meta.get("restart_flag")
    feats.append(
        _feature(
            "restart_2",
            "Restart from BDT (RESTART = 2)",
            restart == 2,
            f"RESTART = {restart}" if restart is not None else "",
            where="Simulation main file, RESTART",
        )
    )
    kc = meta.get("kc_file")
    feats.append(
        _feature(
            "kc_file",
            "Crop/habitat coefficient file",
            bool(kc),
            kc or "",
            where="Simulation main file, 12th input file",
        )
    )

    transport = getattr(model, "transport", None)
    tdetail = ""
    if transport is not None:
        parts = []
        if transport.solute is not None:
            parts.append("solute transport")
        if transport.particle_tracking is not None:
            parts.append(f"{transport.particle_tracking.track_type.lower()} particle tracking")
        parts.append("coupled" if transport.common.is_coupled else "from saved flow")
        tdetail = ", ".join(parts)
        main_file = getattr(transport, "main_file", None)
        if main_file:
            tdetail += f" ({Path(str(main_file)).name})"
    feats.append(
        _feature(
            "transport",
            "Solute transport / particle tracking",
            transport is not None,
            tdetail,
            where="Simulation main file, 13th input file",
        )
    )

    rz_version = str(meta.get("rootzone_version", "") or "")
    rz = getattr(model, "rootzone", None)
    ia, scaling = _rootzone_ia_scaling(rz)
    feats.append(
        _feature(
            "rootzone_v413",
            "Root zone v4.13",
            rz_version.strip() == "4.13",
            f"v{rz_version}" if rz_version else "",
            where="Root zone main file, version header",
        )
    )
    feats.append(
        _feature(
            "initial_abstraction",
            "Initial abstraction (IA)",
            bool(ia),
            ", ".join(ia),
            where="Root zone land-use files",
        )
    )
    feats.append(
        _feature(
            "root_depth_scaling",
            "Root-depth scaling factors",
            bool(scaling),
            ", ".join(scaling),
            where="Root zone land-use files",
        )
    )

    koptdv = meta.get("supply_adjust_option")
    feats.append(
        _feature(
            "hold_diversions",
            "Hold short diversions (KOPTDV 110/111)",
            koptdv in (110, 111),
            f"KOPTDV = {koptdv}" if koptdv is not None else "",
            requires=fork,
            where="Simulation main file, KOPTDV",
        )
    )
    pdist = meta.get("pump_dist_option")
    feats.append(
        _feature(
            "pump_dist",
            "Pumping-distribution heads (PUMPDIST)",
            pdist is not None,
            f"PUMPDIST = {pdist}" if pdist is not None else "",
            requires=fork,
            where="Pumping main file, after PUMPOUTFL",
        )
    )
    v50_warn = [w for w in meta.get("iwfm_compat_warnings", []) if "v5" in w]
    feats.append(
        _feature(
            "rootzone_v50_elements",
            "Root zone v5.0 element-keyed area files",
            bool(v50_warn),
            "official IWFM stops at the first time step" if v50_warn else "",
            requires=fork,
            where="Root zone v5.0 land-use area files",
        )
    )

    warnings: list[str] = list(meta.get("iwfm_compat_warnings", []))
    if transport is not None:
        warnings.extend(transport.warnings)
    needs_fork = any(f["detected"] and f["requires"] == fork for f in feats)
    needs_2026 = any(f["detected"] for f in feats)
    return {
        "features": feats,
        "warnings": warnings,
        "minimum_iwfm": fork if needs_fork else ("2026.0.1848" if needs_2026 else None),
    }


def _rootzone_ia_scaling(rz: Any) -> tuple[list[str], list[str]]:
    ia: list[str] = []
    scaling: list[str] = []
    if rz is None:
        return ia, scaling
    for attr, label in (
        ("nonponded_config", "non-ponded"),
        ("ponded_config", "ponded"),
        ("urban_config", "urban"),
        ("native_riparian_config", "native/riparian"),
    ):
        cfg = getattr(rz, attr, None)
        if cfg is None:
            continue
        if getattr(cfg, "initial_abstraction_flag", None) is not None:
            ia.append(label)
        elif any(
            getattr(r, "initial_abstraction", None) is not None
            for r in getattr(cfg, "element_data", [])
        ):
            ia.append(label)
        elif any(
            getattr(r, "native_ia", None) is not None or getattr(r, "ias", None)
            for r in getattr(cfg, "element_data", [])
        ):
            ia.append(label)
        if getattr(cfg, "root_depth_scaling", None):
            scaling.append(label)
    return ia, scaling
