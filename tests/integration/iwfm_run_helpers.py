"""Helpers for integration tests that run IWFM executables on the sample model.

The sample model simulates 30 years (09/30/1990 - 09/30/2020, monthly).
:func:`prepare_short_sample` copies it, cuts every run to 2 years and runs
the PreProcessor once, so each test only pays for short Simulation runs.
"""

from __future__ import annotations

import calendar
import re
import shutil
from pathlib import Path

import numpy as np

from pyiwfm.runner.runner import IWFMExecutables, IWFMRunner

#: End of the shortened simulation (24 monthly steps)
SHORT_END = "09/30/1992_24:00"
_LONG_ENDS = ("09/30/2020_24:00", "09/30/2010_24:00")

BUDGET_FILES = {
    "gw": "GW.hdf",
    "stream": "StrmBud.hdf",
    "rootzone": "RootZone.hdf",
    "lake": "LakeBud.hdf",
    "unsaturated": "UnsatZoneBud.hdf",
}


def runner_for(exes: IWFMExecutables) -> IWFMRunner:
    return IWFMRunner(executables=exes)


def prepare_short_sample(sample_dir: Path, dest: Path, exes: IWFMExecutables) -> Path:
    """Copy the sample model, shorten all runs to 2 years, run the PreProcessor."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(
        sample_dir, dest, ignore=shutil.ignore_patterns("Results", "*.hdf", "*.out", "Bin")
    )
    (dest / "Results").mkdir(exist_ok=True)
    sim = dest / "Simulation"
    targets = list(sim.glob("*.IN")) + list(sim.glob("*.in"))
    targets += list((sim / "Transport").rglob("*.dat")) if (sim / "Transport").exists() else []
    for f in targets:
        text = f.read_text(encoding="utf-8", errors="replace")
        new = text
        for end in _LONG_ENDS:
            new = new.replace(end, SHORT_END)
        if new != text:
            f.write_text(new, encoding="utf-8")
    pp = runner_for(exes).run_preprocessor(dest / "Preprocessor" / "PreProcessor_MAIN.IN")
    assert pp.success, f"PreProcessor failed: {pp.errors[:5]}"
    return dest


def copy_model(src: Path, dest: Path) -> Path:
    shutil.copytree(src, dest)
    return dest


def run_simulation(model_dir: Path, main_name: str, exes: IWFMExecutables):  # noqa: ANN201
    """Run Simulation on ``model_dir/Simulation/<main_name>``; returns the runner result."""
    return runner_for(exes).run_simulation(model_dir / "Simulation" / main_name)


def set_main_value(main_file: Path, key: str, value: str) -> None:
    """Replace the value on the data line tagged ``/ KEY`` of a Simulation main file."""
    lines = main_file.read_text(encoding="utf-8").splitlines()
    pat = re.compile(rf"/\s*{re.escape(key)}\b")
    for i, line in enumerate(lines):
        if line[:1] not in "Cc*" and pat.search(line):
            tail = line[line.index("/") :]
            lines[i] = f"        {value:<24}{tail}"
            break
    else:
        raise AssertionError(f"{key} not found in {main_file}")
    main_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def set_slot(main_file: Path, slot: int, value: str) -> None:
    """Set file slot ``/<slot>:`` of a Simulation main file."""
    lines = main_file.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if f"/{slot}:" in line and line[:1] not in "Cc*":
            lines[i] = f"     {value:<45}/{slot}: " + line.split(f"/{slot}:", 1)[1].strip()
            break
    else:
        raise AssertionError(f"slot {slot} not found in {main_file}")
    main_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def budget_values(results_dir: Path) -> dict[str, list[np.ndarray]]:
    from pyiwfm.io.budget import BudgetReader

    out: dict[str, list[np.ndarray]] = {}
    for key, name in BUDGET_FILES.items():
        path = results_dir / name
        if path.exists():
            r = BudgetReader(path)
            out[key] = [r.get_values(i)[1] for i in range(r.n_locations)]
    return out


def max_relative_difference(
    a: dict[str, list[np.ndarray]], b: dict[str, list[np.ndarray]]
) -> dict[str, float]:
    """Per budget: max |a - b| over all locations / max |a|."""
    diffs: dict[str, float] = {}
    for key in a:
        assert key in b, f"budget {key} missing in the second run"
        worst = 0.0
        for va, vb in zip(a[key], b[key], strict=True):
            scale = max(float(np.max(np.abs(va))), 1.0)
            worst = max(worst, float(np.max(np.abs(va - vb))) / scale)
        diffs[key] = worst
    return diffs


# ---------------------------------------------------------------------------
# Root zone v4.12 -> v4.13 conversion with pyiwfm's writers
# ---------------------------------------------------------------------------


def convert_rootzone_to_v413(model_dir: Path, ia: float = 0.2, scaling: float = 1.0) -> None:
    """Rewrite the sample's v4.12 land-use files as v4.13 with pyiwfm.

    With ``ia=0.2`` (IWFM's default), ``scaling=1.0`` and crop/habitat
    coefficients of 1.0 (the sample's ET file already holds ETc), IWFM must
    reproduce the v4.12 run exactly.
    """
    from pyiwfm.io.rootzone.v4x import (
        ElementCropRow,
        NativeRiparianWriterV4x,
        NonPondedCropWriterV4x,
        PondedCropWriterV4x,
        UrbanWriterV4x,
        read_native_riparian_v4x,
        read_nonponded_v4x,
        read_ponded_v4x,
        read_urban_v4x,
    )

    sim = model_dir / "Simulation"
    main = sim / "RootZone" / "RootZone_MAIN.dat"
    text = main.read_text(encoding="utf-8")
    assert "#4.12" in text, "sample root zone is expected to be v4.12"
    main.write_text(text.replace("#4.12", "#4.13", 1), encoding="utf-8")
    names: dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"\s*(\S+)\s+/\s*(AGNPFL|PFL|URBFL|NVRVFL)\b", line)
        if m:
            names[m.group(2)] = m.group(1)

    def path(key: str) -> Path:
        return sim / names[key].replace("\\", "/")

    n_elem = 400

    def const(n: int, v: float) -> list[ElementCropRow]:
        return [ElementCropRow(e, [v] * n) for e in range(1, n_elem + 1)]

    npf = path("AGNPFL")
    npc = read_nonponded_v4x(npf, sim, n_elem, version="4.12")
    npc.version = "4.13"
    npc.initial_abstraction_flag = 1
    npc.initial_abstraction = const(npc.n_crops, ia)
    npc.crop_coeff_pointers = const(npc.n_crops, 1)
    npc.root_depth_scaling = const(npc.n_crops, scaling)
    NonPondedCropWriterV4x().write(npc, npf, base_dir=sim)

    pf = path("PFL")
    pc = read_ponded_v4x(pf, sim, n_elem, version="4.12")
    pc.version = "4.13"
    pc.n_rice, pc.n_refuge = 3, 2
    pc.crop_codes = ["RICE_FL", "RICE_NFL", "RICE_NDC", "REFUGE_SL", "REFUGE_PR"]
    pc.initial_abstraction_flag = 0 if ia == 0.2 else 1
    pc.initial_abstraction = [] if ia == 0.2 else const(5, ia)
    pc.crop_coeff_pointers = const(5, 1)
    # v4.12 decomposition water (non-flooded rice) -> v4.13 per-crop application water
    pc.decomp_water_pointers = [
        ElementCropRow(r.element_id, [0.0, r.values[0], 0.0, 0.0, 0.0])
        for r in pc.decomp_water_pointers
    ]
    pc.root_depth_scaling = const(5, scaling)
    PondedCropWriterV4x().write(pc, pf, base_dir=sim)

    uf = path("URBFL")
    uc = read_urban_v4x(uf, sim, n_elem, version="4.12")
    uc.version = "4.13"
    for row in uc.element_data:
        row.initial_abstraction = ia
        row.crop_coeff_column = 1
    uc.root_depth_scaling = const(1, scaling)
    UrbanWriterV4x().write(uc, uf, base_dir=sim)

    nf = path("NVRVFL")
    nc = read_native_riparian_v4x(nf, sim, n_elem, version="4.12")
    nc.version = "4.13"
    nc.n_native, nc.n_riparian = 1, 1
    nc.veg_codes = ["NV", "RV"]
    nc.root_depths = [nc.native_root_depth, nc.riparian_root_depth]
    for nrow in nc.element_data:
        nrow.cns = [nrow.native_cn, nrow.riparian_cn]
        nrow.ias = [ia, ia]
        nrow.etc_columns = [nrow.native_etc_column, nrow.riparian_etc_column]
        nrow.coeff_columns = [1, 1]
    for ic in nc.initial_conditions:
        ic.moistures = [ic.native_moisture, ic.riparian_moisture]
    nc.root_depth_scaling = const(2, scaling)
    NativeRiparianWriterV4x().write(nc, nf, base_dir=sim)

    # Crop/habitat coefficient file (Simulation slot 12): one column of 1.0.
    # A full monthly series: IWFM 2026.0.1848 stops with end-of-file when this
    # file uses the repeating year-4000 dates that work in the ET file.
    rows = [
        "     1        / NCFF",
        "     1        / NSPCFF",
        "     0        / NFQCFF",
        "              / DSSFL",
    ]
    for year in range(1990, 1994):
        for mo in range(1, 13):
            rows.append(f"  {mo:02d}/{calendar.monthrange(year, mo)[1]:02d}/{year}_24:00     1.0")
    (sim / "Kc_ones.dat").write_text("\n".join(rows) + "\n", encoding="utf-8")
    set_slot(sim / "Simulation_Monthly_MAIN.IN", 12, "Kc_ones.dat")


def check_budgets_close(results_dir: Path) -> None:
    """Every budget's balance computed by pyiwfm equals IWFM's Discrepancy column."""
    from pyiwfm.io.budget import BudgetReader
    from pyiwfm.io.budget.checks import check_budget_balance
    from pyiwfm.io.budget.water_balance import build_water_balance

    readers = {
        k: BudgetReader(results_dir / v)
        for k, v in BUDGET_FILES.items()
        if (results_dir / v).exists()
    }
    assert readers, f"no budget files in {results_dir}"
    for key, reader in readers.items():
        titles = reader.get_column_titles(0)
        assert titles is not None, f"{key}: full column titles not read"
        for li in range(reader.n_locations):
            report = check_budget_balance(reader, location_index=li)
            assert report.method == "titles", key
            _, values = reader.get_values(li)
            disc = [i for i, t in enumerate(titles) if t.lower().endswith("discrepancy (=)")]
            iwfm = values[:, disc].sum(axis=1)
            ours = np.array([r.discrepancy for r in report.records])
            scale = max(float(np.max(np.abs(values))), 1.0)
            assert np.max(np.abs(ours - iwfm)) <= 1e-9 * scale, f"{key} location {li}"
    wb = build_water_balance(readers)
    assert wb["links"], "water balance produced no flows"
    labels = " ".join(link["label"] for link in wb["links"])
    assert "Discrepancy" not in labels and "Storage" not in labels
