"""A model read from IWFM files and saved elsewhere names its own files:
root zone sub-files keep their source names (copied verbatim when the root
zone is unchanged), the data files they name are copied, and outputs are
named relative to the Simulation folder, never inside the source model."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from pyiwfm.io.rootzone.v4x import NonPondedCropConfigV4x, UrbanConfigV4x
from pyiwfm.io.rootzone.writer import RootZoneComponentWriter, RootZoneWriterConfig
from pyiwfm.io.small_watershed.writer import (
    SmallWatershedComponentWriter,
    SmallWatershedWriterConfig,
)


def _source_model(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    sim = tmp_path / "Source" / "Simulation"
    (sim / "RootZone" / "Urban").mkdir(parents=True)
    (sim / "RootZone" / "Urban" / "Urban_MAIN.dat").write_text("verbatim\n", encoding="utf-8")
    (sim / "RootZone" / "Urban" / "UrbanAreas.dat").write_text("areas\n", encoding="utf-8")
    (tmp_path / "Source" / "Results").mkdir()
    (tmp_path / "Source" / "Results" / "LWU.hdf").write_text("output\n", encoding="utf-8")
    files = {
        "simulation_main": sim / "Simulation_MAIN.IN",
        "rootzone_main": sim / "RootZone" / "RootZone_MAIN.dat",
        "rootzone_urban": sim / "RootZone" / "Urban" / "Urban_MAIN.dat",
    }
    return sim, files


def _writer(tmp_path: Path, files: dict[str, Path], dirty: set[str]) -> RootZoneComponentWriter:
    model = SimpleNamespace(source_files=files, _dirty=dirty, metadata={})
    out = tmp_path / "Saved" / "Simulation"
    return RootZoneComponentWriter(model, RootZoneWriterConfig(output_dir=out))  # type: ignore[arg-type]


def _urban_config(sim: Path) -> UrbanConfigV4x:
    return UrbanConfigV4x(area_data_file=sim / "RootZone" / "Urban" / "UrbanAreas.dat")


def test_unchanged_sub_file_is_copied_with_its_data(tmp_path: Path) -> None:
    sim, files = _source_model(tmp_path)
    writer = _writer(tmp_path, files, set())
    rz = SimpleNamespace(
        nonponded_config=None,
        ponded_config=None,
        urban_config=_urban_config(sim),
        native_riparian_config=None,
        native_riparian_areas=None,
    )
    written = writer._write_subfiles(rz)  # type: ignore[arg-type]
    out = tmp_path / "Saved" / "Simulation"
    assert written["urban"] == out / "RootZone" / "Urban" / "Urban_MAIN.dat"
    assert written["urban"].read_text(encoding="utf-8") == "verbatim\n"
    assert (out / "RootZone" / "Urban" / "UrbanAreas.dat").read_text(encoding="utf-8") == "areas\n"


def test_relocated_config_names_the_saved_model(tmp_path: Path) -> None:
    sim, files = _source_model(tmp_path)
    writer = _writer(tmp_path, files, {"rootzone"})
    source = NonPondedCropConfigV4x(
        area_data_file=sim / "RootZone" / "Urban" / "UrbanAreas.dat",
        lwu_budget_file=sim / ".." / "Results" / "LWU.hdf",
    )
    cfg = writer._relocate_data_files(source)
    out = tmp_path / "Saved" / "Simulation"
    assert cfg.area_data_file == out / "RootZone" / "Urban" / "UrbanAreas.dat"
    assert cfg.area_data_file.is_file()
    # a budget output is renamed into the saved model, not copied
    assert cfg.lwu_budget_file == tmp_path / "Saved" / "Results" / "LWU.hdf"
    assert not cfg.lwu_budget_file.exists()
    assert source.area_data_file == sim / "RootZone" / "Urban" / "UrbanAreas.dat"  # untouched


def test_small_watershed_outputs_are_relative(tmp_path: Path) -> None:
    sim, files = _source_model(tmp_path)
    model = SimpleNamespace(source_files=files)
    writer = SmallWatershedComponentWriter(
        model,  # type: ignore[arg-type]
        SmallWatershedWriterConfig(output_dir=tmp_path / "Saved" / "Simulation"),
    )
    assert writer._output_name(sim / ".." / "Results" / "SWShed.hdf") == r"..\Results\SWShed.hdf"
    assert writer._output_name(r"..\Results\SWShed.hdf") == r"..\Results\SWShed.hdf"
