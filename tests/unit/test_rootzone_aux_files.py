"""Optional root zone files of a model read from IWFM files are copied and
named in the root zone main file: generic moisture (MSRCFL), ag water demand
(AGWDFL), the area scaling output (ARSCLFL) and the surface flow
destinations (DESTFL, copied as is)."""

from __future__ import annotations

from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import NativeRootZoneCase, build_native_rootzone_model

DEST = "     1   / NDSTN\n     1   / NSPDSTN\n     0   / NFQDSTN\n   12/31/2500_24:00  (1,2)\n"
TS = "     1   / NCOL\n     1.0   / FACT\n     1   / NSP\n     0   / NFQ\n         / DSSFL\n    01/01/2000_24:00   0.5\n"


def _tags(text: str) -> dict[str, str]:
    out = {}
    for ln in text.splitlines():
        if " /" in ln and not ln.startswith("C"):
            value, _, tag = ln.partition(" /")
            if tag.split():
                out[tag.split()[0]] = value.strip()
    return out


def test_aux_files_copied_and_named(tmp_path) -> None:  # noqa: ANN001
    src = tmp_path / "src" / "Simulation"
    (src / "RootZone").mkdir(parents=True)
    rz_main = src / "RootZone" / "RootZone_MAIN.dat"
    rz_main.write_text("#4.12\n", encoding="utf-8")
    files = {
        "rootzone_generic_moisture_ts": src / "RootZone" / "Moist.dat",
        "rootzone_ag_demand_ts": src / "RootZone" / "AgDemand.dat",
        "rootzone_surface_flow_dest": src / "RootZone" / "Dest.dat",
    }
    for key, path in files.items():
        path.write_text(DEST if "dest" in key else TS, encoding="utf-8")
    model = build_native_rootzone_model(NativeRootZoneCase())
    model.source_files["rootzone_main"] = rz_main
    model.source_files.update(files)
    model.metadata["rootzone_area_scale_output"] = True
    result = write_model(model, tmp_path / "out")
    assert not result.errors, result.errors
    sim = tmp_path / "out" / "Simulation"
    tags = _tags((sim / "RootZone" / "RootZone_MAIN.dat").read_text(encoding="utf-8"))
    assert tags["MSRCFL"] == r"RootZone\GenericMoisture.dat"
    assert tags["AGWDFL"] == r"RootZone\AgWaterDemand.dat"
    assert tags["ARSCLFL"] == r"..\Results\LUAreaScale.out"
    assert tags["DESTFL"] == r"RootZone\SurfaceFlowDest.dat"
    assert (sim / "RootZone" / "GenericMoisture.dat").read_text(encoding="utf-8") == TS
    assert (sim / "RootZone" / "AgWaterDemand.dat").read_text(encoding="utf-8") == TS
    # the destinations file is the source's, not overwritten by the ag demand
    assert (sim / "RootZone" / "SurfaceFlowDest.dat").read_text(encoding="utf-8") == DEST
