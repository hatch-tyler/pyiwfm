"""A root zone built in Python is written complete: the land-use sub-file
named in the main file, its area file, precipitation and ET, a surface
flow destinations file, and an unsaturated zone referenced by the
Simulation main file. (IWFM runs these models in the root zone benchmarks.)"""

from __future__ import annotations

from datetime import timedelta

import numpy as np
import pytest

from pyiwfm.components.rootzone import ClimateSeries, LandUseAreaSeries
from pyiwfm.core.exceptions import ComponentError
from pyiwfm.io.model_writer import write_model
from tests.integration.benchmark_models import NativeRootZoneCase, build_native_rootzone_model


def _data(path) -> list[list[str]]:  # noqa: ANN001
    return [
        ln.split(" /")[0].split()  # a tag follows " /"; dates hold "/"
        for ln in path.read_text().splitlines()
        if ln.strip() and not ln.startswith(("C", "c", "*"))
    ]


@pytest.fixture
def written(tmp_path):  # noqa: ANN001, ANN201
    case = NativeRootZoneCase(precip=(0.0, 0.24, 0.0), et=0.01, uz_layers=2)
    model = build_native_rootzone_model(case)
    result = write_model(model, tmp_path / "m")
    assert not result.errors, result.errors
    return case, model, tmp_path / "m" / "Simulation"


def test_main_file_names_the_written_files(written) -> None:  # noqa: ANN001
    _case, _model, sim = written
    main = (sim / "RootZone" / "RootZone_MAIN.dat").read_text()
    assert "RootZone\\NativeRiparian.dat" in main
    tagged = {
        ln.split("/")[-1].split()[0]: ln.split("/")[0].strip()
        for ln in main.splitlines()
        if "/" in ln and not ln.startswith("C") and ln.split("/")[-1].split()
    }
    # no ag or urban: no return flow, reuse or irrigation period files
    assert tagged["RFFL"] == tagged["RUFL"] == tagged["IPFL"] == ""
    assert tagged["AGNPFL"] == tagged["PFL"] == tagged["URBFL"] == ""
    assert (sim / "RootZone" / "SurfaceFlowDest.dat").exists()
    assert "(0,0)" in (sim / "RootZone" / "SurfaceFlowDest.dat").read_text()


def test_native_file_rows_and_area_file(written) -> None:  # noqa: ANN001
    case, model, sim = written
    rows = _data(sim / "RootZone" / "NativeRiparian.dat")
    assert rows[0] == ["RootZone\\NativeRiparianArea.dat"]  # from the Simulation folder
    elem_rows = [r for r in rows if len(r) == 8]  # IE CN CN IA IA ICET ICET ISTRMRV
    assert len(elem_rows) == 4
    assert float(elem_rows[0][1]) == case.cn[0] and float(elem_rows[2][3]) == case.ia[2]
    area = _data(sim / "RootZone" / "NativeRiparianArea.dat")
    assert [float(v) for v in area[:3][0]] == [1.0]  # FACT
    first = area[4]  # time stamp, element 1, native, riparian
    assert first[1:] == ["1", "1000000", "0"]


def test_native_rows_keep_istrmrv_without_ia(tmp_path) -> None:  # noqa: ANN001
    """v4.1-v4.12 rows always have ISTRMRV (IWFM reads 6 columns)."""
    model = build_native_rootzone_model(NativeRootZoneCase())
    for row in model.rootzone.native_riparian_config.element_data:
        row.native_ia = row.riparian_ia = None
    write_model(model, tmp_path / "m")
    rows = _data(tmp_path / "m" / "Simulation" / "RootZone" / "NativeRiparian.dat")
    assert sum(len(r) == 6 for r in rows) == 4


def test_precipitation_and_et_files(written) -> None:  # noqa: ANN001
    case, _model, sim = written
    precip = _data(sim / "Precip.dat")
    assert precip[0] == ["1"] and precip[1] == ["1.0"]
    assert [float(r[1]) for r in precip[5:]] == pytest.approx([0.0, 0.24, 0.0])
    et = _data(sim / "ET.dat")
    assert [float(r[1]) for r in et[5:]] == pytest.approx([0.01] * case.days)
    main = (sim / "Simulation_MAIN.IN").read_text()
    assert "Precip.dat" in main and "ET.dat" in main


def test_hourly_records_are_depth_per_interval(tmp_path) -> None:  # noqa: ANN001
    model = build_native_rootzone_model(NativeRootZoneCase(days=2, precip=()))
    start = NativeRootZoneCase().start
    times = [start + timedelta(hours=k) for k in range(1, 49)]
    model.rootzone.precipitation = ClimateSeries(times=times, values=np.full((48, 1), 0.24))
    write_model(model, tmp_path / "m")
    rows = _data(tmp_path / "m" / "Simulation" / "Precip.dat")
    assert [float(r[1]) for r in rows[5:]] == pytest.approx([0.01] * 48)  # ft per hour


def test_unsaturated_zone_is_referenced(written) -> None:  # noqa: ANN001
    _case, _model, sim = written
    assert (sim / "UnsatZone.dat").exists()
    slot = next(ln for ln in (sim / "Simulation_MAIN.IN").read_text().splitlines() if "/ 7:" in ln)
    assert "UnsatZone.dat" in slot


def test_series_check_shapes() -> None:
    t = [NativeRootZoneCase().start + timedelta(days=k) for k in (1, 2)]
    assert ClimateSeries(times=t, values=[0.1, 0.2]).n_columns == 1
    with pytest.raises(ComponentError):
        ClimateSeries(times=t[:1], values=[0.1])
    with pytest.raises(ComponentError):
        LandUseAreaSeries(times=t, element_ids=[1], areas=np.zeros((1, 1, 2)))
    assert (
        LandUseAreaSeries(times=t[:1], element_ids=[1, 2], areas=np.zeros((2, 2))).n_categories == 2
    )
