"""Subsidence v4.1 and v5.1 (IWFM fork) files: the subsidence-at-all-nodes
output line comes right after the version, before the initial conditions
file, and everything after it reads back unchanged."""

from __future__ import annotations

import pytest

from pyiwfm.io.groundwater.subsidence import SubsidenceReader
from pyiwfm.io.groundwater.subsidence_writer import write_subsidence_main
from tests.integration.benchmark_models import TerzaghiCase, build_terzaghi_model


@pytest.mark.parametrize(("version", "delay"), [("4.1", False), ("5.1", True)])
def test_all_subsidence_line_round_trip(tmp_path, version, delay) -> None:  # noqa: ANN001
    model = build_terzaghi_model(TerzaghiCase(), delay=delay)
    cfg = model.groundwater.subsidence_config
    cfg.version = version
    cfg._raw_all_subs_out_file = r"..\Results\SubsidenceAll.hdf"
    path = write_subsidence_main(cfg, tmp_path / "Subsidence.dat")
    data = [
        ln.split(" /")[0].strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith(("C", "c", "*"))
    ]
    assert data[0] == f"#{version}"
    assert data[1] == r"..\Results\SubsidenceAll.hdf"
    back = SubsidenceReader().read(path, base_dir=tmp_path, n_nodes=9, n_layers=1)
    assert back.version == version
    assert back._raw_all_subs_out_file == r"..\Results\SubsidenceAll.hdf"
    assert back.output_unit == cfg.output_unit
    assert len(back.node_params) == 9
    assert back.node_params[0].inelastic_sc[0] == pytest.approx(cfg.node_params[0].inelastic_sc[0])
    assert back.node_params[0].interbed_thick[0] == pytest.approx(20.0)
