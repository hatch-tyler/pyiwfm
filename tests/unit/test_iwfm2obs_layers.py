"""IWFM2OBS: hydrograph names and layers, the observation well file and
the input file layout of the IWFM fork's IWFM2OBS (2026.0.1848.rev, d36a63f).

A well printed in several layers has one hydrograph line per layer with
the same NAME (``NAME%k`` is the former convention); the multi-layer block
of the input file is the observation well file and FACTXY (the grid,
stratigraphy and Kh come from the simulation).
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pyiwfm.calibration.iwfm2obs import (
    MultiLayerWellSpec,
    compute_multilayer_weights,
    expand_obs_to_layers,
    hydrograph_series_ids,
    is_results_extract_input,
    iwfm2obs_from_model,
    read_iwfm2obs_config,
    read_results_extract_input,
)
from pyiwfm.calibration.obs_well_spec import read_obs_well_spec
from pyiwfm.io.smp import SMPTimeSeries
from tests.conftest import make_simple_grid, make_simple_stratigraphy


def _loc(name: str, layer: int) -> SimpleNamespace:
    return SimpleNamespace(name=name, layer=layer)


class TestSeriesIds:
    def test_same_name_in_several_layers(self) -> None:
        ids, layers = hydrograph_series_ids([_loc("W1", 1), _loc("W1", 2), _loc("S", 1)])
        assert ids == {0: "W1%1", 1: "W1%2", 2: "S"}
        assert layers == {"W1": {1: "W1%1", 2: "W1%2"}, "S": {1: "S"}}

    def test_former_percent_convention_kept(self) -> None:
        ids, layers = hydrograph_series_ids([_loc("W1%1", 1), _loc("W1%3", 3)])
        assert ids == {0: "W1%1", 1: "W1%3"}
        assert layers == {"W1": {1: "W1%1", 3: "W1%3"}}

    def test_name_twice_in_one_layer_rejected(self) -> None:
        with pytest.raises(ValueError, match="more than once for layer 2"):
            hydrograph_series_ids([_loc("W1", 2), _loc("w1", 2)])


def test_expand_keeps_a_single_layer_hydrograph() -> None:
    """An observation whose hydrograph has its plain name is not dropped."""
    ts = SMPTimeSeries(
        bore_id="S",
        times=np.array(["2020-01-01"], dtype="datetime64[s]"),
        values=np.array([1.0]),
        excluded=np.array([False]),
    )
    out = expand_obs_to_layers({"S": ts, "W1": ts}, 2, simulated_ids={"S", "W1%1", "W1%2"})
    assert sorted(out) == ["S", "W1%1", "W1%2"]


class TestObsWellFile:
    def test_names_starting_with_c_are_wells(self, tmp_path: Path) -> None:
        f = tmp_path / "wells.dat"
        f.write_text(
            "\nName X Y Element BOS TOS Layer\n"
            "C_349836N1189228W001  50 50 1  10 90 -1\n\n"
            "c2  60 60 1  10 90 2\n",
            encoding="utf-8",
        )
        wells = read_obs_well_spec(f)
        assert [w.name for w in wells] == ["C_349836N1189228W001", "c2"]
        assert wells[1].overwrite_layer == 2

    @pytest.mark.parametrize(
        ("row", "match"),
        [
            ("W1 50 50 1 10 90 -1\nw1 50 50 1 10 90 -1", "listed twice"),
            ("W1 50 50 1 10 90 0", "LAYER must be"),
            ("W1 50 50 1 10", "NAME X Y ELEMENT BOS TOS"),
        ],
    )
    def test_bad_rows_rejected(self, tmp_path: Path, row: str, match: str) -> None:
        f = tmp_path / "wells.dat"
        f.write_text("header\n" + row + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=match):
            read_obs_well_spec(f)


class TestWeights:
    def setup_method(self) -> None:
        self.grid = make_simple_grid()
        self.strat = make_simple_stratigraphy()  # layer 1: 100..50, layer 2: 50..0
        self.kh = np.array([1.0, 3.0])

    def _w(self, bos: float, tos: float, layer: int = -1) -> np.ndarray:
        well = MultiLayerWellSpec("W", 50.0, 50.0, 1, bos, tos, overwrite_layer=layer)
        return compute_multilayer_weights(well, self.grid, self.strat, self.kh)

    def test_transmissivity_weights(self) -> None:
        np.testing.assert_allclose(self._w(0.0, 100.0), [0.25, 0.75])

    def test_layer_column(self) -> None:
        np.testing.assert_allclose(self._w(0.0, 100.0, layer=1), [1.0, 0.0])
        with pytest.raises(ValueError, match="not a layer"):
            self._w(0.0, 100.0, layer=3)

    def test_no_overlap_uses_nearest_layer(self) -> None:
        """A screen below the aquifers (e.g. in an aquitard) goes to the
        layer nearest its mid point, not to layer 1."""
        np.testing.assert_allclose(self._w(-30.0, -10.0), [0.0, 1.0])
        np.testing.assert_allclose(self._w(110.0, 120.0), [1.0, 0.0])


class TestInputFile:
    # Blank entries are written as in the fork's template: "   / comment"
    BLOCK = "  {}\n  obs.smp\n  out.smp\n  1.0\n     / ins\n     / pcf\n"
    SKIP = "     / blank\n" * 6

    def _write(self, tmp_path: Path, gw: str, multilayer: str) -> Path:
        text = (
            "C IWFM2OBS\n  Sim.in   / sim\n  2   / date\n"
            + self.BLOCK.format(gw)
            + self.SKIP * 3
            + "  N   / head differences\n"
            + multilayer
        )
        path = tmp_path / "iwfm2obs.in"
        path.write_text(text, encoding="utf-8")
        return path

    def test_current_multilayer_layout(self, tmp_path: Path) -> None:
        cfg = read_iwfm2obs_config(
            self._write(tmp_path, "AUTO", "  Y\n  C2VSim_wells.dat  / wells\n  3.28084  / FACTXY\n")
        )
        assert cfg.gw.is_auto
        assert cfg.multilayer_enabled
        assert cfg.multilayer_obs_well_file == "C2VSim_wells.dat"
        assert cfg.multilayer_factxy == pytest.approx(3.28084)
        assert cfg.multilayer_elements_file == ""

    def test_former_multilayer_layout(self, tmp_path: Path) -> None:
        # The former IWFM2OBS used the node coordinates without FACT, so the
        # well X, Y are in node-file units: FACTXY is the node file's FACT
        (tmp_path / "Nd.dat").write_text(
            "C nodes\n  2  / ND\n  3.2808  / FACT\n  1  0.0  0.0\n  2  1.0  1.0\n",
            encoding="utf-8",
        )
        cfg = read_iwfm2obs_config(
            self._write(
                tmp_path, "GW.smp", "  Y\n  wells.dat\n  El.dat\n  Nd.dat\n  St.dat\n  GW.dat\n"
            ),
            base_dir=tmp_path,
        )
        assert cfg.multilayer_factxy == pytest.approx(3.2808)
        assert cfg.multilayer_elements_file == "El.dat"
        assert cfg.multilayer_gw_main_file == "GW.dat"
        assert not cfg.gw.is_auto and not cfg.gw.results_extract

    def test_results_extract_input_detected(self, tmp_path: Path) -> None:
        (tmp_path / "RE.in").write_text(
            "C ResultsExtract\n  ..\\Sim.in / SIMFILE\n  HEAD / DATATYPE\n  RE.out / OUTFILE\n"
            "  2 / NHYD\n  3.28084 / FACTXY\n"
            "  1 0 1 100.0 200.0 C_W1\n  2 0 2 100.0 200.0 C_W1\n",
            encoding="utf-8",
        )
        # Relative paths are taken from the folder IWFM2OBS runs in
        cfg = read_iwfm2obs_config(self._write(tmp_path, "RE.in", "  N\n"), base_dir=tmp_path)
        assert cfg.gw.results_extract
        assert not is_results_extract_input(tmp_path / "missing.in")

        re_in = read_results_extract_input(tmp_path / "RE.in")
        assert re_in.data_type == "HEAD"
        assert re_in.output_file == tmp_path / "RE.out"
        assert [(loc.name, loc.layer) for loc in re_in.locations] == [("C_W1", 1), ("C_W1", 2)]
        assert re_in.locations[0].x == pytest.approx(328.084)


# --- end to end ---------------------------------------------------------------

SIM = textwrap.dedent("""\
    C  Header
    1.0                                     / FACT_LT
    1.0                                     / FACT_AR
    1.0                                     / FACT_VL
    Preprocessor.bin                         / preprocessor
    Groundwater.dat                          / GW main file
                                            / Stream main file
    RZ.dat                                   / Root zone
    SW.dat                                   / Small watersheds
    UZ.dat                                   / Unsaturated zone
    LK.dat                                   / Lakes
    Supp.dat                                 / Supply adjustment
    SurfWater.dat                            / Surface water
    0                                        / Flag
    1.0                                      / Factor
    01/31/2020_24:00                         / Start date
    12/31/2021_24:00                         / End date
    1MON                                     / Time unit
""")


def _model(tmp_path: Path, hydrographs: list[tuple[str, int, float]]) -> Path:
    """A model with GW hydrographs (name, layer, constant head)."""
    d = tmp_path / "model"
    d.mkdir()
    (d / "Sim.in").write_text(SIM, encoding="utf-8")
    gw = ["4.0 / Version", "BC.dat", "     / tile drains", "Pumping.dat", "     / subsidence"]
    gw += ["0.0 / Param"] * 16
    gw += [f"{len(hydrographs)} / NOUTH", "1.0 / FACTXY", "GW_Hyd.out / GWHYDOUTFL", "C  rows"]
    gw += [f"{i} 0 {k} 50.0 50.0 {n}" for i, (n, k, _h) in enumerate(hydrographs, 1)]
    (d / "Groundwater.dat").write_text("\n".join(gw) + "\n", encoding="utf-8")
    out = [f"*  HYDROGRAPH ID  {' '.join(str(i) for i in range(1, len(hydrographs) + 1))}"]
    for date in ("01/31/2020_24:00", "02/29/2020_24:00", "03/31/2020_24:00"):
        out.append(f"{date}  " + "  ".join(f"{h:.4f}" for _n, _k, h in hydrographs))
    (d / "GW_Hyd.out").write_text("\n".join(out) + "\n", encoding="utf-8")
    (d / "obs.smp").write_text(
        " W1    02/15/2020   12:00:00   0.0\n C_W2  02/15/2020   12:00:00   0.0\n",
        encoding="utf-8",
    )
    (d / "wells.dat").write_text(
        "Name X Y Element BOS TOS Layer\nW1 5 5 1 0 100 -1\nC_W2 5 5 1 0 100 1\n",
        encoding="utf-8",
    )
    return d


def _run(d: Path) -> dict[str, dict[str, SMPTimeSeries]]:
    return iwfm2obs_from_model(
        simulation_main_file=d / "Sim.in",
        obs_smp_paths={"gw": d / "obs.smp"},
        output_paths={"gw": d / "out.smp"},
        obs_well_spec_path=d / "wells.dat",
        multilayer_output_path=d / "ml.out",
        grid=make_simple_grid(),
        stratigraphy=make_simple_stratigraphy(),
        hydraulic_conductivity=np.array([1.0, 3.0]),
        well_coord_factor=10.0,  # well (5, 5) -> model (50, 50)
    )


def test_layers_of_one_name_are_averaged(tmp_path: Path) -> None:
    d = _model(tmp_path, [("W1", 1, 100.0), ("W1", 2, 200.0), ("C_W2", 1, 50.0)])
    results = _run(d)
    assert sorted(results["gw"]) == ["C_W2", "W1%1", "W1%2"]
    assert results["gw"]["W1%2"].values[0] == pytest.approx(200.0)

    rows = {
        ln.split()[0]: float(ln.split()[3]) for ln in (d / "ml.out").read_text().splitlines()[1:]
    }
    assert rows["W1"] == pytest.approx(0.25 * 100.0 + 0.75 * 200.0)
    assert rows["C_W2"] == pytest.approx(50.0)  # LAYER 1, a single hydrograph


def test_subsidence_layers_summed_from_results_extract(tmp_path: Path) -> None:
    """Subsidence hydrographs of one name are summed over the layers; the
    hydrographs come from a ResultsExtract run."""
    d = _model(tmp_path, [("W1", 1, 100.0)])
    (d / "RE_Sub.in").write_text(
        "  Sim.in / SIMFILE\n  SUBSIDENCE / DATATYPE\n  RE_Sub.out / OUTFILE\n"
        "  2 / NHYD\n  1.0 / FACTXY\n  1 0 1 50.0 50.0 C_W2\n  2 0 2 50.0 50.0 C_W2\n",
        encoding="utf-8",
    )
    (d / "RE_Sub.out").write_text(
        "*  HYDROGRAPH ID  1  2\n"
        + "".join(f"{t}  0.2500  0.5000\n" for t in ("01/31/2020_24:00", "02/29/2020_24:00")),
        encoding="utf-8",
    )
    results = iwfm2obs_from_model(
        simulation_main_file=d / "Sim.in",
        obs_smp_paths={"subsidence": d / "obs.smp"},
        output_paths={"subsidence": d / "out_sub.smp"},
        results_extract_inputs={"subsidence": d / "RE_Sub.in"},
    )
    assert results["subsidence"]["C_W2"].values[0] == pytest.approx(0.75)

    with pytest.raises(ValueError, match="does not fit"):
        iwfm2obs_from_model(
            simulation_main_file=d / "Sim.in",
            obs_smp_paths={},
            output_paths={},
            results_extract_inputs={"gw": d / "RE_Sub.in"},
        )


def test_missing_screened_layer_is_an_error(tmp_path: Path) -> None:
    d = _model(tmp_path, [("W1", 1, 100.0), ("C_W2", 1, 50.0)])
    with pytest.raises(ValueError, match="W1 screens layer 2"):
        _run(d)


def test_model_values_dated_by_their_time_stamp(tmp_path: Path) -> None:
    """The first row of a GW hydrograph file is the initial state at the
    start date; each row is dated by its time stamp (02/29/2020_24:00 ->
    02/29/2020), not by counting steps from the start date."""
    d = _model(tmp_path, [("C_W2", 1, 0.0)])
    (d / "GW_Hyd.out").write_text(
        "*  HYDROGRAPH ID  1\n"
        "01/31/2020_24:00  10.0\n02/29/2020_24:00  20.0\n03/31/2020_24:00  40.0\n",
        encoding="utf-8",
    )
    (d / "obs.smp").write_text(
        " C_W2  02/29/2020   00:00:00   0.0\n C_W2  03/15/2020   00:00:00   0.0\n",
        encoding="utf-8",
    )
    results = iwfm2obs_from_model(
        simulation_main_file=d / "Sim.in",
        obs_smp_paths={"gw": d / "obs.smp"},
        output_paths={"gw": d / "out.smp"},
    )
    values = results["gw"]["C_W2"].values
    assert values[0] == pytest.approx(20.0)
    assert values[1] == pytest.approx(20.0 + 20.0 * 15 / 31)


def _fake_model_loader(
    d: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, list[tuple[Path, Path]]]:
    """A preprocessor main file next to the simulation, and a model loader
    that records its calls and returns the simple grid with Kh 1 and 3."""
    from pyiwfm.core.model import IWFMModel

    pp = d / "Preprocessor" / "PreProcessor_MAIN.IN"
    pp.parent.mkdir()
    pp.write_text("C stub\n", encoding="utf-8")
    calls: list[tuple[Path, Path]] = []

    def fake_load(sim: Path, pp_file: Path) -> SimpleNamespace:
        calls.append((Path(sim), Path(pp_file)))
        kh = np.tile([1.0, 3.0], (9, 1))  # (n_nodes, n_layers)
        return SimpleNamespace(
            grid=make_simple_grid(),
            stratigraphy=make_simple_stratigraphy(),
            groundwater=SimpleNamespace(aquifer_params=SimpleNamespace(kh=kh)),
        )

    monkeypatch.setattr(IWFMModel, "from_simulation_with_preprocessor", fake_load)
    return pp, calls


def _ml_rows(path: Path) -> dict[str, float]:
    return {
        ln.split()[0]: float(ln.split()[3])
        for ln in path.read_text(encoding="utf-8").splitlines()[1:]
    }


def test_multilayer_model_loaded_with_preprocessor_main_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a grid, stratigraphy and Kh, the model is loaded with the
    preprocessor main file found next to the simulation (the simulation main
    file only names the preprocessor binary)."""
    d = _model(tmp_path, [("W1", 1, 100.0), ("W1", 2, 200.0), ("C_W2", 1, 50.0)])
    pp, calls = _fake_model_loader(d, monkeypatch)
    iwfm2obs_from_model(
        simulation_main_file=d / "Sim.in",
        obs_smp_paths={"gw": d / "obs.smp"},
        output_paths={"gw": d / "out.smp"},
        obs_well_spec_path=d / "wells.dat",
        multilayer_output_path=d / "ml.out",
        well_coord_factor=10.0,
    )
    assert calls == [(d / "Sim.in", pp)]
    assert _ml_rows(d / "ml.out")["W1"] == pytest.approx(0.25 * 100.0 + 0.75 * 200.0)


def test_cli_runs_an_iwfm2obs_input_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``pyiwfm iwfm2obs --config``: the input file's blocks, threshold,
    well file and FACTXY are used; relative paths are taken from the current
    directory, as IWFM2OBS takes them."""
    import argparse

    from pyiwfm.cli.iwfm2obs import run_iwfm2obs

    d = _model(tmp_path, [("W1", 1, 100.0), ("W1", 2, 200.0), ("C_W2", 1, 50.0)])
    _fake_model_loader(d, monkeypatch)
    monkeypatch.chdir(d)
    blank = "     / blank\n" * 6
    (d / "iwfm2obs.in").write_text(
        "C IWFM2OBS\n  Sim.in  / sim\n  2  / date\n"
        "  AUTO\n  obs.smp\n  out.smp\n  30\n     / ins\n     / pcf\n"
        + blank * 3
        + "  N  / head differences\n  Y  / multi-layer\n  wells.dat\n  10.0  / FACTXY\n",
        encoding="utf-8",
    )
    assert run_iwfm2obs(argparse.Namespace(config=str(d / "iwfm2obs.in"))) == 0
    assert "gw: interpolated" in capsys.readouterr().out
    assert (d / "out.smp").exists()
    assert _ml_rows(d / "GW_MultiLayer.out")["W1"] == pytest.approx(0.25 * 100.0 + 0.75 * 200.0)

    # No usable block; a missing input file
    (d / "empty.in").write_text(
        "C IWFM2OBS\n  Sim.in\n  2\n" + blank * 4 + "  N\n  N\n", encoding="utf-8"
    )
    assert run_iwfm2obs(argparse.Namespace(config=str(d / "empty.in"))) == 1
    assert run_iwfm2obs(argparse.Namespace(config=str(d / "missing.in"))) == 1
