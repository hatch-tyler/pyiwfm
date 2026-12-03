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
        cfg = read_iwfm2obs_config(
            self._write(
                tmp_path, "GW.smp", "  Y\n  wells.dat\n  El.dat\n  Nd.dat\n  St.dat\n  GW.dat\n"
            )
        )
        assert cfg.multilayer_factxy == 1.0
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
        cfg = read_iwfm2obs_config(self._write(tmp_path, "RE.in", "  N\n"))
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
