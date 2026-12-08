"""Budget handling for IWFM 2026.0.1848 output.

Covers:
- reading the ``LocationData1%``-prefixed attributes IWFM writes even when
  there is a single location-data block (full titles, column types, widths);
- mass-balance checks driven by IWFM's ``(+)``/``(-)``/``(=)`` markers, with
  several Begin/End storage pairs (root zone soil moisture + pond storage);
- the model-wide water balance (Sankey) flows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from pyiwfm.io.budget import BudgetReader  # noqa: E402
from pyiwfm.io.budget.checks import (  # noqa: E402
    _classify_by_titles,
    _classify_columns,
    check_budget_balance,
)
from pyiwfm.io.budget.water_balance import budget_flows, build_water_balance  # noqa: E402

# Root zone budget columns in the 2026 layout (Ag block with two storage
# pairs, Urban block with one), as (DSS name, full title, column type).
_RZ_COLUMNS = [
    ("AG_AREA", "Ag. Area (@UNITAR@)", 4),
    ("AG_PRECIP", "Ag. Precipitation", 1),
    ("AG_BGN_MS_STOR", "Ag. Beginning Moisture Storage (+)", 2),
    ("AG_BGN_PD_STOR", "Ag. Beginning Pond Storage (+)", 2),
    ("AG_INFILTR", "Ag. Infiltration (+)", 1),
    ("AG_DRAIN", "Ag. Pond Drain (-)", 1),
    ("AG_ET", "Ag. Actual ET (-)", 1),
    ("AG_PERC", "Ag. Percolation (-)", 1),
    ("AG_END_MS_STOR", "Ag. Ending Moisture Storage (-)", 3),
    ("AG_END_PD_STOR", "Ag. Ending Pond Storage (-)", 3),
    ("AG_DISCREPANCY", "Ag. Discrepancy (=)", 1),
    ("URB_BGN_STOR", "Urban Beginning Storage (+)", 2),
    ("URB_INFILTR", "Urban Infiltration (+)", 1),
    ("URB_ET", "Urban Actual ET (-)", 1),
    ("URB_END_STOR", "Urban Ending Storage (-)", 3),
    ("URB_DISCREPANCY", "Urban Discrepancy (=)", 1),
]
_LOCATIONS = ["Region1 (SR1)", "Region2 (SR2)", "ENTIRE MODEL AREA"]
_NT = 5


def _rz_values(rng: np.random.Generator, imbalance: float = 0.0) -> np.ndarray:
    """(n_timesteps, n_columns) root zone values whose discrepancies are consistent."""
    v = np.zeros((_NT, len(_RZ_COLUMNS)))
    idx = {name: i for i, (name, _, _) in enumerate(_RZ_COLUMNS)}
    for t in range(_NT):
        v[t, idx["AG_AREA"]] = 1000.0
        v[t, idx["AG_PRECIP"]] = rng.uniform(10, 20)
        bms, bpd = rng.uniform(50, 60), rng.uniform(5, 8)
        inf, drn, et, perc = rng.uniform(20, 30), rng.uniform(0, 2), rng.uniform(10, 15), 3.0
        ems = bms + inf - drn - et - perc - 1.0
        epd = bpd + 1.0
        v[t, idx["AG_BGN_MS_STOR"]], v[t, idx["AG_BGN_PD_STOR"]] = bms, bpd
        v[t, idx["AG_INFILTR"]], v[t, idx["AG_DRAIN"]] = inf, drn
        v[t, idx["AG_ET"]], v[t, idx["AG_PERC"]] = et, perc
        v[t, idx["AG_END_MS_STOR"]], v[t, idx["AG_END_PD_STOR"]] = ems - imbalance, epd
        v[t, idx["AG_DISCREPANCY"]] = imbalance
        ub, ui, ue = 30.0, rng.uniform(1, 4), rng.uniform(1, 2)
        v[t, idx["URB_BGN_STOR"]], v[t, idx["URB_INFILTR"]], v[t, idx["URB_ET"]] = ub, ui, ue
        v[t, idx["URB_END_STOR"]] = ub + ui - ue
        v[t, idx["URB_DISCREPANCY"]] = 0.0
    return v


def _write_iwfm2026_budget(
    path: Path,
    columns: list[tuple[str, str, int]],
    values_by_location: list[np.ndarray],
    locations: list[str],
    descriptor: str = "root zone budget",
) -> Path:
    """Write an HDF budget laid out the way IWFM 2026 writes it."""
    with h5py.File(path, "w") as f:
        a = f.create_group("Attributes")
        a.create_dataset("Descriptor", data=descriptor)
        a.create_dataset("NTimeSteps", data=_NT)
        a.create_dataset("TimeStep%BeginDateAndTime", data="10/31/1990_24:00")
        a.create_dataset("TimeStep%DeltaT_InMinutes", data=43200)
        a.create_dataset("TimeStep%Unit", data="1MON")
        a.create_dataset("nLocations", data=len(locations))
        a.create_dataset("cLocationNames", data=[n.encode() for n in locations])
        a.create_dataset("NAreas", data=len(locations))
        a.create_dataset("Areas", data=[1.0] * len(locations))
        # Single location-data block, but keys still carry the prefix.
        a.create_dataset("NLocationData", data=1)
        a.create_dataset("LocationData1%NDataColumns", data=len(columns))
        a.create_dataset(
            "LocationData1%cFullColumnHeaders",
            data=[b"Time"] + [t.encode() for _, t, _ in columns],
        )
        a.create_dataset("LocationData1%iDataColumnTypes", data=[c for _, _, c in columns])
        a.create_dataset("LocationData1%iColWidth", data=[17] + [14] * len(columns))
        paths = []
        for loc in locations:
            for name, _, _ in columns:
                paths.append(f"/IWFM_RZ_BUD/{loc.upper()}/VOLUME//1MON/{name}/".encode())
        a.create_dataset("DSSOutput%cPathNames", data=paths)
        for loc, vals in zip(locations, values_by_location, strict=True):
            g = f.create_group(loc)
            g.create_dataset("data", data=vals.T)  # (n_columns, n_timesteps)
    return path


@pytest.fixture
def rz2026_budget(tmp_path: Path) -> Path:
    rng = np.random.default_rng(7)
    vals = [_rz_values(rng) for _ in _LOCATIONS]
    return _write_iwfm2026_budget(tmp_path / "RootZone.hdf", _RZ_COLUMNS, vals, _LOCATIONS)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------


class TestReaderPrefixedAttributes:
    def test_headers_stay_short_names(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        assert r.get_column_headers(0) == [n for n, _, _ in _RZ_COLUMNS]

    def test_full_titles_without_time(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        titles = r.get_column_titles(0)
        assert titles == [t for _, t, _ in _RZ_COLUMNS]

    def test_column_types_and_widths_read(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        loc = r.header.location_data[0]
        assert loc.column_types == [c for _, _, c in _RZ_COLUMNS]
        assert loc.column_widths[0] == 17

    def test_area_factor_applies_to_area_column(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        raw = r.get_dataframe(0)
        conv = r.get_dataframe(0, area_factor=2.0, volume_factor=10.0)
        assert np.allclose(conv["AG_AREA"], raw["AG_AREA"] * 2.0)
        assert np.allclose(conv["AG_INFILTR"], raw["AG_INFILTR"] * 10.0)

    def test_titles_none_when_absent(self, tmp_path: Path) -> None:
        path = tmp_path / "plain.hdf"
        with h5py.File(path, "w") as f:
            a = f.create_group("Attributes")
            a.create_dataset("Descriptor", data="x")
            a.create_dataset("NTimeSteps", data=2)
            a.create_dataset("nLocations", data=1)
            a.create_dataset("cLocationNames", data=[b"L1"])
            a.create_dataset("NLocationData", data=1)
            a.create_dataset("NDataColumns", data=1)
            f.create_group("L1").create_dataset("data", data=np.ones((1, 2)))
        r = BudgetReader(path)
        assert r.get_column_titles(0) is None


# ---------------------------------------------------------------------------
# Balance checks
# ---------------------------------------------------------------------------


class TestBalanceByTitles:
    def test_multi_pair_root_zone_balances(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        for li in range(len(_LOCATIONS)):
            rep = check_budget_balance(r, location_index=li)
            assert rep.method == "titles"
            assert rep.n_violations == 0
            assert rep.max_percent_error == pytest.approx(0.0, abs=1e-9)

    def test_reproduces_iwfm_discrepancy(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(3)
        vals = [_rz_values(rng, imbalance=0.75) for _ in _LOCATIONS]
        path = _write_iwfm2026_budget(tmp_path / "rz.hdf", _RZ_COLUMNS, vals, _LOCATIONS)
        rep = check_budget_balance(BudgetReader(path), location_index=2)
        disc = [rec.discrepancy for rec in rep.records]
        assert disc == pytest.approx([0.75] * _NT)

    def test_storage_change_sums_all_pairs(self, rz2026_budget: Path) -> None:
        r = BudgetReader(rz2026_budget)
        _, v = r.get_values(0)
        idx = {n: i for i, (n, _, _) in enumerate(_RZ_COLUMNS)}
        expected = (
            v[:, idx["AG_END_MS_STOR"]]
            + v[:, idx["AG_END_PD_STOR"]]
            + v[:, idx["URB_END_STOR"]]
            - v[:, idx["AG_BGN_MS_STOR"]]
            - v[:, idx["AG_BGN_PD_STOR"]]
            - v[:, idx["URB_BGN_STOR"]]
        )
        rep = check_budget_balance(r, location_index=0)
        assert [rec.storage_change for rec in rep.records] == pytest.approx(expected.tolist())

    def test_unmarked_and_area_columns_excluded(self) -> None:
        cls = _classify_by_titles([t for _, t, _ in _RZ_COLUMNS], [c for _, _, c in _RZ_COLUMNS])
        assert cls is not None
        titles = [t for _, t, _ in _RZ_COLUMNS]
        used = cls.inflow + cls.outflow + cls.begin_storage + cls.end_storage
        assert titles.index("Ag. Area (@UNITAR@)") not in used
        assert titles.index("Ag. Precipitation") not in used
        assert titles.index("Ag. Discrepancy (=)") not in used
        assert len(cls.begin_storage) == 3
        assert len(cls.end_storage) == 3

    def test_storage_by_title_when_types_missing(self) -> None:
        titles = ["Beginning Storage (+)", "Recharge (+)", "Ending Storage (-)", "Discrepancy (=)"]
        cls = _classify_by_titles(titles, None)
        assert cls is not None
        assert cls.begin_storage == [0]
        assert cls.end_storage == [2]
        assert cls.inflow == [1]

    def test_derived_total_segment_ignored(self) -> None:
        # Small watershed budget: "Net Stream Inflow (=)" is a derived total
        titles = [
            "Root Zone Beginning Storage (+)",
            "Infiltration (+)",
            "Actual ET (-)",
            "Root Zone Ending Storage (-)",
            "Root Zone Discrepancy (=)",
            "Total Surface Flow (+)",
            "Percolation to GW (-)",
            "Net Stream Inflow (=)",
        ]
        cls = _classify_by_titles(titles, None)
        assert cls is not None
        assert cls.inflow == [1]
        assert cls.outflow == [2]

    @pytest.mark.parametrize(
        "titles",
        [
            # Land & water use: (=) is a supply shortage, not a discrepancy
            ["Ag. Supply Requirement (+)", "Ag. Pumping (-)", "Ag. Deliveries (-)",
             "Ag. Shortage (=)"],
            # Diversion details: no markers at all
            ["Actual Diversion", "Diversion Shortage", "Recoverable Loss", "Spills"],
        ],
    )  # fmt: skip
    def test_not_a_mass_balance(self, titles: list[str]) -> None:
        cls = _classify_by_titles(titles, None)
        assert cls is not None
        assert cls.method == "none"
        assert not (cls.inflow or cls.outflow or cls.begin_storage or cls.end_storage)


class TestKeywordFallback:
    def test_multiple_storage_pairs(self) -> None:
        headers = [
            "AG_BGN_MS_STOR",
            "AG_BGN_PD_STOR",
            "Recharge",
            "Pumping",
            "AG_END_MS_STOR",
            "AG_END_PD_STOR",
        ]
        cls = _classify_columns(headers)
        assert cls.begin_storage == [0, 1]
        assert cls.end_storage == [4, 5]
        assert cls.inflow == [2]
        assert cls.outflow == [3]

    def test_full_word_storage_titles(self) -> None:
        cls = _classify_columns(["Beginning Storage (+)", "Ending Storage (-)", "Pumping (-)"])
        assert cls.begin_storage == [0]
        assert cls.end_storage == [1]

    def test_diversion_spill_is_inflow(self) -> None:
        cls = _classify_columns(["Diversion Spills (+)", "DIV_SPILL", "Diversion (-)"])
        assert cls.inflow == [0, 1]
        assert cls.outflow == [2]

    def test_explicit_storage_column_overrides_pairs(self) -> None:
        cls = _classify_columns(
            ["Begin Storage", "End Storage", "Storage Change"], storage_column="Storage Change"
        )
        assert cls.begin_storage == [] and cls.end_storage == []
        assert cls.other_storage == [2]


# ---------------------------------------------------------------------------
# Water balance (Sankey)
# ---------------------------------------------------------------------------


@dataclass
class _LocData:
    column_types: list[int] = field(default_factory=list)


@dataclass
class _Header:
    location_data: list[_LocData]


class _FakeReader:
    """Minimal BudgetReader stand-in: one value per column per timestep."""

    def __init__(self, titles: list[str], per_location: dict[str, list[float]]) -> None:
        self._titles = titles
        self.locations = list(per_location)
        self._values = [np.array([row, row]) for row in per_location.values()]  # 2 steps
        self.header = _Header([_LocData([1] * len(titles))])

    def get_column_headers(self, location: int = 0) -> list[str]:
        return [t.split(" (")[0].upper().replace(" ", "_") for t in self._titles]

    def get_column_titles(self, location: int = 0) -> list[str]:
        return list(self._titles)

    def get_values(self, location: int = 0) -> tuple[np.ndarray, np.ndarray]:
        return np.arange(2.0), self._values[location]


_GW_TITLES = [
    "Percolation",
    "Beginning Storage (+)",
    "Ending Storage (-)",
    "Deep Percolation (+)",
    "Gain from Stream (+)",
    "Boundary Inflow (+)",
    "Pumping (-)",
    "GW Return Flow (-)",
    "Discrepancy (=)",
    "Cumulative Subsidence",
]
_STREAM_TITLES = [
    "Upstream Inflow (+)",
    "Downstream Outflow (-)",
    "GW Return Flow (+)",
    "Return Flow (+)",
    "Diversion Spills (+)",
    "Gain from GW_Inside Model (+)",
    "Diversion (-)",
    "Discrepancy (=)",
]


def _gw_reader() -> _FakeReader:
    #        perc  bgn  end  dperc gain_s bnd  pump gwrf disc cum
    region = [9.0, 100, 95, 10.0, 4.0, 2.0, 18.0, 3.0, 0.0, 7.0]
    model = [18.0, 200, 190, 20.0, 8.0, 4.0, 36.0, 6.0, 0.0, 14.0]
    return _FakeReader(_GW_TITLES, {"Region1": region, "ENTIRE MODEL AREA": model})


def _stream_reader() -> _FakeReader:
    #          up    down  gwrf  rf   spill gain_gw div  disc
    reach1 = [50.0, 45.0, 3.0, 2.0, 1.0, -4.0, 7.0, 0.0]
    reach2 = [45.0, 40.0, 3.0, 2.0, 0.0, -4.0, 6.0, 0.0]
    return _FakeReader(_STREAM_TITLES, {"Reach1": reach1, "Reach2": reach2})


def _links(wb: dict) -> dict[tuple[str, str], tuple[float, str]]:
    nodes = wb["nodes"]
    return {
        (nodes[lk["source"]], nodes[lk["target"]]): (lk["value"], lk["label"]) for lk in wb["links"]
    }


class TestWaterBalance:
    def test_uses_model_wide_location(self) -> None:
        flows, basis = budget_flows("gw", _gw_reader(), {"gw"})  # type: ignore[arg-type]
        assert basis == "ENTIRE MODEL AREA"
        pump = next(f for f in flows if f.labels == ["Pumping"])
        assert pump.value == pytest.approx(72.0)  # 36 x 2 steps

    def test_interface_flow_drawn_once_from_receiver(self) -> None:
        wb = build_water_balance({"gw": _gw_reader(), "stream": _stream_reader()})  # type: ignore[dict-item]
        links = _links(wb)
        # Stream loses 8/step to GW (reach sum, 2 steps = 16); GW reports
        # Gain from Stream = 8/step (2 steps = 16) -> drawn once
        assert links[("Streams", "Groundwater")][0] == pytest.approx(16.0)
        assert "Gain from Stream" in links[("Streams", "Groundwater")][1]
        assert "Gain from GW_Inside Model" not in links[("Streams", "Groundwater")][1]

    def test_gw_return_flow_not_taken_for_return_flow(self) -> None:
        wb = build_water_balance({"gw": _gw_reader(), "stream": _stream_reader()})  # type: ignore[dict-item]
        links = _links(wb)
        assert links[("Groundwater", "Streams")] == (pytest.approx(12.0), "GW Return Flow")
        assert links[("Root Zone", "Streams")] == (pytest.approx(8.0), "Return Flow")

    def test_diversion_spill_flows_into_streams(self) -> None:
        wb = build_water_balance({"stream": _stream_reader()})  # type: ignore[dict-item]
        links = _links(wb)
        assert links[("Diversions", "Streams")] == (pytest.approx(2.0), "Diversion Spills")
        assert links[("Streams", "Diversions")][0] == pytest.approx(26.0)

    def test_stream_reaches_report_net_routing(self) -> None:
        wb = build_water_balance({"stream": _stream_reader()})  # type: ignore[dict-item]
        links = _links(wb)
        # (50 + 45) - (45 + 40) = +10 per step -> 20 net inflow
        assert links[("Net Stream Inflow", "Streams")][0] == pytest.approx(20.0)
        assert wb["basis"]["stream"] == "sum of 2 locations"

    def test_storage_discrepancy_and_unmarked_not_flows(self) -> None:
        wb = build_water_balance({"gw": _gw_reader()})  # type: ignore[dict-item]
        labels = " ".join(lk["label"] for lk in wb["links"])
        for word in ("Storage", "Discrepancy", "Cumulative"):
            assert word not in labels
        assert "Percolation" not in [lk["label"] for lk in wb["links"]]

    def test_unknown_budget_types_ignored(self) -> None:
        wb = build_water_balance({"lwu": _gw_reader()})  # type: ignore[dict-item]
        assert wb["links"] == [] and wb["nodes"] == []
