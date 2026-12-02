"""Plots added for IWFM 2026.0.1848: transport, root zone parameters, balance check."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from pyiwfm.io.rootzone.v4x import (  # noqa: E402
    ElementCropRow,
    NonPondedCropConfigV4x,
    UrbanConfigV4x,
    UrbanElementRowV4x,
)
from pyiwfm.io.transport import read_transport  # noqa: E402
from pyiwfm.io.transport.results import ConcentrationResults  # noqa: E402
from pyiwfm.visualization.plot_budget import plot_budget_balance_check  # noqa: E402
from pyiwfm.visualization.plot_rootzone import (  # noqa: E402
    plot_rootzone_parameter_map,
    rootzone_element_values,
)
from pyiwfm.visualization.plot_transport import (  # noqa: E402
    plot_concentration_map,
    plot_concentration_timeseries,
    plot_particle_paths,
    plot_transport_setup,
)
from tests.conftest import make_simple_grid  # noqa: E402

FIXTURES = Path(__file__).parent.parent / "fixtures" / "iwfm2026"


@pytest.fixture(autouse=True)
def _close() -> None:
    yield
    plt.close("all")


def _conc() -> ConcentrationResults:
    # 2 x 2 grid points, 1 layer, 2 times; columns ordered ix (outer), iy (inner)
    ix = np.array([1, 1, 2, 2])
    iy = np.array([1, 2, 1, 2])
    return ConcentrationResults(
        times=["09/30/1991_24:00", "09/30/1992_24:00"],
        x=np.array([0.5, 0.5, 1.5, 1.5]),
        y=np.array([1.5, 0.5, 1.5, 0.5]),
        z=np.zeros(4),
        ix=ix,
        iy=iy,
        layer=np.ones(4, dtype=np.int64),
        values=np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0]]),
    )


def test_concentration_map_and_series() -> None:
    c = _conc()
    fig, ax = plot_concentration_map(c, "09/30/1992_24:00", grid=make_simple_grid())
    img = ax.get_images()[0]
    arr = img.get_array()
    assert arr.shape == (2, 2)
    assert np.ma.is_masked(arr[0, 0])  # zero masked
    assert arr[1, 1] == 6.0  # iy 2 (bottom row), ix 2
    plot_concentration_map(c, 0, log=True)
    fig, ax = plot_concentration_timeseries(c, 1.4, 0.6)
    line = ax.get_lines()[0]
    np.testing.assert_array_equal(line.get_ydata(), [3.0, 6.0])


def test_particle_paths() -> None:
    df = pd.DataFrame(
        {
            "time": ["t1", "t2", "t1", "t2"],
            "particle_id": [1, 1, 2, 2],
            "x": [0.0, 0.5, 1.0, 1.5],
            "y": [0.0, 0.5, 1.0, 1.5],
            "z": [1.0] * 4,
            "layer": [1, 1, 1, 2],
        }
    )
    _, ax = plot_particle_paths(df, grid=make_simple_grid())
    assert "2 particles" in ax.get_title()
    plot_particle_paths(df, color_by="layer", max_particles=1)


@pytest.mark.parametrize("case", [1, 2, 3])
def test_transport_setup(case: int) -> None:
    cfg = read_transport(
        FIXTURES / f"Transport/Case{case}/TransportMain.dat", FIXTURES, list(range(1, 442)), 2
    )
    _, ax = plot_transport_setup(cfg)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("domain" in lb for lb in labels)


def _rz_model():
    grid = make_simple_grid()
    ids = sorted(grid.elements)
    np_cfg = NonPondedCropConfigV4x(
        n_crops=2,
        curve_numbers=[ElementCropRow(e, [70.0 + e, 80.0]) for e in ids],
        initial_abstraction_flag=1,
        initial_abstraction=[ElementCropRow(e, [0.1 * e, 0.2]) for e in ids],
        root_depth_scaling=[ElementCropRow(ids[0], [1.5, 1.0])],
    )
    urban = UrbanConfigV4x(
        element_data=[
            UrbanElementRowV4x(e, 0.5, 65.0, 1, 1, 0.0, 1, 1, 1, 1, initial_abstraction=v)
            for e, v in zip(ids, [0.0, -1.0, 0.15, 0.3], strict=False)
        ]
    )
    rz = SimpleNamespace(
        nonponded_config=np_cfg, ponded_config=None, urban_config=urban, native_riparian_config=None
    )
    return SimpleNamespace(mesh=grid, rootzone=rz), ids


def test_rootzone_values_use_iwfm_defaults() -> None:
    model, ids = _rz_model()
    ia = rootzone_element_values(model, "initial_abstraction", "nonponded", 0)  # type: ignore[arg-type]
    np.testing.assert_allclose(ia, [0.1 * e for e in ids])
    urb = rootzone_element_values(model, "initial_abstraction", "urban")  # type: ignore[arg-type]
    np.testing.assert_allclose(urb, [0.2, 0.2, 0.15, 0.3])  # IA <= 0 -> 0.2
    scl = rootzone_element_values(model, "root_depth_scaling", "nonponded", 0)  # type: ignore[arg-type]
    assert scl[0] == 1.5 and np.all(scl[1:] == 1.0)
    with pytest.raises(ValueError, match="no v4.x ponded"):
        rootzone_element_values(model, "curve_number", "ponded")  # type: ignore[arg-type]
    _, ax = plot_rootzone_parameter_map(model, "curve_number", "nonponded", 1)  # type: ignore[arg-type]
    assert "curve number" in ax.get_title()


def test_balance_check_plot() -> None:
    recs = [
        SimpleNamespace(percent_error=p, date=f"1991-0{i + 1}-01T00:00:00")
        for i, p in enumerate([0.1, 2.0, 0.3])
    ]
    report = SimpleNamespace(
        records=recs,
        budget_type="gw",
        location="A",
        max_percent_error=2.0,
        n_violations=1,
        method="titles",
    )
    _, ax = plot_budget_balance_check(report, tolerance_percent=1.0)
    assert "1 step(s) over" in ax.get_title()
    report.method = "none"
    _, ax = plot_budget_balance_check(report)
    assert "not a mass balance" in ax.get_title()
