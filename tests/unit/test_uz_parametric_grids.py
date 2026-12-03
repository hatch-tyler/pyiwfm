"""Unsaturated zone files with parametric grids (NGROUP > 0): the grid
block is kept as read and written back, and what follows it (the initial
conditions) still reads. Official IWFM 2026.0.1848 cannot run parametric
unsaturated zone input (it passes 3 conversion factors where 6 are needed;
fixed in the IWFM fork, c59fd94), so this is checked by round trip only."""

from __future__ import annotations

import numpy as np

from pyiwfm.components.unsaturated_zone import AppUnsatZone
from pyiwfm.core.model import IWFMModel
from pyiwfm.io.unsaturated_zone.reader import UnsatZoneMainReader
from pyiwfm.io.unsaturated_zone.writer import UnsatZoneComponentWriter, UnsatZoneWriterConfig

UZ = r"""#4.0
     2                         / NUNSAT
     0.001                     / UZCONV
     150                       / UZITERMX
     ..\Results\UZBud.hdf     / UZBUDFL
     ..\Results\UZZBud.hdf    / UZZBUDFL
     ..\Results\UZFinal.out   / UZFNFL
     2                         / NGROUP
     1.0  1.0  1.0             / FX FTHICK FK
     1day                      / TUNITZ
C  group 1: elements 1-2 and 4 (ranges up to the comment line)
    1-2
    4
C  parametric nodes and elements
     4     / NDP
     1     / NEP
    1  1  2  3  4
    1  0.0    0.0    20.0 0.30 0.35 10.0 2   20.0 0.30 0.35 10.0 2
    2  100.0  0.0    20.0 0.31 0.35 11.0 2
                     20.0 0.31 0.35 11.0 2
    3  100.0  100.0  20.0 0.32 0.35 12.0 2   20.0 0.32 0.35 12.0 2
    4  0.0    100.0  20.0 0.33 0.35 13.0 2   20.0 0.33 0.35 13.0 2
C  group 2: element 3, one node (constant)
    3
C
     1     / NDP
     0     / NEP
    5  50.0  50.0  15.0 0.25 0.4 5.0 1   15.0 0.25 0.4 5.0 1
C  initial conditions
    0     0.12    0.15
"""


def test_parametric_block_round_trip(tmp_path) -> None:  # noqa: ANN001
    src = tmp_path / "UZ.dat"
    src.write_text(UZ, encoding="utf-8")
    cfg = UnsatZoneMainReader().read(src, base_dir=tmp_path)
    assert cfg.n_parametric_grids == 2
    assert "".join(cfg.parametric_grid_lines).count("/ NDP") == 2
    np.testing.assert_allclose(cfg.initial_soil_moisture[0], [0.12, 0.15])

    uz = AppUnsatZone.from_config(cfg)
    model = IWFMModel(name="uz", unsaturated_zone=uz)
    out_dir = tmp_path / "out"
    UnsatZoneComponentWriter(
        model, UnsatZoneWriterConfig(output_dir=out_dir, main_file="UZ.dat")
    ).write_all()
    written = next(out_dir.rglob("UZ.dat"))
    text = written.read_text(encoding="utf-8")
    assert "".join(cfg.parametric_grid_lines) in text  # verbatim
    again = UnsatZoneMainReader().read(written, base_dir=out_dir)
    assert again.n_parametric_grids == 2
    assert again.parametric_grid_lines == cfg.parametric_grid_lines
    np.testing.assert_allclose(again.initial_soil_moisture[0], [0.12, 0.15])
