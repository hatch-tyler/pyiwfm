"""Root zone land-use files: IWFM 2026.0.1848 formats.

* v4.13 layouts (NRICE/NREFUGE, NNTV/NRPN, crop/habitat coefficient
  pointers, ponded application water per crop),
* initial abstraction (ag v4.13 FIA section; urban and native/riparian
  columns in v4.1-v4.13),
* root-depth scaling tables (v4.1-v4.13),

read the way ``Class_*LandUse_v41.f90`` reads them.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.rootzone.v4x import (
    DEFAULT_INITIAL_ABSTRACTION,
    ElementCropRow,
    NativeRiparianWriterV4x,
    NonPondedCropWriterV4x,
    PondedCropWriterV4x,
    UrbanWriterV4x,
    _version_family,
    effective_ag_initial_abstraction,
    effective_native_initial_abstraction,
    effective_urban_initial_abstraction,
    read_native_riparian_v4x,
    read_nonponded_v4x,
    read_ponded_v4x,
    read_urban_v4x,
)

NE = 2


def _nonponded(ia_section: str = "", scaling: str = "", coeff: bool = True) -> str:
    """Two crops, two elements, in the v4.13 template order."""
    coeff_block = "   0   7   8\n" if coeff else ""
    return (
        "C  non-ponded ag v4.13\n"
        "   2                 / NCROP\n"
        "   0                 / FLDMD\n"
        "   GR\n"
        "   PA\n"
        "   area.dat          / LUFLNP\n"
        "   0                 / NBCROP\n"
        "                     / CLWUBUDFL  (read even when NBCROP = 0)\n"
        "                     / CRZBUDFL\n"
        "   rootfrac.dat      / RZFRACFL\n"
        "   1.0               / FACT\n"
        "   1   4.0   1\n"
        "   2   5.0   0\n"
        "C CN\n"
        "   1   70.0   72.0\n"
        "   2   71.0   73.0\n"
        f"{ia_section}"
        "C ICET\n"
        "   0   1   2\n"
        f"{coeff_block}"
        "C ICAW\n"
        "   0   0   0\n"
        "C ICIP\n"
        "   0   1   1\n"
        "   minsm.dat         / MINSMFL\n"
        "   0   1   1\n"
        "                     / TRGSMFL\n"
        "   0   1   1\n"
        "   0   1   1\n"
        "                     / DPFL\n"
        "C IC\n"
        "   1   0.5   0.2   0.3\n"
        "   2   0.5   0.2   0.3\n"
        f"{scaling}"
    )


def _write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


# ---------------------------------------------------------------------------
# Version family
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("version", "family"),
    [("4.0", "v40"), ("4.01", "v40"), ("#4.01", "v40"), ("4.1", "v41"), ("4.12", "v41"),
     ("4.13", "v41"), ("5.0", "v5"), ("", "unknown")],
)  # fmt: skip
def test_version_family(version: str, family: str) -> None:
    # parse_version maps "4.01" and "4.1" to the same tuple; the gate must not
    assert _version_family(version) == family


# ---------------------------------------------------------------------------
# Non-ponded ag
# ---------------------------------------------------------------------------


class TestNonPondedV413:
    def test_ia_table_coeff_and_scaling(self, tmp_path: Path) -> None:
        ia = "C FIA\n   1                 / FIA\n   0   0.15   0.25\n"
        scl = "C SCLFACT\n   1   1.1   0.9\n   2   1.2   0.8\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded(ia, scl)), tmp_path, NE, version="4.13"
        )
        assert cfg.initial_abstraction_flag == 1
        assert [r.values for r in cfg.initial_abstraction] == [[0.15, 0.25]] * NE  # IE=0
        assert [r.values for r in cfg.etc_pointers] == [[1.0, 2.0]] * NE
        assert [r.values for r in cfg.crop_coeff_pointers] == [[7.0, 8.0]] * NE
        assert [r.values for r in cfg.root_depth_scaling] == [[1.1, 0.9], [1.2, 0.8]]
        assert effective_ag_initial_abstraction(cfg)[2] == [0.15, 0.25]

    def test_section_absent_when_next_line_is_etc_row(self, tmp_path: Path) -> None:
        # A v4.12-style file read as v4.13: the ETc row has 1 + NCROP numbers
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded()), tmp_path, NE, version="4.13"
        )
        assert cfg.initial_abstraction_flag is None
        assert [r.values for r in cfg.etc_pointers] == [[1.0, 2.0]] * NE
        assert effective_ag_initial_abstraction(cfg)[1] == [DEFAULT_INITIAL_ABSTRACTION] * 2

    def test_flag_zero(self, tmp_path: Path) -> None:
        ia = "   0                 / FIA\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded(ia)), tmp_path, NE, version="4.13"
        )
        assert cfg.initial_abstraction_flag == 0
        assert cfg.initial_abstraction == []

    def test_flag_other_than_0_1_warns(self, tmp_path: Path, caplog) -> None:
        ia = "   2                 / FIA\n"
        with caplog.at_level(logging.WARNING):
            cfg = read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded(ia)), tmp_path, NE, version="4.13"
            )
        assert cfg.initial_abstraction_flag == 2
        assert "treats it as 0" in caplog.text

    def test_non_integer_flag_is_fatal(self, tmp_path: Path) -> None:
        ia = "   1.0               / FIA\n"
        with pytest.raises(FileFormatError, match="FIA"):
            read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded(ia)), tmp_path, NE, version="4.13"
            )

    def test_ia_out_of_range_warns(self, tmp_path: Path, caplog) -> None:
        ia = "   1   / FIA\n   0   1.5   0.2\n"
        with caplog.at_level(logging.WARNING):
            read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded(ia)), tmp_path, NE, version="4.13"
            )
        assert "outside [0, 1)" in caplog.text

    def test_v412_reads_scaling_but_no_ia_or_coeff(self, tmp_path: Path) -> None:
        scl = "   1   2.0   2.0\n   2   3.0   3.0\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded("", scl, coeff=False)),
            tmp_path,
            NE,
            version="4.12",
        )
        assert cfg.initial_abstraction_flag is None
        assert cfg.crop_coeff_pointers == []
        assert [r.values for r in cfg.root_depth_scaling] == [[2.0, 2.0], [3.0, 3.0]]

    def test_v40_ignores_trailing_scaling(self, tmp_path: Path) -> None:
        scl = "   1   2.0   2.0\n   2   3.0   3.0\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded("", scl, coeff=False)),
            tmp_path,
            NE,
            version="4.0",
        )
        assert cfg.root_depth_scaling == []

    def test_roundtrip(self, tmp_path: Path) -> None:
        ia = "   1   / FIA\n   1   0.1   0.2\n   2   0.3   0.05\n"
        scl = "   1   1.1   0.9\n   2   1.2   0.8\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded(ia, scl)), tmp_path, NE, version="4.13"
        )
        out = tmp_path / "out.dat"
        NonPondedCropWriterV4x().write(cfg, out)
        again = read_nonponded_v4x(out, tmp_path, NE, version="4.13")
        assert again.initial_abstraction == cfg.initial_abstraction
        assert again.crop_coeff_pointers == cfg.crop_coeff_pointers
        assert again.root_depth_scaling == cfg.root_depth_scaling
        assert again.etc_pointers == cfg.etc_pointers
        assert again.initial_conditions == cfg.initial_conditions

    def test_pointer_tables_written_as_integers(self, tmp_path: Path) -> None:
        # IWFM reads column pointers with an integer list-directed read
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded()), tmp_path, NE, version="4.13"
        )
        out = tmp_path / "out.dat"
        NonPondedCropWriterV4x().write(cfg, out)
        text = out.read_text()
        etc_rows = text.split("ETc pointers")[1].splitlines()[1:3]
        for row in etc_rows:
            assert "." not in row, row

    def test_writer_refuses_ag_ia_before_v413(self, tmp_path: Path) -> None:
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded(coeff=False)), tmp_path, NE, version="4.12"
        )
        cfg.initial_abstraction_flag = 0
        with pytest.raises(ValueError, match="v4.13"):
            NonPondedCropWriterV4x().write(cfg, tmp_path / "out.dat")


class TestScalingTable:
    def test_incomplete_table_ignored_with_warning(self, tmp_path: Path, caplog) -> None:
        scl = "   1   1.1   0.9\n"  # one of two rows
        with caplog.at_level(logging.WARNING):
            cfg = read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
            )
        assert cfg.root_depth_scaling == []
        assert "IWFM ignores it" in caplog.text

    def test_malformed_value_ignored(self, tmp_path: Path, caplog) -> None:
        scl = "   1   1.1   x\n   2   1.2   0.8\n"
        with caplog.at_level(logging.WARNING):
            cfg = read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
            )
        assert cfg.root_depth_scaling == []

    def test_rows_may_wrap_lines(self, tmp_path: Path) -> None:
        # One list-directed read of NElements x (1 + NCROP) numbers
        scl = "   1   1.1\n   0.9   2\n   1.2   0.8\n"
        cfg = read_nonponded_v4x(
            _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
        )
        assert [r.values for r in cfg.root_depth_scaling] == [[1.1, 0.9], [1.2, 0.8]]

    def test_ie_zero_is_fatal(self, tmp_path: Path) -> None:
        scl = "   0   1.1   0.9\n   0   1.2   0.8\n"
        with pytest.raises(FileFormatError, match="Element ID 0"):
            read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
            )

    def test_duplicate_element_is_fatal(self, tmp_path: Path) -> None:
        scl = "   1   1.1   0.9\n   1   1.2   0.8\n"
        with pytest.raises(FileFormatError, match="more than once"):
            read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
            )

    def test_nonpositive_factor_warns(self, tmp_path: Path, caplog) -> None:
        scl = "   1   0.0   0.9\n   2   1.2   0.8\n"
        with caplog.at_level(logging.WARNING):
            read_nonponded_v4x(
                _write(tmp_path, "np.dat", _nonponded("", scl)), tmp_path, NE, version="4.13"
            )
        assert "zero root depth" in caplog.text


# ---------------------------------------------------------------------------
# Ponded ag
# ---------------------------------------------------------------------------


def _ponded_v413(ia: str = "") -> str:
    return (
        "   2                 / NRICE\n"
        "   1                 / NREFUGE\n"
        "   RICE_A\n"
        "   RICE_B\n"
        "   REF_A\n"
        "   parea.dat         / LUFLP\n"
        "   0                 / NBCROP\n"
        "                     / CLWUBUDFL\n"
        "                     / CRZBUDFL\n"
        "   1.0               / FACT\n"
        "   2.5\n"
        "   2.6\n"
        "   2.7\n"
        "   0   80.0   81.0   82.0\n"
        f"{ia}"
        "   0   1   1   2\n"
        "   0   3   3   3\n"
        "   0   0   0   0\n"
        "   0   1   1   1\n"
        "   pond.dat          / PNDTHFL\n"
        "   flow.dat          / FLOWFL\n"
        "   0   1   2   3\n"
        "   0   4   0   5\n"
        "   0   6   6   6\n"
        "   0   7   7   7\n"
        "   1   0.5   0.3   0.3   0.3\n"
        "   2   0.5   0.3   0.3   0.3\n"
        "   1   1.0   1.0   2.0\n"
        "   2   1.0   1.0   2.0\n"
    )


class TestPondedV413:
    def test_read(self, tmp_path: Path) -> None:
        ia = "   1   / FIA\n   0   0.1   0.1   0.3\n"
        cfg = read_ponded_v4x(
            _write(tmp_path, "p.dat", _ponded_v413(ia)), tmp_path, NE, version="4.13"
        )
        assert (cfg.n_rice, cfg.n_refuge, cfg.n_crops) == (2, 1, 3)
        assert cfg.crop_codes == ["RICE_A", "RICE_B", "REF_A"]
        assert cfg.root_depths == [2.5, 2.6, 2.7]
        assert [r.values for r in cfg.crop_coeff_pointers] == [[3.0, 3.0, 3.0]] * NE
        # application water: one column per crop in v4.13
        assert [r.values for r in cfg.decomp_water_pointers] == [[4.0, 0.0, 5.0]] * NE
        assert cfg.initial_abstraction_flag == 1
        assert [r.values for r in cfg.root_depth_scaling][1] == [1.0, 1.0, 2.0]

    def test_roundtrip(self, tmp_path: Path) -> None:
        cfg = read_ponded_v4x(
            _write(tmp_path, "p.dat", _ponded_v413()), tmp_path, NE, version="4.13"
        )
        out = tmp_path / "out.dat"
        PondedCropWriterV4x().write(cfg, out)
        again = read_ponded_v4x(out, tmp_path, NE, version="4.13")
        assert again.crop_codes == cfg.crop_codes
        assert again.decomp_water_pointers == cfg.decomp_water_pointers
        assert again.crop_coeff_pointers == cfg.crop_coeff_pointers
        assert again.root_depth_scaling == cfg.root_depth_scaling
        assert again.initial_abstraction_flag is None


# ---------------------------------------------------------------------------
# Urban
# ---------------------------------------------------------------------------


def _urban(rows: str, scaling: str = "") -> str:
    return (
        "   uarea.dat     / LUFLU\n"
        "   1.0           / FACT\n"
        "   2.0           / ROOTURB\n"
        "   pop.dat       / POPULFL\n"
        "   wu.dat        / WTRUSEFL\n"
        "   spec.dat      / URBSPECFL\n"
        f"{rows}"
        "   1   0.5   0.25\n"
        "   2   0.5   0.25\n"
        f"{scaling}"
    )


class TestUrban:
    def test_v412_with_ia_column(self, tmp_path: Path) -> None:
        rows = (
            "   1   0.5   65.0   0.15   1   1   0.0   4   2   2   1\n"
            "   2   0.5   66.0   0.0    1   1   0.0   4   2   2   1\n"
        )
        cfg = read_urban_v4x(
            _write(tmp_path, "u.dat", _urban(rows, "   1   1.5\n   2   0.5\n")),
            tmp_path,
            NE,
            version="4.12",
        )
        r = cfg.element_data[0]
        assert (r.curve_number, r.initial_abstraction, r.pop_column, r.water_use_column) == (
            65.0,
            0.15,
            1,
            1,
        )
        assert r.crop_coeff_column is None
        # IWFM ignores IA <= 0 for urban lands
        assert effective_urban_initial_abstraction(cfg) == {1: 0.15, 2: 0.2}
        assert [s.values for s in cfg.root_depth_scaling] == [[1.5], [0.5]]

    def test_v412_without_ia(self, tmp_path: Path) -> None:
        rows = "   0   0.5   65.0   1   1   0.0   4   2   2   1\n"  # IE=0 shorthand
        cfg = read_urban_v4x(_write(tmp_path, "u.dat", _urban(rows)), tmp_path, NE, "4.12")
        assert [r.element_id for r in cfg.element_data] == [1, 2]
        assert cfg.element_data[1].initial_abstraction is None
        assert cfg.element_data[1].etc_column == 4

    def test_v413_with_coeff_and_ia(self, tmp_path: Path, caplog) -> None:
        rows = (
            "   1   0.5   65.0   -1.0   1   1   0.0   4   9   2   2   1\n"
            "   2   0.5   65.0   0.25   1   1   0.0   4   9   2   2   1\n"
        )
        with caplog.at_level(logging.WARNING):
            cfg = read_urban_v4x(_write(tmp_path, "u.dat", _urban(rows)), tmp_path, NE, "4.13")
        assert cfg.element_data[0].crop_coeff_column == 9
        assert cfg.element_data[0].return_flow_column == 2
        assert "uses 0.2" in caplog.text
        out = tmp_path / "out.dat"
        UrbanWriterV4x().write(cfg, out)
        again = read_urban_v4x(out, tmp_path, NE, "4.13")
        assert again.element_data == cfg.element_data

    def test_v413_without_ia(self, tmp_path: Path) -> None:
        rows = "   0   0.5   65.0   1   1   0.0   4   9   2   2   1\n"
        cfg = read_urban_v4x(_write(tmp_path, "u.dat", _urban(rows)), tmp_path, NE, "4.13")
        assert cfg.element_data[0].initial_abstraction is None
        assert cfg.element_data[0].crop_coeff_column == 9


# ---------------------------------------------------------------------------
# Native / riparian
# ---------------------------------------------------------------------------


class TestNativeRiparian:
    def test_v412_with_ia_columns(self, tmp_path: Path) -> None:
        text = (
            "   narea.dat   / LUFLNVRV\n"
            "   1.0         / FACT\n"
            "   3.0\n"
            "   4.0\n"
            "   1   60.0   61.0   0.1   -0.5   5   6   12\n"
            "   2   60.0   61.0   0.0    0.3   5   6   0\n"
            "   1   0.2   0.3\n"
            "   2   0.2   0.3\n"
            "   1   1.0   2.0\n"
            "   2   1.0   2.0\n"
        )
        cfg = read_native_riparian_v4x(_write(tmp_path, "n.dat", text), tmp_path, NE, "4.12")
        r = cfg.element_data[0]
        assert (r.native_ia, r.riparian_ia, r.native_etc_column, r.riparian_stream_node) == (
            0.1,
            -0.5,
            5,
            12,
        )
        # IA < 0 -> 0.2; 0.0 is accepted
        assert effective_native_initial_abstraction(cfg) == {1: [0.1, 0.2], 2: [0.0, 0.3]}
        assert [s.values for s in cfg.root_depth_scaling] == [[1.0, 2.0]] * NE
        out = tmp_path / "out.dat"
        NativeRiparianWriterV4x().write(cfg, out)
        again = read_native_riparian_v4x(out, tmp_path, NE, "4.12")
        assert again.element_data == cfg.element_data
        assert again.root_depth_scaling == cfg.root_depth_scaling

    def test_v40_five_columns(self, tmp_path: Path) -> None:
        text = (
            "   narea.dat   / LUFLNVRV\n"
            "   1.0\n"
            "   3.0\n"
            "   4.0\n"
            "   1   60.0   61.0   5   6\n"
            "   2   60.0   61.0   5   6\n"
            "   1   0.2   0.3\n"
            "   2   0.2   0.3\n"
        )
        cfg = read_native_riparian_v4x(_write(tmp_path, "n.dat", text), tmp_path, NE, "4.0")
        assert cfg.element_data[1].riparian_etc_column == 6
        assert cfg.element_data[1].native_ia is None

    def test_v413_categories(self, tmp_path: Path) -> None:
        # NNTV = 2, NRPN = 1:  CN[3] IA[3] ICET[3] ICCFF[3] ISTRMRV
        text = (
            "   2   / NNTV\n"
            "   1   / NRPN\n"
            "   NV1\n"
            "   NV2\n"
            "   RV1\n"
            "   narea.dat   / LUFLNVRV\n"
            "   1.0         / FACT\n"
            "   3.0\n"
            "   3.5\n"
            "   4.0\n"
            "   0   60 61 62   0.2 0.1 0.3   5 6 7   8 9 10   4\n"
            "   1   0.2 0.25 0.3\n"
            "   2   0.2 0.25 0.3\n"
            "   1   1.0 1.1 1.2\n"
            "   2   1.0 1.1 1.2\n"
        )
        cfg = read_native_riparian_v4x(_write(tmp_path, "n.dat", text), tmp_path, NE, "4.13")
        assert (cfg.n_native, cfg.n_riparian, cfg.veg_codes) == (2, 1, ["NV1", "NV2", "RV1"])
        assert cfg.root_depths == [3.0, 3.5, 4.0]
        r = cfg.element_data[1]
        assert r.cns == [60.0, 61.0, 62.0]
        assert r.ias == [0.2, 0.1, 0.3]
        assert r.etc_columns == [5, 6, 7]
        assert r.coeff_columns == [8, 9, 10]
        assert r.riparian_stream_node == 4
        assert (r.native_cn, r.riparian_cn) == (60.0, 62.0)  # first native / first riparian
        assert cfg.initial_conditions[0].moistures == [0.2, 0.25, 0.3]
        out = tmp_path / "out.dat"
        NativeRiparianWriterV4x().write(cfg, out)
        again = read_native_riparian_v4x(out, tmp_path, NE, "4.13")
        assert again.element_data == cfg.element_data
        assert again.initial_conditions == cfg.initial_conditions
        assert again.root_depth_scaling == cfg.root_depth_scaling


def test_curve_number_out_of_range_warns(tmp_path: Path, caplog) -> None:
    text = _nonponded().replace("   1   70.0   72.0", "   1   170.0   72.0")
    with caplog.at_level(logging.WARNING):
        read_nonponded_v4x(_write(tmp_path, "np.dat", text), tmp_path, NE, version="4.13")
    assert "outside 0-100" in caplog.text


def test_effective_ag_ia_ignores_table_when_flag_not_one() -> None:
    from pyiwfm.io.rootzone.v4x import NonPondedCropConfigV4x

    cfg = NonPondedCropConfigV4x(
        n_crops=1,
        curve_numbers=[ElementCropRow(1, [70.0])],
        initial_abstraction_flag=2,
        initial_abstraction=[ElementCropRow(1, [0.05])],
    )
    assert effective_ag_initial_abstraction(cfg) == {1: [0.2]}
