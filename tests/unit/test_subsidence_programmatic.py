"""Subsidence defined in Python and written in IWFM's v4.0/v5.0 formats.

Covers :func:`subsidence_config_from_nodes`, the GW writer's path for
``AppGW.node_subsidence`` / ``AppGW.subsidence``, the v5.0 order of SUBDZ
(right after UNITLTOU, before the hydrograph section) and the optional
v5.0 initial interbed heads in the main and initial-conditions files.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from pyiwfm.components.groundwater import NodeSubsidence
from pyiwfm.io.groundwater.subsidence import (
    SubsidenceHydrographSpec,
    read_gw_subsidence,
    subsidence_config_from_nodes,
)
from pyiwfm.io.groundwater.subsidence_writer import write_gw_subsidence, write_subsidence_main
from pyiwfm.io.groundwater.writer import GWComponentWriter, GWWriterConfig


def _nodes(n: int = 3, n_layers: int = 2, *, delay: bool = True) -> list[NodeSubsidence]:
    return [
        NodeSubsidence(
            node_id=i + 1,
            elastic_sc=[1.0e-6 * (k + 1) for k in range(n_layers)],
            inelastic_sc=[3.0e-5 * (k + 1) for k in range(n_layers)],
            interbed_thick=[20.0 + k for k in range(n_layers)],
            interbed_thick_min=[0.5] * n_layers,
            precompact_head=[100.0 - i for _ in range(n_layers)],
            kv_sub=[2.5e-5] * n_layers if delay else [],
            n_eq=[4.0] * n_layers if delay else [],
        )
        for i in range(n)
    ]


def _data_tags(path: Path) -> list[str]:
    return [
        ln.split("/", 1)[1].strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if " / " in ln
    ]


class TestConfigFromNodes:
    def test_version_from_kv(self) -> None:
        assert subsidence_config_from_nodes(_nodes(delay=True)).version == "5.0"
        assert subsidence_config_from_nodes(_nodes(delay=False)).version == "4.0"

    def test_default_dz_gives_ten_sublayers(self) -> None:
        cfg = subsidence_config_from_nodes(_nodes(n_layers=2))
        assert cfg.interbed_dz == pytest.approx(21.0 / 19.0)

    def test_n_eq_defaults_to_one(self) -> None:
        nodes = _nodes(n_layers=1)
        for nd in nodes:
            nd.n_eq = []
        cfg = subsidence_config_from_nodes(nodes)
        assert all(p.n_eq == [1.0] for p in cfg.node_params)

    def test_missing_kv_for_a_layer_rejected(self) -> None:
        nodes = _nodes(n_layers=2)
        nodes[1].kv_sub = [1.0e-5]
        with pytest.raises(ValueError, match="kv_sub for every layer"):
            subsidence_config_from_nodes(nodes)

    def test_hydrograph_file_required_and_slash_rejected(self) -> None:
        spec = SubsidenceHydrographSpec(id=1, hydtyp=1, layer=1, x=2.0)
        with pytest.raises(ValueError, match="hydrograph_output_file"):
            subsidence_config_from_nodes(_nodes(), hydrograph_specs=[spec])
        with pytest.raises(ValueError, match="'/'"):
            subsidence_config_from_nodes(
                _nodes(), hydrograph_specs=[spec], hydrograph_output_file="../Results/S.out"
            )

    def test_initial_heads_checks(self) -> None:
        with pytest.raises(ValueError, match="version 5.0"):
            subsidence_config_from_nodes(_nodes(delay=False), initial_heads=np.zeros((3, 2)))
        with pytest.raises(ValueError, match="shape"):
            subsidence_config_from_nodes(_nodes(), initial_heads=np.zeros((2, 2)))


class TestV50FileLayout:
    def test_subdz_between_unit_and_nouts(self, tmp_path: Path) -> None:
        cfg = subsidence_config_from_nodes(_nodes(), interbed_dz=0.5)
        path = write_subsidence_main(cfg, tmp_path / "Subs.dat")
        tags = _data_tags(path)
        i = tags.index("Interbed DZ")
        assert tags[i - 1] == "Output unit"
        assert tags[i + 1] == "NOUTS"

    def test_roundtrip_with_hydrographs_and_initial_heads(self, tmp_path: Path) -> None:
        heads = np.array([[110.0, 105.5], [111.0, 106.5], [112.0, 107.25]])
        cfg = subsidence_config_from_nodes(
            _nodes(),
            interbed_dz=0.75,
            hydrograph_specs=[
                SubsidenceHydrographSpec(id=1, hydtyp=1, layer=2, x=3.0, name="N3"),
                SubsidenceHydrographSpec(id=2, hydtyp=0, layer=0, x=10.0, y=20.0, name="XY"),
            ],
            hydrograph_output_file="..\\Results\\Subs.out",
            initial_heads=heads,
        )
        path = write_subsidence_main(cfg, tmp_path / "Subs.dat")

        back = read_gw_subsidence(path, n_nodes=3, n_layers=2)
        assert back.version == "5.0"
        assert back.interbed_dz == pytest.approx(0.75)
        assert back.n_hydrograph_outputs == 2
        assert [s.layer for s in back.hydrograph_specs] == [2, 0]
        assert back.hydrograph_specs[0].x == 3.0
        np.testing.assert_allclose(back.initial_heads, heads)
        for orig, got in zip(cfg.node_params, back.node_params, strict=True):
            assert got.elastic_sc == pytest.approx(orig.elastic_sc, rel=1e-7)
            assert got.inelastic_sc == pytest.approx(orig.inelastic_sc, rel=1e-7)
            assert got.kv_sub == pytest.approx(orig.kv_sub, rel=1e-7)
            assert got.n_eq == orig.n_eq

    def test_no_initial_heads_block_by_default(self, tmp_path: Path) -> None:
        path = write_subsidence_main(subsidence_config_from_nodes(_nodes()), tmp_path / "S.dat")
        assert "FACTHSUB" not in path.read_text(encoding="utf-8")
        assert read_gw_subsidence(path, n_nodes=3, n_layers=2).initial_heads is None

    def test_kv_time_unit_roundtrip(self, tmp_path: Path) -> None:
        """The fork's optional TUNITKV line follows the conversion factors."""
        cfg = subsidence_config_from_nodes(_nodes(), kv_time_unit="1day")
        path = write_subsidence_main(cfg, tmp_path / "Subs.dat")
        tags = _data_tags(path)
        assert tags[tags.index("TUNITKV") - 1] == "Conversion factors"

        back = read_gw_subsidence(path, n_nodes=3, n_layers=2)
        assert back.kv_time_unit == "1DAY"
        assert [p.node_id for p in back.node_params] == [1, 2, 3]
        assert back.node_params[2].kv_sub == pytest.approx([2.5e-5, 2.5e-5])

    def test_no_kv_time_unit_by_default(self, tmp_path: Path) -> None:
        path = write_subsidence_main(subsidence_config_from_nodes(_nodes()), tmp_path / "S.dat")
        assert "TUNITKV" not in path.read_text(encoding="utf-8")
        assert read_gw_subsidence(path, n_nodes=3, n_layers=2).kv_time_unit == ""

    def test_kv_time_unit_checks(self) -> None:
        with pytest.raises(ValueError, match="version 5.0"):
            subsidence_config_from_nodes(_nodes(delay=False), kv_time_unit="1DAY")
        with pytest.raises(ValueError, match="not an IWFM time unit"):
            subsidence_config_from_nodes(_nodes(), kv_time_unit="7DAY")

    def test_ic_file_interbed_heads_roundtrip(self, tmp_path: Path) -> None:
        cfg = subsidence_config_from_nodes(_nodes())
        cfg._raw_ic_file = "SubsIC.dat"
        cfg.ic_interbed_thick = np.full((3, 2), 19.5)
        cfg.ic_precompact_head = np.full((3, 2), 99.0)
        cfg.ic_initial_heads = np.array([[90.0, 91.0], [92.0, 93.0], [94.0, 95.0]])
        write_gw_subsidence(cfg, tmp_path / "Subs.dat", tmp_path / "SubsIC.dat")

        back = read_gw_subsidence(tmp_path / "Subs.dat", n_nodes=3, n_layers=2)
        np.testing.assert_allclose(back.ic_interbed_thick, 19.5)
        np.testing.assert_allclose(back.ic_initial_heads, cfg.ic_initial_heads)


class TestGWWriterProgrammatic:
    def _writer(self, tmp_path: Path, gw: object) -> GWComponentWriter:
        model = MagicMock()
        model.groundwater = gw
        return GWComponentWriter(model, GWWriterConfig(output_dir=tmp_path))

    def test_node_subsidence_written_as_v50(self, tmp_path: Path) -> None:
        gw = MagicMock()
        gw.subsidence_config = None
        gw.node_subsidence = _nodes()
        gw.subsidence = []
        path = self._writer(tmp_path, gw).write_subsidence()

        back = read_gw_subsidence(path, n_nodes=3, n_layers=2)
        assert back.version == "5.0"
        assert [p.node_id for p in back.node_params] == [1, 2, 3]
        assert back.node_params[0].kv_sub == pytest.approx([2.5e-5, 2.5e-5])

    def test_explicit_config_wins(self, tmp_path: Path) -> None:
        gw = MagicMock()
        gw.subsidence_config = subsidence_config_from_nodes(_nodes(), interbed_dz=0.25)
        gw.node_subsidence = _nodes(delay=False)
        gw.subsidence = []
        path = self._writer(tmp_path, gw).write_subsidence()
        assert read_gw_subsidence(path, n_nodes=3, n_layers=2).interbed_dz == 0.25

    def test_ic_file_written_next_to_main_file(self, tmp_path: Path) -> None:
        """A config with IC data gets its IC file written and referenced."""
        cfg = subsidence_config_from_nodes(_nodes())
        cfg._raw_ic_file = r"..\..\Elsewhere\SubsIC.dat"
        cfg.ic_interbed_thick = np.full((3, 2), 19.5)
        cfg.ic_precompact_head = np.full((3, 2), 99.0)
        gw = MagicMock()
        gw.subsidence_config = cfg
        model = MagicMock()
        model.groundwater = gw
        writer = GWComponentWriter(model, GWWriterConfig(output_dir=tmp_path, gw_subdir="GW"))
        path = writer.write_subsidence()

        assert (tmp_path / "GW" / "SubsIC.dat").exists()
        assert r"GW\SubsIC.dat" in path.read_text(encoding="utf-8")
        assert cfg._raw_ic_file == r"..\..\Elsewhere\SubsIC.dat"  # model left unchanged
        back = read_gw_subsidence(path, base_dir=tmp_path, n_nodes=3, n_layers=2)
        np.testing.assert_allclose(back.ic_interbed_thick, 19.5)
