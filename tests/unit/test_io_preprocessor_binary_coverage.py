"""Tests for pyiwfm.io.binary.preprocessor module.

The reader is exercised against small synthetic ``PreProcessor.bin`` files
that are built byte-for-byte in the layout written by the IWFM Fortran
(``PrintData_To_PPBinaryOutputFile`` and the component writers it calls),
for every stream component version (4.0, 4.1, 4.2, 4.21, 5.0).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

from pyiwfm.io.binary import (
    AppElementData,
    AppNodeData,
    PreprocessorBinaryData,
    PreprocessorBinaryReader,
    StratigraphyData,
    read_preprocessor_binary,
)
from pyiwfm.io.binary.preprocessor import (
    FLOW_DEST_LAKE,
    FLOW_DEST_OUTSIDE,
    FLOW_DEST_STREAM_NODE,
    RatingTableData,
)

# ---------------------------------------------------------------------------
# Synthetic binary builder (stream access, little endian)
# ---------------------------------------------------------------------------


class _Bin:
    """Accumulates bytes exactly as IWFM's FortBinFileType%WriteData does."""

    def __init__(self) -> None:
        self.buf = bytearray()

    def i(self, *vals: int) -> _Bin:
        for v in vals:
            self.buf += struct.pack("<i", int(v))
        return self

    def d(self, *vals: float) -> _Bin:
        for v in vals:
            self.buf += struct.pack("<d", float(v))
        return self

    def logical(self, v: bool) -> _Bin:
        # Intel Fortran .TRUE. is -1
        return self.i(-1 if v else 0)

    def s(self, text: str, length: int) -> _Bin:
        self.buf += text.ljust(length)[:length].encode("ascii")
        return self

    def table(self, x: list[float], y: list[float]) -> _Bin:
        self.i(len(x))
        self.d(*x)
        self.d(*y)
        return self


# Synthetic model: 4 nodes (IDs 11..14), 1 quad element (ID 21),
# 4 faces, 1 subregion, 2 layers, 4 stream nodes (IDs 101..104) in two
# reaches, 1 lake (ID 5).
NODE_IDS = [11, 12, 13, 14]
STRM_IDS = [101, 102, 103, 104]


def _write_grid(b: _Bin) -> None:
    b.i(4, 1, 4, 1, 4)  # NNodes, NElements, NFaces, NSubregions, NBoundaryFaces
    b.d(0.0, 100.0, 100.0, 0.0)  # X
    b.d(0.0, 0.0, 100.0, 100.0)  # Y
    b.i(4)  # NVertex
    b.i(1, 2, 3, 4)  # Vertex(4,1)
    for k, nid in enumerate(NODE_IDS):  # AppNode
        b.i(nid).d(2500.0).logical(True).i(2, 2, 1, 2)
        b.i(1)  # SurroundingElement
        b.i((k + 1) % 4 + 1, (k + 3) % 4 + 1)  # ConnectedNode
        b.i(k + 1, (k + 3) % 4 + 1)  # FaceID
        b.i(1, 0)  # ElemID_OnCCWSide
        b.d(0.5, 0.5)  # IrrotationalCoeff
    # AppElement: ID, Subregion, Area, sizes(4,4,6,6), FaceID, VertexArea,
    # VertexAreaFraction, DELShp, RotDELShp
    b.i(21, 1).d(10000.0).i(4, 4, 6, 6)
    b.i(1, 2, 3, 4)
    b.d(*[2500.0] * 4)
    b.d(*[0.25] * 4)
    b.d(*[1.0] * 6)
    b.d(*[0.0] * 6)
    # Faces: per face Node(2), Element(2), Length, BoundaryFace
    for k in range(4):
        b.i(k + 1, (k + 1) % 4 + 1, 1, 0).d(100.0).logical(True)
    b.i(1, 2, 3, 4)  # BoundaryFaceList
    # Subregion: ID, Name*50, NRegionElements, NNeighborRegions, Area,
    # RegionElements, (no neighbours)
    b.i(1).s("Region One", 50).i(1, 0).d(10000.0).i(1)


def _write_strat(b: _Bin) -> None:
    b.i(2)  # NLayers
    b.i(1, 1, 1, 1)  # TopActiveLayer
    for v in [True, True, True, True, True, True, False, True]:  # ActiveNode(4,2)
        b.logical(v)
    b.d(100.0, 101.0, 102.0, 103.0)  # GSElev
    b.d(100.0, 101.0, 102.0, 103.0, 50.0, 51.0, 52.0, 53.0)  # TopElev(4,2)
    b.d(50.0, 51.0, 52.0, 53.0, 0.0, 1.0, 2.0, 3.0)  # BottomElev(4,2)


def _write_strm_lake(b: _Bin) -> None:
    b.i(1).i(4).i(1)  # stream node 4 -> lake 1
    b.i(0)  # no bypass -> lake
    b.i(1).i(1).i(2)  # lake 1 -> stream node 2


def _write_strm_gw(b: _Bin, version: int) -> None:
    if version == 0:
        b.i(0)
        return
    if version in (42, 421):
        b.i(version, 5, 4)  # iVersion, nTotalGWNodes, NStrmNodes
        for k in range(4):
            ng = 2 if k == 0 else 1
            b.i(ng)
            b.i(*[k + 1 + j for j in range(ng)])  # iGWNodes
            b.i(*[1] * ng)  # iLayers
            if version == 421:
                b.i(*range(1, ng + 1))  # iGWNodeRanks
            b.d(*[1.0 / ng] * ng)  # rFractionForGW
        return
    b.i(version, 4)
    b.i(1, 2, 3, 4)  # iGWNode
    b.i(1, 1, 2, 2)  # iLayer
    b.d(1.0, 1.0, 0.5, 0.5)  # rFractionForGW


def _write_lake_gw(b: _Bin) -> None:
    b.i(1)  # nLakes
    b.i(1)  # NElems
    b.i(4, 1).i(1, 2, 3, 4).i(1, 1, 1, 1)  # NGWNode, iElemID, iGWNode, iLayer


def _write_lake(b: _Bin) -> None:
    b.i(40)  # component version
    b.i(1)  # NLakes
    b.i(5, 1, 4).d(10000.0).i(FLOW_DEST_STREAM_NODE, 2)
    b.i(1)  # Elements
    b.i(1, 2, 3, 4)  # Nodes
    b.d(2500.0, 2500.0, 2500.0, 2500.0)  # NodeAreas
    b.table([100.0, 110.0], [0.0, 1.0e5])


def _write_stream(b: _Bin, version: int) -> None:
    if version == 0:
        b.i(0)
        return
    b.i(version).logical(True).i(4, 2)  # iComponentVersion, lRouted, NStrmNodes, NReaches
    if version != 50:
        b.s("1min", 6)
    upstream = [[], [1], [], [3]]
    for k, sid in enumerate(STRM_IDS):
        b.i(sid)
        if version != 50:
            b.d(1000.0 * (k + 1)).d(90.0 - k)
            b.table([90.0 - k, 95.0 - k], [0.0, 60.0 * (k + 1)])
        b.i(len(upstream[k]))
        if upstream[k]:
            b.i(*upstream[k])
    if version == 41:
        for k in range(4):
            b.table([0.0, 5.0], [10.0 + k, 20.0 + k])
    # Reaches: ID, cName*20, UpstrmNode, DownstrmNode, OutflowDestType,
    # OutflowDest, NUpstrmReaches, UpstrmReaches
    b.i(7).s("Upper", 20).i(1, 2, FLOW_DEST_STREAM_NODE, 3, 0)
    b.i(8).s("Lower", 20).i(3, 4, FLOW_DEST_LAKE, 1, 1, 7)
    if version == 421:
        for k in range(4):
            b.table([0.0, 5.0], [30.0 + k, 40.0 + k])


def _write_matrix(b: _Bin) -> None:
    b.i(2)  # nComps
    b.i(1, 3)  # iComps
    b.i(4, 1)  # nCompNodes
    b.i(1, 5)  # iCompGlobalNodeStart
    b.i(6).i(1, 3, 5, 7, 9, 10)  # SIZE(NJD), NJD
    b.i(1, 3, 5, 7, 9)  # iIndexDiag
    b.i(9).i(1, 2, 2, 3, 3, 4, 4, 1, 5)  # SIZE(JND), JND


def _build(path: Path, stream_version: int = 40, gw_version: int | None = None) -> Path:
    if gw_version is None:
        gw_version = {40: 40, 41: 41, 42: 42, 421: 421, 50: 50, 0: 0}[stream_version]
    b = _Bin()
    _write_grid(b)
    _write_strat(b)
    _write_strm_lake(b)
    _write_strm_gw(b, gw_version)
    _write_lake_gw(b)
    _write_lake(b)
    _write_stream(b, stream_version)
    _write_matrix(b)
    path.write_bytes(bytes(b.buf))
    return path


# ---------------------------------------------------------------------------
# Dataclass construction tests
# ---------------------------------------------------------------------------


class TestDataclasses:
    def test_app_node(self) -> None:
        node = AppNodeData(
            id=1,
            area=100.0,
            boundary_node=True,
            n_connected_node=3,
            n_face_id=2,
            surrounding_elements=np.array([1, 2, 3], dtype=np.int32),
            connected_nodes=np.array([10, 20, 30], dtype=np.int32),
            face_ids=np.array([5, 6], dtype=np.int32),
            elem_id_on_ccw_side=np.array([1, 2], dtype=np.int32),
            irrotational_coeff=np.array([0.5, 0.7], dtype=np.float64),
        )
        assert node.id == 1
        assert node.boundary_node is True

    def test_app_element(self) -> None:
        elem = AppElementData(
            id=42,
            subregion=2,
            area=500.0,
            face_ids=np.array([10, 11, 12], dtype=np.int32),
            vertex_areas=np.ones(4),
            vertex_area_fractions=np.ones(4) / 4,
            integral_del_shp_i_del_shp_j=np.ones(9),
            integral_rot_del_shp_i_del_shp_j=np.zeros(9),
        )
        assert elem.id == 42

    def test_defaults(self) -> None:
        data = PreprocessorBinaryData()
        assert data.n_nodes == 0
        assert data.app_faces is None
        assert data.streams is None
        assert data.matrix_n_equations == 0
        assert data.matrix_connectivity.shape == (0,)
        assert data.node_ids.size == 0
        assert data.element_ids.size == 0

    def test_stratigraphy_data(self) -> None:
        strat = StratigraphyData(
            n_layers=1,
            ground_surface_elev=np.zeros(2),
            top_elev=np.zeros((2, 1)),
            bottom_elev=np.zeros((2, 1)),
            active_node=np.ones((2, 1), dtype=np.bool_),
            active_layer_above=np.zeros((2, 1), dtype=np.int32),
            active_layer_below=np.zeros((2, 1), dtype=np.int32),
            top_active_layer=np.ones(2, dtype=np.int32),
            bottom_active_layer=np.ones(2, dtype=np.int32),
        )
        assert strat.top_elev.shape == (2, 1)

    def test_rating_table_n_points(self) -> None:
        t = RatingTableData(x=np.array([1.0, 2.0]), y=np.array([3.0, 4.0]))
        assert t.n_points == 2


# ---------------------------------------------------------------------------
# Full-file reads
# ---------------------------------------------------------------------------


class TestReadSyntheticBinary:
    @pytest.fixture
    def data(self, tmp_path: Path) -> PreprocessorBinaryData:
        return read_preprocessor_binary(_build(tmp_path / "pp.bin", 40))

    def test_grid(self, data: PreprocessorBinaryData) -> None:
        assert (data.n_nodes, data.n_elements, data.n_faces) == (4, 1, 4)
        np.testing.assert_array_equal(data.node_ids, NODE_IDS)
        np.testing.assert_array_equal(data.element_ids, [21])
        np.testing.assert_array_equal(data.vertex, [1, 2, 3, 4])
        node = data.app_nodes[0]
        assert node.boundary_node is True
        np.testing.assert_array_equal(node.connected_nodes, [2, 4])
        np.testing.assert_allclose(node.irrotational_coeff, [0.5, 0.5])
        elem = data.app_elements[0]
        assert elem.subregion == 1
        assert elem.integral_del_shp_i_del_shp_j.size == 6

    def test_faces_interleaved(self, data: PreprocessorBinaryData) -> None:
        faces = data.app_faces
        assert faces is not None
        np.testing.assert_array_equal(faces.nodes[1], [2, 3])
        np.testing.assert_array_equal(faces.elements[:, 0], [1, 1, 1, 1])
        np.testing.assert_allclose(faces.lengths, [100.0] * 4)
        assert faces.boundary.all()
        np.testing.assert_array_equal(data.boundary_face_list, [1, 2, 3, 4])

    def test_subregion(self, data: PreprocessorBinaryData) -> None:
        sub = data.subregions[0]
        assert sub.name == "Region One"
        np.testing.assert_array_equal(sub.region_elements, [1])

    def test_stratigraphy(self, data: PreprocessorBinaryData) -> None:
        st = data.stratigraphy
        assert st is not None
        assert st.n_layers == 2
        np.testing.assert_allclose(st.top_elev[:, 1], [50.0, 51.0, 52.0, 53.0])
        np.testing.assert_allclose(st.bottom_elev[3], [53.0, 3.0])
        assert not st.active_node[2, 1]
        np.testing.assert_array_equal(st.bottom_active_layer, [2, 2, 1, 2])

    def test_connectors(self, data: PreprocessorBinaryData) -> None:
        sl = data.stream_lake_connector
        assert sl is not None
        assert sl.n_connections == 1
        np.testing.assert_array_equal(sl.stream_nodes, [4])
        np.testing.assert_array_equal(sl.lake_to_stream_nodes, [2])
        assert sl.bypass_sources.size == 0
        sg = data.stream_gw_connector
        assert sg is not None
        assert sg.version == 40
        np.testing.assert_array_equal(sg.gw_nodes, [1, 2, 3, 4])
        np.testing.assert_array_equal(sg.layers, [1, 1, 2, 2])
        np.testing.assert_allclose(sg.fractions, [1.0, 1.0, 0.5, 0.5])
        lg = data.lake_gw_connector
        assert lg is not None
        np.testing.assert_array_equal(lg.lake_elements[0], [1])
        np.testing.assert_array_equal(lg.lake_nodes[0], [1, 2, 3, 4])

    def test_lake(self, data: PreprocessorBinaryData) -> None:
        lk = data.lakes
        assert lk is not None
        assert lk.version == 40
        np.testing.assert_array_equal(lk.lake_ids, [5])
        assert lk.lake_names == ["Lake 5"]
        np.testing.assert_array_equal(lk.lake_outflow_dest_type, [FLOW_DEST_STREAM_NODE])
        np.testing.assert_array_equal(lk.lake_outflow_dest, [2])
        np.testing.assert_allclose(lk.lake_node_areas[0], [2500.0] * 4)
        assert lk.rating_tables[0].n_points == 2

    def test_streams(self, data: PreprocessorBinaryData) -> None:
        s = data.streams
        assert s is not None
        assert s.version == 40 and s.routed
        assert s.rating_table_time_unit == "1min"
        np.testing.assert_array_equal(s.node_ids, STRM_IDS)
        np.testing.assert_allclose(s.node_bottom_elevs, [90.0, 89.0, 88.0, 87.0])
        np.testing.assert_allclose(s.node_lengths, [1000.0, 2000.0, 3000.0, 4000.0])
        np.testing.assert_allclose(s.node_rating_tables[3].y, [0.0, 240.0])
        np.testing.assert_array_equal(s.node_upstream_nodes[3], [3])
        assert s.reach_names == ["Upper", "Lower"]
        np.testing.assert_array_equal(s.reach_upstream_node_indices, [1, 3])
        np.testing.assert_array_equal(s.reach_upstream_nodes, [101, 103])
        np.testing.assert_array_equal(s.reach_downstream_nodes, [102, 104])
        np.testing.assert_array_equal(s.reach_outflow_dest_type, [1, 3])
        np.testing.assert_array_equal(s.reach_outflow_dest, [3, 1])
        np.testing.assert_array_equal(s.reach_outflow_dest_ids, [103, 1])
        np.testing.assert_array_equal(s.reach_upstream_reaches[1], [7])
        assert s.reach_node_ids(1) == [103, 104]
        assert s.node_wet_perimeter_tables == []

    def test_matrix(self, data: PreprocessorBinaryData) -> None:
        assert data.matrix_n_equations == 5
        np.testing.assert_array_equal(data.matrix_component_ids, [1, 3])
        np.testing.assert_array_equal(data.matrix_njd, [1, 3, 5, 7, 9, 10])
        np.testing.assert_array_equal(data.matrix_index_diag, [1, 3, 5, 7, 9])
        assert data.matrix_connectivity.size == 9


class TestStreamVersions:
    def test_v41_wet_perimeter_after_nodes(self, tmp_path: Path) -> None:
        s = read_preprocessor_binary(_build(tmp_path / "pp.bin", 41)).streams
        assert s is not None and s.version == 41
        assert len(s.node_wet_perimeter_tables) == 4
        np.testing.assert_allclose(s.node_wet_perimeter_tables[2].y, [12.0, 22.0])
        assert s.reach_names == ["Upper", "Lower"]

    def test_v42_multi_gw_nodes(self, tmp_path: Path) -> None:
        data = read_preprocessor_binary(_build(tmp_path / "pp.bin", 42))
        sg = data.stream_gw_connector
        assert sg is not None and sg.version == 42
        assert sg.n_total_gw_nodes == 5
        np.testing.assert_array_equal(sg.node_gw_nodes[0], [1, 2])
        np.testing.assert_allclose(sg.node_fractions[0], [0.5, 0.5])
        np.testing.assert_array_equal(sg.gw_nodes, [1, 2, 3, 4])
        assert sg.node_ranks == []
        assert data.streams is not None and data.streams.version == 42
        assert data.matrix_n_equations == 5

    def test_v421_ranks_and_wet_perimeter_after_reaches(self, tmp_path: Path) -> None:
        data = read_preprocessor_binary(_build(tmp_path / "pp.bin", 421))
        sg = data.stream_gw_connector
        assert sg is not None
        np.testing.assert_array_equal(sg.node_ranks[0], [1, 2])
        s = data.streams
        assert s is not None and s.version == 421
        np.testing.assert_allclose(s.node_wet_perimeter_tables[3].y, [33.0, 43.0])
        assert data.matrix_n_equations == 5

    def test_v50_minimal_nodes(self, tmp_path: Path) -> None:
        data = read_preprocessor_binary(_build(tmp_path / "pp.bin", 50))
        s = data.streams
        assert s is not None and s.version == 50
        assert s.rating_table_time_unit == ""
        assert s.node_rating_tables == []
        assert np.isnan(s.node_bottom_elevs).all()
        np.testing.assert_array_equal(s.node_upstream_nodes[1], [1])
        np.testing.assert_array_equal(s.reach_outflow_dest_type, [1, 3])
        assert data.matrix_n_equations == 5

    def test_no_streams(self, tmp_path: Path) -> None:
        data = read_preprocessor_binary(_build(tmp_path / "pp.bin", 0))
        assert data.streams is not None and data.streams.n_reaches == 0
        assert data.stream_gw_connector is not None
        assert data.stream_gw_connector.n_stream_nodes == 0
        assert data.matrix_n_equations == 5

    def test_unsupported_stream_version(self, tmp_path: Path) -> None:
        path = _build(tmp_path / "pp.bin", 40)
        raw = bytearray(path.read_bytes())
        # Patch the stream component version (first int after the lake section)
        b = _Bin()
        _write_grid(b)
        _write_strat(b)
        _write_strm_lake(b)
        _write_strm_gw(b, 40)
        _write_lake_gw(b)
        _write_lake(b)
        off = len(b.buf)
        raw[off : off + 4] = struct.pack("<i", 99)
        path.write_bytes(bytes(raw))
        with pytest.raises(ValueError, match="stream component version 99"):
            read_preprocessor_binary(path)

    def test_outflow_outside(self, tmp_path: Path) -> None:
        path = tmp_path / "pp.bin"
        _build(path, 40)
        raw = path.read_bytes()
        # Rewrite reach "Lower" to drain outside the model (type 0, dest 0)
        old = struct.pack("<5i", 3, 4, FLOW_DEST_LAKE, 1, 1)
        new = struct.pack("<5i", 3, 4, FLOW_DEST_OUTSIDE, 0, 1)
        assert raw.count(old) == 1
        path.write_bytes(raw.replace(old, new))
        s = read_preprocessor_binary(path).streams
        assert s is not None
        np.testing.assert_array_equal(s.reach_outflow_dest_type, [1, 0])
        np.testing.assert_array_equal(s.reach_outflow_dest_ids, [103, 0])


class TestModelFromBinary:
    def test_from_preprocessor_binary_uses_ids(self, tmp_path: Path) -> None:
        from pyiwfm.core.model import IWFMModel

        model = IWFMModel.from_preprocessor_binary(_build(tmp_path / "pp.bin", 40))
        assert sorted(model.mesh.nodes) == NODE_IDS
        assert model.mesh.elements[21].vertices == (11, 12, 13, 14)
        assert model.streams is not None
        assert model.streams.reaches[8].nodes == [103, 104]
        assert model.streams.nodes[101].gw_node == 11
        assert model.streams.nodes[104].bottom_elev == 87.0
        assert model.lakes is not None
        assert model.lakes.lakes[5].elements == [21]


class TestReaderBasics:
    def test_file_not_found_raises(self) -> None:
        with pytest.raises(FileNotFoundError, match="Binary file not found"):
            read_preprocessor_binary(Path("nonexistent_file.bin"))

    def test_endian(self) -> None:
        assert PreprocessorBinaryReader().endian == "<"
        assert PreprocessorBinaryReader(endian=">").endian == ">"

    def test_truncated_file_raises(self, tmp_path: Path) -> None:
        path = _build(tmp_path / "pp.bin", 40)
        path.write_bytes(path.read_bytes()[:500])
        with pytest.raises(EOFError):
            read_preprocessor_binary(path)
