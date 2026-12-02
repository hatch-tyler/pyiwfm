"""
PreProcessor Binary File Reader for IWFM.

This module reads the binary output file produced by the IWFM PreProcessor
(``PreProcessor.bin``).  The file is opened by IWFM with
``ACCESS='STREAM', FORM='UNFORMATTED'`` so it holds raw bytes with no Fortran
record markers.  Every ``WriteData`` call in the Fortran writes the value(s)
as-is:

- ``INTEGER`` -> 4-byte signed integer
- ``REAL(8)`` -> 8-byte IEEE double
- ``LOGICAL`` -> 4-byte integer (non-zero / odd = ``.TRUE.``)
- ``CHARACTER(LEN=n)`` -> exactly *n* bytes, blank padded
- arrays -> their elements back to back, 2-D arrays in column-major order;
  the array length is **not** written unless the Fortran writes it
  explicitly as a separate integer.

The layout implemented here follows ``PrintData_To_PPBinaryOutputFile`` in
``Package_Model.f90`` (IWFM 2025.0.1747 / 2026.0.1848) and the component
writers it calls, in this order:

1. AppGrid (``Class_AppGrid::WritePreProcessedData``)
2. Stratigraphy (``Class_Stratigraphy::WritePreProcessedData``)
3. Stream-lake connector (``StrmLakeConnector::WritePreprocesssedData``)
4. Stream-GW connector (``Class_StrmGWConnector`` and its versions)
5. Lake-GW connector (``LakeGWConnector::WritePreprocessedData``)
6. Lakes (``Package_AppLake`` / ``Class_BaseAppLake``)
7. Streams (``Package_AppStream`` and the v4.0/4.1/4.2/4.21/5.0 classes)
8. Matrix structure (``Package_Matrix::WritePreprocessedData``)

Indices vs. IDs
---------------
The PreProcessor converts most cross references to **1-based indices**
before writing the file.  Element vertices, face nodes/elements, subregion
element lists, lake element lists, stream reach upstream/downstream nodes
and reach/lake outflow destinations are therefore indices into the
corresponding arrays (node, element, stream node, lake).  The user-facing
IDs are available as ``app_nodes[i].id``, ``app_elements[i].id``,
``StreamData.node_ids`` and ``LakeData.lake_ids``.  :class:`StreamData`
exposes both the raw indices and the converted IDs for reach end nodes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyiwfm.io.binary import StreamAccessBinaryReader

# Fixed-length string sizes used by IWFM binary output
_SUBREGION_NAME_LEN = 50  # Class_AppGrid: iRegionNameLen
_REACH_NAME_LEN = 20  # Class_StrmReach: StrmReachType%cName
_TIME_UNIT_LEN = 6  # Class_BaseAppStream: TimeUnitRatingTableFlow

# Flow destination types (Package_Misc: f_iFlowDest_*)
FLOW_DEST_OUTSIDE = 0
FLOW_DEST_STREAM_NODE = 1
FLOW_DEST_ELEMENT = 2
FLOW_DEST_LAKE = 3
FLOW_DEST_SUBREGION = 4
FLOW_DEST_GW_ELEMENT = 5
FLOW_DEST_ELEMENT_SET = 6

#: Stream component versions understood by the reader
SUPPORTED_STREAM_VERSIONS = (40, 41, 42, 421, 50)
#: Lake component versions understood by the reader
SUPPORTED_LAKE_VERSIONS = (40, 50)


def _empty_i() -> NDArray[np.int32]:
    return np.array([], dtype=np.int32)


def _empty_f() -> NDArray[np.float64]:
    return np.array([], dtype=np.float64)


@dataclass
class RatingTableData:
    """A Fortran ``PairedDataType`` table (``NPoints``, ``XPoint``, ``YPoint``)."""

    x: NDArray[np.float64]
    y: NDArray[np.float64]

    @property
    def n_points(self) -> int:
        return int(self.x.size)


@dataclass
class AppNodeData:
    """Pre-processed application node data."""

    id: int
    area: float
    boundary_node: bool
    n_connected_node: int
    n_face_id: int
    surrounding_elements: NDArray[np.int32]
    connected_nodes: NDArray[np.int32]
    face_ids: NDArray[np.int32]
    elem_id_on_ccw_side: NDArray[np.int32]
    irrotational_coeff: NDArray[np.float64]


@dataclass
class AppElementData:
    """Pre-processed application element data."""

    id: int
    subregion: int
    area: float
    face_ids: NDArray[np.int32]
    vertex_areas: NDArray[np.float64]
    vertex_area_fractions: NDArray[np.float64]
    integral_del_shp_i_del_shp_j: NDArray[np.float64]
    integral_rot_del_shp_i_del_shp_j: NDArray[np.float64]


@dataclass
class AppFaceData:
    """Pre-processed application face data."""

    nodes: NDArray[np.int32]  # (n_faces, 2) - node indices for each face
    elements: NDArray[np.int32]  # (n_faces, 2) - element indices on each side
    boundary: NDArray[np.bool_]  # (n_faces,) - True if boundary face
    lengths: NDArray[np.float64]  # (n_faces,) - face lengths


@dataclass
class SubregionData:
    """Pre-processed subregion data."""

    id: int
    name: str
    n_elements: int
    n_neighbor_regions: int
    area: float
    region_elements: NDArray[np.int32]
    neighbor_region_ids: NDArray[np.int32]
    neighbor_n_boundary_faces: NDArray[np.int32]
    neighbor_boundary_faces: list[NDArray[np.int32]]


@dataclass
class StratigraphyData:
    """Pre-processed stratigraphy data."""

    n_layers: int
    ground_surface_elev: NDArray[np.float64]  # (n_nodes,)
    top_elev: NDArray[np.float64]  # (n_nodes, n_layers)
    bottom_elev: NDArray[np.float64]  # (n_nodes, n_layers)
    active_node: NDArray[np.bool_]  # (n_nodes, n_layers)
    active_layer_above: NDArray[np.int32]  # (n_nodes, n_layers)
    active_layer_below: NDArray[np.int32]  # (n_nodes, n_layers)
    top_active_layer: NDArray[np.int32]  # (n_nodes,)
    bottom_active_layer: NDArray[np.int32]  # (n_nodes,)


@dataclass
class StreamGWConnectorData:
    """Pre-processed stream-GW connector data.

    Versions 40, 41 and 50 store one GW node per stream node
    (``gw_nodes``/``layers``/``fractions``).  Versions 42 and 421 store a
    list of GW nodes per stream node (``node_gw_nodes`` etc.); for those,
    ``gw_nodes``/``layers`` hold the first GW node/layer of each stream node
    for backward compatibility.  ``version == 0`` means no streams.
    """

    n_stream_nodes: int
    gw_nodes: NDArray[np.int32]  # GW node index for each stream node
    layers: NDArray[np.int32]  # Layer for each connection
    version: int = 0
    fractions: NDArray[np.float64] = field(default_factory=_empty_f)
    n_total_gw_nodes: int = 0
    node_gw_nodes: list[NDArray[np.int32]] = field(default_factory=list)
    node_layers: list[NDArray[np.int32]] = field(default_factory=list)
    node_ranks: list[NDArray[np.int32]] = field(default_factory=list)
    node_fractions: list[NDArray[np.float64]] = field(default_factory=list)


@dataclass
class LakeGWConnectorData:
    """Pre-processed lake-GW connector data.

    For each lake: the lake element indices, the GW nodes of those elements
    (concatenated in element order, ``n_gw_nodes_per_element`` entries per
    element) and the aquifer layer each node interacts with.
    """

    n_lakes: int
    lake_elements: list[NDArray[np.int32]]  # Elements for each lake
    lake_nodes: list[NDArray[np.int32]]  # GW nodes for each lake
    lake_layers: list[NDArray[np.int32]] = field(default_factory=list)
    n_gw_nodes_per_element: list[NDArray[np.int32]] = field(default_factory=list)


@dataclass
class StreamLakeConnectorData:
    """Pre-processed stream-lake connector data.

    The binary holds three sub-connectors, each as ``(source, destination)``
    index pairs: stream node -> lake (``stream_nodes``/``lake_ids``), bypass
    -> lake and lake -> stream node.
    """

    n_connections: int
    stream_nodes: NDArray[np.int32]  # Stream node indices (stream -> lake)
    lake_ids: NDArray[np.int32]  # Receiving lake indices (stream -> lake)
    bypass_sources: NDArray[np.int32] = field(default_factory=_empty_i)
    bypass_lakes: NDArray[np.int32] = field(default_factory=_empty_i)
    lake_to_stream_lakes: NDArray[np.int32] = field(default_factory=_empty_i)
    lake_to_stream_nodes: NDArray[np.int32] = field(default_factory=_empty_i)


@dataclass
class StreamData:
    """Pre-processed stream data.

    Reach outflow follows the Fortran ``StrmReachType`` convention:
    ``reach_outflow_dest_type`` is an IWFM flow destination type
    (``0`` = outside the model, ``1`` = stream node, ``3`` = lake) and
    ``reach_outflow_dest`` is the 1-based *index* of the destination
    (stream node index for type 1, lake index for type 3, ``0`` for type 0).
    ``reach_outflow_dest_ids`` holds the same destination converted to the
    stream node ID (type 1); lake destinations stay lake indices unless the
    caller maps them with :attr:`LakeData.lake_ids`.

    ``reach_upstream_nodes``/``reach_downstream_nodes`` are stream node
    **IDs**; the raw indices written by IWFM are in
    ``reach_upstream_node_indices``/``reach_downstream_node_indices``.  The
    nodes of reach *i* are ``node_ids[up_idx - 1 : dn_idx]``.
    """

    n_reaches: int
    n_stream_nodes: int
    reach_ids: NDArray[np.int32]
    reach_names: list[str]
    reach_upstream_nodes: NDArray[np.int32]
    reach_downstream_nodes: NDArray[np.int32]
    reach_outflow_dest: NDArray[np.int32]
    version: int = 0
    routed: bool = True
    rating_table_time_unit: str = ""
    node_ids: NDArray[np.int32] = field(default_factory=_empty_i)
    node_lengths: NDArray[np.float64] = field(default_factory=_empty_f)
    node_bottom_elevs: NDArray[np.float64] = field(default_factory=_empty_f)
    node_rating_tables: list[RatingTableData] = field(default_factory=list)
    node_upstream_nodes: list[NDArray[np.int32]] = field(default_factory=list)
    node_wet_perimeter_tables: list[RatingTableData] = field(default_factory=list)
    reach_upstream_node_indices: NDArray[np.int32] = field(default_factory=_empty_i)
    reach_downstream_node_indices: NDArray[np.int32] = field(default_factory=_empty_i)
    reach_outflow_dest_type: NDArray[np.int32] = field(default_factory=_empty_i)
    reach_outflow_dest_ids: NDArray[np.int32] = field(default_factory=_empty_i)
    reach_upstream_reaches: list[NDArray[np.int32]] = field(default_factory=list)

    def reach_node_ids(self, i: int) -> list[int]:
        """Stream node IDs of the *i*-th reach (0-based reach position)."""
        if self.reach_upstream_node_indices.size == 0 or self.node_ids.size == 0:
            return list(
                range(int(self.reach_upstream_nodes[i]), int(self.reach_downstream_nodes[i]) + 1)
            )
        up = int(self.reach_upstream_node_indices[i])
        dn = int(self.reach_downstream_node_indices[i])
        return [int(v) for v in self.node_ids[up - 1 : dn]]


@dataclass
class LakeData:
    """Pre-processed lake data.

    Lake names and maximum elevations are simulation inputs and are not
    stored in the PreProcessor binary; ``lake_names`` defaults to
    ``"Lake <id>"`` and ``lake_max_elevations`` to ``0.0``.
    ``lake_elements``/``lake_nodes`` are element/GW node indices.
    ``lake_outflow_dest_type``/``lake_outflow_dest`` follow the same
    convention as :class:`StreamData` reach outflow.
    """

    n_lakes: int
    lake_ids: NDArray[np.int32]
    lake_names: list[str]
    lake_max_elevations: NDArray[np.float64]
    lake_elements: list[NDArray[np.int32]]
    version: int = 0
    lake_areas: NDArray[np.float64] = field(default_factory=_empty_f)
    lake_outflow_dest_type: NDArray[np.int32] = field(default_factory=_empty_i)
    lake_outflow_dest: NDArray[np.int32] = field(default_factory=_empty_i)
    lake_nodes: list[NDArray[np.int32]] = field(default_factory=list)
    lake_node_areas: list[NDArray[np.float64]] = field(default_factory=list)
    rating_tables: list[RatingTableData] = field(default_factory=list)


@dataclass
class PreprocessorBinaryData:
    """Complete preprocessor binary output structure."""

    # Grid dimensions
    n_nodes: int = 0
    n_elements: int = 0
    n_faces: int = 0
    n_subregions: int = 0
    n_boundary_faces: int = 0

    # Coordinates
    x: NDArray[np.float64] = field(default_factory=lambda: np.array([]))
    y: NDArray[np.float64] = field(default_factory=lambda: np.array([]))

    # Element connectivity.  ``vertex`` is the Fortran Vertex(4, NElements)
    # array flattened in column-major order (always 4 slots per element,
    # 0 for the unused 4th vertex of triangles); values are node indices.
    n_vertex: NDArray[np.int32] = field(default_factory=lambda: np.array([]))
    vertex: NDArray[np.int32] = field(default_factory=lambda: np.array([]))

    # App grid data
    app_nodes: list[AppNodeData] = field(default_factory=list)
    app_elements: list[AppElementData] = field(default_factory=list)
    app_faces: AppFaceData | None = None
    boundary_face_list: NDArray[np.int32] = field(default_factory=lambda: np.array([]))
    subregions: list[SubregionData] = field(default_factory=list)

    # Stratigraphy
    stratigraphy: StratigraphyData | None = None

    # Component connectors
    stream_lake_connector: StreamLakeConnectorData | None = None
    stream_gw_connector: StreamGWConnectorData | None = None
    lake_gw_connector: LakeGWConnectorData | None = None

    # Components
    lakes: LakeData | None = None
    streams: StreamData | None = None

    # Matrix data (sparse matrix structure).  ``matrix_n_equations`` is the
    # total number of equations (rows); ``matrix_connectivity`` is JND.
    matrix_n_equations: int = 0
    matrix_connectivity: NDArray[np.int32] = field(default_factory=lambda: np.array([]))
    matrix_component_ids: NDArray[np.int32] = field(default_factory=_empty_i)
    matrix_component_n_nodes: NDArray[np.int32] = field(default_factory=_empty_i)
    matrix_component_start: NDArray[np.int32] = field(default_factory=_empty_i)
    matrix_njd: NDArray[np.int32] = field(default_factory=_empty_i)
    matrix_index_diag: NDArray[np.int32] = field(default_factory=_empty_i)

    @property
    def node_ids(self) -> NDArray[np.int32]:
        """User node IDs in index order (falls back to ``1..n_nodes``)."""
        if len(self.app_nodes) == self.n_nodes:
            return np.array([n.id for n in self.app_nodes], dtype=np.int32)
        return np.arange(1, self.n_nodes + 1, dtype=np.int32)

    @property
    def element_ids(self) -> NDArray[np.int32]:
        """User element IDs in index order (falls back to ``1..n_elements``)."""
        if len(self.app_elements) == self.n_elements:
            return np.array([e.id for e in self.app_elements], dtype=np.int32)
        return np.arange(1, self.n_elements + 1, dtype=np.int32)


class PreprocessorBinaryReader:
    """Reader for IWFM PreProcessor binary output files.

    See the module docstring for the byte encoding and section order.
    """

    def __init__(self, endian: str = "<") -> None:
        self.endian = endian

    def read(self, filepath: Path | str) -> PreprocessorBinaryData:
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Binary file not found: {filepath}")

        data = PreprocessorBinaryData()

        with StreamAccessBinaryReader(filepath, self.endian) as f:
            self._read_grid_data(f, data)
            self._read_stratigraphy(f, data)
            self._read_stream_lake_connector(f, data)
            self._read_stream_gw_connector(f, data)
            self._read_lake_gw_connector(f, data)
            self._read_lake_data(f, data)
            self._read_stream_data(f, data)
            self._read_matrix_data(f, data)

        return data

    # -- helpers ------------------------------------------------------------

    @staticmethod
    def _read_paired_data(f: StreamAccessBinaryReader) -> RatingTableData:
        """``PairedData_WriteToFile``: NPoints, XPoint(NPoints), YPoint(NPoints)."""
        n = f.read_int()
        if n < 0:
            raise ValueError(f"Invalid rating table size {n} at offset {f.get_position() - 4}")
        return RatingTableData(x=f.read_doubles(n), y=f.read_doubles(n))

    # -- Section 1: AppGrid ------------------------------------------------

    def _read_grid_data(self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData) -> None:
        # 5 dimension ints
        data.n_nodes = f.read_int()
        data.n_elements = f.read_int()
        data.n_faces = f.read_int()
        data.n_subregions = f.read_int()
        data.n_boundary_faces = f.read_int()

        # Coordinates
        data.x = f.read_doubles(data.n_nodes)
        data.y = f.read_doubles(data.n_nodes)

        # Element connectivity: NVertex(NElements), Vertex(4, NElements)
        data.n_vertex = f.read_ints(data.n_elements)
        data.vertex = f.read_ints(4 * data.n_elements)

        # Per-node app data
        for _ in range(data.n_nodes):
            data.app_nodes.append(self._read_app_node(f))

        # Per-element app data
        for _ in range(data.n_elements):
            data.app_elements.append(self._read_app_element(f))

        # Face data
        data.app_faces = self._read_app_faces(f, data.n_faces)

        # Boundary face list (written even when empty)
        data.boundary_face_list = f.read_ints(data.n_boundary_faces)

        # Subregion data
        for _ in range(data.n_subregions):
            data.subregions.append(self._read_subregion(f))

    def _read_app_node(self, f: StreamAccessBinaryReader) -> AppNodeData:
        node_id = f.read_int()
        area = f.read_double()
        boundary_node = f.read_logical()
        n_connected = f.read_int()
        n_face_id = f.read_int()
        n_surround = f.read_int()
        n_connected_arr = f.read_int()

        surrounding = f.read_ints(n_surround)
        connected = f.read_ints(n_connected_arr)
        face_ids = f.read_ints(n_face_id)
        elem_ccw = f.read_ints(n_face_id)
        irrot_coeff = f.read_doubles(n_face_id)

        return AppNodeData(
            id=node_id,
            area=area,
            boundary_node=boundary_node,
            n_connected_node=n_connected,
            n_face_id=n_face_id,
            surrounding_elements=surrounding,
            connected_nodes=connected,
            face_ids=face_ids,
            elem_id_on_ccw_side=elem_ccw,
            irrotational_coeff=irrot_coeff,
        )

    def _read_app_element(self, f: StreamAccessBinaryReader) -> AppElementData:
        elem_id = f.read_int()
        subregion = f.read_int()
        area = f.read_double()
        n_faces = f.read_int()
        n_vert_area = f.read_int()
        n_del_shp = f.read_int()
        n_rot_shp = f.read_int()

        face_ids = f.read_ints(n_faces)
        vert_areas = f.read_doubles(n_vert_area)
        vert_fracs = f.read_doubles(n_vert_area)
        del_shp = f.read_doubles(n_del_shp)
        rot_shp = f.read_doubles(n_rot_shp)

        return AppElementData(
            id=elem_id,
            subregion=subregion,
            area=area,
            face_ids=face_ids,
            vertex_areas=vert_areas,
            vertex_area_fractions=vert_fracs,
            integral_del_shp_i_del_shp_j=del_shp,
            integral_rot_del_shp_i_del_shp_j=rot_shp,
        )

    def _read_app_faces(self, f: StreamAccessBinaryReader, n_faces: int) -> AppFaceData:
        """``Class_AppFace::WriteData``: per face Node(2), Element(2), Length, BoundaryFace."""
        if n_faces <= 0:
            return AppFaceData(
                nodes=np.array([], dtype=np.int32).reshape(0, 2),
                elements=np.array([], dtype=np.int32).reshape(0, 2),
                boundary=np.array([], dtype=np.bool_),
                lengths=np.array([], dtype=np.float64),
            )

        e = self.endian
        rec = np.dtype(
            [
                ("nodes", f"{e}i4", (2,)),
                ("elems", f"{e}i4", (2,)),
                ("len", f"{e}f8"),
                ("bnd", f"{e}i4"),
            ]
        )
        raw = np.frombuffer(f.read_raw(rec.itemsize * n_faces), dtype=rec, count=n_faces)
        return AppFaceData(
            nodes=raw["nodes"].astype(np.int32),
            elements=raw["elems"].astype(np.int32),
            boundary=raw["bnd"] != 0,
            lengths=raw["len"].astype(np.float64),
        )

    def _read_subregion(self, f: StreamAccessBinaryReader) -> SubregionData:
        sub_id = f.read_int()
        name = f.read_string(_SUBREGION_NAME_LEN)
        n_elements = f.read_int()
        n_neighbors = f.read_int()
        area = f.read_double()

        region_elements = f.read_ints(n_elements)
        neighbor_ids = f.read_ints(n_neighbors)
        neighbor_n_faces = f.read_ints(n_neighbors)

        # Boundary faces of all neighbours are written as one concatenated array
        neighbor_faces: list[NDArray[np.int32]] = []
        for nf in neighbor_n_faces:
            neighbor_faces.append(f.read_ints(int(nf)))

        return SubregionData(
            id=sub_id,
            name=name.strip(),
            n_elements=n_elements,
            n_neighbor_regions=n_neighbors,
            area=area,
            region_elements=region_elements,
            neighbor_region_ids=neighbor_ids,
            neighbor_n_boundary_faces=neighbor_n_faces,
            neighbor_boundary_faces=neighbor_faces,
        )

    # -- Section 2: Stratigraphy -------------------------------------------

    def _read_stratigraphy(self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData) -> None:
        n_layers = f.read_int()
        n = data.n_nodes

        # Fortran write order: NLayers, TopActiveLayer, ActiveNode,
        #   GSElev, TopElev, BottomElev
        # 2-D arrays are (NNodes, NLayers) stored column-major (Fortran order).
        top_active = f.read_ints(n)
        active_flat = f.read_logicals(n * n_layers)
        gs_elev = f.read_doubles(n)
        top_flat = f.read_doubles(n * n_layers)
        bottom_flat = f.read_doubles(n * n_layers)

        active_2d = active_flat.reshape((n, n_layers), order="F")

        # Derived: bottom-most active layer (1-based; 0 if none)
        bottom_active = np.zeros(n, dtype=np.int32)
        for k in range(n_layers):
            bottom_active[active_2d[:, k]] = k + 1

        data.stratigraphy = StratigraphyData(
            n_layers=n_layers,
            ground_surface_elev=gs_elev,
            top_elev=top_flat.reshape((n, n_layers), order="F"),
            bottom_elev=bottom_flat.reshape((n, n_layers), order="F"),
            active_node=active_2d,
            # Not stored in binary; IWFM recomputes them on read.
            active_layer_above=np.zeros((n, n_layers), dtype=np.int32),
            active_layer_below=np.zeros((n, n_layers), dtype=np.int32),
            top_active_layer=top_active,
            bottom_active_layer=bottom_active,
        )

    # -- Section 3: StrmLakeConnector (3 sub-connectors) -------------------

    def _read_stream_lake_connector(
        self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData
    ) -> None:
        def pair() -> tuple[int, NDArray[np.int32], NDArray[np.int32]]:
            n = f.read_int()
            if n > 0:
                return n, f.read_ints(n), f.read_ints(n)
            return n, _empty_i(), _empty_i()

        n1, strm_nodes, lake_ids = pair()  # stream node -> lake
        _n2, byp_src, byp_lake = pair()  # bypass -> lake
        _n3, l2s_lake, l2s_node = pair()  # lake -> stream node

        data.stream_lake_connector = StreamLakeConnectorData(
            n_connections=n1,
            stream_nodes=strm_nodes,
            lake_ids=lake_ids,
            bypass_sources=byp_src,
            bypass_lakes=byp_lake,
            lake_to_stream_lakes=l2s_lake,
            lake_to_stream_nodes=l2s_node,
        )

    # -- Section 4: StrmGWConnector ----------------------------------------

    def _read_stream_gw_connector(
        self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData
    ) -> None:
        version = f.read_int()

        if version == 0:
            data.stream_gw_connector = StreamGWConnectorData(
                n_stream_nodes=0, gw_nodes=_empty_i(), layers=_empty_i(), version=0
            )
            return

        if version in (42, 421):
            # nTotalGWNodes, NStrmNodes, then per stream node:
            #   nGWNodes, iGWNodes, iLayers, [iGWNodeRanks (421)], rFractionForGW
            n_total = f.read_int()
            n_strm = f.read_int()
            node_gw: list[NDArray[np.int32]] = []
            node_lay: list[NDArray[np.int32]] = []
            node_rank: list[NDArray[np.int32]] = []
            node_frac: list[NDArray[np.float64]] = []
            for _ in range(n_strm):
                ng = f.read_int()
                node_gw.append(f.read_ints(ng))
                node_lay.append(f.read_ints(ng))
                if version == 421:
                    node_rank.append(f.read_ints(ng))
                node_frac.append(f.read_doubles(ng))
            first_gw = np.array([a[0] if a.size else 0 for a in node_gw], dtype=np.int32)
            first_lay = np.array([a[0] if a.size else 0 for a in node_lay], dtype=np.int32)
            first_frac = np.array([a[0] if a.size else 0.0 for a in node_frac], dtype=np.float64)
            data.stream_gw_connector = StreamGWConnectorData(
                n_stream_nodes=n_strm,
                gw_nodes=first_gw,
                layers=first_lay,
                version=version,
                fractions=first_frac,
                n_total_gw_nodes=n_total,
                node_gw_nodes=node_gw,
                node_layers=node_lay,
                node_ranks=node_rank,
                node_fractions=node_frac,
            )
            return

        # Base connector (40, 41, 50): iVersion, N, iGWNode(N), iLayer(N),
        # rFractionForGW(N)
        n_strm = f.read_int()
        gw_nodes = f.read_ints(n_strm)
        layers = f.read_ints(n_strm)
        fractions = f.read_doubles(n_strm)

        data.stream_gw_connector = StreamGWConnectorData(
            n_stream_nodes=n_strm,
            gw_nodes=gw_nodes,
            layers=layers,
            version=version,
            fractions=fractions,
            n_total_gw_nodes=n_strm,
            node_gw_nodes=[gw_nodes[i : i + 1] for i in range(n_strm)],
            node_layers=[layers[i : i + 1] for i in range(n_strm)],
            node_fractions=[fractions[i : i + 1] for i in range(n_strm)],
        )

    # -- Section 5: LakeGWConnector ----------------------------------------

    def _read_lake_gw_connector(
        self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData
    ) -> None:
        n_lakes = f.read_int()

        lake_elements: list[NDArray[np.int32]] = []
        lake_nodes: list[NDArray[np.int32]] = []
        lake_layers: list[NDArray[np.int32]] = []
        n_per_elem: list[NDArray[np.int32]] = []

        # Per lake: NElems; per element: NGWNode, iElemID, iGWNode(NGWNode),
        # iLayer(NGWNode)
        for _ in range(max(n_lakes, 0)):
            ne = f.read_int()
            elems = np.zeros(ne, dtype=np.int32)
            counts = np.zeros(ne, dtype=np.int32)
            nodes: list[NDArray[np.int32]] = []
            lays: list[NDArray[np.int32]] = []
            for j in range(ne):
                ng = f.read_int()
                counts[j] = ng
                elems[j] = f.read_int()
                nodes.append(f.read_ints(ng))
                lays.append(f.read_ints(ng))
            lake_elements.append(elems)
            n_per_elem.append(counts)
            lake_nodes.append(np.concatenate(nodes).astype(np.int32) if nodes else _empty_i())
            lake_layers.append(np.concatenate(lays).astype(np.int32) if lays else _empty_i())

        data.lake_gw_connector = LakeGWConnectorData(
            n_lakes=max(n_lakes, 0),
            lake_elements=lake_elements,
            lake_nodes=lake_nodes,
            lake_layers=lake_layers,
            n_gw_nodes_per_element=n_per_elem,
        )

    # -- Section 6: AppLake (version-prefixed) -----------------------------

    def _read_lake_data(self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData) -> None:
        version = f.read_int()

        if version == 0:
            data.lakes = LakeData(
                n_lakes=0,
                lake_ids=_empty_i(),
                lake_names=[],
                lake_max_elevations=_empty_f(),
                lake_elements=[],
                version=0,
            )
            return
        if version not in SUPPORTED_LAKE_VERSIONS:
            raise ValueError(f"Unsupported lake component version {version} in preprocessor binary")

        # Class_BaseAppLake::WritePreprocessedData: NLakes, then per lake
        # ID, NElements, NNodes, Area, OutflowDestType, OutflowDest,
        # Elements(NElements), Nodes(NNodes), NodeAreas(NNodes), RatingTable
        n_lakes = f.read_int()
        lake_ids = np.zeros(n_lakes, dtype=np.int32)
        areas = np.zeros(n_lakes, dtype=np.float64)
        dest_type = np.zeros(n_lakes, dtype=np.int32)
        dest = np.zeros(n_lakes, dtype=np.int32)
        lake_elements: list[NDArray[np.int32]] = []
        lake_nodes: list[NDArray[np.int32]] = []
        node_areas: list[NDArray[np.float64]] = []
        tables: list[RatingTableData] = []

        for i in range(n_lakes):
            lake_ids[i] = f.read_int()
            ne = f.read_int()
            nn = f.read_int()
            areas[i] = f.read_double()
            dest_type[i] = f.read_int()
            dest[i] = f.read_int()
            lake_elements.append(f.read_ints(ne))
            lake_nodes.append(f.read_ints(nn))
            node_areas.append(f.read_doubles(nn))
            tables.append(self._read_paired_data(f))

        data.lakes = LakeData(
            n_lakes=n_lakes,
            lake_ids=lake_ids,
            lake_names=[f"Lake {int(lake_ids[i])}" for i in range(n_lakes)],
            lake_max_elevations=np.zeros(n_lakes, dtype=np.float64),
            lake_elements=lake_elements,
            version=version,
            lake_areas=areas,
            lake_outflow_dest_type=dest_type,
            lake_outflow_dest=dest,
            lake_nodes=lake_nodes,
            lake_node_areas=node_areas,
            rating_tables=tables,
        )

    # -- Section 7: AppStream (version-prefixed) ---------------------------

    def _read_stream_data(self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData) -> None:
        version = f.read_int()

        if version == 0:
            data.streams = StreamData(
                n_reaches=0,
                n_stream_nodes=0,
                reach_ids=_empty_i(),
                reach_names=[],
                reach_upstream_nodes=_empty_i(),
                reach_downstream_nodes=_empty_i(),
                reach_outflow_dest=_empty_i(),
                version=0,
            )
            return
        if version not in SUPPORTED_STREAM_VERSIONS:
            raise ValueError(
                f"Unsupported stream component version {version} in preprocessor binary"
            )

        routed = f.read_logical()
        n_strm_nodes = f.read_int()
        n_reaches = f.read_int()
        time_unit = ""
        if version != 50:
            time_unit = f.read_string(_TIME_UNIT_LEN).strip()

        node_ids = np.zeros(n_strm_nodes, dtype=np.int32)
        lengths = np.full(n_strm_nodes, np.nan, dtype=np.float64)
        bottoms = np.full(n_strm_nodes, np.nan, dtype=np.float64)
        tables: list[RatingTableData] = []
        upstream_nodes: list[NDArray[np.int32]] = []

        for i in range(n_strm_nodes):
            node_ids[i] = f.read_int()
            if version != 50:
                # Class_StrmNode: ID, rLength, BottomElev, RatingTable,
                #   nConnectedNodes, ConnectedNodes
                lengths[i] = f.read_double()
                bottoms[i] = f.read_double()
                tables.append(self._read_paired_data(f))
            # v5.0 (Class_StrmNode_v50): ID, nConnectedNodes, ConnectedNodes
            nc = f.read_int()
            upstream_nodes.append(f.read_ints(nc))

        wet_perim: list[RatingTableData] = []
        if version == 41:
            # Class_StrmNode_v41: wetted-perimeter tables follow the base node data
            wet_perim = [self._read_paired_data(f) for _ in range(n_strm_nodes)]

        # Class_StrmReach: ID, cName*20, UpstrmNode, DownstrmNode,
        #   OutflowDestType, OutflowDest, NUpstrmReaches, UpstrmReaches
        reach_ids = np.zeros(n_reaches, dtype=np.int32)
        reach_names: list[str] = []
        up_idx = np.zeros(n_reaches, dtype=np.int32)
        dn_idx = np.zeros(n_reaches, dtype=np.int32)
        out_type = np.zeros(n_reaches, dtype=np.int32)
        out_dest = np.zeros(n_reaches, dtype=np.int32)
        up_reaches: list[NDArray[np.int32]] = []

        for i in range(n_reaches):
            reach_ids[i] = f.read_int()
            reach_names.append(f.read_string(_REACH_NAME_LEN).strip())
            up_idx[i] = f.read_int()
            dn_idx[i] = f.read_int()
            out_type[i] = f.read_int()
            out_dest[i] = f.read_int()
            nup = f.read_int()
            up_reaches.append(f.read_ints(nup))

        if version == 421:
            # Class_AppStream_v421: wetted-perimeter tables after the reaches
            wet_perim = [self._read_paired_data(f) for _ in range(n_strm_nodes)]

        def to_id(idx: int) -> int:
            return int(node_ids[idx - 1]) if 1 <= idx <= n_strm_nodes else int(idx)

        up_ids = np.array([to_id(int(v)) for v in up_idx], dtype=np.int32)
        dn_ids = np.array([to_id(int(v)) for v in dn_idx], dtype=np.int32)
        dest_ids = np.array(
            [
                to_id(int(d)) if t == FLOW_DEST_STREAM_NODE else int(d)
                for t, d in zip(out_type, out_dest, strict=True)
            ],
            dtype=np.int32,
        )

        data.streams = StreamData(
            n_reaches=n_reaches,
            n_stream_nodes=n_strm_nodes,
            reach_ids=reach_ids,
            reach_names=reach_names,
            reach_upstream_nodes=up_ids,
            reach_downstream_nodes=dn_ids,
            reach_outflow_dest=out_dest,
            version=version,
            routed=routed,
            rating_table_time_unit=time_unit,
            node_ids=node_ids,
            node_lengths=lengths,
            node_bottom_elevs=bottoms,
            node_rating_tables=tables,
            node_upstream_nodes=upstream_nodes,
            node_wet_perimeter_tables=wet_perim,
            reach_upstream_node_indices=up_idx,
            reach_downstream_node_indices=dn_idx,
            reach_outflow_dest_type=out_type,
            reach_outflow_dest_ids=dest_ids,
            reach_upstream_reaches=up_reaches,
        )

    # -- Section 8: Matrix ---------------------------------------------------

    def _read_matrix_data(self, f: StreamAccessBinaryReader, data: PreprocessorBinaryData) -> None:
        """``Package_Matrix::WritePreprocessedData``.

        nComps, iComps(nComps), nCompNodes(nComps), iCompGlobalNodeStart(nComps),
        SIZE(NJD), NJD, iIndexDiag(SIZE(NJD)-1), SIZE(JND), JND.
        """
        if f.at_eof():
            return
        n_comps = f.read_int()
        data.matrix_component_ids = f.read_ints(n_comps)
        data.matrix_component_n_nodes = f.read_ints(n_comps)
        data.matrix_component_start = f.read_ints(n_comps)
        n_njd = f.read_int()
        data.matrix_njd = f.read_ints(n_njd)
        data.matrix_index_diag = f.read_ints(n_njd - 1)
        n_jnd = f.read_int()
        data.matrix_connectivity = f.read_ints(n_jnd)
        data.matrix_n_equations = max(n_njd - 1, 0)


def read_preprocessor_binary(filepath: Path | str, endian: str = "<") -> PreprocessorBinaryData:
    """Convenience function to read preprocessor binary file.

    Args:
        filepath: Path to the binary file
        endian: Byte order

    Returns:
        PreprocessorBinaryData with all preprocessed data
    """
    reader = PreprocessorBinaryReader(endian=endian)
    return reader.read(filepath)
