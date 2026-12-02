"""Pumping-distribution heads file (PUMPDISTFL) of the IWFM fork 2026.0.1848.rev.

Within a layer, IWFM splits an element pump's or a well's pumping among the
nodes of its element by area fraction x Kh x saturated thickness, using
groundwater heads.  The fork's PUMPDIST option selects those heads; with
PUMPDIST 0 or 1 the heads of each time step's last split can be recorded
to PUMPDISTFL, and with PUMPDIST 2 they are read back from it
(``Package_AppPumping/PumpDistribution``).

File layout (Fortran unformatted *stream*, no record markers, native
little-endian)::

    int32   version (= 1)
    int32   NNodes
    int32   NLayers
    per time step:
        int32     time step number
        char[16]  time stamp (MM/DD/YYYY_hh:mm)
        int32     flag: 0 = the last split used the start-of-step heads
                        (no heads follow); 1 = other heads (heads follow)
        float64   heads(NNodes, NLayers), Fortran (column-major) order
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyiwfm.core.exceptions import FileFormatError

#: Format version written and read by the fork
PUMP_DIST_FILE_VERSION = 1

_STAMP_LEN = 16


@dataclass
class PumpDistRecord:
    """One time step of a pumping-distribution heads file."""

    step: int
    time_stamp: str
    flag: int  # 0: start-of-step heads (no array); 1: heads below
    heads: NDArray[np.float64] | None = None  # (n_nodes, n_layers)


@dataclass
class PumpDistHeads:
    """Contents of a pumping-distribution heads file."""

    n_nodes: int
    n_layers: int
    version: int = PUMP_DIST_FILE_VERSION
    records: list[PumpDistRecord] = field(default_factory=list)

    def heads_at(self, step: int) -> NDArray[np.float64] | None:
        """Heads used at *step*, or ``None`` when the start-of-step heads were used."""
        for rec in self.records:
            if rec.step == step:
                return rec.heads
        raise KeyError(f"no record for time step {step}")


def read_pump_dist_heads(path: Path | str) -> PumpDistHeads:
    """Read a pumping-distribution heads file (PUMPDISTFL)."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 12:
        raise FileFormatError(f"{path.name}: too short for a pumping-distribution header")
    version, n_nodes, n_layers = struct.unpack_from("<3i", data, 0)
    if version != PUMP_DIST_FILE_VERSION:
        raise FileFormatError(
            f"{path.name}: Pumping distribution heads file has format version {version}; "
            f"this program reads version {PUMP_DIST_FILE_VERSION}!"
        )
    if n_nodes <= 0 or n_layers <= 0:
        raise FileFormatError(f"{path.name}: invalid header (nodes={n_nodes}, layers={n_layers})")
    out = PumpDistHeads(n_nodes=n_nodes, n_layers=n_layers, version=version)
    pos = 12
    n_vals = n_nodes * n_layers
    head_bytes = 8 * n_vals
    while pos < len(data):
        if pos + 4 + _STAMP_LEN + 4 > len(data):
            raise FileFormatError(f"{path.name}: truncated record header at byte {pos}")
        step = struct.unpack_from("<i", data, pos)[0]
        stamp = data[pos + 4 : pos + 4 + _STAMP_LEN].decode("ascii", errors="replace")
        flag = struct.unpack_from("<i", data, pos + 4 + _STAMP_LEN)[0]
        pos += 4 + _STAMP_LEN + 4
        heads = None
        if flag == 1:
            if pos + head_bytes > len(data):
                raise FileFormatError(f"{path.name}: truncated heads for time step {step}")
            heads = (
                np.frombuffer(data, dtype="<f8", count=n_vals, offset=pos)
                .reshape((n_nodes, n_layers), order="F")
                .copy()
            )
            pos += head_bytes
        elif flag != 0:
            raise FileFormatError(f"{path.name}: invalid flag {flag} at time step {step}")
        out.records.append(PumpDistRecord(step, stamp.strip(), flag, heads))
    return out


def write_pump_dist_heads(heads: PumpDistHeads, path: Path | str) -> Path:
    """Write a pumping-distribution heads file the fork can read with PUMPDIST = 2."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<3i", heads.version, heads.n_nodes, heads.n_layers))
        for rec in heads.records:
            stamp = rec.time_stamp.ljust(_STAMP_LEN)[:_STAMP_LEN].encode("ascii")
            flag = 1 if rec.heads is not None else 0
            fh.write(struct.pack("<i", rec.step))
            fh.write(stamp)
            fh.write(struct.pack("<i", flag))
            if rec.heads is not None:
                arr = np.asarray(rec.heads, dtype="<f8")
                if arr.shape != (heads.n_nodes, heads.n_layers):
                    raise ValueError(
                        f"heads for step {rec.step} have shape {arr.shape}, expected "
                        f"{(heads.n_nodes, heads.n_layers)}"
                    )
                fh.write(arr.tobytes(order="F"))
    return path
