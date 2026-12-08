"""IWFM transport component (IWFM 2026.0.1848+): input and output files.

The transport component is referenced from slot 13 of the Simulation main
file.  It simulates one solute with a Lagrangian (random-walk parcel)
method and/or particle tracking, either coupled with the flow simulation
or from the saved Tecplot velocity and head outputs of an earlier run.

- :func:`read_transport` / :func:`write_transport` - the 8 input files
  (:class:`TransportConfig`)
- :func:`read_concentrations` - solute concentration output
- :func:`read_particle_paths` - particle tracking output
- :func:`read_tecplot_velocities` / :func:`iter_tecplot_velocities` - the
  groundwater velocity file used as saved flow
- :func:`lagrangian_grid` - the concentration grid as IWFM builds it

The readers reproduce how IWFM reads the files, including its quirks
(see :mod:`pyiwfm.io.transport.reader`), and record warnings in
:attr:`TransportConfig.warnings`.
"""

from __future__ import annotations

from pyiwfm.io.transport.config import (
    AquiferPropertyData,
    CommonDataConfig,
    DispersivityData,
    LagrangianSoluteConfig,
    ParticleSource,
    PartTrackingConfig,
    Point3D,
    SoluteSource,
    SoluteTransportConfig,
    TransportConfig,
    TransportMainConfig,
)
from pyiwfm.io.transport.reader import read_transport
from pyiwfm.io.transport.results import (
    ConcentrationResults,
    LagrangianGrid,
    TecplotVelocityHeader,
    VelocityBlock,
    intended_grid_counts,
    iter_tecplot_velocities,
    lagrangian_grid,
    read_concentrations,
    read_particle_paths,
    read_tecplot_velocities,
)
from pyiwfm.io.transport.writer import write_transport

__all__ = [
    "AquiferPropertyData",
    "CommonDataConfig",
    "ConcentrationResults",
    "DispersivityData",
    "LagrangianGrid",
    "LagrangianSoluteConfig",
    "ParticleSource",
    "PartTrackingConfig",
    "Point3D",
    "SoluteSource",
    "SoluteTransportConfig",
    "TecplotVelocityHeader",
    "TransportConfig",
    "TransportMainConfig",
    "VelocityBlock",
    "intended_grid_counts",
    "iter_tecplot_velocities",
    "lagrangian_grid",
    "read_concentrations",
    "read_particle_paths",
    "read_tecplot_velocities",
    "read_transport",
    "write_transport",
]
