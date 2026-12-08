"""Data classes for the IWFM 2026.0.1848 transport component input files.

File tree (all names in the files are relative to the Simulation main
file's directory)::

    Simulation main, slot 13
    └── transport main file         TransportMainConfig
        ├── SLFL  solute main       SoluteTransportConfig
        │   ├── DISPFL  dispersivity          AquiferPropertyData (+ ratios)
        │   ├── INICONC initial concentration AquiferPropertyData
        │   └── STSLNFL Lagrangian solute     LagrangianSoluteConfig
        ├── PTFL  particle tracking PartTrackingConfig
        └── CDFL  common data       CommonDataConfig
            └── AQPORFL porosity    AquiferPropertyData
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

#: Coupling option (COUPLOPT): 1 = simulated together with flow;
#: anything else = transport only, from saved velocity and head files.
COUPLED = 1
SAVED_FLOW = 2

LAGRANGIAN = 1
FEM = 2  # accepted by IWFM but not implemented (the run crashes)

FORWARD = "FORWARD"
BACKWARD = "BACKWARD"

#: Particle-tracking solution types (SOLNTYPE)
PT_SOLUTION_TYPES = {1: "Euler", 2: "Runge-Kutta 2", 3: "Runge-Kutta 4"}


@dataclass
class AquiferPropertyData:
    """Porosity, dispersivity or initial concentration (one value per node and layer).

    ``option`` 1: ``layer_values[k]`` applies to every node of layer k+1.
    ``option`` 2: ``node_values[node_id][k]`` per node and layer.
    ``factor`` is the conversion factor (FPORSTY / FLNDISP / FCONC); stored
    values are as written in the file (unscaled).
    """

    option: int = 1
    factor: float = 1.0
    layer_values: list[float] = field(default_factory=list)
    node_values: dict[int, list[float]] = field(default_factory=dict)

    def values(self, node_ids: list[int], n_layers: int) -> list[list[float]]:
        """Scaled values as ``[layer][node]`` (IWFM's in-memory array)."""
        if self.option == 1:
            return [
                [v * self.factor] * len(node_ids)
                for v in (self.layer_values + [0.0] * n_layers)[:n_layers]
            ]
        out: list[list[float]] = []
        for k in range(n_layers):
            row = []
            for nid in node_ids:
                vals = self.node_values.get(nid, [])
                row.append(vals[k] * self.factor if k < len(vals) else 0.0)
            out.append(row)
        return out


@dataclass
class DispersivityData(AquiferPropertyData):
    """Longitudinal dispersivity plus transverse/longitudinal ratios."""

    horizontal_ratio: float = 0.1  # HTRLNGDSPR
    vertical_ratio: float = 0.1  # VTRLNGDSPR


@dataclass
class Point3D:
    x: float
    y: float
    z: float


@dataclass
class SoluteSource:
    """Lagrangian solute source: ``X Y Z CONC Q TSTART TEND``."""

    x: float
    y: float
    z: float
    concentration: float
    flow_rate: float
    start: str
    end: str


@dataclass
class ParticleSource:
    """Particle-tracking source: ``X Y Z TSTART TEND``."""

    x: float
    y: float
    z: float
    start: str
    end: str


@dataclass
class LagrangianSoluteConfig:
    """Lagrangian solute transport file (STSLNFL)."""

    output_skip: int = 1  # NTSKIP
    begin_date: str = ""  # BDT (sets only the step count; see notes)
    end_date: str = ""  # EDT
    dx: float = 0.0
    dy: float = 0.0
    lower_left: Point3D = field(default_factory=lambda: Point3D(0.0, 0.0, 0.0))
    upper_right: Point3D = field(default_factory=lambda: Point3D(0.0, 0.0, 0.0))
    n_parcels: int = 0  # NUMPAR
    concentration_factor: float = 1.0  # FACTCONC
    sources: list[SoluteSource] = field(default_factory=list)
    output_file: Path | None = None  # STROFL


@dataclass
class SoluteTransportConfig:
    """Solute transport main file (SLFL)."""

    dispersivity_file: Path | None = None
    initial_concentration_file: Path | None = None
    solution_type: int = LAGRANGIAN
    lagrangian_file: Path | None = None
    dispersivity: DispersivityData | None = None
    initial_concentration: AquiferPropertyData | None = None
    lagrangian: LagrangianSoluteConfig | None = None


@dataclass
class PartTrackingConfig:
    """Particle tracking file (PTFL)."""

    release_skip: int = 1  # RELSKIP
    output_skip: int = 1  # OUTSKIP
    begin_date: str = ""
    end_date: str = ""
    lower_left: Point3D = field(default_factory=lambda: Point3D(0.0, 0.0, 0.0))
    upper_right: Point3D = field(default_factory=lambda: Point3D(0.0, 0.0, 0.0))
    n_particles: int = 0  # NUMPAR
    track_type: str = FORWARD
    solution_type: int = 3
    sources: list[ParticleSource] = field(default_factory=list)
    output_file: Path | None = None  # PARTRCKOUT


@dataclass
class CommonDataConfig:
    """Transport common data file (CDFL)."""

    porosity_file: Path | None = None
    coupling_option: int = COUPLED
    velocity_file: Path | None = None  # VELFL (COUPLOPT != 1)
    velocity_factor: float = 1.0  # FACTVEL
    head_file: Path | None = None  # HEADFL
    # FACTHD: IWFM 2026.0.1848 uses it only as the length factor of the
    # 100 ft/day velocity cap (cap = 100 * time conversion / FACTHD); heads
    # are not scaled, and the template's "2 = meters" divides by 2.  The IWFM
    # fork (from ac66ffa) multiplies the saved heads by it (a conversion
    # factor like FACTVEL) and takes their unit from the head file's
    # "(UNIT=...)" header; FACTHD <= 0 is fatal there.  1.0 reads the same in both.
    head_factor: float = 1.0
    porosity: AquiferPropertyData | None = None

    @property
    def is_coupled(self) -> bool:
        return self.coupling_option == COUPLED


@dataclass
class TransportMainConfig:
    """Transport main file (Simulation main slot 13)."""

    solute_file: Path | None = None  # SLFL
    particle_tracking_file: Path | None = None  # PTFL
    common_data_file: Path | None = None  # CDFL


@dataclass
class TransportConfig:
    """Everything read from an IWFM transport component."""

    main_file: Path | None = None
    main: TransportMainConfig = field(default_factory=TransportMainConfig)
    common: CommonDataConfig = field(default_factory=CommonDataConfig)
    solute: SoluteTransportConfig | None = None
    particle_tracking: PartTrackingConfig | None = None
    #: Problems found while reading: input IWFM accepts but mis-handles
    warnings: list[str] = field(default_factory=list)

    @property
    def has_solute(self) -> bool:
        return self.solute is not None

    @property
    def has_particle_tracking(self) -> bool:
        return self.particle_tracking is not None
