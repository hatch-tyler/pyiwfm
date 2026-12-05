"""Readers for the IWFM 2026.0.1848 transport component input files.

The files are read the way ``Package_Transport`` (``TransportManager.f90``,
``TransportDataReader.f90``, ``Package_LagrangianSoluteTransport.f90``,
``Package_ParticleTracking.f90``) reads them, quirks included:

* Where IWFM stops with an error, :class:`FileFormatError` is raised with
  IWFM's message.
* Where IWFM accepts the input but misreads it, silently ignores it, or
  crashes later, the file is read the way IWFM reads it and a warning is
  logged and recorded in :attr:`TransportConfig.warnings`.

All file names are resolved against the IWFM working directory (the
directory of the Simulation main file).
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pyiwfm.core.exceptions import FileFormatError
from pyiwfm.io.transport._fortran import FortranLineReader, parse_real
from pyiwfm.io.transport.config import (
    BACKWARD,
    COUPLED,
    FEM,
    FORWARD,
    LAGRANGIAN,
    PT_SOLUTION_TYPES,
    SAVED_FLOW,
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

logger = logging.getLogger(__name__)

#: Extensions IWFM opens as text files
TEXT_EXTENSIONS = {".txt", ".dat", ".in", ".in1", ".in2", ".out", ".bud"}

_TIMESTAMP_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})_(\d{2}):(\d{2})$")
_TOKEN_LEN = 16  # f_iTimeStampLength: source tokens are CHARACTER(16)


class _Ctx:
    """Shared state while reading one transport component."""

    def __init__(
        self,
        cfg: TransportConfig,
        working_dir: Path,
        node_ids: list[int] | None,
        n_layers: int | None,
        simulation_begin: str | None,
    ) -> None:
        self.cfg = cfg
        self.working_dir = working_dir
        self.node_ids = node_ids
        self.n_layers = n_layers
        self.simulation_begin = simulation_begin

    def warn(self, message: str) -> None:
        logger.warning("%s", message)
        self.cfg.warnings.append(message)

    def resolve(self, name: str) -> Path | None:
        name = name.strip()
        if not name:
            return None
        p = Path(name.replace("\\", "/"))
        return p if p.is_absolute() else (self.working_dir / p)

    def check_text(self, path: Path, description: str) -> None:
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            self.warn(
                f"{path.name}: IWFM opens the {description} only with a text extension "
                f"({', '.join(sorted(TEXT_EXTENSIONS))}) and stops on {path.suffix or 'none'}"
            )


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


def _read_timestamp(r: FortranLineReader, what: str, ctx: _Ctx, wrong_msg: str) -> str:
    """BDT/EDT: whole record, left-adjusted, columns 1-16 only (no '/' strip)."""
    raw = r.read_line(what).lstrip()
    stamp = raw[:16]
    if not _TIMESTAMP_RE.match(stamp):
        raise FileFormatError(
            f"{r.path.name}: {what} must be in MM/DD/YYYY_hh:mm format, got {stamp!r} "
            f"(IWFM: '{wrong_msg}')",
            line_number=r.line_number,
        )
    return stamp


def _timestamp_key(stamp: str) -> tuple[int, int, int, int, int]:
    m = _TIMESTAMP_RE.match(stamp)
    if not m:
        return (0, 0, 0, 0, 0)
    mo, d, y, hh, mm = (int(g) for g in m.groups())
    return (y, mo, d, hh, mm)


def _read_point(r: FortranLineReader, what: str) -> Point3D:
    x, y, z = r.read_reals(3, what)
    return Point3D(x, y, z)


def _tokenize_source(line: str, ctx: _Ctx, r: FortranLineReader, n: int, what: str) -> list[str]:
    """IWFM's hand tokeniser: blanks/tabs/commas, each token cut to 16 chars."""
    tokens = [t for t in re.split(r"[ \t,]+", line.strip()) if t]
    if len(tokens) < n:
        raise FileFormatError(
            f"{r.path.name}: {what} needs {n} values, found {len(tokens)} "
            "(IWFM stops with a Fortran read error)",
            line_number=r.line_number,
        )
    tokens = tokens[:n]
    long = [t for t in tokens if len(t) > _TOKEN_LEN]
    if long:
        ctx.warn(
            f"{r.path.name} line {r.line_number}: {what} value(s) {long} are longer than "
            f"{_TOKEN_LEN} characters; IWFM truncates them to {_TOKEN_LEN}"
        )
    return [t[:_TOKEN_LEN] for t in tokens]


def _check_source_xy(
    r: FortranLineReader, i: int, x: float, y: float, z: float, ll: Point3D, ur: Point3D, ctx: _Ctx
) -> None:
    if not (ll.x <= x <= ur.x):
        raise FileFormatError(
            f"{r.path.name}: X coordinate for source {i} is outside the transport domain!",
            line_number=r.line_number,
        )
    if not (ll.y <= y <= ur.y):
        raise FileFormatError(
            f"{r.path.name}: Y coordinate for source {i} is outside the transport domain!",
            line_number=r.line_number,
        )
    if not (min(ll.z, ur.z) <= z <= max(ll.z, ur.z)):
        # IWFM 2026.0.1848's "Z" check re-tests X, so Z is never validated there
        ctx.warn(
            f"{r.path.name}: Z = {z} of source {i} is outside the domain Z range "
            f"[{ll.z}, {ur.z}]; IWFM 2026.0.1848 does not check Z (its Z test re-tests "
            "X), the IWFM fork stops"
        )


# ---------------------------------------------------------------------------
# Aquifer property files: porosity, dispersivity, initial concentration
# ---------------------------------------------------------------------------


def _peek_record_tokens(r: FortranLineReader) -> int | None:
    """Value tokens on the next non-comment record, without consuming it."""
    pos = r._pos  # noqa: SLF001 - same package
    lines = r._lines  # noqa: SLF001
    while pos < len(lines) and lines[pos][:1] in ("C", "c", "*"):
        pos += 1
    while pos < len(lines) and not lines[pos].strip():
        pos += 1
    if pos >= len(lines):
        return None
    text = lines[pos].split("/")[0] if " /" in lines[pos] else lines[pos]
    return len(text.replace(",", " ").split())


def _read_property_table(
    r: FortranLineReader,
    data: AquiferPropertyData,
    ctx: _Ctx,
    label: str,
    not_in_model_msg: str,
    duplicate_msg: str,
    undefined_msg: str,
) -> None:
    n_layers = ctx.n_layers
    if data.option == 1:
        if n_layers is None:
            raise FileFormatError(
                f"{r.path.name}: the number of layers is needed to read {label} (option 1)"
            )
        for k in range(n_layers):
            # IDLYR is ignored: record k is layer k
            _idlyr, value = r.read_values(2, f"{label} for layer {k + 1}")
            data.layer_values.append(parse_real(value))
        return
    if data.option != 2:
        ctx.warn(
            f"{r.path.name}: {label} option {data.option} is not 1 or 2; IWFM reads no "
            "values and leaves them 0 (porosity 0 gives infinite pore velocities)"
        )
        return
    if ctx.node_ids is None or n_layers is None:
        raise FileFormatError(
            f"{r.path.name}: node IDs and the number of layers are needed to read "
            f"{label} (option 2)"
        )
    # Layers 2..NL: IWFM 2026.0.1848 reads two values per row and ignores the
    # first; the IWFM fork (from ac66ffa, as the template shows) reads one
    # value per row. A one-value row is read as the fork reads it, a longer
    # one as IWFM 2026.0.1848 does; "value value" rows read the same in both.
    known = set(ctx.node_ids)
    warned_short = warned_long = warned_differ = False
    for _ in range(len(ctx.node_ids)):
        vals: list[float] = []
        node_id = -1
        for k in range(n_layers):
            ntok = _peek_record_tokens(r)
            if k > 0 and ntok == 1:
                if not warned_short:
                    warned_short = True
                    ctx.warn(
                        f"{r.path.name} line {r.line_number + 1}: {label} rows for layers "
                        "2..NL have one value (the IWFM fork's layout); IWFM 2026.0.1848 "
                        "reads 2 values per layer row, so it takes the next line's first "
                        "value and every following node shifts"
                    )
                (value,) = r.read_values(1, f"{label} (layer {k + 1})")
                vals.append(parse_real(value))
                continue
            if ntok is not None and ntok > 2 and not warned_long:
                warned_long = True
                ctx.warn(
                    f"{r.path.name} line {r.line_number + 1}: {label} row has {ntok} "
                    "values; IWFM reads only the first 2 per layer and ignores the rest "
                    "of the line (layers 2..NL need their own rows)"
                )
            first, value = r.read_values(2, f"{label} (layer {k + 1})")
            if k > 0 and parse_real(first) != parse_real(value) and not warned_differ:
                warned_differ = True
                ctx.warn(
                    f"{r.path.name} line {r.line_number}: {label} row for layer {k + 1} "
                    f"is '{first} {value}'; IWFM 2026.0.1848 reads {value}, the IWFM fork "
                    f"reads {first} (it takes one value per row for layers 2..NL; give the "
                    "value twice for both)"
                )
            if k == 0:
                node_id = int(parse_real(first))
                if node_id not in known:
                    raise FileFormatError(
                        f"{r.path.name}: {not_in_model_msg.format(id=node_id)}",
                        line_number=r.line_number,
                    )
                if node_id in data.node_values:
                    raise FileFormatError(
                        f"{r.path.name}: {duplicate_msg.format(id=node_id)}",
                        line_number=r.line_number,
                    )
            vals.append(parse_real(value))
        data.node_values[node_id] = vals
    for nid in ctx.node_ids:
        if nid not in data.node_values:
            raise FileFormatError(f"{r.path.name}: {undefined_msg.format(id=nid)}")


_POROSITY_MSGS = (
    "Groundwater node ID {id} listed for aquifer parameters is not in the model!",
    "Groundwater node ID {id} is listed more than once for aquifer parameter entry!",
    "Aquifer porosity is not defined at node {id}!",
)
_DISPERSIVITY_MSGS = (
    "Groundwater node ID {id} listed for aquifer parameters is not in the model!",
    "Groundwater node ID {id} is listed more than once for aquifer parameter entry!",
    "Aquifer parameters are not defined at node {id}!",
)
_CONC_MSGS = (
    "Groundwater node ID {id} listed for initial concentration is not in the model!",
    "Groundwater node ID {id} is listed more than once for initial concentration entry!",
    "Initial concentration is not defined at node {id}!",
)


def read_porosity(path: Path, ctx: _Ctx) -> AquiferPropertyData:
    r = FortranLineReader(path)
    data = AquiferPropertyData(option=r.read_int("AQPARAOPT"), factor=r.read_real("FPORSTY"))
    _read_property_table(r, data, ctx, "porosity", *_POROSITY_MSGS)
    return data


def read_dispersivity(path: Path, ctx: _Ctx) -> DispersivityData:
    r = FortranLineReader(path)
    data = DispersivityData(option=r.read_int("DISPSTYOPT"), factor=r.read_real("FLNDISP"))
    _read_property_table(r, data, ctx, "dispersivity", *_DISPERSIVITY_MSGS)
    # A zero ratio is valid in the IWFM fork (from ac66ffa; only negative ratios
    # are fatal), which always reads both. IWFM 2026.0.1848 skips VTRLNGDSPR
    # after a zero HTRLNGDSPR and closes the file on either zero, so the run
    # fails anyway there: the file is read as the fork reads it.
    data.horizontal_ratio = r.read_real("HTRLNGDSPR")
    data.vertical_ratio = r.read_real("VTRLNGDSPR")
    for name, ratio in (
        ("HTRLNGDSPR", data.horizontal_ratio),
        ("VTRLNGDSPR", data.vertical_ratio),
    ):
        if ratio == 0.0:
            ctx.warn(
                f"{path.name}: {name} = 0. IWFM 2026.0.1848 closes the solute transport "
                "main file, so its run stops with 'An unopened file is being accessed!' "
                "while reading INICONC; the IWFM fork accepts it"
            )
    return data


def read_initial_concentration(path: Path, ctx: _Ctx) -> AquiferPropertyData:
    r = FortranLineReader(path)
    data = AquiferPropertyData(option=r.read_int("ICOPT"), factor=r.read_real("FCONC"))
    _read_property_table(r, data, ctx, "initial concentration", *_CONC_MSGS)
    return data


# ---------------------------------------------------------------------------
# Lagrangian solute transport
# ---------------------------------------------------------------------------


def read_lagrangian_solute(path: Path, ctx: _Ctx) -> LagrangianSoluteConfig:
    r = FortranLineReader(path)
    cfg = LagrangianSoluteConfig()
    cfg.output_skip = r.read_int("NTSKIP")
    if cfg.output_skip <= 0:
        raise FileFormatError(
            f"{path.name}: Output time skip is not defined !", line_number=r.line_number
        )
    wrong = "Simulation ending time should be in MM/DD/YYYY_hh:mm format!"
    cfg.begin_date = _read_timestamp(r, "BDT", ctx, wrong)
    cfg.end_date = _read_timestamp(r, "EDT", ctx, wrong)
    if _timestamp_key(cfg.end_date) <= _timestamp_key(cfg.begin_date):
        ctx.warn(
            f"{path.name}: solute transport EDT {cfg.end_date} is not after BDT; IWFM "
            "reports 'Solute transport end time is not defined!' but continues and crashes"
        )
    if ctx.simulation_begin and cfg.begin_date != ctx.simulation_begin:
        ctx.warn(
            f"{path.name}: solute transport BDT {cfg.begin_date} differs from the "
            f"Simulation BDT {ctx.simulation_begin}; IWFM 2026.0.1848 always starts "
            "transport at the Simulation BDT and uses this BDT only to count the steps "
            "to EDT; the IWFM fork starts at this BDT and stops if it is earlier"
        )
    cfg.dx = r.read_real("DX")
    if cfg.dx <= 0:
        raise FileFormatError(f"{path.name}: DX is not defined !", line_number=r.line_number)
    cfg.dy = r.read_real("DY")
    if cfg.dy <= 0:
        raise FileFormatError(f"{path.name}: DY is not defined!", line_number=r.line_number)
    if cfg.dx != cfg.dy:
        ctx.warn(
            f"{path.name}: DX ({cfg.dx}) differs from DY ({cfg.dy}). IWFM 2026.0.1848 counts "
            "grid columns with DY and rows with DX (NX = (Xur-Xll)/DY, NY = (Yur-Yll)/DX) but "
            "spaces them by DX and DY, so the grid over- or under-runs the domain (fixed "
            "in the IWFM fork)"
        )
    cfg.lower_left = _read_point(r, "X_LWRLFT Y_LWRLFT Z_LWRLFT")
    cfg.upper_right = _read_point(r, "X_UPRRGT Y_UPRRGT Z_UPRRGT")
    cfg.n_parcels = r.read_int("NUMPAR")
    if cfg.n_parcels <= 0:
        raise FileFormatError(
            f"{path.name}: Number of Largangian parcels  is not defined !",
            line_number=r.line_number,
        )
    cfg.concentration_factor = r.read_real("FACTCONC")
    if cfg.concentration_factor <= 0:
        ctx.warn(
            f"{path.name}: FACTCONC = {cfg.concentration_factor} <= 0; IWFM reports "
            "'Concentration conversion factor not defined or read error!' but continues"
        )
    n_src = r.read_int("NUMSRC")
    if n_src > cfg.n_parcels:
        raise FileFormatError(
            f"{path.name}: Number of sources (NUMSRC) is greater than number of parcels (NUMPAR) !",
            line_number=r.line_number,
        )
    if n_src <= 0:
        ctx.warn(f"{path.name}: NUMSRC = {n_src}; IWFM's source handling misbehaves with 0")
    for i in range(1, n_src + 1):
        line = r.read_line(f"solute source {i}")
        tok = _tokenize_source(line, ctx, r, 7, f"solute source {i}")
        try:
            x, y, z, conc, q = (parse_real(t) for t in tok[:5])
        except ValueError as exc:
            raise FileFormatError(
                f"{path.name}: invalid number in solute source {i}: {tok[:5]}",
                line_number=r.line_number,
            ) from exc
        _check_source_xy(r, i, x, y, z, cfg.lower_left, cfg.upper_right, ctx)
        for t in tok[5:7]:
            if not _TIMESTAMP_RE.match(t):
                raise FileFormatError(
                    f"{path.name}: source {i} time {t!r} is not MM/DD/YYYY_hh:mm (IWFM: "
                    "'Simulation starting time should be in MM/DD/YYYY_hh:mm format!')",
                    line_number=r.line_number,
                )
        cfg.sources.append(SoluteSource(x, y, z, conc, q, tok[5], tok[6]))
    out = r.read_string("STROFL")
    if not out:
        raise FileFormatError(
            f"{path.name}: No solute transport output file name is specified!",
            line_number=r.line_number,
        )
    cfg.output_file = ctx.resolve(out)
    if cfg.output_file is not None:
        ctx.check_text(cfg.output_file, "end-of-simulation solute transport output file")
    return cfg


def read_solute_main(path: Path, ctx: _Ctx) -> SoluteTransportConfig:
    r = FortranLineReader(path)
    cfg = SoluteTransportConfig()
    disp = r.read_string("DISPFL")
    if not disp:
        raise FileFormatError(
            f"{path.name}: No aquifer property file name is specified for Dispersivity!"
        )
    cfg.dispersivity_file = ctx.resolve(disp)
    assert cfg.dispersivity_file is not None
    ctx.check_text(cfg.dispersivity_file, "solute transport dispersivity file")
    cfg.dispersivity = read_dispersivity(cfg.dispersivity_file, ctx)
    ini = r.read_string("INICONC")
    if not ini:
        raise FileFormatError(
            f"{path.name}: No aquifer property file name is specified for InitialConcentration!"
        )
    cfg.initial_concentration_file = ctx.resolve(ini)
    assert cfg.initial_concentration_file is not None
    ctx.check_text(cfg.initial_concentration_file, "solute transport initial concentration file")
    cfg.initial_concentration = read_initial_concentration(cfg.initial_concentration_file, ctx)
    cfg.solution_type = r.read_int("SLNTYPE")
    lag = r.read_string("STSLNFL")
    cfg.lagrangian_file = ctx.resolve(lag)
    if cfg.solution_type == FEM:
        ctx.warn(
            f"{path.name}: SLNTYPE = 2 (FEM) is accepted by IWFM but not implemented; the "
            "run crashes"
        )
    elif cfg.solution_type != LAGRANGIAN:
        raise FileFormatError(
            f"{path.name}: SLNTYPE = {cfg.solution_type} must be 1 (Lagrangian) or 2 "
            "(IWFM stops without a message)",
            line_number=r.line_number,
        )
    if cfg.solution_type == LAGRANGIAN:
        if cfg.lagrangian_file is None:
            raise FileFormatError(f"{path.name}: STSLNFL (Lagrangian solute file) is blank")
        ctx.check_text(cfg.lagrangian_file, "Lagrangian solute transport file")
        cfg.lagrangian = read_lagrangian_solute(cfg.lagrangian_file, ctx)
    return cfg


# ---------------------------------------------------------------------------
# Particle tracking
# ---------------------------------------------------------------------------


def read_particle_tracking(path: Path, ctx: _Ctx) -> PartTrackingConfig:
    r = FortranLineReader(path)
    cfg = PartTrackingConfig()
    unopened = "IWFM closes the file and stops with 'An unopened file is being accessed!'"
    cfg.release_skip = r.read_int("RELSKIP")
    if cfg.release_skip == 0:
        raise FileFormatError(f"{path.name}: RELSKIP = 0; {unopened}", line_number=r.line_number)
    cfg.output_skip = r.read_int("OUTSKIP")
    if cfg.output_skip == 0:
        raise FileFormatError(f"{path.name}: OUTSKIP = 0; {unopened}", line_number=r.line_number)
    if cfg.release_skip < 0 or cfg.output_skip < 0:
        ctx.warn(f"{path.name}: negative RELSKIP/OUTSKIP are accepted by IWFM")
    wrong = "Simulation ending time should be in MM/DD/YYYY_hh:mm format!"
    cfg.begin_date = _read_timestamp(r, "BDT", ctx, wrong)
    cfg.end_date = _read_timestamp(r, "EDT", ctx, wrong)
    if _timestamp_key(cfg.end_date) <= _timestamp_key(cfg.begin_date):
        ctx.warn(
            f"{path.name}: particle tracking EDT {cfg.end_date} is not after BDT; IWFM "
            "silently skips particle tracking"
        )
    if ctx.simulation_begin and cfg.begin_date != ctx.simulation_begin:
        ctx.warn(
            f"{path.name}: particle tracking BDT {cfg.begin_date} differs from the "
            f"Simulation BDT {ctx.simulation_begin}; IWFM 2026.0.1848 starts at the "
            "Simulation BDT; the IWFM fork starts at this BDT and stops if it is earlier"
        )
    cfg.lower_left = _read_point(r, "X_LWRLFT Y_LWRLFT Z_LWRLFT")
    cfg.upper_right = _read_point(r, "X_UPRRGT Y_UPRRGT Z_UPRRGT")
    cfg.n_particles = r.read_int("NUMPAR")
    if cfg.n_particles <= 0:
        raise FileFormatError(
            f"{path.name}: Error Reading Number of Particles !", line_number=r.line_number
        )
    raw_type = r.read_string("TRACKTYPE")
    track = raw_type[:8]
    if track not in (FORWARD, BACKWARD):
        hint = " (IWFM compares case-sensitively)" if track.upper() in (FORWARD, BACKWARD) else ""
        raise FileFormatError(
            f"{path.name}: TRACKTYPE {raw_type!r} must be FORWARD or BACKWARD{hint}; {unopened}",
            line_number=r.line_number,
        )
    if raw_type != track:
        ctx.warn(f"{path.name}: TRACKTYPE {raw_type!r} is read by IWFM as {track!r}")
    cfg.track_type = track
    cfg.solution_type = r.read_int("SOLNTYPE")
    if cfg.solution_type not in PT_SOLUTION_TYPES:
        raise FileFormatError(
            f"{path.name}: Error Reading Solution Type ! (SOLNTYPE must be 1, 2 or 3)",
            line_number=r.line_number,
        )
    n_src = r.read_int("NUMSRC")
    if n_src > cfg.n_particles:
        raise FileFormatError(
            f"{path.name}: Number of sources (NUMSRC) is greater than number of parcels (NUMPAR) !",
            line_number=r.line_number,
        )
    for i in range(1, n_src + 1):
        line = r.read_line(f"particle source {i}")
        tok = _tokenize_source(line, ctx, r, 5, f"particle source {i}")
        try:
            x, y, z = (parse_real(t) for t in tok[:3])
        except ValueError as exc:
            raise FileFormatError(
                f"{path.name}: invalid number in particle source {i}: {tok[:3]}",
                line_number=r.line_number,
            ) from exc
        _check_source_xy(r, i, x, y, z, cfg.lower_left, cfg.upper_right, ctx)
        for t in tok[3:5]:
            if not _TIMESTAMP_RE.match(t):
                raise FileFormatError(
                    f"{path.name}: source {i} time {t!r} is not MM/DD/YYYY_hh:mm",
                    line_number=r.line_number,
                )
        cfg.sources.append(ParticleSource(x, y, z, tok[3], tok[4]))
    out = r.read_string("PARTRCKOUT")
    if not out:
        raise FileFormatError(
            f"{path.name}: No particle tracking output file name is specified!",
            line_number=r.line_number,
        )
    cfg.output_file = ctx.resolve(out)
    if cfg.output_file is not None:
        ctx.check_text(cfg.output_file, "end-of-simulation particle tracking output file")
    return cfg


# ---------------------------------------------------------------------------
# Common data and main file
# ---------------------------------------------------------------------------


def read_common_data(path: Path, ctx: _Ctx) -> CommonDataConfig:
    r = FortranLineReader(path)
    cfg = CommonDataConfig()
    por = r.read_string("AQPORFL")
    if not por:
        raise FileFormatError(
            f"{path.name}: No aquifer property file name is specified for Porosity!"
        )
    cfg.porosity_file = ctx.resolve(por)
    assert cfg.porosity_file is not None
    ctx.check_text(cfg.porosity_file, "transport aquifer porosity file")
    cfg.porosity = read_porosity(cfg.porosity_file, ctx)
    cfg.coupling_option = r.read_int("COUPLOPT")
    if cfg.coupling_option == COUPLED:
        return cfg  # the saved-flow lines are never read
    if cfg.coupling_option != SAVED_FLOW:
        ctx.warn(
            f"{path.name}: COUPLOPT = {cfg.coupling_option}; IWFM treats any value other "
            "than 1 as 2 (transport only, from saved velocity and head files)"
        )
    vel = r.read_string("VELFL")
    if not vel:
        raise FileFormatError(f"{path.name}: No velocity file name is specified!")
    cfg.velocity_file = ctx.resolve(vel)
    assert cfg.velocity_file is not None
    ctx.check_text(cfg.velocity_file, "saved velocity file")
    cfg.velocity_factor = r.read_real("FACTVEL")
    if cfg.velocity_factor < 0:
        raise FileFormatError(
            f"{path.name}: Velocity conversion factor is less than zero!",
            line_number=r.line_number,
        )
    cfg.head_file = ctx.resolve(r.read_string("HEADFL"))
    cfg.head_factor = r.read_real("FACTHD")
    if cfg.head_factor < 0:
        raise FileFormatError(
            f"{path.name}: FACTHD is less than zero (IWFM reports 'Velocity conversion "
            "factor is less than zero!')",
            line_number=r.line_number,
        )
    if cfg.head_factor == 0:
        ctx.warn(f"{path.name}: FACTHD = 0; the IWFM fork stops ('must be greater than zero')")
    elif cfg.head_factor != 1.0:
        ctx.warn(
            f"{path.name}: FACTHD = {cfg.head_factor}. IWFM 2026.0.1848 does not scale heads "
            "with it; it only divides the 100 ft/day velocity cap by it (the template's "
            "'2 = meters' therefore halves the cap, where a metre model needs 3.2808). The "
            "IWFM fork multiplies the saved heads by it (a conversion factor); 1.0 reads "
            "the same in both"
        )
    return cfg


def read_transport(
    main_file: Path | str,
    working_dir: Path | str | None = None,
    node_ids: list[int] | None = None,
    n_layers: int | None = None,
    simulation_begin: str | None = None,
) -> TransportConfig:
    """Read an IWFM transport component.

    Parameters
    ----------
    main_file : Path or str
        Transport main file (Simulation main file slot 13).
    working_dir : Path or str, optional
        Directory the file names inside the transport files are relative
        to: the Simulation main file's directory.  Defaults to the parent
        of *main_file*'s directory tree that makes the porosity file exist,
        falling back to *main_file*'s directory.
    node_ids : list[int], optional
        Groundwater node IDs (needed for option-2 property tables).
    n_layers : int, optional
        Number of aquifer layers (needed for the property tables).
    simulation_begin : str, optional
        Simulation BDT (``MM/DD/YYYY_hh:mm``), to flag transport BDTs that
        IWFM ignores.

    Returns
    -------
    TransportConfig
    """
    main_file = Path(main_file)
    cfg = TransportConfig(main_file=main_file)
    wd = Path(working_dir) if working_dir is not None else _guess_working_dir(main_file)
    ctx = _Ctx(cfg, wd, node_ids, n_layers, simulation_begin)

    r = FortranLineReader(main_file)
    sl = r.read_string("SLFL")
    pt = r.read_string("PTFL")
    cd_name = r.read_string("CDFL")
    if len(cd_name) > 200:
        ctx.warn(
            f"{main_file.name}: CDFL is {len(cd_name)} characters; IWFM reads only the first "
            "200 (ALine*200)"
        )
        cd_name = cd_name[:200]
    cfg.main = TransportMainConfig(
        solute_file=ctx.resolve(sl),
        particle_tracking_file=ctx.resolve(pt),
        common_data_file=ctx.resolve(cd_name),
    )
    if cfg.main.solute_file is None and cfg.main.particle_tracking_file is None:
        raise FileFormatError(
            f"{main_file.name}: Neither solute transport nor particle tracking file is defined !"
        )
    if cfg.main.common_data_file is None:
        raise FileFormatError(f"{main_file.name}: Transport common data file is not defined !")

    cfg.common = read_common_data(cfg.main.common_data_file, ctx)
    if cfg.main.solute_file is not None:
        ctx.check_text(cfg.main.solute_file, "solute transport main file")
        cfg.solute = read_solute_main(cfg.main.solute_file, ctx)
        if not cfg.common.is_coupled and cfg.common.head_file is None:
            ctx.warn(
                f"{cfg.main.common_data_file.name}: HEADFL is blank; IWFM accepts it but "
                "solute transport then crashes reading heads"
            )
    if cfg.main.particle_tracking_file is not None:
        ctx.check_text(cfg.main.particle_tracking_file, "particle tracking file")
        cfg.particle_tracking = read_particle_tracking(cfg.main.particle_tracking_file, ctx)
        if cfg.particle_tracking.track_type == BACKWARD:
            if cfg.common.is_coupled:
                raise FileFormatError(
                    "Backward particle tracking is not possible with flow simulation. Use "
                    "saved velocity and head files from a previous IWFM run-RunType Option 2  !"
                )
            if cfg.solute is not None:
                raise FileFormatError(
                    "Backward particle tracking is not possible with solute transport and "
                    "should be run alone. Turn off solute transport  !"
                )
    return cfg


def _guess_working_dir(main_file: Path) -> Path:
    """Directory that the names in the transport files are relative to.

    IWFM resolves them against the Simulation main file's directory; when
    that is unknown, walk up from the transport main file until the first
    referenced file exists.
    """
    r = FortranLineReader(main_file)
    names: list[str] = []
    for what in ("SLFL", "PTFL", "CDFL"):
        try:
            names.append(r.read_string(what))
        except FileFormatError:
            break
    names = [n for n in names if n]
    for cand in [main_file.parent, *main_file.parents]:
        for n in names:
            if (cand / n.replace("\\", "/")).exists():
                return cand
    return main_file.parent
