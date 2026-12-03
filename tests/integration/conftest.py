"""Pytest configuration and fixtures for integration tests.

Provides fixtures for locating IWFM sample models and executables.
Tests are skipped if paths are not available.

The sample model can be obtained three ways (checked in this order):
1. ``IWFM_SAMPLE_MODEL_DIR`` environment variable
2. Default local path ``~/OneDrive/Desktop/iwfm-2026.0.1848/SampleModel``
3. Automatic download (cached at ``~/.cache/pyiwfm/``) of DWR's unmodified
   ``IWFM-2026.0.1848_SampleModel.zip``: from the ``iwfm-test-models`` GitHub
   release, checked against its SHA-256, or else from the CNRA data portal

Executables are discovered via :class:`IWFMExecutableManager`, which searches
the sample model's ``Bin/`` (the official executables shipped with the 2026
sample model) and a sibling ``Bin/`` (2025 layout) first, then falls back to
downloading binaries from GitHub releases.

The 2026 sample model has no ``Simulation_MAIN.IN``; use the
``sample_simulation_main`` fixture, which falls back to
``Simulation_Monthly_MAIN.IN``.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
import shutil
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib import request

import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default paths (fallbacks when env vars not set)
# ---------------------------------------------------------------------------

_SAMPLE_VERSION = "2026.0.1848"

_DEFAULT_SAMPLE_MODELS = (
    Path.home() / "OneDrive" / "Desktop" / f"iwfm-{_SAMPLE_VERSION}" / "SampleModel",
)

# Download sources, tried in order: (url, sha256 or None to skip the check).
# The GitHub release holds DWR's sample-model zip unmodified
# (https://github.com/hatch-tyler/iwfm-test-models); CNRA is the original.
_SAMPLE_ZIP_SOURCES: tuple[tuple[str, str | None], ...] = (
    (
        "https://github.com/hatch-tyler/iwfm-test-models/releases/download/"
        f"sample-{_SAMPLE_VERSION}/IWFM-{_SAMPLE_VERSION}_SampleModel.zip",
        "e29439f3282c32b57477a41de3da5b471969280d07c6f3a87a4468cf993afca7",
    ),
    (
        "https://data.cnra.ca.gov/dataset/"
        "5c4b82c9-d219-4d71-a6cc-7ea6ccbaa54b/resource/"
        "22f032bb-3f63-40a8-8980-0325e71d741b/download/"
        f"iwfm-{_SAMPLE_VERSION}.zip",
        None,
    ),
)
_CACHE_DIR = Path.home() / ".cache" / "pyiwfm" / f"iwfm-{_SAMPLE_VERSION}"

# The sample-model folder at any depth, any case ("samplemodel/" in the 2025
# release zip, "IWFM/IWFM-2026.0.1848/SampleModel/" in 2026).
_SAMPLE_DIR_RE = re.compile(r"^(?:.*/)?samplemodel/", re.IGNORECASE)
# A nested release archive (the 2026 release zips each part separately).
_NESTED_SAMPLE_ZIP_RE = re.compile(r"samplemodel[^/]*\.zip$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Download helper
# ---------------------------------------------------------------------------


def _extract_sample_model(zf: zipfile.ZipFile, dest: Path) -> bool:
    """Extract the sample-model folder of *zf* into *dest*.

    Finds the folder at any depth or, failing that, inside a nested
    ``*SampleModel*.zip``. Returns ``True`` if anything was extracted.
    """
    extracted = False
    for info in zf.infolist():
        m = _SAMPLE_DIR_RE.match(info.filename)
        if not m:
            continue
        rel = info.filename[m.end() :]
        if not rel:
            continue
        target = dest / rel
        if info.is_dir():
            # Keep empty folders: IWFM writes into SampleModel/Results.
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info) as src, open(target, "wb") as out:
            shutil.copyfileobj(src, out)
        extracted = True
    if extracted:
        return True
    for name in zf.namelist():
        if _NESTED_SAMPLE_ZIP_RE.search(name):
            with zipfile.ZipFile(io.BytesIO(zf.read(name))) as inner:
                if _extract_sample_model(inner, dest):
                    return True
    return False


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download_sample_zip(zip_path: Path) -> bool:
    """Download the sample-model zip from the first source that works."""
    for url, sha256 in _SAMPLE_ZIP_SOURCES:
        logger.info("Downloading IWFM sample model from %s ...", url)
        try:
            request.urlretrieve(url, zip_path)  # noqa: S310
        except Exception:
            logger.warning("Failed to download IWFM sample model from %s", url, exc_info=True)
            zip_path.unlink(missing_ok=True)
            continue
        if sha256 is not None and _sha256(zip_path) != sha256:
            logger.warning("SHA-256 mismatch for %s; discarded", url)
            zip_path.unlink(missing_ok=True)
            continue
        return True
    return False


@contextmanager
def _cache_lock(lock_path: Path, timeout: float = 1800.0) -> Iterator[None]:
    """Hold an exclusive lock file, so that one pytest-xdist worker at a time
    downloads and unpacks the sample model (each worker is its own pytest
    session). A lock older than *timeout* seconds is taken as stale."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            try:
                if time.time() - lock_path.stat().st_mtime > timeout:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.monotonic() > deadline:
                raise TimeoutError(f"Timed out waiting for {lock_path}") from None
            time.sleep(0.5)
    try:
        yield
    finally:
        os.close(fd)
        lock_path.unlink(missing_ok=True)


def _download_and_cache_sample_model() -> Path | None:
    """Download the IWFM release zip and cache its sample model locally.

    Returns the cached ``SampleModel/`` directory (which includes the
    official executables in ``Bin/``), or ``None`` if the download or
    extraction fails. Safe with pytest-xdist: the workers take turns under a
    lock file, and the model is unpacked into a temporary folder that is
    renamed into place, so ``SampleModel/`` exists only when complete.
    """
    sample_dir = _CACHE_DIR / "SampleModel"
    if sample_dir.exists() and any(sample_dir.iterdir()):
        return sample_dir

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with _cache_lock(_CACHE_DIR / ".download.lock"):
        # Another worker may have finished while this one waited
        if sample_dir.exists() and any(sample_dir.iterdir()):
            return sample_dir

        zip_path = _CACHE_DIR / f"iwfm-{_SAMPLE_VERSION}.zip"
        if not zip_path.exists() and not _download_sample_zip(zip_path):
            return None

        staging = _CACHE_DIR / "SampleModel.partial"
        shutil.rmtree(staging, ignore_errors=True)
        try:
            with zipfile.ZipFile(zip_path) as zf:
                ok = _extract_sample_model(zf, staging)
        except Exception:
            logger.warning("Failed to extract IWFM sample model zip", exc_info=True)
            ok = False
        if not ok:
            shutil.rmtree(staging, ignore_errors=True)
            return None

        shutil.rmtree(sample_dir, ignore_errors=True)  # an empty leftover
        os.replace(staging, sample_dir)
        # Clean up the zip to save disk space
        zip_path.unlink(missing_ok=True)
    return sample_dir


def find_sample_simulation_main(sample_dir: Path) -> Path:
    """Return the sample model's Simulation main file.

    2025 and earlier ship ``Simulation_MAIN.IN``; 2026.0.1848 ships
    ``Simulation_Monthly_MAIN.IN`` and ``Simulation_Daily_MAIN.IN`` instead.
    """
    sim_dir = sample_dir / "Simulation"
    for name in ("Simulation_MAIN.IN", "Simulation_Monthly_MAIN.IN", "Simulation_Daily_MAIN.IN"):
        candidate = sim_dir / name
        if candidate.exists():
            return candidate
    return sim_dir / "Simulation_MAIN.IN"


def _resolve_sample_model_path() -> Path:
    """Resolve the sample model path (env var → default → download).

    Returns
    -------
    Path
        Path to the sample model directory.

    Raises
    ------
    pytest.skip
        If no sample model is available.
    """
    env = os.environ.get("IWFM_SAMPLE_MODEL_DIR")
    if env:
        path = Path(env)
        if path.exists():
            return path
        pytest.skip(f"IWFM_SAMPLE_MODEL_DIR set but not found: {path}")

    for default in _DEFAULT_SAMPLE_MODELS:
        if default.exists():
            return default

    downloaded = _download_and_cache_sample_model()
    if downloaded is not None:
        return downloaded

    pytest.skip("Sample model not available (set IWFM_SAMPLE_MODEL_DIR or ensure network access)")


# ---------------------------------------------------------------------------
# Model path fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def sample_model_path_session() -> Path:
    """Session-scoped sample model path (downloads once per session)."""
    return _resolve_sample_model_path()


@pytest.fixture
def sample_model_path(sample_model_path_session: Path) -> Path:
    """Return path to the IWFM Sample Model directory.

    Resolution order:
    1. ``IWFM_SAMPLE_MODEL_DIR`` environment variable
    2. Default local path
    3. Auto-download (GitHub release, then CNRA; cached at ``~/.cache/pyiwfm/``)
    """
    return sample_model_path_session


@pytest.fixture
def sample_simulation_main(sample_model_path: Path) -> Path:
    """Return the sample model's Simulation main file.

    See :func:`find_sample_simulation_main`.
    """
    return find_sample_simulation_main(sample_model_path)


@pytest.fixture
def c2vsimcg_path() -> Path:
    """Return path to the C2VSimCG (Coarse Grid) model directory.

    Requires the ``C2VSIMCG_DIR`` environment variable to be set.
    Skips the test if the env var is not set or the directory does not exist.
    """
    env = os.environ.get("C2VSIMCG_DIR")
    if not env:
        pytest.skip("C2VSIMCG_DIR environment variable not set")
    path = Path(env)
    if not path.exists():
        pytest.skip(f"C2VSimCG model directory not found: {path}")
    return path


@pytest.fixture
def c2vsimfg_path() -> Path:
    """Return path to the C2VSimFG (Fine Grid) model directory.

    Requires the ``C2VSIMFG_DIR`` environment variable to be set (same
    convention as ``test_calibration_c2vsimfg.py``). Skips the test if the
    env var is not set or the directory does not exist.
    """
    env = os.environ.get("C2VSIMFG_DIR")
    if not env:
        pytest.skip("C2VSIMFG_DIR environment variable not set")
    path = Path(env)
    if not path.exists():
        pytest.skip(f"C2VSimFG model directory not found: {path}")
    return path


# ---------------------------------------------------------------------------
# Executable fixtures (unified via IWFMExecutableManager)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def iwfm_executables(sample_model_path_session: Path):  # noqa: ANN201
    """Session-scoped IWFM executables via IWFMExecutableManager.

    Searches the ``Bin/`` sibling of the sample model first (preserves
    CNRA zip layout for local Windows users), then falls back to
    downloading platform-appropriate binaries from GitHub releases.

    Returns
    -------
    IWFMExecutables
        Dataclass with paths to preprocessor, simulation, etc.
    """
    from pyiwfm.runner.executables import IWFMExecutableManager

    # Official executables matching the sample model: SampleModel/Bin
    # (2026.0.1848 layout) or a sibling Bin/ (2025 CNRA zip layout).
    search_paths = [
        d
        for d in (sample_model_path_session / "Bin", sample_model_path_session.parent / "Bin")
        if d.exists()
    ]

    from pyiwfm.core.exceptions import PyIWFMError

    mgr = IWFMExecutableManager(search_paths=search_paths)
    try:
        exes = mgr.find_or_download()
    except (RuntimeError, PyIWFMError, OSError):
        # No build for this platform (e.g. no official Linux 2026 build) or
        # the download failed (offline)
        pytest.skip("IWFM executables not available (local search and GitHub download failed)")

    if not exes.preprocessor or not exes.simulation:
        pytest.skip("IWFM executables incomplete (missing preprocessor or simulation)")

    return exes


@pytest.fixture
def preprocessor_exe(iwfm_executables) -> Path:  # noqa: ANN001
    """Return path to PreProcessor executable."""
    exe = iwfm_executables.preprocessor
    if exe is None or not exe.exists():
        pytest.skip("PreProcessor executable not found")
    return exe


@pytest.fixture
def simulation_exe(iwfm_executables) -> Path:  # noqa: ANN001
    """Return path to Simulation executable."""
    exe = iwfm_executables.simulation
    if exe is None or not exe.exists():
        pytest.skip("Simulation executable not found")
    return exe


# ---------------------------------------------------------------------------
# Short (2-year) runs of the sample model with the official executables
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def short_sample(tmp_path_factory, sample_model_path_session: Path, iwfm_executables):  # noqa: ANN001, ANN201
    """Sample model cut to 2 years with the PreProcessor already run.

    Tests copy this directory (``iwfm_run_helpers.copy_model``) before
    changing anything.
    """
    from tests.integration.iwfm_run_helpers import prepare_short_sample

    dest = tmp_path_factory.mktemp("short_sample") / "SampleModel"
    return prepare_short_sample(sample_model_path_session, dest, iwfm_executables)


@pytest.fixture(scope="session")
def short_flow_run(tmp_path_factory, short_sample: Path, iwfm_executables):  # noqa: ANN001, ANN201
    """The 2-year flow simulation (monthly main file) of the sample, run once.

    Its Results/ hold the budgets plus the Tecplot velocity and all-node head
    files that the sample's transport Cases 1 and 2 read as saved flow.
    """
    from tests.integration.iwfm_run_helpers import copy_model, run_simulation

    model = copy_model(short_sample, tmp_path_factory.mktemp("flow_run") / "SampleModel")
    sim = run_simulation(model, "Simulation_Monthly_MAIN.IN", iwfm_executables)
    assert sim.success, f"flow run failed: {sim.errors[:5]}"
    return model


# ---------------------------------------------------------------------------
# IWFM fork (2026.0.1848.rev) runs: opt-in
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def fork_executables():  # noqa: ANN201
    """Executables of the IWFM fork, from ``IWFM_FORK_BIN`` (skips if unset)."""
    from pyiwfm.runner.runner import find_iwfm_executables

    env = os.environ.get("IWFM_FORK_BIN")
    if not env or not Path(env).exists():
        pytest.skip("IWFM_FORK_BIN not set (directory with the IWFM fork's executables)")
    exes = find_iwfm_executables(search_paths=[Path(env)])
    if not exes.preprocessor or not exes.simulation:
        pytest.skip(f"IWFM fork executables not found in {env}")
    return exes


@pytest.fixture(scope="session")
def fork_short_sample(tmp_path_factory, fork_executables):  # noqa: ANN001, ANN201
    """2-year sample model for the fork (``IWFM_FORK_SAMPLE_DIR``, DSS-7 data).

    The fork reads DSS-7 files only; the official sample's TSDATA_IN.DSS is
    DSS-6, so a converted copy of the sample is needed.
    """
    from tests.integration.iwfm_run_helpers import prepare_short_sample

    env = os.environ.get("IWFM_FORK_SAMPLE_DIR")
    if not env or not Path(env).exists():
        pytest.skip("IWFM_FORK_SAMPLE_DIR not set (sample model with DSS-7 time series)")
    dest = tmp_path_factory.mktemp("fork_sample") / "SampleModel"
    return prepare_short_sample(Path(env), dest, fork_executables)
