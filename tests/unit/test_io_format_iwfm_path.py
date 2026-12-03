"""Writing file names into IWFM input files (``format_iwfm_path``)."""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from pyiwfm.io.ascii.reader import strip_inline_comment
from pyiwfm.io.ascii.writer import format_iwfm_path


def test_none_is_blank() -> None:
    assert format_iwfm_path(None, ".") == ""


@pytest.mark.parametrize("name", [r"GW\GW_MAIN.dat", "Results/GW.hdf", r"C:\model\heads.bin"])
def test_relative_and_windows_paths_kept_with_backslashes(name: str) -> None:
    """Official IWFM ends a value at any '/': separators are written as '\\'."""
    assert format_iwfm_path(name, "/anything") == name.replace("/", "\\")


def test_posix_absolute_path_written_relative() -> None:
    """A leading "/" after whitespace starts an IWFM comment: the value would be lost."""
    path = PurePosixPath("/data/model/Results/heads.bin")
    text = format_iwfm_path(path, "/data/model/Simulation")
    assert text == r"..\Results\heads.bin"
    value, _ = strip_inline_comment(f"     {text:<30}  / PUMPDISTFL")
    assert value == text


def test_unrelated_posix_paths_still_resolve() -> None:
    text = format_iwfm_path("/other/heads.bin", "/data/model/Simulation")
    assert not text.startswith("/")
    assert "/" not in text
    assert text.split("\\").count("..") == 3
