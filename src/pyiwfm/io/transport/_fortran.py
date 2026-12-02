"""Line reader that mimics how IWFM's ``AsciiFileType`` reads input files.

The transport input files are read with plain Fortran list-directed I/O,
and several of their quirks only make sense in those terms:

* Comment lines (``C``, ``c`` or ``*`` in column 1) are skipped *before*
  each read, not inside a multi-line read.
* A scalar read takes the first value of the next non-blank record and
  discards the rest of that record.
* An array read keeps consuming records until it has all its values, then
  discards the rest of the last record (``ReadData(arr)``).
* ``/`` ends a list-directed read; ``r*value`` repeats a value; ``D``
  exponents are allowed.
* A string read takes the whole next non-comment record, so a blank line
  is an empty string.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from pyiwfm.core.exceptions import FileFormatError

logger = logging.getLogger(__name__)

COMMENT_CHARS = "Cc*"

_REPEAT_RE = re.compile(r"^(\d+)\*(.*)$")


def _is_comment(line: str) -> bool:
    return bool(line) and line[0] in COMMENT_CHARS


def _clean(text: str) -> str:
    """IWFM ``CleanSpecialCharacters``: control characters become blanks."""
    return "".join(ch if ord(ch) >= 32 else " " for ch in text)


def _value_tokens(record: str) -> tuple[list[str], bool]:
    """Split a record into list-directed value tokens.

    Returns the tokens before a ``/`` terminator and whether one was seen.
    Commas and blanks separate values; ``r*v`` expands to ``r`` copies.
    """
    out: list[str] = []
    for raw in record.replace(",", " ").split():
        if raw.startswith("/"):
            return out, True
        m = _REPEAT_RE.match(raw)
        if m:
            out.extend([m.group(2)] * int(m.group(1)))
        else:
            out.append(raw)
    return out, False


def parse_real(token: str) -> float:
    """Parse a Fortran real (``1.0D3`` allowed)."""
    return float(token.replace("D", "E").replace("d", "e"))


def parse_int(token: str) -> int:
    """Parse a Fortran list-directed integer (a real-looking token is an error)."""
    return int(token)


class FortranLineReader:
    """Sequential reader over one IWFM input file."""

    def __init__(self, path: Path | str, lines: list[str] | None = None) -> None:
        self.path = Path(path)
        if lines is None:
            with open(self.path, encoding="utf-8", errors="replace") as fh:
                lines = fh.read().splitlines()
        self._lines = lines
        self._pos = 0

    # -- position ------------------------------------------------------

    @property
    def line_number(self) -> int:
        """1-based number of the last line read."""
        return self._pos

    def at_eof(self) -> bool:
        """True if only comment lines remain."""
        pos = self._pos
        while pos < len(self._lines):
            if not _is_comment(self._lines[pos]):
                return False
            pos += 1
        return True

    def _error(self, message: str) -> FileFormatError:
        return FileFormatError(f"{self.path.name}: {message}", line_number=self._pos)

    def _skip_comments(self) -> None:
        while self._pos < len(self._lines) and _is_comment(self._lines[self._pos]):
            self._pos += 1

    def _next_record(self, what: str) -> str:
        if self._pos >= len(self._lines):
            raise self._error(f"end of file while reading {what}")
        line = self._lines[self._pos]
        self._pos += 1
        return line

    # -- reads ---------------------------------------------------------

    def read_values(self, n: int, what: str) -> list[str]:
        """List-directed read of *n* values (may cross records)."""
        self._skip_comments()
        values: list[str] = []
        while len(values) < n:
            record = self._next_record(what)
            if values and _is_comment(record):
                logger.warning(
                    "%s line %d: comment line inside a multi-line read of %s; IWFM "
                    "does not skip comments here and stops with a read error",
                    self.path.name,
                    self._pos,
                    what,
                )
            toks, slash = _value_tokens(_clean(record))
            values.extend(toks)
            if slash and len(values) < n:
                raise self._error(f"'/' ended the read of {what} after {len(values)} of {n} values")
        return values[:n]

    def read_real(self, what: str) -> float:
        tok = self.read_values(1, what)[0]
        try:
            return parse_real(tok)
        except ValueError as exc:
            raise self._error(f"invalid real value {tok!r} for {what}") from exc

    def read_int(self, what: str) -> int:
        tok = self.read_values(1, what)[0]
        try:
            return parse_int(tok)
        except ValueError as exc:
            raise self._error(f"invalid integer value {tok!r} for {what}") from exc

    def read_reals(self, n: int, what: str) -> list[float]:
        toks = self.read_values(n, what)
        try:
            return [parse_real(t) for t in toks]
        except ValueError as exc:
            raise self._error(f"invalid real value in {what}: {toks}") from exc

    def read_line(self, what: str) -> str:
        """Whole next non-comment record (blank line -> ``""`` after cleanup)."""
        self._skip_comments()
        return _clean(self._next_record(what))

    def read_string(self, what: str) -> str:
        """A file name or keyword: inline comment stripped, left-adjusted.

        The comment is cut at the first ``/`` that follows a blank (or is
        in column 1), the rule used by pyiwfm and the IWFM fork.  Upstream
        IWFM 2026.0.1848 cuts at the *first* ``/`` anywhere, so a value
        that still contains ``/`` is reported.
        """
        line = self.read_line(what)
        value = strip_inline(line)
        if "/" in value:
            logger.warning(
                "%s line %d: %s %r contains '/'; upstream IWFM 2026.0.1848 cuts the "
                "value at the first '/' (use '\\' in paths)",
                self.path.name,
                self._pos,
                what,
                value,
            )
        return value


def strip_inline(line: str) -> str:
    """Cut at a ``/`` in column 1 or after a blank; strip both ends."""
    for i, ch in enumerate(line):
        if ch == "/" and (i == 0 or ord(line[i - 1]) <= 32):
            return line[:i].strip()
    return line.strip()


def windows_relpath(path: Path, start: Path) -> str:
    """Relative path written with ``\\`` separators (IWFM's convention).

    Falls back to the absolute path when *path* is on another drive.
    """
    import os

    try:
        rel = os.path.relpath(path, start)
    except ValueError:
        rel = str(path)
    return rel.replace("/", "\\")
