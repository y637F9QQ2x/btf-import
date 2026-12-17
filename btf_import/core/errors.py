"""Exception types raised by the core."""

from __future__ import annotations

from typing import Optional

__all__ = ["AnalysisCancelled", "BtfImportError", "LimitError", "ParseError"]


class BtfImportError(Exception):
    """Base class of every exception the plugin raises on purpose."""


class ParseError(BtfImportError):
    """Malformed, truncated or implausible input.

    This is the only exception the parsers raise for bad *data*: malformed
    input never surfaces as ``IndexError``, ``struct.error``,
    ``UnicodeDecodeError``, ``zlib.error``, ``lzma.LZMAError``,
    ``RecursionError`` or ``MemoryError``.  ``offset`` is the position in the
    parsed buffer the problem was detected at, if known.
    """

    def __init__(self, message: str, offset: Optional[int] = None) -> None:
        self.message = message
        self.offset = offset
        super().__init__(message if offset is None else f"{message} (at {offset:#x})")


class LimitError(ParseError):
    """A hard cap on a count, a size or a nesting depth was exceeded."""


class AnalysisCancelled(BtfImportError):
    """Raised by long-running work when the caller asked it to stop."""
