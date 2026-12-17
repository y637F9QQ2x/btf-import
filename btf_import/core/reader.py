"""Bounds-checked random-access reads over a memoryview.

Every read checks ``0 <= offset`` and ``offset + size <= len`` before it
unpacks anything, so ``struct.error`` and ``IndexError`` cannot happen; a read
outside the buffer raises :class:`~.errors.ParseError` with the offset.
"""

from __future__ import annotations

import struct
from typing import Optional, Union

from .errors import ParseError
from .model import MAX_NAME

__all__ = ["ByteReader"]

#: (u16, u32, i32, u64) unpackers per byte order.
_LITTLE = (struct.Struct("<H"), struct.Struct("<I"), struct.Struct("<i"), struct.Struct("<Q"))
_BIG = (struct.Struct(">H"), struct.Struct(">I"), struct.Struct(">i"), struct.Struct(">Q"))


class ByteReader:
    """Random-access reads at absolute offsets of ``data`` in one byte order."""

    __slots__ = ("_view", "size", "big_endian", "_u16", "_u32", "_i32", "_u64")

    def __init__(self, data: Union[bytes, bytearray, memoryview], *, big_endian: bool = False) -> None:
        if isinstance(data, memoryview):
            view = data if data.format == "B" and data.ndim == 1 else data.cast("B")
        elif isinstance(data, (bytes, bytearray)):
            view = memoryview(data)
        else:
            raise TypeError("ByteReader needs bytes, bytearray or a memoryview")
        self._view = view
        self.size = len(view)
        self.big_endian = bool(big_endian)
        self._u16, self._u32, self._i32, self._u64 = _BIG if big_endian else _LITTLE

    def with_order(self, big_endian: bool) -> "ByteReader":
        """The same bytes read in another byte order (no copy)."""
        return ByteReader(self._view, big_endian=big_endian)

    def require(self, off: int, n: int) -> None:
        """Raise :class:`ParseError` unless ``n`` bytes at ``off`` are inside the buffer."""
        if not isinstance(off, int) or not isinstance(n, int):
            raise TypeError("offsets and sizes are integers")
        if off < 0 or n < 0 or off + n > self.size:
            raise ParseError(f"read of {n} bytes outside the {self.size}-byte buffer", off)

    def u8(self, off: int) -> int:
        self.require(off, 1)
        return self._view[off]

    def u16(self, off: int) -> int:
        self.require(off, 2)
        return self._u16.unpack_from(self._view, off)[0]

    def u32(self, off: int) -> int:
        self.require(off, 4)
        return self._u32.unpack_from(self._view, off)[0]

    def i32(self, off: int) -> int:
        self.require(off, 4)
        return self._i32.unpack_from(self._view, off)[0]

    def u64(self, off: int) -> int:
        self.require(off, 8)
        return self._u64.unpack_from(self._view, off)[0]

    def bytes(self, off: int, n: int) -> bytes:
        self.require(off, n)
        return self._view[off:off + n].tobytes()

    def unpack(self, layout: struct.Struct, off: int) -> tuple:
        """The fields of ``layout`` (a ``struct.Struct`` that names its own byte order) at ``off``."""
        if not isinstance(layout, struct.Struct):
            raise TypeError("unpack needs a struct.Struct")
        self.require(off, layout.size)
        return layout.unpack_from(self._view, off)

    def window(self, off: int, n: int) -> memoryview:
        """``n`` bytes at ``off`` without copying them."""
        self.require(off, n)
        return self._view[off:off + n]

    def cstring(self, off: int, limit: int = MAX_NAME) -> Optional[bytes]:
        """The NUL-terminated bytes at ``off`` (without the NUL), or ``None`` without a NUL in ``limit`` bytes.

        Only ``[off, off + limit)`` is searched, never the rest of the buffer.
        """
        self.require(off, 1)
        end = min(self.size, off + max(0, limit))
        chunk = self._view[off:end].tobytes()
        stop = chunk.find(b"\x00")
        return None if stop < 0 else chunk[:stop]
