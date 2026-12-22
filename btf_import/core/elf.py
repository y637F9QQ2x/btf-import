"""A minimal ELF section-table reader: find ``.BTF`` and ``.BTF.base`` and return their bytes.

File I/O stays out of the core: every function takes a ``read(offset, length)``
callable that returns the bytes of the file there (fewer at its end).  The
section-header table is read in bounded chunks and only the wanted sections
are kept, so a hostile ``e_shnum``/``e_shentsize`` cannot make it hold the
whole table in memory.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence

from .errors import AnalysisCancelled, LimitError, ParseError
from .reader import ByteReader

__all__ = ["ELF_MAGIC", "SectionRef", "extract", "find_sections"]

ELF_MAGIC = b"\x7fELF"
SHT_NOBITS = 8
SHF_COMPRESSED = 0x800
SHN_UNDEF = 0
SHN_LORESERVE = 0xFF00
SHN_XINDEX = 0xFFFF
ELFCOMPRESS_ZLIB = 1
ELFCOMPRESS_ZSTD = 2
#: Most section headers read (ELF allows 2^32 through section 0; real files have a few thousand).
MAX_SECTIONS = 1 << 20
#: Largest section-header entry accepted (ELF64 uses 64 bytes, ELF32 40; larger is legal but never seen).
MAX_SHENTSIZE = 4096
#: Bytes of the section-header table read at once.
_TABLE_CHUNK = 1 << 20
#: Largest section-name string table read.
MAX_SHSTRTAB = 16 << 20
MAX_SECTION_NAME = 256
#: Compressed bytes fed to the inflater per call.
_CHUNK = 1 << 20

Reader = Callable[[int, int], bytes]
ShouldCancel = Optional[Callable[[], bool]]
#: ``(sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link)`` of one section header, per class and order.
_ELF64_LE = struct.Struct("<IIQQQQI")
_ELF64_BE = struct.Struct(">IIQQQQI")
_ELF32_LE = struct.Struct("<IIIIIII")
_ELF32_BE = struct.Struct(">IIIIIII")


def _layout(wide: bool, big_endian: bool) -> struct.Struct:
    if wide:
        return _ELF64_BE if big_endian else _ELF64_LE
    return _ELF32_BE if big_endian else _ELF32_LE


@dataclass(frozen=True, slots=True)
class SectionRef:
    name: str
    offset: int
    size: int
    flags: int
    compressed: bool
    wide: bool = True
    big_endian: bool = False


def _read_exact(read: Reader, offset: int, length: int) -> bytes:
    data = read(offset, length) if length else b""
    if data is None or len(data) < length:
        raise ParseError(f"short read of {length} bytes", offset)
    return bytes(data[:length])


def find_sections(read: Reader, file_size: int, names: Sequence[str] = (".BTF", ".BTF.base"),
                  should_cancel: ShouldCancel = None) -> Dict[str, SectionRef]:
    """The sections of the ELF file called ``names`` that have file contents (``SHT_NOBITS`` is skipped)."""
    if file_size < 0x34:
        raise ParseError("too short for an ELF header")
    ident = _read_exact(read, 0, 0x40 if file_size >= 0x40 else 0x34)
    if ident[:4] != ELF_MAGIC:
        raise ParseError("no ELF magic")
    if ident[4] not in (1, 2) or ident[5] not in (1, 2):
        raise ParseError(f"unknown ELF class {ident[4]} or data encoding {ident[5]}", 4)
    wide = ident[4] == 2
    big_endian = ident[5] == 2
    head = ByteReader(ident, big_endian=big_endian)
    if wide:
        if len(ident) < 0x40:
            raise ParseError("too short for an ELF64 header")
        shoff, shentsize, shnum, shstrndx = head.u64(0x28), head.u16(0x3A), head.u16(0x3C), head.u16(0x3E)
        minimum = 0x40
    else:
        shoff, shentsize, shnum, shstrndx = head.u32(0x20), head.u16(0x2E), head.u16(0x30), head.u16(0x32)
        minimum = 0x28
    if shoff == 0:
        raise ParseError("the ELF file has no section headers")
    if shentsize < minimum:
        raise ParseError(f"ELF section header size {shentsize} is below {minimum}", 0x3A if wide else 0x2E)
    if shentsize > MAX_SHENTSIZE:
        raise LimitError(f"ELF section header size {shentsize} is above {MAX_SHENTSIZE}", 0x3A if wide else 0x2E)
    if shoff + minimum > file_size:
        raise ParseError("the ELF section headers start past the end of the file", 0x28 if wide else 0x20)
    first = _section(_read_exact(read, shoff, minimum), wide, big_endian)
    if shnum == 0:
        shnum = first[5]  # e_shnum == 0: the real count is section 0's sh_size
    if shstrndx == SHN_XINDEX:
        shstrndx = first[6]  # the real index is section 0's sh_link
    if shnum > MAX_SECTIONS:
        raise LimitError(f"more than {MAX_SECTIONS} ELF sections")
    if shnum * shentsize > file_size or shoff + shnum * shentsize > file_size:
        raise ParseError("the ELF section headers run past the end of the file", shoff)
    if not shnum or shstrndx >= shnum:
        raise ParseError(f"the section-name table index {shstrndx} is not a section", shoff)
    _name, _type, _flags, str_offset, str_size, _size, _link = _section(
        _read_exact(read, shoff + shstrndx * shentsize, minimum), wide, big_endian)
    if _type == SHT_NOBITS or str_offset + str_size > file_size:
        raise ParseError("the section-name table is outside the file", shoff)
    if str_size > MAX_SHSTRTAB:
        raise LimitError(f"section-name table larger than {MAX_SHSTRTAB} bytes")
    strtab = _read_exact(read, str_offset, str_size)
    wanted = set(names)
    found: Dict[str, SectionRef] = {}
    layout = _layout(wide, big_endian)
    per_chunk = max(1, _TABLE_CHUNK // shentsize)
    for first_index in range(0, shnum, per_chunk):
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled while reading the ELF section headers")
        count = min(per_chunk, shnum - first_index)
        chunk = ByteReader(_read_exact(read, shoff + first_index * shentsize, count * shentsize),
                           big_endian=big_endian)
        for slot in range(count):
            if first_index + slot == 0:
                continue
            name_off, sh_type, flags, _addr, offset, size, _link = chunk.unpack(layout, slot * shentsize)
            if sh_type == SHT_NOBITS or name_off >= len(strtab):
                continue
            stop = strtab.find(b"\x00", name_off, name_off + MAX_SECTION_NAME + 1)
            if stop < 0:
                continue
            name = strtab[name_off:stop].decode("utf-8", "replace")
            if name not in wanted or name in found:
                continue
            if offset + size > file_size:
                raise ParseError(f"section {name} runs past the end of the file", offset)
            found[name] = SectionRef(name, offset, size, flags, bool(flags & SHF_COMPRESSED), wide, big_endian)
    return found


def _section(raw: bytes, wide: bool, big_endian: bool) -> tuple:
    """``(sh_name, sh_type, sh_flags, sh_offset, size, sh_size, sh_link)`` of one section header."""
    r = ByteReader(raw, big_endian=big_endian)
    if wide:
        size = r.u64(32)
        return r.u32(0), r.u32(4), r.u64(8), r.u64(24), size, size, r.u32(40)
    size = r.u32(20)
    return r.u32(0), r.u32(4), r.u32(8), r.u32(16), size, size, r.u32(24)


def extract(read: Reader, ref: SectionRef, limit: int) -> bytes:
    """The contents of ``ref`` (inflated when the section is ``SHF_COMPRESSED`` with zlib), at most ``limit`` bytes."""
    if not ref.compressed:
        if ref.size > limit:
            raise LimitError(f"section {ref.name} is larger than {limit} bytes")
        return _read_exact(read, ref.offset, ref.size)
    header_size = 24 if ref.wide else 12
    if ref.size < header_size:
        raise ParseError(f"compressed section {ref.name} is shorter than its header", ref.offset)
    if ref.size > limit:
        raise LimitError(f"compressed section {ref.name} is larger than {limit} bytes")
    raw = _read_exact(read, ref.offset, ref.size)
    r = ByteReader(raw, big_endian=ref.big_endian)
    ch_type = r.u32(0)
    expected = r.u64(8) if ref.wide else r.u32(4)
    if ch_type == ELFCOMPRESS_ZSTD:
        raise ParseError(f"zstd-compressed section not supported ({ref.name}): this Python has no zstd decoder; "
                         "decompress the section with an external tool and import the result", ref.offset)
    if ch_type != ELFCOMPRESS_ZLIB:
        raise ParseError(f"unknown section compression {ch_type}", ref.offset)
    if expected > limit:
        raise LimitError(f"section {ref.name} inflates to more than {limit} bytes")
    inflater = zlib.decompressobj()
    pieces = []
    total = 0
    payload = memoryview(raw)[header_size:]
    try:
        for start in range(0, len(payload), _CHUNK):
            pending = payload[start:start + _CHUNK].tobytes()
            while pending:
                piece = inflater.decompress(pending, limit + 1 - total)
                stalled = not piece and len(inflater.unconsumed_tail) == len(pending)
                pending = inflater.unconsumed_tail
                total += len(piece)
                pieces.append(piece)
                if total > limit:
                    raise LimitError(f"section {ref.name} inflates to more than {limit} bytes")
                if inflater.eof or stalled:
                    break
            if inflater.eof:
                break
    except zlib.error as exc:
        raise ParseError(f"corrupt zlib data in section {ref.name}: {exc}", ref.offset) from None
    except MemoryError:
        raise LimitError(f"not enough memory to inflate section {ref.name}") from None
    if not inflater.eof:
        raise ParseError(f"truncated zlib data in section {ref.name}", ref.offset)
    data = b"".join(pieces)
    if len(data) != expected:
        raise ParseError(f"section {ref.name} inflates to {len(data)} bytes, not {expected}", ref.offset)
    return data
