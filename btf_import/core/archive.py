"""Unwrapping containers in memory: xz, gzip and tar (as BTFHub's ``.btf.tar.xz`` archives use).

Every decompression is bounded: one :class:`Budget` per input counts every
byte that any container level produces (decompressed streams and the copies
of tar members alike), each call asks for at most what is left, and the
budget also carries the cancel check that is polled per chunk.  xz streams are
decoded with a memory limit, corrupt data becomes :class:`~.errors.ParseError`,
running out of memory becomes :class:`~.errors.LimitError`, and the tar reader
is written here (512-byte blocks, strict sizes, a member cap) instead of using
``tarfile``, so a hostile archive cannot make it read past its data, allocate
without bound or loop.  ``lzma`` is imported only when xz data is met, so a
Python built without it still reads everything else.  zstd data (a ``.ko.zst``
module) is recognised by its frame magic and refused with a message that says
how to decompress it, since the standard library of Python 3.10 to 3.13 has no
zstd decoder.
"""

from __future__ import annotations

import zlib
from typing import Callable, List, Optional, Sequence, Tuple, Union

from .elf import ELF_MAGIC
from .errors import AnalysisCancelled, LimitError, ParseError
from .model import MAX_TAR_MEMBERS

__all__ = ["ZSTD_UNSUPPORTED", "Budget", "container_kind", "decompress_gzip", "decompress_xz",
           "decompressed_streams", "nothing_inside", "tar_members", "unpack"]

Data = Union[bytes, bytearray, memoryview]
ShouldCancel = Optional[Callable[[], bool]]

XZ_MAGIC = b"\xfd7zXZ\x00"
GZIP_MAGIC = b"\x1f\x8b"
#: The magic number of a zstd frame (``0xFD2FB528`` little endian).
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
#: Why zstd data is refused, and what to do instead.
ZSTD_UNSUPPORTED = ("zstd-compressed data (such as a .ko.zst module) is not supported: decompress it first, for "
                    "example with zstd -d, and import the result")
BTF_PREFIXES = (b"\x9f\xeb\x01\x00", b"\xeb\x9f\x01\x00")
BLOCK = 512
#: Compressed bytes fed per call, and decompressed bytes asked for per call.
_IN_CHUNK = 1 << 20
_OUT_CHUNK = 4 << 20
#: Most concatenated xz streams or gzip members read.
MAX_STREAMS = 64
#: Nesting levels of containers (tar.xz and tar.gz are two).
MAX_NESTING = 2
#: Largest GNU long-name and pax payloads read for a member name.
MAX_LONG_NAME = 4096
MAX_PAX = 65536
#: Memory the xz decoder may use (``xz -9`` needs about 65 MiB); a larger dictionary is refused.
XZ_MEMLIMIT = 128 << 20
#: Raw BTF blobs and ELF files collected from one input, at most (the rest of the archive is not read).
MAX_PAYLOADS = 64
#: Decompressed streams and tar members that are neither BTF nor ELF kept for a header search, at most (the largest).
MAX_RAW_PAYLOADS = 4
#: Decompression calls that return nothing in a row before a stream counts as stuck.
_MAX_STALLS = 4


class Budget:
    """The bytes one input may still expand to, shared by every container level, and its cancel check."""

    __slots__ = ("limit", "left", "should_cancel")

    def __init__(self, limit: int, should_cancel: ShouldCancel = None) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError("a budget is a non-negative number of bytes")
        self.limit = limit
        self.left = limit
        self.should_cancel = should_cancel

    def room(self) -> int:
        return max(0, self.left)

    def take(self, count: int, message: str) -> None:
        """Count ``count`` more bytes; :class:`LimitError` with ``message`` once the budget is exceeded."""
        self.left -= count
        if self.left < 0:
            raise LimitError(message)

    def give_back(self, count: int) -> None:
        self.left = min(self.limit, self.left + count)

    def poll(self, what: str) -> None:
        if self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled(f"cancelled while {what}")


def _budget(limit: Union[int, Budget], should_cancel: ShouldCancel) -> Budget:
    if isinstance(limit, Budget):
        if should_cancel is not None and limit.should_cancel is None:
            limit.should_cancel = should_cancel
        return limit
    return Budget(limit, should_cancel)


def _lzma():
    try:
        import lzma
    except ImportError:
        raise ParseError("xz support is not available in this Python (its lzma module is missing)") from None
    return lzma


def container_kind(data: Data) -> str:
    """``'btf'``, ``'elf'``, ``'xz'``, ``'gzip'``, ``'zstd'``, ``'tar'`` or ``'unknown'``, from the first bytes."""
    head = bytes(data[:8])
    if head[:4] in BTF_PREFIXES:
        return "btf"
    if head[:4] == ELF_MAGIC:
        return "elf"
    if head[:6] == XZ_MAGIC:
        return "xz"
    if head[:2] == GZIP_MAGIC:
        return "gzip"
    if head[:4] == ZSTD_MAGIC:
        return "zstd"
    if len(data) >= BLOCK and bytes(data[257:262]) == b"ustar" and _checksum_ok(bytes(data[:BLOCK])):
        return "tar"
    return "unknown"


def _skip_zeros(view: memoryview, pos: int) -> int:
    """The first offset at or after ``pos`` that does not hold a NUL (stream padding), searched in chunks."""
    while pos < len(view):
        chunk = view[pos:pos + _IN_CHUNK].tobytes()
        stripped = chunk.lstrip(b"\x00")
        if stripped:
            return pos + len(chunk) - len(stripped)
        pos += len(chunk)
    return pos


def _view(data: Data) -> memoryview:
    return memoryview(data).cast("B") if isinstance(data, memoryview) else memoryview(data)


def _ignored(notes: Optional[List[str]], what: str, number: int, offset: int, why: str) -> None:
    if notes is not None:
        notes.append(f"{what} {number} at offset {offset:#x} was ignored with its partial output: {why}")


def decompress_xz(data: Data, limit: Union[int, Budget], should_cancel: ShouldCancel = None,
                  notes: Optional[List[str]] = None) -> bytes:
    """Decompress every xz stream of ``data`` (trailing bytes that start no stream are ignored).

    A stream after the first that is corrupt, cut short or over the decoder's
    memory limit is ignored with its partial output, as trailing junk is, and
    ``notes`` (when given) says so; the first one must be complete.
    """
    lzma = _lzma()
    budget = _budget(limit, should_cancel)
    message = f"xz data decompresses to more than {budget.limit} bytes"
    view = _view(data)
    result: List[bytes] = []
    pos = 0
    for streams in range(MAX_STREAMS + 1):
        if streams == MAX_STREAMS:
            raise LimitError(f"more than {MAX_STREAMS} xz streams")
        pieces: List[bytes] = []
        produced = 0
        fed_end = pos
        stalls = 0
        try:
            decompressor = lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=XZ_MEMLIMIT)
            while not decompressor.eof:
                budget.poll("decompressing xz data")
                if decompressor.needs_input:
                    if fed_end >= len(view):
                        break  # cut short
                    chunk = view[fed_end:fed_end + _IN_CHUNK].tobytes()
                    fed_end += len(chunk)
                else:
                    chunk = b""
                piece = decompressor.decompress(chunk, max_length=min(_OUT_CHUNK, budget.room() + 1))
                stalls = stalls + 1 if not piece and not chunk else 0
                if stalls > _MAX_STALLS:
                    break  # no input taken and no output given: treat as cut short
                produced += len(piece)
                pieces.append(piece)
                budget.take(len(piece), message)
        except (lzma.LZMAError, EOFError) as exc:
            budget.give_back(produced)
            over_memory = "memory usage limit" in str(exc).lower()
            if streams:  # junk after a complete stream, as lzma.decompress treats it
                why = (f"it needs more than {XZ_MEMLIMIT >> 20} MiB of memory to decompress" if over_memory
                       else f"corrupt xz data ({exc})")
                _ignored(notes, "xz stream", streams + 1, pos, why)
                break
            if over_memory:
                raise LimitError(f"the xz data needs more than {XZ_MEMLIMIT >> 20} MiB of memory to decompress",
                                 fed_end) from None
            raise ParseError(f"corrupt xz data: {exc}", fed_end) from None
        except MemoryError:
            raise LimitError("not enough memory to decompress the xz data") from None
        if not decompressor.eof:
            budget.give_back(produced)
            if streams:  # a cut-short stream after a complete one is ignored like a corrupt one
                _ignored(notes, "xz stream", streams + 1, pos, "it is cut short")
                break
            raise ParseError("truncated xz stream", fed_end)
        result.extend(pieces)
        pos = _skip_zeros(view, fed_end - len(decompressor.unused_data))
        if bytes(view[pos:pos + len(XZ_MAGIC)]) != XZ_MAGIC:
            break
    return b"".join(result)


def decompress_gzip(data: Data, limit: Union[int, Budget], should_cancel: ShouldCancel = None,
                    notes: Optional[List[str]] = None) -> bytes:
    """Decompress every gzip member of ``data`` (trailing bytes that start no member are ignored).

    A member after the first that is corrupt or cut short is ignored with its
    partial output, and ``notes`` (when given) says so; the first one must be complete.
    """
    budget = _budget(limit, should_cancel)
    message = f"gzip data decompresses to more than {budget.limit} bytes"
    view = _view(data)
    result: List[bytes] = []
    pos = 0
    for members in range(MAX_STREAMS + 1):
        if members == MAX_STREAMS:
            raise LimitError(f"more than {MAX_STREAMS} gzip members")
        pieces: List[bytes] = []
        produced = 0
        fed_end = pos
        pending = b""
        stuck = False
        try:
            inflater = zlib.decompressobj(31)
            while not inflater.eof:
                budget.poll("decompressing gzip data")
                if not pending:
                    if fed_end >= len(view):
                        break  # cut short
                    pending = view[fed_end:fed_end + _IN_CHUNK].tobytes()
                    fed_end += len(pending)
                before = len(pending)
                piece = inflater.decompress(pending, min(_OUT_CHUNK, budget.room() + 1))
                pending = inflater.unconsumed_tail
                produced += len(piece)
                pieces.append(piece)
                budget.take(len(piece), message)
                if not piece and len(pending) == before and pending:
                    stuck = True
                    break
        except zlib.error as exc:
            budget.give_back(produced)
            if members:  # junk after a complete member
                _ignored(notes, "gzip member", members + 1, pos, f"corrupt gzip data ({exc})")
                break
            raise ParseError(f"corrupt gzip data: {exc}", fed_end) from None
        except MemoryError:
            raise LimitError("not enough memory to decompress the gzip data") from None
        if not inflater.eof:
            budget.give_back(produced)
            if members:  # a cut-short or stuck member after a complete one is ignored like a corrupt one
                _ignored(notes, "gzip member", members + 1, pos, "it makes no progress" if stuck else "it is cut short")
                break
            if stuck:
                raise ParseError("the gzip stream makes no progress", fed_end)
            raise ParseError("truncated gzip stream", fed_end)
        result.extend(pieces)
        pos = _skip_zeros(view, fed_end - len(inflater.unused_data) - len(pending))
        if bytes(view[pos:pos + 2]) != GZIP_MAGIC:
            break
    return b"".join(result)


def _octal(field: bytes) -> Optional[int]:
    text = field.replace(b"\x00", b" ").strip()
    if not text:
        return 0
    if any(c not in b"01234567" for c in text):
        return None
    return int(text, 8)


def _checksum_ok(block: bytes) -> bool:
    stored = _octal(block[148:156])
    if stored is None:
        return False
    unsigned = sum(block[:148]) + 8 * 0x20 + sum(block[156:])
    signed = sum(b - 256 if b > 127 else b for b in block[:148] + block[156:]) + 8 * 0x20
    return stored in (unsigned, signed)


def _tar_size(field: bytes, at: int) -> int:
    if field[0] & 0x80:  # GNU base-256
        if field[0] == 0xFF:
            raise ParseError("negative tar member size", at)
        return int.from_bytes(bytes([field[0] & 0x7F]) + field[1:], "big")
    value = _octal(field)
    if value is None:
        raise ParseError("invalid tar member size", at)
    return value


def _cstr(raw: bytes) -> str:
    return raw.split(b"\x00", 1)[0].decode("utf-8", "replace")


def _pax_path(payload: bytes) -> Optional[str]:
    """The ``path`` record of a pax extended header (``"<len> path=<name>\\n"`` records)."""
    pos = 0
    path = None
    for _record in range(1024):
        if pos >= len(payload):
            break
        space = payload.find(b" ", pos, pos + 20)
        digits = payload[pos:space] if space > pos else b""
        if not digits.isdigit():
            break
        length = int(digits)
        record = payload[space + 1:pos + length]
        if length <= len(digits) + 1 or pos + length > len(payload) or not record.endswith(b"\n"):
            break
        key, _sep, value = record[:-1].partition(b"=")
        if key == b"path":
            path = value.decode("utf-8", "replace")
        pos += length
    return path


def tar_members(data: Data, limit: Union[int, Budget], *, max_members: int = MAX_TAR_MEMBERS,
                should_cancel: ShouldCancel = None) -> List[Tuple[str, bytes]]:
    """``(name, contents)`` of every regular file in the tar archive ``data``.

    A corrupt header after at least one member ends the archive (a damaged
    tail); a corrupt first header is a :class:`ParseError`.  The copies of
    the members count towards ``limit``.
    """
    budget = _budget(limit, should_cancel)
    message = f"tar members larger than {budget.limit} bytes in all"
    view = _view(data)
    members: List[Tuple[str, bytes]] = []
    pos = 0
    headers = 0
    long_name: Optional[str] = None
    while pos + BLOCK <= len(view):
        budget.poll("reading a tar archive")
        block = view[pos:pos + BLOCK].tobytes()
        if not block.strip(b"\x00"):
            break  # the end-of-archive blocks
        if not _checksum_ok(block):
            if headers:
                break
            raise ParseError("invalid tar header", pos)
        headers += 1
        if headers > max_members:
            raise LimitError(f"more than {max_members} tar members")
        size = _tar_size(block[124:136], pos + 124)
        start = pos + BLOCK
        if size > len(view) - start:
            raise ParseError("tar member runs past the end of the archive", pos)
        typeflag = block[156:157]
        name = long_name if long_name is not None else _cstr(block[:100])
        if long_name is None and block[257:263] == b"ustar\x00" and block[345] != 0:
            name = _cstr(block[345:500]) + "/" + name
        long_name = None
        if typeflag == b"L":
            if size <= MAX_LONG_NAME:
                long_name = _cstr(view[start:start + size].tobytes())
        elif typeflag == b"x":
            if size <= MAX_PAX:
                long_name = _pax_path(view[start:start + size].tobytes())
        elif typeflag in (b"0", b"\x00", b"7"):
            budget.take(size, message)
            members.append((name, view[start:start + size].tobytes()))
        pos = start + (size + BLOCK - 1) // BLOCK * BLOCK
    return members


def _strip_suffix(name: str, suffixes: Tuple[str, ...]) -> str:
    for suffix in suffixes:
        if name.lower().endswith(suffix):
            return name[:-len(suffix)]
    return name


def _btf_named(name: str) -> bool:
    """Whether ``name`` is a ``*.btf`` file, also once a compression suffix is stripped."""
    return _strip_suffix(name, (".xz", ".gz")).lower().endswith(".btf")


def _has_btf_magic(data: Data) -> bool:
    """Whether ``data`` holds a BTF magic value anywhere (searched in overlapping chunks)."""
    view = _view(data)
    overlap = len(BTF_PREFIXES[0]) - 1
    pos = 0
    while pos < len(view):
        chunk = view[pos:pos + _IN_CHUNK + overlap].tobytes()
        if any(prefix in chunk for prefix in BTF_PREFIXES):
            return True
        pos += _IN_CHUNK
    return False


def _keep_raw(data: Data, name: str, raw_out: Optional[List[Tuple[str, bytes]]], notes: List[str]) -> None:
    """Keep data that is neither BTF nor ELF for a header search (when the caller asked).

    Data without any BTF magic value cannot hold BTF and is not kept, so
    small unrelated files (compressed documentation) never take a place.
    At most :data:`MAX_RAW_PAYLOADS` are kept: the largest ones (the earlier
    one on a tie), and ``notes`` names every one that is left out.
    """
    if raw_out is None or not _has_btf_magic(data):
        return
    if len(raw_out) < MAX_RAW_PAYLOADS:
        raw_out.append((name, bytes(data)))
        return
    left_out = name
    smallest = min(range(len(raw_out)), key=lambda index: (len(raw_out[index][1]), -index))
    if len(data) > len(raw_out[smallest][1]):
        left_out = raw_out.pop(smallest)[0]
        raw_out.append((name, bytes(data)))
    notes.append(f"decompressed data {left_out or '(unnamed)'} was not searched for BTF: only the "
                 f"{MAX_RAW_PAYLOADS} largest streams of an input that hold a BTF magic value are searched")


def _unpack(data: Data, name: str, budget: Budget, depth: int, out: List[Tuple[str, bytes]],
            notes: List[str], raw_out: Optional[List[Tuple[str, bytes]]] = None, decompressed: bool = False) -> None:
    kind = container_kind(data)
    if kind in ("btf", "elf"):
        out.append((name, bytes(data)))
        return
    if kind == "zstd":
        notes.append(f"{name or 'the data'}: {ZSTD_UNSUPPORTED}")
        return
    if kind == "unknown":
        if decompressed:
            _keep_raw(data, name, raw_out, notes)
        return
    if depth >= MAX_NESTING:
        return
    if kind == "xz":
        _unpack(decompress_xz(data, budget, notes=notes), _strip_suffix(name, (".xz", ".txz")), budget, depth + 1,
                out, notes, raw_out, True)
    elif kind == "gzip":
        _unpack(decompress_gzip(data, budget, notes=notes), _strip_suffix(name, (".gz", ".tgz")), budget,
                depth + 1, out, notes, raw_out, True)
    else:
        # *.btf members first, so the payload cap never drops one of them for another member (a stable sort).
        members = sorted(tar_members(data, budget), key=lambda item: not _btf_named(item[0]))
        for index, (member, contents) in enumerate(members):
            if len(out) >= MAX_PAYLOADS:
                notes.append(f"at least {len(members) - index} archive members were not read: only the first "
                             f"{MAX_PAYLOADS} BTF or ELF payloads of an input are considered")
                break
            _unpack(contents, member, budget, depth + 1, out, notes, raw_out, raw_out is not None)


def nothing_inside(kind: str, notes: Sequence[str]) -> str:
    """The message for a container with no BTF or ELF data inside, with the first notes about it."""
    more = f"; and {len(notes) - 4} more" if len(notes) > 4 else ""
    return f"no BTF or ELF data inside the {kind} container" + "".join(f"; {n}" for n in notes[:4]) + more


def unpack(data: Data, limit: Union[int, Budget], should_cancel: ShouldCancel = None,
           notes: Optional[List[str]] = None) -> List[Tuple[str, bytes]]:
    """``(name, payload)`` of every raw BTF blob and ELF file inside ``data`` (at most two container levels).

    ``*.btf`` names come first, then larger payloads.  Everything every level
    produces counts towards ``limit`` (one budget for the whole input), at
    most :data:`MAX_PAYLOADS` payloads are collected (``*.btf`` members of a
    tar archive before the others), and running out of memory is a
    :class:`LimitError`.  ``notes`` (when given) receives a line for every
    later stream that was ignored and for members the payload cap left unread.
    Raises :class:`ParseError` when nothing usable is inside.
    """
    budget = _budget(limit, should_cancel)
    raw = bytes(data)
    kind = container_kind(raw)
    if kind == "unknown":
        raise ParseError("not BTF, ELF, xz, gzip or tar data")
    if kind == "zstd":
        raise ParseError(ZSTD_UNSUPPORTED)
    found: List[Tuple[str, bytes]] = []
    said = notes if notes is not None else []
    try:
        _unpack(raw, "", budget, 0, found, said)
    except MemoryError:
        raise LimitError("not enough memory to unpack the input") from None
    if not found:
        raise ParseError(nothing_inside(kind, said))
    return sorted(found, key=lambda item: (not item[0].lower().endswith(".btf"), -len(item[1])))


def decompressed_streams(data: Data, limit: Union[int, Budget], should_cancel: ShouldCancel = None,
                         notes: Optional[List[str]] = None) -> List[Tuple[str, bytes]]:
    """``(name, data)`` of the decompressed xz or gzip streams and tar members inside ``data`` that are
    neither BTF nor ELF but hold a BTF magic value.

    The containers are walked as :func:`unpack` walks them (the same nesting,
    payload cap and one budget of ``limit`` bytes), and at most
    :data:`MAX_RAW_PAYLOADS` of them are returned, the largest (``notes``
    names each one left out).  This is for a search for BTF headers (an
    ``Image.gz``, or a plain ``Image`` in a tar archive) after :func:`unpack`
    found nothing usable.  Data that is not a container gives an empty list.
    """
    budget = _budget(limit, should_cancel)
    raw = bytes(data)
    if container_kind(raw) not in ("xz", "gzip", "tar"):
        return []
    said = notes if notes is not None else []
    streams: List[Tuple[str, bytes]] = []
    try:
        _unpack(raw, "", budget, 0, [], said, streams)
    except MemoryError:
        raise LimitError("not enough memory to unpack the input") from None
    return streams
