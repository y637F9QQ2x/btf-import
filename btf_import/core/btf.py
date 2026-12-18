"""The BTF reader: header, layout section, type section and string section.

Blob-level corruption (a bad header, sections outside the blob or overlapping,
a truncated record, a ``vlen`` larger than the bytes left, a layout entry that
disagrees with a settled kind, an unknown kind without a layout entry, more
than :data:`~.model.MAX_ELEMENTS` members, enumerators, parameters and DATASEC
entries in all) raises :class:`~.errors.ParseError`.  Type-level problems (references to missing ids,
cycles, odd sizes) are left to the planner, which degrades them one type at a
time, so one bad type never loses the rest of the blob.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple, Union

from .errors import AnalysisCancelled, LimitError, ParseError
from .model import (HEADER_V1, HEADER_V2, KIND_ARRAY, KIND_CONST, KIND_DATASEC, KIND_DECL_TAG, KIND_ENUM,
                    KIND_ENUM64, KIND_FLOAT, KIND_FUNC, KIND_FUNC_PROTO, KIND_FWD, KIND_INT, KIND_LOC_PARAM,
                    KIND_LOCSEC, KIND_MASK, KIND_NAMES, KIND_PTR, KIND_RESTRICT, KIND_SHIFT,
                    KIND_STRUCT, KIND_TYPE_TAG, KIND_TYPEDEF, KIND_UNION, KIND_VAR, KIND_VOLATILE, KNOWN_LAYOUT,
                    MAX_BLOB, MAX_DEPTH, MAX_ELEMENTS, MAX_HEADER, MAX_LAYOUT_ENTRIES, MAX_NAME, MAX_TYPES, NR_KINDS,
                    POLL_EVERY, PROVISIONAL_KINDS, TYPE_RECORD, VLEN_MASK, Btf, BtfType, EnumValue, Header, KindStats,
                    Member, Param, SecInfo)
from .reader import ByteReader

__all__ = ["check_base", "infer_pointer_size", "legacy_bitfield", "legacy_bits", "looks_distilled", "looks_split",
           "parse", "parse_header", "probe_header", "relocate", "strip", "survey"]

Data = Union[bytes, bytearray, memoryview]
ShouldCancel = Optional[Callable[[], bool]]

#: Kinds whose ``size/type`` word is a type id.
_REF_KINDS = frozenset((KIND_PTR, KIND_TYPEDEF, KIND_VOLATILE, KIND_CONST, KIND_RESTRICT, KIND_FUNC,
                        KIND_FUNC_PROTO, KIND_VAR, KIND_DECL_TAG, KIND_TYPE_TAG))
#: Kinds that only qualify or rename the type they point at.
_TRANSPARENT = frozenset((KIND_TYPEDEF, KIND_VOLATILE, KIND_CONST, KIND_RESTRICT, KIND_TYPE_TAG))
#: Kinds whose elements start with a name offset.
_NAMED_ELEMENTS = frozenset((KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FUNC_PROTO))
#: Most warnings one parse keeps (the rest are counted in a closing line).
MAX_WARNINGS = 200
#: Integer names whose size is the C ``long`` (and so the pointer size on LP64 and ILP32 kernels).
_LONG_NAMES = frozenset(("long int", "long unsigned int", "long", "unsigned long", "long signed int"))
#: Kinds whose ``vlen`` elements become Python objects (and count towards :data:`~.model.MAX_ELEMENTS`).
_MATERIALIZED = frozenset((KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FUNC_PROTO, KIND_DATASEC))


# --------------------------------------------------------------------------- header


def _decode_header(reader: ByteReader, off: int) -> Header:
    """The header at ``off`` (its sections need not be inside ``reader``)."""
    if reader.size - off < HEADER_V1 or off < 0:
        raise ParseError("too short for a BTF header", off)
    first, second = reader.u8(off), reader.u8(off + 1)
    if (first, second) == (0x9F, 0xEB):
        big_endian = False
    elif (first, second) == (0xEB, 0x9F):
        big_endian = True
    else:
        raise ParseError("no BTF magic", off)
    r = reader.with_order(big_endian)
    version, flags = r.u8(off + 2), r.u8(off + 3)
    if version != 1:
        raise ParseError(f"unsupported BTF version {version}", off + 2)
    if flags != 0:
        raise ParseError(f"unsupported BTF header flags {flags:#x}", off + 3)
    hdr_len = r.u32(off + 4)
    if hdr_len < HEADER_V1 or HEADER_V1 < hdr_len < HEADER_V2:
        raise ParseError(f"invalid BTF header length {hdr_len}", off + 4)
    if hdr_len > MAX_HEADER:
        raise ParseError(f"implausible BTF header length {hdr_len}", off + 4)
    if hdr_len > HEADER_V2:
        padding = r.window(off + HEADER_V2, hdr_len - HEADER_V2)
        if padding.tobytes().count(0) != len(padding):
            raise ParseError("unknown nonzero BTF header fields", off + HEADER_V2)
    type_off, type_len = r.u32(off + 8), r.u32(off + 12)
    str_off, str_len = r.u32(off + 16), r.u32(off + 20)
    layout_off = layout_len = 0
    if hdr_len >= HEADER_V2:
        layout_off, layout_len = r.u32(off + 24), r.u32(off + 28)
    if type_off % 4:
        raise ParseError("the type section is not 4-byte aligned", off + 8)
    if layout_len % 4 or (layout_len and layout_off % 4):
        raise ParseError("the layout section is not made of aligned 4-byte entries", off + 24)
    if layout_len // 4 > MAX_LAYOUT_ENTRIES:
        raise ParseError(f"the layout section has more than {MAX_LAYOUT_ENTRIES} entries", off + 28)
    sections = sorted((start, length, name) for start, length, name in
                      ((type_off, type_len, "type"), (str_off, str_len, "string"), (layout_off, layout_len, "layout"))
                      if length)
    for (start_a, len_a, name_a), (start_b, _len_b, name_b) in zip(sections, sections[1:]):
        if start_a + len_a > start_b:
            raise ParseError(f"the {name_a} and {name_b} sections overlap", off)
    end = max((start + length for start, length, _name in sections), default=0)
    return Header(big_endian, version, flags, hdr_len, type_off, type_len, str_off, str_len, layout_off, layout_len,
                  hdr_len + end)


def probe_header(data: Data, off: int = 0) -> Optional[Header]:
    """The header at ``off`` if it is a plausible BTF header, else ``None`` (cheap; used for carving)."""
    try:
        header = _decode_header(ByteReader(data), off)
    except ParseError:
        return None
    if header.type_len == 0 or header.total_size > MAX_BLOB:
        return None
    return header


def parse_header(data: Data, *, split: bool = False) -> Header:
    """The header of the blob ``data`` with every section checked against the blob.

    ``split`` relaxes the string-section rules for a split blob (its strings
    continue the base's, so they need not start with NUL and may be empty).
    """
    reader = ByteReader(data)
    if reader.size > MAX_BLOB:
        raise LimitError(f"BTF data larger than {MAX_BLOB} bytes")
    header = _decode_header(reader, 0)
    if header.total_size > reader.size:
        raise ParseError(f"BTF sections end at {header.total_size:#x}, past the {reader.size:#x} bytes of data")
    if header.str_len == 0:
        if not split:
            raise ParseError("empty BTF string section")
    else:
        start = header.hdr_len + header.str_off
        if reader.u8(start + header.str_len - 1) != 0:
            raise ParseError("the BTF string section does not end with NUL", start + header.str_len - 1)
        if not split and reader.u8(start) != 0:
            raise ParseError("the BTF string section does not start with NUL", start)
    return header


# --------------------------------------------------------------------------- cancellation


class _Poller:
    """Counts work and asks ``should_cancel`` once per :data:`~.model.POLL_EVERY` items (members included)."""

    __slots__ = ("should_cancel", "work", "what")

    def __init__(self, should_cancel: ShouldCancel, what: str) -> None:
        self.should_cancel = should_cancel
        self.work = 0
        self.what = what

    def step(self, count: int = 1) -> None:
        if self.should_cancel is None:
            return
        self.work += count
        if self.work >= POLL_EVERY:
            self.work = 0
            if self.should_cancel():
                raise AnalysisCancelled(f"cancelled while {self.what}")


# --------------------------------------------------------------------------- raw records


class _Record(NamedTuple):
    pos: int
    name_off: int
    kind: int
    kflag: bool
    vlen: int
    size_type: int
    body: int
    info_sz: int
    elem_sz: int


def _read_layout(r: ByteReader, header: Header,
                 warnings: Optional[List[str]] = None) -> Tuple[Tuple[int, int, int], ...]:
    """The layout section's ``(info_sz, elem_sz, flags)`` per kind.

    An entry that differs from the specification for a settled kind (0 to 19)
    is refused.  For the kinds still in the Linux 7.4 release candidates (20 to
    22) the blob's own entry sizes their records, with a warning: the reader
    never looks inside those records.
    """
    if not header.layout_len:
        return ()
    start = header.hdr_len + header.layout_off
    entries = []
    for kind in range(header.layout_len // 4):
        at = start + 4 * kind
        entry = (r.u8(at), r.u8(at + 1), r.u16(at + 2))
        if kind < NR_KINDS and entry[:2] != KNOWN_LAYOUT[kind]:
            if kind not in PROVISIONAL_KINDS:
                raise ParseError(f"the layout entry of {KIND_NAMES[kind]} ({entry[0]}, {entry[1]}) disagrees with "
                                 f"the specification {KNOWN_LAYOUT[kind]}", at)
            if warnings is not None:
                warnings.append(f"the layout entry of {KIND_NAMES[kind]} ({entry[0]}, {entry[1]}) differs from the "
                                f"Linux 7.4 release candidates' {KNOWN_LAYOUT[kind]}; the blob's entry sizes its "
                                "records")
        entries.append(entry)
    return tuple(entries)


def _sizes(kind: int, layout: Tuple[Tuple[int, int, int], ...]) -> Optional[Tuple[int, int]]:
    """``(info_sz, elem_sz)`` of ``kind``: the specification's, or the blob's for provisional and unknown kinds."""
    if kind in PROVISIONAL_KINDS and kind < len(layout):
        return layout[kind][0], layout[kind][1]
    if kind < NR_KINDS:
        return KNOWN_LAYOUT[kind]
    if kind < len(layout):
        return layout[kind][0], layout[kind][1]
    return None


def _records(r: ByteReader, header: Header, layout: Tuple[Tuple[int, int, int], ...], first_id: int,
             max_types: int, poll: _Poller, max_elements: Optional[int] = None) -> Iterator[_Record]:
    """Every record of the type section, with the sizes of its trailing data checked against the section.

    Also refuses more than ``max_elements`` members, enumerators, parameters
    and DATASEC entries in all, before any of them is read.
    """
    cap = MAX_ELEMENTS if max_elements is None else max_elements
    pos = header.hdr_len + header.type_off
    end = pos + header.type_len
    next_id = first_id
    elements = 0
    while pos < end:
        if next_id > max_types:
            raise LimitError(f"more than {max_types} BTF types", pos)
        if end - pos < TYPE_RECORD:
            raise ParseError("truncated BTF type record", pos)
        info = r.u32(pos + 4)
        kind = (info >> KIND_SHIFT) & KIND_MASK
        vlen = info & VLEN_MASK
        sizes = _sizes(kind, layout)
        if sizes is None:
            raise ParseError(f"unknown BTF kind {kind} without a layout entry", pos)
        info_sz, elem_sz = sizes
        body = pos + TYPE_RECORD
        left = end - body
        if info_sz > left or vlen * elem_sz > left - info_sz:
            raise ParseError(f"BTF {KIND_NAMES[kind] if kind < NR_KINDS else f'kind {kind}'} record with "
                             f"vlen {vlen} runs past the type section", pos)
        if kind in _MATERIALIZED:
            elements += vlen
            if elements > cap:
                raise LimitError(f"more than {cap} members, enumerators, parameters and DATASEC entries", pos)
        poll.step()
        yield _Record(pos, r.u32(pos), kind, bool(info >> 31), vlen, r.u32(pos + 8), body, info_sz, elem_sz)
        pos = body + info_sz + vlen * elem_sz
        next_id += 1


def _name_offsets(r: ByteReader, rec: _Record, poll: _Poller) -> Iterator[int]:
    """The string offsets one record mentions, one at a time (for the split checks)."""
    yield rec.name_off
    if rec.kind in _NAMED_ELEMENTS:
        for index in range(rec.vlen):
            poll.step()
            yield r.u32(rec.body + index * rec.elem_sz)


def _highest_ref(r: ByteReader, rec: _Record, poll: _Poller) -> int:
    """The largest type id one record mentions (0 when it mentions none)."""
    kind, body = rec.kind, rec.body
    highest = rec.size_type if kind in _REF_KINDS else 0
    if kind == KIND_ARRAY:
        return max(highest, r.u32(body), r.u32(body + 4))
    if kind in (KIND_STRUCT, KIND_UNION, KIND_FUNC_PROTO, KIND_DATASEC):
        shift = 0 if kind == KIND_DATASEC else 4
        for index in range(rec.vlen):
            poll.step()
            highest = max(highest, r.u32(body + index * rec.elem_sz + shift))
    return highest


# --------------------------------------------------------------------------- names


class _Names:
    """Name lookup across a split blob and its base chain, with a cache per offset."""

    def __init__(self, own: bytes, own_start: int, base: Optional[Btf]) -> None:
        self.tables: List[Tuple[int, bytes]] = [(own_start, own)]
        btf = base
        for _depth in range(MAX_DEPTH):
            if btf is None:
                break
            self.tables.append((btf.str_start, btf.strings))
            btf = btf.base
        self.cache: Dict[int, Optional[str]] = {0: ""}

    def get(self, off: int) -> Optional[str]:
        """The name at ``off``; ``None`` when ``off`` is outside every table or the name is unterminated."""
        if off in self.cache:
            return self.cache[off]
        name = None
        for start, table in self.tables:
            if off >= start:
                local = off - start
                if local < len(table):
                    stop = table.find(b"\x00", local, local + MAX_NAME + 1)
                    if stop >= 0:
                        name = table[local:stop].decode("utf-8", "replace")
                break
        self.cache[off] = name
        return name


def _string_start(tables: List[Tuple[int, bytes]], off: int) -> bool:
    for start, table in tables:
        if off >= start:
            local = off - start
            return local < len(table) and (local == 0 or table[local - 1] == 0)
    return False


# --------------------------------------------------------------------------- parse


class _Warnings:
    def __init__(self) -> None:
        self.items: List[str] = []
        self.dropped = 0

    def add(self, text: str) -> None:
        if len(self.items) < MAX_WARNINGS:
            self.items.append(text)
        else:
            self.dropped += 1

    def result(self) -> Tuple[str, ...]:
        if self.dropped:
            return tuple(self.items) + (f"{self.dropped} more warnings are not listed",)
        return tuple(self.items)


def parse(data: Data, *, base: Optional[Btf] = None, should_cancel: ShouldCancel = None,
          max_types: int = MAX_TYPES, max_elements: Optional[int] = None) -> Btf:
    """Parse the BTF blob ``data`` (a split blob on top of ``base`` when given)."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("BTF data must be bytes")
    if base is not None and not isinstance(base, Btf):
        raise TypeError("base must be a parsed Btf")
    header = parse_header(data, split=base is not None)
    r = ByteReader(data, big_endian=header.big_endian)
    layout_notes: List[str] = []
    layout = _read_layout(r, header, layout_notes)
    poll = _Poller(should_cancel, "reading BTF types")
    strings = r.bytes(header.hdr_len + header.str_off, header.str_len)
    str_start = base.str_start + len(base.strings) if base is not None else 0
    first_id = base.last_id + 1 if base is not None else 1
    names = _Names(strings, str_start, base)
    warnings = _Warnings()
    for note in layout_notes:
        warnings.add(note)
    counts = [0] * NR_KINDS
    unknown: Dict[int, int] = {}
    tags: Dict[str, int] = {}
    bitfields = locsec_sites = decl_tags = 0
    types: List[BtfType] = []

    def name_of(off: int, where: str) -> str:
        found = names.get(off)
        if found is None:
            warnings.add(f"{where}: name offset {off:#x} is outside the string section")
            return ""
        return found

    for rec in _records(r, header, layout, first_id, max_types, poll, max_elements):
        type_id = first_id + len(types)
        kind, body, vlen, kflag = rec.kind, rec.body, rec.vlen, rec.kflag
        where = f"type {type_id}"
        name = name_of(rec.name_off, where)
        if kind >= NR_KINDS:
            unknown[kind] = unknown.get(kind, 0) + 1
            types.append(BtfType(type_id, kind, name, kflag, vlen))
            continue
        counts[kind] += 1
        if kind == KIND_INT:
            data_word = r.u32(body)
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type,
                                 int_encoding=(data_word >> 24) & 0x0F, int_offset=(data_word >> 16) & 0xFF,
                                 int_bits=data_word & 0xFF))
        elif kind == KIND_ARRAY:
            types.append(BtfType(type_id, kind, name, kflag, vlen, array_elem=r.u32(body),
                                 array_index=r.u32(body + 4), nelems=r.u32(body + 8)))
        elif kind in (KIND_STRUCT, KIND_UNION):
            members = []
            for index in range(vlen):
                poll.step()
                at = body + 12 * index
                offset = r.u32(at + 8)
                size = offset >> 24 if kflag else 0
                bitfields += size > 0
                members.append(Member(name_of(r.u32(at), where), r.u32(at + 4), offset & 0xFFFFFF if kflag else offset,
                                      size))
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type, members=tuple(members)))
        elif kind == KIND_ENUM:
            values = []
            for index in range(vlen):
                poll.step()
                at = body + 8 * index
                value = r.i32(at + 4) if kflag else r.u32(at + 4)
                values.append(EnumValue(name_of(r.u32(at), where), value))
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type, values=tuple(values)))
        elif kind == KIND_ENUM64:
            values = []
            for index in range(vlen):
                poll.step()
                at = body + 12 * index
                value = r.u32(at + 4) | (r.u32(at + 8) << 32)
                if kflag and value >= 1 << 63:
                    value -= 1 << 64
                values.append(EnumValue(name_of(r.u32(at), where), value))
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type, values=tuple(values)))
        elif kind == KIND_FUNC_PROTO:
            params = []
            for i in range(vlen):
                poll.step()
                params.append(Param(name_of(r.u32(body + 8 * i), where), r.u32(body + 8 * i + 4)))
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type, params=tuple(params)))
        elif kind == KIND_FUNC:
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type, linkage=vlen))
        elif kind == KIND_VAR:
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type, linkage=r.u32(body)))
        elif kind == KIND_DATASEC:
            infos = []
            for i in range(vlen):
                poll.step()
                infos.append(SecInfo(r.u32(body + 12 * i), r.u32(body + 12 * i + 4), r.u32(body + 12 * i + 8)))
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type, secinfos=tuple(infos)))
        elif kind == KIND_DECL_TAG:
            decl_tags += 1
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type, component_idx=r.i32(body)))
        elif kind == KIND_TYPE_TAG:
            tags[name] = tags.get(name, 0) + 1
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type))
        elif kind == KIND_LOCSEC:
            locsec_sites += vlen
            types.append(BtfType(type_id, kind, name, kflag, vlen))
        elif kind in (KIND_FLOAT, KIND_LOC_PARAM):
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type))
        elif kind in _REF_KINDS:  # PTR, TYPEDEF, VOLATILE, CONST, RESTRICT
            types.append(BtfType(type_id, kind, name, kflag, vlen, ref=rec.size_type))
        else:  # UNKN, FWD, LOC_PROTO
            types.append(BtfType(type_id, kind, name, kflag, vlen, size=rec.size_type if kind != KIND_FWD else 0))

    stats = KindStats(tuple(counts), tuple(sorted(unknown.items())), bitfields, locsec_sites,
                      tuple(sorted(tags.items())), decl_tags)
    btf = Btf(header, first_id, tuple(types), base, layout, stats, (), strings, str_start)
    legacy = _legacy_bitfields(btf, poll)
    if legacy:
        stats = KindStats(stats.counts, stats.unknown, stats.bitfields + legacy, stats.locsec_sites, stats.type_tags,
                          stats.decl_tags)
    return Btf(header, first_id, btf.types, base, layout, stats, warnings.result(), strings, str_start)


def strip(btf: Btf, type_id: int) -> Optional[BtfType]:
    """The type ``type_id`` names once typedefs, modifiers and tags are followed (``None``: void, missing or a loop)."""
    for _depth in range(MAX_DEPTH + 1):
        found = btf.get(type_id)
        if found is None or found.kind not in _TRANSPARENT:
            return found
        type_id = found.ref
    return None


def legacy_bits(btf: Btf, type_id: int,
                memo: Optional[Dict[int, Optional[Tuple[int, int]]]] = None) -> Optional[Tuple[int, int]]:
    """``(int_offset, int_bits)`` when ``type_id`` names an INT with fewer bits than its size (a legacy bitfield).

    ``memo`` (type id to result) lets a caller look each type up once.
    """
    if memo is not None and type_id in memo:
        return memo[type_id]
    target = strip(btf, type_id)
    result = None
    if target is not None and target.kind == KIND_INT and \
            not (target.int_offset == 0 and target.int_bits == target.size * 8):
        result = (target.int_offset, target.int_bits)
    if memo is not None:
        memo[type_id] = result
    return result


def legacy_bitfield(btf: Btf, member: Member,
                    memo: Optional[Dict[int, Optional[Tuple[int, int]]]] = None) -> Optional[Tuple[int, int]]:
    """``(bit offset, width)`` of a member that an INT with fewer bits than its size makes a bitfield (kflag 0)."""
    bits = legacy_bits(btf, member.type_id, memo)
    if bits is None:
        return None
    return member.bit_offset + bits[0], bits[1]


def _legacy_bitfields(btf: Btf, poll: _Poller) -> int:
    found = 0
    memo: Dict[int, Optional[Tuple[int, int]]] = {}
    for t in btf.types:
        poll.step()
        if t.kind in (KIND_STRUCT, KIND_UNION) and not t.kflag:
            for member in t.members:
                poll.step()
                if legacy_bits(btf, member.type_id, memo) is not None:
                    found += 1
    return found


# --------------------------------------------------------------------------- split blobs


def survey(data: Data, should_cancel: ShouldCancel = None) -> Tuple[int, bool]:
    """``(types, split)`` of ``data`` after one walk over its records (its structure checked, split blobs accepted)."""
    header = parse_header(data, split=True)
    r = ByteReader(data, big_endian=header.big_endian)
    split = header.str_len == 0 or r.u8(header.hdr_len + header.str_off) != 0
    layout = _read_layout(r, header)
    poll = _Poller(should_cancel, "checking BTF")
    count = 0
    highest = 0
    for rec in _records(r, header, layout, 1, MAX_TYPES, poll):
        count += 1
        if not split:
            split = any(off >= header.str_len for off in _name_offsets(r, rec, poll))
        highest = max(highest, _highest_ref(r, rec, poll))
    # Forward references are legal in a standalone blob, so only the total decides.
    return count, split or highest > count


def looks_split(data: Data, should_cancel: ShouldCancel = None) -> bool:
    """Whether ``data`` is a split blob: it names strings or types that a standalone blob would not have."""
    return survey(data, should_cancel)[1]


def check_base(split_data: Data, base: Btf, should_cancel: ShouldCancel = None) -> None:
    """Refuse ``base`` unless every name of ``split_data`` that points into it lands on a string start.

    Also refuses a base after which the split blob's type ids would point past
    its own last type.  Raises ``ParseError('base does not match ...')``.
    """
    if not isinstance(base, Btf):
        raise TypeError("base must be a parsed Btf")
    header = parse_header(split_data, split=True)
    r = ByteReader(split_data, big_endian=header.big_endian)
    if header.big_endian != base.header.big_endian:
        raise ParseError("base does not match: the byte orders differ")
    layout = _read_layout(r, header)
    own = r.bytes(header.hdr_len + header.str_off, header.str_len)
    floor = base.str_start + len(base.strings)
    tables = _Names(own, floor, base).tables
    poll = _Poller(should_cancel, "checking the base BTF")
    count = 0
    highest = 0
    for rec in _records(r, header, layout, base.last_id + 1, MAX_TYPES, poll):
        count += 1
        for off in _name_offsets(r, rec, poll):
            if off and not _string_start(tables, off):
                raise ParseError(f"base does not match: name offset {off:#x} is not the start of a string", rec.pos)
        highest = max(highest, _highest_ref(r, rec, poll))
    if highest > base.last_id + count:
        raise ParseError(f"base does not match: type id {highest} is past the last type {base.last_id + count}")


def looks_distilled(btf: Btf) -> bool:
    """Whether ``btf`` looks like a distilled base: a named struct or union with a size but no members.

    C has no such type (an empty struct has size 0); a module's ``.BTF.base``
    keeps every named struct, union and enum that way.
    """
    return any(t.kind in (KIND_STRUCT, KIND_UNION) and t.name and not t.vlen and t.size for t in btf.types)


# --------------------------------------------------------------------------- relocation onto a full base


#: Kinds a distilled base holds; each is matched in the full base by class and name (and size where libbpf does).
_RELOC_KINDS = frozenset((KIND_INT, KIND_FLOAT, KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FWD))
_COMPOSITES = frozenset((KIND_STRUCT, KIND_UNION))


def _reloc_class(t: BtfType) -> str:
    if t.kind in (KIND_ENUM, KIND_ENUM64):
        return "enum"
    if t.kind == KIND_UNION or (t.kind == KIND_FWD and t.kflag):
        return "union"
    if t.kind in (KIND_STRUCT, KIND_FWD):
        return "struct"
    return KIND_NAMES[t.kind]


def _scalar_key(t: BtfType) -> tuple:
    """What a distilled INT, FLOAT, ENUM or ENUM64 must share with its full-base match (libbpf's rule)."""
    if t.kind == KIND_INT:
        return ("int", t.name, t.size, t.int_encoding)
    if t.kind == KIND_FLOAT:
        return ("float", t.name, t.size)
    return ("enum", t.name, t.size)


def _prefer_int(candidate: BtfType) -> Tuple[bool, int]:
    """Sort key: a full-width integer before a legacy bitfield integer of the same name, then the lowest id."""
    return not (candidate.int_offset == 0 and candidate.int_bits == 8 * candidate.size), candidate.id


class _RelocIndex:
    """The full base's named types, indexed so that each distilled type is looked up with a few dict probes.

    ``probes`` counts the dict lookups and candidate comparisons (the work is
    one :meth:`add` per indexed type and one :meth:`find` per distilled type).
    """

    def __init__(self) -> None:
        #: ``(class, name)`` -> the preferred definition (a FWD's match; :func:`_prefer_full` order).
        self.by_class: Dict[Tuple[str, str], BtfType] = {}
        #: name -> structs and unions with that name (libbpf counts them by name only).
        self.composites: Dict[str, int] = {}
        #: ``(class, name)`` -> the first struct or union with that class and name.
        self.first_composite: Dict[Tuple[str, str], BtfType] = {}
        #: ``(class, name, size)`` -> ``[first struct or union, how many share the key]``.
        self.sized: Dict[Tuple[str, str, int], List] = {}
        #: :func:`_scalar_key` -> the preferred INT, FLOAT, ENUM or ENUM64.
        self.scalars: Dict[tuple, BtfType] = {}
        self.probes = 0

    def add(self, t: BtfType) -> None:
        self.probes += 1
        cls = _reloc_class(t)
        key = (cls, t.name)
        best = self.by_class.get(key)
        if best is None or _prefer_full(t) < _prefer_full(best):
            self.by_class[key] = t
        if t.kind in _COMPOSITES:
            self.composites[t.name] = self.composites.get(t.name, 0) + 1
            self.first_composite.setdefault(key, t)
            entry = self.sized.setdefault((cls, t.name, t.size), [t, 0])
            entry[1] += 1
        elif t.kind != KIND_FWD:
            scalar = _scalar_key(t)
            current = self.scalars.get(scalar)
            if current is None:
                self.scalars[scalar] = t
            elif t.kind == KIND_INT and _prefer_int(t) < _prefer_int(current):
                self.scalars[scalar] = t
            elif t.kind != KIND_INT and _prefer_full(t) < _prefer_full(current):
                self.scalars[scalar] = t

    def find(self, t: BtfType, embedded: bool) -> Optional[BtfType]:
        """The full-base match of the distilled type ``t`` (``None``: none); raises :class:`ParseError` if ambiguous.

        As libbpf: a FWD matches by class and name; an INT, FLOAT or enum by
        name and size (an INT also by encoding); a struct or union by class and
        name, and by size as well when the module holds it by value
        (``embedded``) or the full base has more than one struct or union of
        that name.  Several candidates of that size are refused.
        """
        self.probes += 1
        cls = _reloc_class(t)
        if t.kind == KIND_FWD:
            return self.by_class.get((cls, t.name))
        if t.kind not in _COMPOSITES:
            return self.scalars.get(_scalar_key(t))
        if not embedded and self.composites.get(t.name, 0) <= 1:
            return self.first_composite.get((cls, t.name))
        entry = self.sized.get((cls, t.name, t.size))
        if entry is None:
            return None
        if entry[1] > 1:
            raise ParseError(f"base does not match the distilled base: {t.kind_name.lower()} {t.name} "
                             f"({t.size} bytes) has {entry[1]} candidates of that size in the base")
        return entry[0]


def _embedded_composites(split: Btf, poll: _Poller) -> Set[int]:
    """Ids of the base structs and unions that the split blob's structs and unions hold by value.

    As libbpf marks them: each member's type is followed through typedefs,
    modifiers, type tags and arrays (a pointer ends the walk).  Every type id is
    walked once (loops end the walk), so the work is linear in the blob.
    """
    reached: Dict[int, int] = {}
    found: Set[int] = set()
    for t in split.types:
        poll.step()
        if t.kind not in _COMPOSITES:
            continue
        for member in t.members:
            poll.step()
            target = _by_value(split, member.type_id, reached, poll)
            if target:
                found.add(target)
    return found


def _by_value(split: Btf, type_id: int, reached: Dict[int, int], poll: _Poller) -> int:
    """The base struct or union that ``type_id`` names by value (0: none); every id walked is memoized."""
    path: List[int] = []
    on_path: Set[int] = set()
    current = type_id
    result = 0
    while True:
        known = reached.get(current)
        if known is not None:
            result = known
            break
        t = split.get(current)
        if t is None or current in on_path:
            break
        poll.step()
        path.append(current)
        on_path.add(current)
        if t.kind in _TRANSPARENT:
            current = t.ref
        elif t.kind == KIND_ARRAY:
            current = t.array_elem
        else:
            if t.kind in _COMPOSITES and current < split.first_id:
                result = current
            break
    for visited in path:
        reached[visited] = result
    return result


def _type_refs(t: BtfType) -> Iterator[int]:
    yield t.ref
    yield t.array_elem
    yield t.array_index
    for member in t.members:
        yield member.type_id
    for param in t.params:
        yield param.type_id
    for info in t.secinfos:
        yield info.type_id


def _prefer_full(candidate: BtfType) -> Tuple[bool, bool, int]:
    """Sort key: definitions with members (or enumerators) first, forward declarations last, then the lowest id."""
    return candidate.kind == KIND_FWD, not candidate.vlen, candidate.id


def relocate(split: Btf, full: Btf, should_cancel: ShouldCancel = None) -> Btf:
    """``split`` (parsed on its distilled base) re-based onto ``full``, the complete BTF of the same kernel.

    Every base type the split blob refers to is looked up in ``full`` with
    libbpf's rule for relocating a module's distilled base when it loads the
    module (see :meth:`_RelocIndex.find`): by kind and name, and by size for
    integers, floats, enums and for the structs and unions that the module
    holds by value or whose name the full base uses more than once.  Each
    lookup is a few dict probes, so the work is linear in both blobs.  The
    split blob's own ids move to follow ``full``'s last id.  Raises
    :class:`ParseError` when a referenced base type has no match, or more than
    one where the size decides.
    """
    if not isinstance(split, Btf) or not isinstance(full, Btf):
        raise TypeError("relocate needs parsed Btf objects")
    if split.base is None:
        raise ParseError("only split BTF can be relocated")
    if full.split:
        raise ParseError("the base BTF is itself split BTF")
    if full.header.big_endian != split.header.big_endian:
        raise ParseError("base does not match: the byte orders differ")
    poll = _Poller(should_cancel, "relocating the module's BTF")
    wanted: Set[int] = set()
    for t in split.types:
        poll.step()
        wanted.update(ref for ref in _type_refs(t) if 0 < ref < split.first_id)
    embedded = _embedded_composites(split, poll)
    index = _RelocIndex()
    for t in full.types:
        poll.step()
        if t.name and t.kind in _RELOC_KINDS:
            index.add(t)
    mapping: Dict[int, int] = {}
    missing: List[str] = []
    for type_id in sorted(wanted):
        poll.step()
        t = split.base.get(type_id)
        found = None
        if t is not None and t.name and t.kind in _RELOC_KINDS:
            found = index.find(t, type_id in embedded)
        if found is not None:
            mapping[type_id] = found.id
        elif t is None:
            missing.append(f"type id {type_id}")
        else:
            missing.append(f"{t.kind_name.lower()} {t.name or '(anonymous)'}")
    if missing:
        raise ParseError(f"base does not match the distilled base: {len(missing)} of the types the module uses are "
                         f"not in it (the first: {missing[0]})")
    shift = full.last_id + 1 - split.first_id

    def moved(type_id: int) -> int:
        if type_id <= 0:
            return 0
        return mapping[type_id] if type_id < split.first_id else type_id + shift

    types = []
    for t in split.types:
        poll.step(1 + len(t.members) + len(t.params) + len(t.secinfos))
        types.append(dataclasses.replace(
            t, id=t.id + shift, ref=moved(t.ref), array_elem=moved(t.array_elem), array_index=moved(t.array_index),
            members=tuple(Member(m.name, moved(m.type_id), m.bit_offset, m.bitfield_size) for m in t.members),
            params=tuple(Param(p.name, moved(p.type_id)) for p in t.params),
            secinfos=tuple(SecInfo(moved(i.type_id), i.offset, i.size) for i in t.secinfos)))
    return Btf(split.header, full.last_id + 1, tuple(types), full, split.layout, split.stats, split.warnings,
               split.strings, full.str_start + len(full.strings))


# --------------------------------------------------------------------------- facts


def infer_pointer_size(btf: Btf) -> Optional[int]:
    """The size of the C ``long`` (``long int`` / ``long unsigned int``), which is the pointer size of LP64/ILP32."""
    for t in btf.all_types():
        if t.kind == KIND_INT and t.name in _LONG_NAMES and t.size in (4, 8):
            return t.size
    return None
