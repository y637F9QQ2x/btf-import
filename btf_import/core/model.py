"""BTF facts from the public specification, the caps the parsers enforce, and the parsed data model.

The numbers re-state the public BTF documentation (Linux ``Documentation/bpf/btf.rst``
and the UAPI ``btf.h`` of the Linux 7.4 release candidates): kinds 0 to 22, a 7-bit
kind field, a 24-bit ``vlen`` field and the ``layout`` section that lets a reader
skip kinds it does not know.  Kinds 20 to 22 and the layout section were added for
Linux 7.4 and are still in its release candidates, so a layout entry that differs
for one of those kinds is trusted (with a warning) rather than refused.  Nothing
here is mutable at module level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = [
    "BTF_MAGIC", "Btf", "BtfType", "EnumValue", "Header", "KIND_NAMES", "KNOWN_LAYOUT", "KindStats", "Member",
    "PROVISIONAL_KINDS", "Param", "SecInfo",
]

BTF_MAGIC = 0xEB9F
BTF_VERSION = 1
HEADER_V1 = 24  # magic .. str_len
HEADER_V2 = 32  # .. layout_off, layout_len (added for Linux 7.4, in its release candidates)
#: Largest header accepted when the bytes past :data:`HEADER_V2` are zero (a newer writer's padding).
MAX_HEADER = 4096
TYPE_RECORD = 12  # name_off, info, size/type

KIND_UNKN = 0
KIND_INT = 1
KIND_PTR = 2
KIND_ARRAY = 3
KIND_STRUCT = 4
KIND_UNION = 5
KIND_ENUM = 6
KIND_FWD = 7
KIND_TYPEDEF = 8
KIND_VOLATILE = 9
KIND_CONST = 10
KIND_RESTRICT = 11
KIND_FUNC = 12
KIND_FUNC_PROTO = 13
KIND_VAR = 14
KIND_DATASEC = 15
KIND_FLOAT = 16
KIND_DECL_TAG = 17
KIND_TYPE_TAG = 18
KIND_ENUM64 = 19
KIND_LOC_PARAM = 20
KIND_LOC_PROTO = 21
KIND_LOCSEC = 22
NR_KINDS = 23
#: Kinds added for Linux 7.4 (release candidates): their layout entries in a blob are trusted over this table.
PROVISIONAL_KINDS = frozenset((KIND_LOC_PARAM, KIND_LOC_PROTO, KIND_LOCSEC))

KIND_NAMES = ("UNKN", "INT", "PTR", "ARRAY", "STRUCT", "UNION", "ENUM", "FWD", "TYPEDEF", "VOLATILE", "CONST",
              "RESTRICT", "FUNC", "FUNC_PROTO", "VAR", "DATASEC", "FLOAT", "DECL_TAG", "TYPE_TAG", "ENUM64",
              "LOC_PARAM", "LOC_PROTO", "LOCSEC")

#: ``info`` word fields: kind in bits 24-30, vlen in bits 0-23, kflag in bit 31.
KIND_SHIFT = 24
KIND_MASK = 0x7F
VLEN_MASK = 0xFFFFFF
#: Kinds a 7-bit field can hold; 23 and above are unknown to this reader.
MAX_KIND = 0x7F

#: INT encoding bits (bits 24-27 of the INT data word).
INT_SIGNED = 1
INT_CHAR = 2
INT_BOOL = 4

#: FUNC and VAR linkage.
LINKAGE_STATIC = 0
LINKAGE_GLOBAL = 1
LINKAGE_EXTERN = 2
LINKAGE_NAMES = ("static", "global", "extern")

#: LOC_PARAM flags word (counted only, never applied).
LOC_PARAM_FLAGS_MASK = 0xFFFFFFFF

#: (info_sz, elem_sz): the bytes that follow the 12-byte record once, and per ``vlen`` element.
KNOWN_LAYOUT = (
    (0, 0),    # UNKN
    (4, 0),    # INT: encoding, offset, bits
    (0, 0),    # PTR
    (12, 0),   # ARRAY: type, index_type, nelems
    (0, 12),   # STRUCT: name_off, type, offset per member
    (0, 12),   # UNION
    (0, 8),    # ENUM: name_off, val per value
    (0, 0),    # FWD
    (0, 0),    # TYPEDEF
    (0, 0),    # VOLATILE
    (0, 0),    # CONST
    (0, 0),    # RESTRICT
    (0, 0),    # FUNC
    (0, 8),    # FUNC_PROTO: name_off, type per parameter
    (4, 0),    # VAR: linkage
    (0, 12),   # DATASEC: type, offset, size per variable
    (0, 0),    # FLOAT
    (4, 0),    # DECL_TAG: component_idx
    (0, 0),    # TYPE_TAG
    (0, 12),   # ENUM64: name_off, val_lo32, val_hi32 per value
    (4, 4),    # LOC_PARAM: flags word, then one u32 per value
    (0, 4),    # LOC_PROTO: one LOC_PARAM id per parameter
    (0, 12),   # LOCSEC: func, loc_proto, offset per inline site
)

# Caps (every one is exercised by the tests with smaller overrides).
MAX_BLOB = 256 << 20
MAX_DECOMPRESSED = 256 << 20
MAX_TYPES = 0xFFFFF
MAX_NAME = 1024
MAX_DEPTH = 64
MAX_CANDIDATES = 64
MAX_TAR_MEMBERS = 4096
MAX_LAYOUT_ENTRIES = 128
#: Members, enumerators, parameters and DATASEC entries one blob may hold in all (each becomes a Python object).
MAX_ELEMENTS = 1 << 22
#: Polls of ``should_cancel`` happen once per this many items.
POLL_EVERY = 4096


@dataclass(frozen=True, slots=True)
class Header:
    big_endian: bool
    version: int
    flags: int
    hdr_len: int
    type_off: int
    type_len: int
    str_off: int
    str_len: int
    layout_off: int
    layout_len: int
    #: Bytes the blob occupies: the header plus the furthest section end.
    total_size: int


@dataclass(frozen=True, slots=True)
class Member:
    name: str
    type_id: int
    #: Bit offset from the start of the struct (already split from the bitfield size when kflag is set).
    bit_offset: int
    #: Bitfield width in bits when kflag is set; 0 otherwise (legacy INT bitfields are found by the planner).
    bitfield_size: int


@dataclass(frozen=True, slots=True)
class Param:
    name: str
    type_id: int


@dataclass(frozen=True, slots=True)
class EnumValue:
    name: str
    value: int


@dataclass(frozen=True, slots=True)
class SecInfo:
    type_id: int
    offset: int
    size: int


@dataclass(frozen=True, slots=True)
class BtfType:
    id: int
    kind: int
    name: str
    kflag: bool
    vlen: int
    #: ``size`` for INT, STRUCT, UNION, ENUM, ENUM64, DATASEC, FLOAT and LOC_PARAM; 0 otherwise.
    size: int = 0
    #: ``type`` for PTR, TYPEDEF, modifiers, FUNC, FUNC_PROTO (return), VAR and DECL_TAG; 0 otherwise.
    ref: int = 0
    int_encoding: int = 0
    int_bits: int = 0
    int_offset: int = 0
    array_elem: int = 0
    array_index: int = 0
    nelems: int = 0
    members: Tuple[Member, ...] = ()
    params: Tuple[Param, ...] = ()
    values: Tuple[EnumValue, ...] = ()
    linkage: int = 0
    secinfos: Tuple[SecInfo, ...] = ()
    component_idx: int = -1

    @property
    def kind_name(self) -> str:
        return KIND_NAMES[self.kind] if self.kind < NR_KINDS else f"KIND_{self.kind}"


@dataclass(frozen=True, slots=True)
class KindStats:
    #: Types per kind 0 to 22.
    counts: Tuple[int, ...]
    #: ``(kind, count)`` of the unknown kinds skipped through the layout section.
    unknown: Tuple[Tuple[int, int], ...] = ()
    #: Members that are bitfields (kflag-encoded or legacy INT bitfields).
    bitfields: int = 0
    #: Inline sites listed by LOCSEC records.
    locsec_sites: int = 0
    #: ``(tag, count)`` of TYPE_TAG records (``user``, ``rcu``, ``percpu``, ...).
    type_tags: Tuple[Tuple[str, int], ...] = ()
    decl_tags: int = 0

    def count(self, kind: int) -> int:
        return self.counts[kind] if 0 <= kind < len(self.counts) else 0

    @property
    def total(self) -> int:
        return sum(self.counts) + sum(count for _kind, count in self.unknown)


@dataclass(frozen=True, eq=False)
class Btf:
    """One parsed BTF blob; ``base`` is the blob a split blob extends."""

    header: Header
    first_id: int
    types: Tuple[BtfType, ...]
    base: Optional["Btf"]
    #: ``(info_sz, elem_sz, flags)`` per kind from the layout section (empty without one).
    layout: Tuple[Tuple[int, int, int], ...]
    stats: KindStats
    warnings: Tuple[str, ...]
    #: The string section (names of a split blob below ``str_start`` live in the base).
    strings: bytes = b""
    str_start: int = 0
    #: A distilled base (a module's ``.BTF.base``): its named structs, unions and enums carry a size, no members.
    distilled: bool = False

    @property
    def count(self) -> int:
        """Types of this blob (void, id 0, not counted)."""
        return len(self.types)

    @property
    def last_id(self) -> int:
        return self.first_id + len(self.types) - 1

    @property
    def split(self) -> bool:
        return self.base is not None

    def get(self, type_id: int) -> Optional[BtfType]:
        """The type with ``type_id`` (looked up in the base below :attr:`first_id`); ``None`` for void or unknown."""
        if not isinstance(type_id, int) or type_id <= 0:
            return None
        if type_id < self.first_id:
            return self.base.get(type_id) if self.base is not None else None
        index = type_id - self.first_id
        return self.types[index] if index < len(self.types) else None

    def all_types(self) -> Tuple[BtfType, ...]:
        """Every type of the base chain and this blob, in id order."""
        chain = []
        btf: Optional[Btf] = self
        for _depth in range(MAX_DEPTH):
            if btf is None:
                break
            chain.append(btf.types)
            btf = btf.base
        result: Tuple[BtfType, ...] = ()
        for types in reversed(chain):
            result += types
        return result
