"""Turn a parsed :class:`~.model.Btf` into an :class:`ImportPlan` that does not depend on Binary Ninja.

The plan names every type the way Binary Ninja will know it (one namespace for
C's struct, union, enum and typedef names), describes each type in a small
immutable IR, and lists the function prototypes and data variables to apply.
:func:`build_plan` never raises on bad input except :class:`~.errors.AnalysisCancelled`:
a broken type degrades (to ``void``, raw bytes, or a dropped member) with a
warning, and the rest of the blob is still planned.

The IR is a DAG (one IR object per BTF type, shared by every use), so every
walk over it is memoized by node identity, every resolution result is
memoized with its height, and the total work is bounded by a budget that is
proportional to the number of types.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Collection, Dict, FrozenSet, List, Optional, Set, Tuple, Union

from .btf import infer_pointer_size, legacy_bits
from .errors import AnalysisCancelled
from .model import (INT_BOOL, INT_CHAR, INT_SIGNED, KIND_ARRAY, KIND_CONST, KIND_DATASEC, KIND_ENUM, KIND_ENUM64,
                    KIND_FLOAT, KIND_FUNC, KIND_FUNC_PROTO, KIND_FWD, KIND_INT, KIND_NAMES, KIND_PTR, KIND_RESTRICT,
                    KIND_STRUCT, KIND_TYPE_TAG, KIND_TYPEDEF, KIND_UNION, KIND_VAR, KIND_VOLATILE, LINKAGE_EXTERN,
                    LINKAGE_GLOBAL, MAX_DEPTH, NR_KINDS, POLL_EVERY, Btf, BtfType, KindStats)

__all__ = [
    "IR", "Array", "Bool", "Bytes", "Char", "Definition", "EnumDef", "Float", "Func", "FuncDecl", "ImportPlan",
    "Inline", "Int", "MemberDef", "Named", "Ptr", "Qual", "RESERVED", "StructDef", "TypedefDef", "VarDecl", "Void",
    "build_plan", "describe", "sanitize",
]

ShouldCancel = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- IR


@dataclass(frozen=True, slots=True)
class Void:
    pass


@dataclass(frozen=True, slots=True)
class Int:
    size: int
    signed: bool


@dataclass(frozen=True, slots=True)
class Bool:
    size: int


@dataclass(frozen=True, slots=True)
class Char:
    """C's plain ``char``; ``signed`` is the BTF INT encoding's (unsigned on arm64 and since Linux 6.2)."""

    signed: bool = True


@dataclass(frozen=True, slots=True)
class Float:
    size: int


@dataclass(frozen=True, slots=True)
class Ptr:
    target: "IR"


@dataclass(frozen=True, slots=True)
class Array:
    elem: "IR"
    count: int


@dataclass(frozen=True, slots=True)
class Named:
    """A reference by name: ``cls`` is ``struct``, ``union``, ``enum`` or ``typedef``."""

    cls: str
    name: str
    size: int
    align: int


@dataclass(frozen=True, slots=True)
class Inline:
    """An anonymous struct, union or enum written where it is used."""

    definition: Union["StructDef", "EnumDef"]


@dataclass(frozen=True, slots=True)
class Func:
    ret: "IR"
    params: Tuple[Tuple[str, "IR"], ...]
    varargs: bool


@dataclass(frozen=True, slots=True)
class Qual:
    inner: "IR"
    const: bool
    volatile: bool


@dataclass(frozen=True, slots=True)
class Bytes:
    """Raw bytes standing in for a type that cannot be described (odd sizes, broken references)."""

    size: int


IR = Union[Void, Int, Bool, Char, Float, Ptr, Array, Named, Inline, Func, Qual, Bytes]


@dataclass(frozen=True, slots=True)
class MemberDef:
    name: str
    offset: int
    bit_position: int
    bit_width: int
    type: IR


@dataclass(frozen=True, slots=True)
class StructDef:
    name: Optional[str]
    union: bool
    size: int
    align: int
    packed: bool
    members: Tuple[MemberDef, ...]


@dataclass(frozen=True, slots=True)
class EnumDef:
    name: Optional[str]
    size: int
    signed: bool
    values: Tuple[Tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class TypedefDef:
    name: str
    target: IR


Definition = Union[StructDef, EnumDef, TypedefDef]


@dataclass(frozen=True, slots=True)
class FuncDecl:
    name: str
    ret: IR
    params: Tuple[Tuple[str, IR], ...]
    varargs: bool
    linkage: int
    btf_id: int


@dataclass(frozen=True, slots=True)
class VarDecl:
    name: str
    section: str
    #: Offset in ``section``; ``None`` when the DATASEC records no offsets (an eBPF object before loading).
    offset: Optional[int]
    size: int
    type: IR
    linkage: int


@dataclass(frozen=True)
class ImportPlan:
    #: ``(Binary Ninja name, definition)`` of every type to define.
    types: Tuple[Tuple[str, Definition], ...]
    prototypes: Tuple[FuncDecl, ...]
    #: Function names with differing prototypes (not applied).
    ambiguous: Tuple[str, ...]
    variables: Tuple[VarDecl, ...]
    #: ``(kind, BTF name, Binary Ninja name)`` of every name that had to change.
    renamed: Tuple[Tuple[str, str, str], ...]
    #: ``(what, name, reason)`` of everything left out.
    skipped: Tuple[Tuple[str, str, str], ...]
    ptr_size: int
    ptr_size_source: str
    stats: KindStats
    warnings: Tuple[str, ...]
    #: Defined types by class (``struct``, ``union``, ``enum``, ``typedef``).
    type_counts: Tuple[Tuple[str, int], ...] = ()
    #: ``(name, size)`` of every DATASEC whose variables are planned.
    datasecs: Tuple[Tuple[str, int], ...] = ()
    #: Prototypes of base (kernel) functions that a split blob's view imports by name.
    externs: Tuple[FuncDecl, ...] = ()
    #: Names of distilled-base types (a size, no members) that are referenced by name and not defined.
    named_only: Tuple[str, ...] = ()


# --------------------------------------------------------------------------- names

#: Names that are C keywords, Binary Ninja's built-in integer, float and character names, or ``bool``: a typedef
#: with one of them is not defined (it would shadow the builtin) and references to it resolve to its target.
RESERVED = frozenset((
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum", "extern",
    "float", "for", "goto", "if", "inline", "int", "long", "register", "restrict", "return", "short", "signed",
    "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "_Bool",
    "_Complex", "_Imaginary", "_Alignas", "_Alignof", "_Atomic", "_Generic", "_Noreturn", "_Static_assert",
    "_Thread_local", "bool", "true", "false",
    "int8_t", "int16_t", "int32_t", "int64_t", "int128_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t",
    "uint128_t", "float16", "float32", "float64", "float80", "float128", "long double", "wchar_t", "wchar16",
    "wchar32", "char16_t", "char32_t",
))
MAX_IDENT = 255
MAX_WARNINGS = 1000
_IDENT_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")
_FLOAT_SIZES = (2, 4, 8, 10, 12, 16)
_INT_SIZES = (1, 2, 4, 8, 16)
#: Array sizes at or above this are not real (``nelems * elem_size`` overflowed).
MAX_ARRAY_BYTES = 1 << 32
_MODIFIERS = (KIND_CONST, KIND_VOLATILE, KIND_RESTRICT, KIND_TYPE_TAG)
#: Every IR resolved at depth ``d`` nests at most ``HEIGHT_LIMIT - d`` levels (so no IR is deeper than this).
HEIGHT_LIMIT = MAX_DEPTH + 2
#: Resolution steps allowed per type, plus a floor, before the rest of the type graph degrades to void.  Real BTF
#: needs about one step per type; the budget only stops hostile graphs.
STEPS_PER_TYPE = 128
STEPS_FLOOR = 1 << 16
#: How deep a member's type key looks into function prototypes and anonymous types (same-named type comparison).
KEY_DEPTH = 3
#: IR nodes :func:`describe` spells out before it writes ``...``.
DESCRIBE_NODES = 64
#: Binary Ninja's names of 32-bit x86, whose i386 ABI aligns 8-byte scalars (``long long``, ``double``) to 4.
X86_32 = frozenset(("x86", "i386", "i486", "i586", "i686"))


def sanitize(name: str) -> str:
    """``name`` as an identifier: other characters become ``_``, no leading digit, at most 255 characters."""
    text = "".join(c if c in _IDENT_CHARS else "_" for c in name[:MAX_IDENT])
    if text and text[0].isdigit():
        text = "_" + text[:MAX_IDENT - 1]
    return text


def _natural(size: int, cap: int = 16) -> int:
    """The natural alignment of a scalar of ``size`` bytes (the largest power of two dividing it, at most ``cap``)."""
    if size <= 0:
        return 1
    align = size & -size
    return min(align, cap, 16)


def describe(ir: IR, depth: int = 0) -> str:
    """A short C-like spelling of ``ir`` for reports (at most :data:`DESCRIBE_NODES` nodes and 16 levels)."""
    return _describe(ir, depth, [DESCRIBE_NODES])


def _describe(ir: IR, depth: int, budget: List[int]) -> str:
    if depth > 16 or budget[0] <= 0:
        return "..."
    budget[0] -= 1
    if isinstance(ir, Void):
        return "void"
    if isinstance(ir, Int):
        return f"{'' if ir.signed else 'u'}int{8 * ir.size}_t"
    if isinstance(ir, Bool):
        return "bool"
    if isinstance(ir, Char):
        return "char" if ir.signed else "unsigned char"
    if isinstance(ir, Float):
        return {4: "float", 8: "double"}.get(ir.size, f"float{8 * ir.size}")
    if isinstance(ir, Ptr):
        return _describe(ir.target, depth + 1, budget) + "*"
    if isinstance(ir, Array):
        return f"{_describe(ir.elem, depth + 1, budget)}[{ir.count}]"
    if isinstance(ir, Named):
        return ir.name if ir.cls == "typedef" else f"{ir.cls} {ir.name}"
    if isinstance(ir, Inline):
        inner = ir.definition
        if isinstance(inner, EnumDef):
            return "enum {...}"
        return f"{'union' if inner.union else 'struct'} {{...}}"
    if isinstance(ir, Func):
        params = ", ".join(_describe(t, depth + 1, budget) for _n, t in ir.params[:8])
        if len(ir.params) > 8:
            params += ", ..."
        if ir.varargs:
            params = params + ", ..." if params else "..."
        return f"{_describe(ir.ret, depth + 1, budget)} (*)({params or 'void'})"
    if isinstance(ir, Qual):
        words = ("const " if ir.const else "") + ("volatile " if ir.volatile else "")
        return words + _describe(ir.inner, depth + 1, budget)
    if isinstance(ir, Bytes):
        return f"uint8_t[{ir.size}]"
    return "?"


def _children(node: IR) -> Tuple[IR, ...]:
    """The IR nodes directly inside ``node`` (none for a leaf)."""
    if isinstance(node, Ptr):
        return (node.target,)
    if isinstance(node, Array):
        return (node.elem,)
    if isinstance(node, Qual):
        return (node.inner,)
    if isinstance(node, Func):
        return (node.ret,) + tuple(t for _n, t in node.params)
    if isinstance(node, Inline) and isinstance(node.definition, StructDef):
        return tuple(m.type for m in node.definition.members)
    return ()


class _Warnings:
    def __init__(self) -> None:
        self.items: List[str] = []
        self.dropped = 0
        self.seen: Set[str] = set()

    def add(self, text: str) -> None:
        if text in self.seen:
            return
        self.seen.add(text)  # a repeat is counted once, listed or not
        if len(self.items) < MAX_WARNINGS:
            self.items.append(text)
        else:
            self.dropped += 1

    def result(self) -> Tuple[str, ...]:
        if self.dropped:
            return tuple(self.items) + (f"{self.dropped} more warnings are not listed",)
        return tuple(self.items)


# --------------------------------------------------------------------------- planner


class _Planner:
    def __init__(self, btf: Btf, ptr_size: int, should_cancel: ShouldCancel, own_from: int = 1,
                 scalar_cap: int = 16) -> None:
        self.btf = btf
        self.ptr = ptr_size
        #: Largest alignment of a scalar (4 for the i386 ABI, else 16).
        self.scalar_cap = scalar_cap
        #: The first type id whose problems are reported (a split blob's own types).
        self.own_from = own_from
        self.should_cancel = should_cancel
        self.work = 0
        self.warn = _Warnings()
        self.everything = btf.all_types()
        #: id -> (reference class, Binary Ninja name) of every type defined under a name.
        self.names: Dict[int, Tuple[str, str]] = {}
        #: Binary Ninja name -> (owning id, class) of the names in use.
        self.used: Dict[str, Tuple[int, str]] = {}
        #: Definitions in the order they were named: (id, Binary Ninja name, kind label).
        self.order: List[Tuple[int, str, str]] = []
        #: Typedef ids that resolve to their target (self-aliases, reserved names, unnamed).
        self.transparent: Set[int] = set()
        #: Typedef id -> the anonymous struct, union or enum id it names (and that is defined under its name).
        self.claims: Dict[int, int] = {}
        #: BTF struct/union/enum name -> first id defining it (for FWD and empty-enum resolution).
        self.by_tag: Dict[Tuple[str, str], int] = {}
        self.renamed: List[Tuple[str, str, str]] = []
        self.skipped: List[Tuple[str, str, str]] = []
        #: Named structs, unions and enums of a distilled base: a size, no members; referenced, never defined.
        self.shells: FrozenSet[int] = _shells(btf)
        self.size_memo: Dict[int, int] = {}
        self.sizing: Set[int] = set()
        #: struct id -> (alignment, packed, guessed: only distilled-base shells' upper bounds set the alignment).
        self.align_memo: Dict[int, Tuple[int, bool, bool]] = {}
        #: ``(class, name)`` of the shell structs and unions (filled once the names are known).
        self.shell_refs: Optional[FrozenSet[Tuple[str, str]]] = None
        #: ``(id(node), bound)`` -> (node, the node with its shell references' alignment lowered to ``bound``).
        self.placed_memo: Dict[Tuple[int, int], Tuple[IR, IR]] = {}
        self.target_memo: Dict[int, Tuple[int, int, bool]] = {}
        self.legacy_memo: Dict[int, Optional[Tuple[int, int]]] = {}
        #: type id -> (IR, height) of every resolved type.
        self.ir_memo: Dict[int, Tuple[IR, int]] = {}
        #: id(node) -> (node, height) of the composite IR nodes measured so far.
        self.heights: Dict[int, Tuple[IR, int]] = {}
        #: id(node) -> (node, canonical number) and the canonical numbers of structural keys (hash-consing).
        self.canon_ids: Dict[int, Tuple[IR, int]] = {}
        self.canon_table: Dict[tuple, int] = {}
        self.sig_memo: Dict[int, Tuple[int, tuple]] = {}
        #: ``(type id, depth)`` -> the number of its member key, and flat key -> number (hash-consing: a key holds
        #: its children's numbers, never their tuples, so hashing and comparing a key costs its own length only).
        self.key_memo: Dict[Tuple[int, int], int] = {}
        self.key_table: Dict[tuple, int] = {}
        #: enum type id -> the number of its enumerator list in ``key_table`` (hashed once per enum).
        self.values_memo: Dict[int, int] = {}
        self.expanding: Set[int] = set()
        self.steps = 0
        self.budget = STEPS_PER_TYPE * len(self.everything) + STEPS_FLOOR
        self.exhausted = False

    # -- housekeeping
    def tick(self) -> None:
        self.work += 1
        if self.work % POLL_EVERY == 0 and self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("cancelled while planning the import")

    def guarded(self, what: str, action: Callable[[], None]) -> None:
        try:
            action()
        except AnalysisCancelled:
            raise
        except Exception as exc:  # one bad type must never lose the rest of the import (RecursionError included)
            self.warn.add(f"internal error while planning {what}: {type(exc).__name__}: {exc}")

    # -- naming
    def unique(self, base: str, type_id: int, cls: str, label: str, btf_name: str) -> Optional[str]:
        owner = self.used.get(base)
        same_kind = owner is not None and owner[1] == cls and label != "typedef"
        firsts = (base, f"{base}__btf{type_id}") if same_kind else (base, f"{base}__{label}", f"{base}__btf{type_id}")
        for candidate in firsts:
            if candidate not in self.used and candidate not in RESERVED:
                if candidate != base:
                    self.renamed.append((label, btf_name, candidate))
                return candidate
        for extra in range(1, 65):
            candidate = f"{base}__btf{type_id}_{extra}"
            if candidate not in self.used:
                self.renamed.append((label, btf_name, candidate))
                return candidate
        return None

    def skip(self, type_id: int, what: str, name: str, reason: str) -> None:
        if type_id >= self.own_from:
            self.skipped.append((what, name, reason))

    def intern(self, key: tuple) -> int:
        """The number of the flat ``key`` in :attr:`key_table` (equal keys share one number)."""
        return self.key_table.setdefault(key, len(self.key_table))

    def values_key(self, t: BtfType) -> int:
        """The number of an enum's enumerator list (hashed once per enum type)."""
        hit = self.values_memo.get(t.id)
        if hit is None:
            hit = self.values_memo[t.id] = self.intern(("values", t.values))
        return hit

    def member_key(self, type_id: int, depth: int = 0) -> int:
        """What a member's type is, by BTF names (named types stop the walk), for comparing same-named types.

        Function prototypes and anonymous types are looked into down to
        :data:`KEY_DEPTH` levels; each ``(type id, depth)`` is computed once.
        The result is a number from :attr:`key_table`: equal for equal keys,
        different otherwise, and a key refers to its children by their numbers,
        so a key's size never grows with the nesting below it.
        """
        memo_key = (type_id, depth)
        hit = self.key_memo.get(memo_key)
        if hit is not None:
            return hit
        self.tick()
        chain: List[tuple] = []
        current = type_id
        for step in range(MAX_DEPTH + 1):
            if current == 0:
                chain.append(("void",))
                break
            t = self.btf.get(current)
            if t is None:
                chain.append(("missing",))
                break
            kind = t.kind
            if kind == KIND_PTR or kind in _MODIFIERS or (kind == KIND_TYPEDEF and not t.name):
                chain.append((kind,))
                current = t.ref
                continue
            if kind == KIND_ARRAY:
                chain.append((kind, t.nelems))
                current = t.array_elem
                continue
            if step:  # the type the chain ends at has its own key: built once, however many chains reach it
                chain.append(("at", self.member_key(current, depth)))
            elif kind == KIND_INT:
                chain.append((kind, t.name, t.size, t.int_encoding, t.int_offset, t.int_bits))
            elif kind == KIND_FLOAT:
                chain.append((kind, t.name, t.size))
            elif t.name and kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FWD, KIND_TYPEDEF):
                chain.append((kind, t.name))
            elif depth >= KEY_DEPTH:
                chain.append((kind, t.size, t.vlen))
            elif kind == KIND_FUNC_PROTO:
                params = []
                for p in t.params:
                    self.tick()
                    params.append(self.member_key(p.type_id, depth + 1))
                chain.append((kind, self.member_key(t.ref, depth + 1), tuple(params)))
            elif kind in (KIND_STRUCT, KIND_UNION):
                members = []
                for m in t.members:
                    self.tick()
                    members.append((m.name, m.bit_offset, m.bitfield_size, self.member_key(m.type_id, depth + 1)))
                chain.append((kind, t.size, tuple(members)))
            elif kind in (KIND_ENUM, KIND_ENUM64):
                chain.append((kind, t.size, self.values_key(t)))
            else:
                chain.append((kind,))
            break
        else:
            chain.append(("deep",))
        result = self.intern(("key",) + tuple(chain))
        self.key_memo[memo_key] = result
        return result

    def signature(self, t: BtfType) -> Tuple[int, tuple]:
        """``(hash, signature)`` of a named type, computed once per type id (a flat tuple: names, offsets, numbers)."""
        hit = self.sig_memo.get(t.id)
        if hit is not None:
            return hit
        if t.kind in (KIND_STRUCT, KIND_UNION):
            members = []
            for m in t.members:
                self.tick()
                members.append((m.name, m.bit_offset, m.bitfield_size, self.member_key(m.type_id)))
            sig: tuple = (t.kind, t.size, t.kflag, t.vlen, tuple(members))
        elif t.kind in (KIND_ENUM, KIND_ENUM64):
            sig = ("enum", t.size, t.vlen, t.values)
        else:
            sig = (t.kind, t.ref)
        result = (hash(sig), sig)
        self.sig_memo[t.id] = result
        return result

    def same(self, first: BtfType, other: BtfType) -> bool:
        """Whether two same-named types are the same type twice (dedup leftovers): one definition serves both."""
        if (first.kind, first.size, first.kflag, first.vlen) != (other.kind, other.size, other.kflag, other.vlen) \
                and not (first.kind in (KIND_ENUM, KIND_ENUM64) and other.kind in (KIND_ENUM, KIND_ENUM64)):
            return False
        mine, theirs = self.signature(first), self.signature(other)
        return mine[0] == theirs[0] and mine[1] == theirs[1]

    def register(self, type_id: int, cls: str, btf_name: str, label: str, sig_type: BtfType) -> None:
        base = sanitize(btf_name) or f"anon__btf{type_id}"
        owner = self.used.get(base)
        if owner is not None and owner[1] == cls:
            first = self.btf.get(owner[0])
            if first is not None and self.same(first, sig_type):
                self.names[type_id] = (cls, base)  # the same type twice (dedup leftovers): one definition
                return
        name = self.unique(base, type_id, cls, label, btf_name)
        if name is None:
            self.skip(type_id, label, btf_name, "no free name")
            return
        self.names[type_id] = (cls, name)
        self.used[name] = (type_id, cls)
        self.order.append((type_id, name, label))

    def name_types(self) -> None:
        types = self.everything
        claimed_ids: Set[int] = set()
        for t in types:  # typedef struct {...} name: the anonymous type is defined under the typedef's name
            self.tick()
            if t.kind == KIND_TYPEDEF and sanitize(t.name) and sanitize(t.name) not in RESERVED:
                target = self.btf.get(t.ref)
                if target is not None and target.kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64) and \
                        not target.name and target.id not in claimed_ids:
                    self.claims[t.id] = target.id
                    claimed_ids.add(target.id)
        for t in types:
            self.tick()
            if t.kind in (KIND_STRUCT, KIND_UNION) and t.name:
                cls = "union" if t.kind == KIND_UNION else "struct"
                self.by_tag.setdefault((cls, t.name), t.id)
                self.register(t.id, cls, t.name, cls, t)
        full_enums = {t.name for t in types if t.kind in (KIND_ENUM, KIND_ENUM64) and t.name and t.vlen}
        for t in types:
            self.tick()
            if t.kind in (KIND_ENUM, KIND_ENUM64) and t.name:
                if not t.vlen and t.name in full_enums:
                    continue  # a forward declaration of an enum defined elsewhere: resolved by name
                self.by_tag.setdefault(("enum", t.name), t.id)
                self.register(t.id, "enum", t.name, "enum", t)
        for t in types:
            self.tick()
            if t.kind != KIND_TYPEDEF:
                continue
            ident = sanitize(t.name)
            target = self.btf.get(t.ref)
            if not ident or ident in RESERVED:
                self.transparent.add(t.id)
                if ident in RESERVED:
                    self.skip(t.id, "typedef", t.name, "reserved name, references use its target")
                continue
            if target is not None and target.kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FWD) \
                    and target.name == t.name:
                self.transparent.add(t.id)  # typedef struct foo foo
                continue
            claimed = self.claims.get(t.id)
            if claimed is not None:
                anon = self.btf.get(claimed)
                cls = "enum" if anon.kind in (KIND_ENUM, KIND_ENUM64) else \
                    ("union" if anon.kind == KIND_UNION else "struct")
                self.register(claimed, cls, t.name, "typedef", anon)
                if claimed in self.names:
                    self.names[t.id] = self.names[claimed]
                continue
            self.register(t.id, "typedef", t.name, "typedef", t)
        for t in types:
            self.tick()
            if t.kind in (KIND_ENUM, KIND_ENUM64) and not t.name and t.id not in self.names:
                first = sanitize(t.values[0].name) if t.values else ""
                self.register(t.id, "enum", f"anon_enum_{first}" if first else f"anon_enum__btf{t.id}", "enum", t)

    # -- sizes and alignment
    def size_of(self, type_id: int, depth: int = 0) -> Optional[int]:
        """Bytes of ``type_id``; ``None`` when invalid (a loop, a missing type, an overflowing array)."""
        if type_id == 0:
            return 0
        if type_id in self.size_memo:
            return self.size_memo[type_id]
        t = self.btf.get(type_id)
        if t is None or depth > MAX_DEPTH or type_id in self.sizing:
            return None
        self.sizing.add(type_id)
        try:
            result = self._size(t, depth)
        finally:
            self.sizing.discard(type_id)
        if result is not None:
            self.size_memo[type_id] = result
        return result

    def _size(self, t: BtfType, depth: int) -> Optional[int]:
        if t.kind in (KIND_INT, KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64, KIND_FLOAT):
            return t.size
        if t.kind == KIND_PTR:
            return self.ptr
        if t.kind == KIND_ARRAY:
            elem = self.size_of(t.array_elem, depth + 1)
            if elem is None or elem * t.nelems >= MAX_ARRAY_BYTES:
                return None
            return elem * t.nelems
        if t.kind == KIND_TYPEDEF or t.kind in _MODIFIERS:
            return self.size_of(t.ref, depth + 1)
        if t.kind in (KIND_FWD, KIND_FUNC_PROTO):
            return 0
        return None

    def scalar_align(self, size: int) -> int:
        return _natural(size, self.scalar_cap)

    def shell_align(self, t: BtfType) -> int:
        """A distilled-base struct's alignment is not recorded: at most its size's natural one and a pointer's.

        This is an upper bound: where the shell is held by value, the member's
        offset and the containing struct's size can only lower it (see
        :meth:`_layout_now`).
        """
        return max(1, min(self.scalar_align(t.size), self.ptr))

    def align_target(self, type_id: int) -> Tuple[int, int, bool]:
        """``(alignment, 0, guessed)`` of a scalar-like type; ``(0, struct id, False)`` where a struct's layout decides.

        ``guessed`` marks a distilled-base shell's alignment, an upper bound.
        Typedefs, modifiers and arrays are followed (a chain longer than
        :data:`~.model.MAX_DEPTH` is corrupt and counts as byte-aligned).  The
        result depends only on ``type_id``, so it is memoized.
        """
        hit = self.target_memo.get(type_id)
        if hit is not None:
            return hit
        result = (1, 0, False)
        current = type_id
        for _step in range(MAX_DEPTH + 1):
            t = self.btf.get(current)
            if t is None:
                break
            kind = t.kind
            if kind in (KIND_INT, KIND_FLOAT, KIND_ENUM, KIND_ENUM64):
                result = (self.scalar_align(t.size), 0, False)
                break
            if kind == KIND_PTR:
                result = (self.ptr, 0, False)
                break
            if kind in (KIND_STRUCT, KIND_UNION):
                result = (self.shell_align(t), 0, True) if t.id in self.shells else (0, t.id, False)
                break
            if kind == KIND_ARRAY:
                current = t.array_elem
            elif kind == KIND_TYPEDEF or kind in _MODIFIERS:
                current = t.ref
            else:
                break
        self.target_memo[type_id] = result
        return result

    def align_of(self, type_id: int) -> int:
        align, inner, _guessed = self.align_target(type_id)
        if not inner:
            return align
        biggest, packed = self.layout(self.btf.get(inner))
        return 1 if packed else biggest

    def placement(self, t: BtfType, index: int) -> Tuple[int, int]:
        """``(bit offset, bitfield width)`` of member ``index`` (width 0: not a bitfield)."""
        member = t.members[index]
        if t.kflag:
            return member.bit_offset, member.bitfield_size
        bits = legacy_bits(self.btf, member.type_id, self.legacy_memo)
        return (member.bit_offset + bits[0], bits[1]) if bits is not None else (member.bit_offset, 0)

    def layout(self, t: BtfType) -> Tuple[int, bool]:
        """``(natural alignment, packed)``: packed unless every member and the size sit at natural alignment.

        Computed bottom-up with an explicit stack (no recursion, no depth cap),
        so the answer depends only on the type; a struct that contains itself by
        value (corrupt input) counts as byte-aligned where it recurs.
        """
        if t.id in self.align_memo:
            return self.align_memo[t.id][:2]
        stack: List[List] = [[t, 0]]
        active = {t.id}
        while stack:
            frame = stack[-1]
            top, index = frame
            pushed = False
            while index < len(top.members):
                self.tick()
                _align, inner, _guessed = self.align_target(top.members[index].type_id)
                index += 1
                if inner and inner not in self.align_memo and inner not in active:
                    frame[1] = index
                    stack.append([self.btf.get(inner), 0])
                    active.add(inner)
                    pushed = True
                    break
            if pushed:
                continue
            self.align_memo[top.id] = self._layout_now(top)
            stack.pop()
            active.discard(top.id)
        return self.align_memo[t.id][:2]

    def _layout_now(self, t: BtfType) -> Tuple[int, bool, bool]:
        """``(alignment, packed, guessed)``; ``guessed``: only distilled-base shells' guesses set the alignment.

        A guessed alignment is an upper bound, so the evidence of where the
        member sits lowers it: its byte offset and this struct's size are
        multiples of its real alignment (a shell alone never makes a struct
        packed).
        """
        biggest = 1
        guessed_biggest = 0
        size_bit = t.size & -t.size
        aligned = True
        for index, member in enumerate(t.members):
            self.tick()
            bit_offset, width = self.placement(t, index)
            align, inner, guessed = self.align_target(member.type_id)
            if inner:
                found = self.align_memo.get(inner)
                if found is None or found[1]:
                    align, guessed = 1, False
                else:
                    align, guessed = found[0], found[2]
            if guessed:
                offset = bit_offset // 8
                if offset:
                    align = min(align, offset & -offset)
                if size_bit:
                    align = min(align, size_bit)
                guessed_biggest = max(guessed_biggest, align)
            else:
                biggest = max(biggest, align)
            if not width and (bit_offset % 8 or (bit_offset // 8) % align):
                aligned = False
        if t.size % biggest:
            aligned = False
        if guessed_biggest > biggest:
            return guessed_biggest, not aligned, True
        return biggest, not aligned, False

    def placed(self, ir: IR, offset: int, size: int) -> IR:
        """``ir`` as the type of a member at byte ``offset`` of a ``size``-byte struct.

        A distilled-base shell's alignment is a guess (an upper bound), so a
        reference to one held here by value (directly, as array elements or
        under a qualifier) carries it lowered as :meth:`_layout_now` lowers
        it: to the lowest set bit of the offset and of the size.  Each
        ``(node, bound)`` is worked out once, and an IR without such a
        reference comes back as it is.
        """
        bound = min(offset & -offset if offset else 1 << 30, size & -size if size else 1 << 30)
        if self.shell_refs is None:
            self.shell_refs = frozenset(self.names[i] for i in self.shells
                                        if i in self.names and self.names[i][0] in ("struct", "union"))
        if not self.shell_refs:
            return ir
        return self._lowered(ir, bound)

    def _lowered(self, ir: IR, bound: int) -> IR:
        key = (id(ir), bound)
        hit = self.placed_memo.get(key)
        if hit is not None and hit[0] is ir:
            return hit[1]
        result = ir
        if isinstance(ir, Named):
            if ir.align > bound and (ir.cls, ir.name) in self.shell_refs:
                result = Named(ir.cls, ir.name, ir.size, bound)
        elif isinstance(ir, Array):
            elem = self._lowered(ir.elem, bound)
            result = ir if elem is ir.elem else Array(elem, ir.count)
        elif isinstance(ir, Qual):
            inner = self._lowered(ir.inner, bound)
            result = ir if inner is ir.inner else Qual(inner, ir.const, ir.volatile)
        self.placed_memo[key] = (ir, result)
        return result

    # -- IR bookkeeping
    def height(self, root: IR) -> int:
        """Nesting levels of ``root`` (a leaf is 1), measured once per IR node."""
        if not _children(root):
            return 1
        known = self.heights
        stack = [root]
        while stack:
            node = stack[-1]
            hit = known.get(id(node))
            if hit is not None and hit[0] is node:
                stack.pop()
                continue
            kids = _children(node)
            pending = [k for k in kids if _children(k) and not self._measured(k)]
            if pending:
                stack.extend(pending)
                continue
            known[id(node)] = (node, 1 + max(self._measured(k) or 1 for k in kids))
            stack.pop()
        return known[id(root)][1]

    def _measured(self, node: IR) -> int:
        hit = self.heights.get(id(node))
        return hit[1] if hit is not None and hit[0] is node else 0

    def canon(self, root: IR) -> int:
        """A number equal for structurally equal IR and different otherwise (hash-consing, linear in the DAG)."""
        memo = self.canon_ids
        stack = [root]
        while stack:
            node = stack[-1]
            hit = memo.get(id(node))
            if hit is not None and hit[0] is node:
                stack.pop()
                continue
            pending = [k for k in _children(node) if not (id(k) in memo and memo[id(k)][0] is k)]
            if pending:
                stack.extend(pending)
                continue
            key = self._canon_key(node)
            memo[id(node)] = (node, self.canon_table.setdefault(key, len(self.canon_table)))
            stack.pop()
        return memo[id(root)][1]

    def _canon_key(self, node: IR) -> tuple:
        def number(child: IR) -> int:
            return self.canon_ids[id(child)][1]

        if isinstance(node, Ptr):
            return ("p", number(node.target))
        if isinstance(node, Array):
            return ("a", number(node.elem), node.count)
        if isinstance(node, Qual):
            return ("q", number(node.inner), node.const, node.volatile)
        if isinstance(node, Func):
            return ("f", number(node.ret), tuple((n, number(t)) for n, t in node.params), node.varargs)
        if isinstance(node, Inline):
            d = node.definition
            if isinstance(d, EnumDef):
                return ("e", d.name, d.size, d.signed, d.values)
            return ("s", d.name, d.union, d.size, d.align, d.packed,
                    tuple((m.name, m.offset, m.bit_position, m.bit_width, number(m.type)) for m in d.members))
        return ("leaf", node)  # Void, Int, Bool, Char (with its sign), Float, Named, Bytes: flat values, cheap to hash

    def references(self, root: IR, seen: Dict[int, IR], found: Set[str]) -> None:
        """Add the name of every Named reference inside ``root`` to ``found``; ``seen`` spans every call."""
        stack = [root]
        while stack:
            node = stack.pop()
            if isinstance(node, Named):
                found.add(node.name)
                continue
            kids = _children(node)
            if not kids or id(node) in seen:
                continue
            seen[id(node)] = node
            self.tick()
            stack.extend(kids)

    # -- resolution
    def named(self, type_id: int, depth: int) -> Named:
        cls, name = self.names[type_id]
        return Named(cls, name, self.size_of(type_id, depth) or 0, self.align_of(type_id))

    def resolve(self, type_id: int, depth: int = 0) -> IR:
        """The IR of ``type_id`` used at ``depth``, memoized with its height.

        A memoized result is reused only where it fits under
        :data:`HEIGHT_LIMIT`; past that, and past the step budget, ``void``
        stands in with a warning.  Every result (degraded ones included) is
        memoized, so no type is expanded more than once per level of one path.
        """
        if type_id == 0:
            return Void()
        hit = self.ir_memo.get(type_id)
        if hit is not None:
            if depth + hit[1] <= HEIGHT_LIMIT:
                return hit[0]
            self.warn.add(f"type {type_id}: the type chain is deeper than {MAX_DEPTH}; void is used")
            return Void()
        self.tick()
        if depth > MAX_DEPTH:
            self.warn.add(f"type {type_id}: the type chain is deeper than {MAX_DEPTH}; void is used")
            return Void()
        if self.steps >= self.budget:
            if not self.exhausted:
                self.exhausted = True
                self.warn.add(f"planning stopped expanding types after {self.steps} steps (the type graph is too "
                              "large or corrupt); the types not reached yet are void")
            return Void()
        self.steps += 1
        result = self._resolve(type_id, depth)
        self.ir_memo[type_id] = (result, self.height(result))
        return result

    def _resolve(self, type_id: int, depth: int) -> IR:
        t = self.btf.get(type_id)
        if t is None:
            self.warn.add(f"type id {type_id} does not exist; void is used")
            return Void()
        kind = t.kind
        if kind == KIND_INT:
            return self.int_ir(t)
        if kind == KIND_PTR:
            return Ptr(self.resolve(t.ref, depth + 1))
        if kind == KIND_ARRAY:
            if self.size_of(type_id, depth) is None:
                self.warn.add(f"array type {type_id} has no valid size; raw bytes are used")
                return Bytes(0)
            return Array(self.resolve(t.array_elem, depth + 1), t.nelems)
        if kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64):
            if type_id in self.names:
                return self.named(type_id, depth)
            if kind in (KIND_ENUM, KIND_ENUM64):
                if t.name:  # an empty enum forward-declaring one defined elsewhere
                    first = self.by_tag.get(("enum", t.name))
                    if first is not None and first in self.names:
                        return self.named(first, depth)
                return Inline(self.enum_def(t, None))
            if type_id in self.expanding:
                self.warn.add(f"anonymous {KIND_NAMES[kind].lower()} {type_id} contains itself; raw bytes are used")
                return Bytes(t.size)
            self.expanding.add(type_id)
            try:
                return Inline(self.struct_def(t, None, depth + 1))
            finally:
                self.expanding.discard(type_id)
        if kind == KIND_FWD:
            cls = "union" if t.kflag else "struct"
            first = self.by_tag.get((cls, t.name))
            if first is not None and first in self.names:
                return self.named(first, depth)
            ident = sanitize(t.name) or f"anon__btf{type_id}"
            owner = self.used.get(ident)
            if owner is not None and owner[1] != cls:
                ident = f"{ident}__{cls}"
            return Named(cls, ident, 0, 1)
        if kind == KIND_TYPEDEF:
            if type_id in self.names:
                return self.named(type_id, depth)
            return self.resolve(t.ref, depth + 1)
        if kind in _MODIFIERS:
            return self.qualified(t, depth)
        if kind == KIND_FUNC_PROTO:
            func = self.func_ir(t, depth)
            if func is None:
                return Void()
            return func
        if kind == KIND_FLOAT:
            if t.size in _FLOAT_SIZES:
                return Float(t.size)
            self.warn.add(f"float type {type_id} has size {t.size}; raw bytes are used")
            return Bytes(t.size)
        label = KIND_NAMES[kind] if kind < NR_KINDS else f"kind {kind}"
        self.warn.add(f"type {type_id} ({label}) is not a data type; void is used")
        return Void()

    def int_ir(self, t: BtfType) -> IR:
        if t.size not in _INT_SIZES:
            self.warn.add(f"integer type {t.id} has size {t.size}; raw bytes are used")
            return Bytes(t.size)
        if t.int_encoding & INT_BOOL or t.name == "_Bool":
            return Bool(t.size)
        if t.size == 1 and (t.name == "char" or (t.int_encoding & INT_CHAR and
                                                 t.name not in ("signed char", "unsigned char"))):
            return Char(bool(t.int_encoding & INT_SIGNED))
        return Int(t.size, bool(t.int_encoding & INT_SIGNED))

    def qualified(self, t: BtfType, depth: int) -> IR:
        const = volatile = False
        current = t
        steps = 0
        while current is not None and current.kind in _MODIFIERS:
            if steps > MAX_DEPTH:
                self.warn.add(f"type {t.id}: the modifier chain is longer than {MAX_DEPTH}; void is used")
                return Void()
            const = const or current.kind == KIND_CONST
            volatile = volatile or current.kind == KIND_VOLATILE
            steps += 1
            if current.ref == 0:
                current = None
                break
            nxt = self.btf.get(current.ref)
            if nxt is None:
                self.warn.add(f"type id {current.ref} does not exist; void is used")
                current = None
                break
            current = nxt
        inner = Void() if current is None else self.resolve(current.id, depth + steps)
        if isinstance(inner, Qual):
            const, volatile = const or inner.const, volatile or inner.volatile
            inner = inner.inner
        return Qual(inner, const, volatile) if const or volatile else inner

    def func_ir(self, proto: BtfType, depth: int) -> Optional[Func]:
        params = []
        varargs = False
        for index, param in enumerate(proto.params):
            self.tick()
            if param.type_id == 0:
                if index == len(proto.params) - 1:
                    varargs = True
                    break
                self.warn.add(f"function prototype {proto.id} has a void parameter before the last one")
                return None
            params.append((sanitize(param.name), self.resolve(param.type_id, depth + 1)))
        return Func(self.resolve(proto.ref, depth + 1), tuple(params), varargs)

    # -- definitions
    def struct_def(self, t: BtfType, name: Optional[str], depth: int) -> StructDef:
        members = []
        kind = "union" if t.kind == KIND_UNION else "struct"
        label = f"{kind} {name or t.name or t.id}"
        for index, member in enumerate(t.members):
            self.tick()
            bit_offset, width = self.placement(t, index)
            ir = self.resolve(member.type_id, depth + 1)
            storage = self.size_of(member.type_id, depth + 1)
            if storage is None:
                self.warn.add(f"{label}: member {member.name or index} has no valid size; raw bytes are used")
                ir, storage = Bytes(0), 0
            if width:
                if width > storage * 8:
                    self.warn.add(f"{label}: bitfield {member.name or index} is wider ({width} bits) than its "
                                  f"{storage}-byte type; dropped")
                    continue
                if bit_offset + width > t.size * 8:
                    self.warn.add(f"{label}: bitfield {member.name or index} lies outside the {t.size} bytes; dropped")
                    continue
            else:
                if bit_offset % 8:
                    self.warn.add(f"{label}: member {member.name or index} is not byte-aligned; dropped")
                    continue
                if bit_offset // 8 + storage > t.size:
                    self.warn.add(f"{label}: member {member.name or index} lies outside the {t.size} bytes; dropped")
                    continue
                ir = self.placed(ir, bit_offset // 8, t.size)
            members.append(MemberDef(sanitize(member.name), bit_offset // 8, bit_offset % 8, width, ir))
        align, packed = self.layout(t)
        return StructDef(name, t.kind == KIND_UNION, t.size, 1 if packed else align, packed, tuple(members))

    def enum_def(self, t: BtfType, name: Optional[str]) -> EnumDef:
        size = t.size
        if size not in (1, 2, 4, 8):
            self.warn.add(f"enum {name or t.id} has size {size}; 4 is used")
            size = 4
        values = tuple((sanitize(v.name) or f"value_{index}", v.value) for index, v in enumerate(t.values))
        return EnumDef(name, size, t.kflag, values)

    def definition(self, type_id: int, name: str) -> Optional[Definition]:
        t = self.btf.get(type_id)
        if t is None:
            return None
        if t.kind in (KIND_STRUCT, KIND_UNION):
            return self.struct_def(t, name, 0)
        if t.kind in (KIND_ENUM, KIND_ENUM64):
            return self.enum_def(t, name)
        return TypedefDef(name, self.resolve(t.ref, 1))


def _shells(btf: Btf) -> FrozenSet[int]:
    """Ids of the named, member-less structs, unions and enums of every distilled base below ``btf``."""
    found: Set[int] = set()
    blob = btf.base
    for _depth in range(MAX_DEPTH):
        if blob is None:
            break
        if blob.distilled:
            found.update(t.id for t in blob.types
                         if t.kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM, KIND_ENUM64) and t.name and not t.vlen)
        blob = blob.base
    return frozenset(found)


def _definition_irs(definition: Definition) -> List[IR]:
    if isinstance(definition, StructDef):
        return [m.type for m in definition.members]
    if isinstance(definition, TypedefDef):
        return [definition.target]
    return []


#: States of :func:`_break_typedef_loops`' walk (any other state is a distance): on the path being walked, part
#: of a loop, and leading into a loop without being part of it.
_WALKING = -1
_LOOP = -2
_INTO_LOOP = -3


def _break_typedef_loops(defs: List[Tuple[str, Definition]], warn: _Warnings,
                         tick: Callable[[], None] = lambda: None) -> List[Tuple[str, Definition]]:
    """Typedefs that end up naming themselves (``typedef A B; typedef B A;``) are retargeted to void.

    So is every typedef more than :data:`~.model.MAX_DEPTH` typedefs away
    from the end of its chain (corrupt input), with its own warning; a typedef
    that only leads into a loop keeps its target (the loop's typedefs become
    void).  Each typedef is walked once, its state remembered, and ``tick`` is
    called once per typedef walked.
    """
    targets: Dict[str, str] = {}
    for name, d in defs:
        target = d.target if isinstance(d, TypedefDef) else None
        while isinstance(target, Qual):  # ``typedef const B A`` still names B
            target = target.inner
        if isinstance(target, Named) and target.cls == "typedef":
            targets[name] = target.name
    state: Dict[str, int] = {}  # name -> a state above, or how many typedefs follow it in its chain
    for start in targets:
        if start in state:
            continue
        path: List[str] = []
        current = start
        while current in targets and current not in state:
            tick()
            state[current] = _WALKING
            path.append(current)
            current = targets[current]
        after = state.get(current, 0)  # 0: the chain ends at a type that is not a typedef reference
        if after == _WALKING:  # the walk came back onto its own path: the rest of the path is a loop
            cycle = path.index(current)
            for name in path[cycle:]:
                state[name] = _LOOP
            path = path[:cycle]
            after = _LOOP
        for name in reversed(path):
            after = _INTO_LOOP if after in (_LOOP, _INTO_LOOP) else after + 1
            state[name] = after
    result = []
    for name, definition in defs:
        found = state.get(name, 0)
        if found == _LOOP:
            warn.add(f"typedef {name} refers to itself; void is used")
            definition = TypedefDef(name, Void())
        elif found > MAX_DEPTH:
            warn.add(f"typedef {name}: the chain of typedefs is longer than {MAX_DEPTH}; void is used")
            definition = TypedefDef(name, Void())
        result.append((name, definition))
    return result


def _choose(groups: Dict[str, List[Tuple[tuple, FuncDecl]]], ambiguous: List[str]) -> List[FuncDecl]:
    chosen = []
    for name, entries in groups.items():
        if len({key for key, _decl in entries}) > 1:
            ambiguous.append(name)
        else:
            chosen.append(entries[0][1])
    return chosen


def build_plan(btf: Btf, *, ptr_size_hint: Optional[int] = None, split_only: bool = False,
               should_cancel: ShouldCancel = None, extern_names: Optional[Collection[str]] = None,
               arch_hint: str = "") -> ImportPlan:
    """Plan the import of ``btf``.  ``split_only`` keeps a split blob's own types plus the base types they use.

    ``extern_names`` (split blobs only) are the view's imported function names:
    the base's global FUNC prototypes with those names are planned as
    :attr:`ImportPlan.externs`.  ``arch_hint`` is the view's architecture name;
    32-bit x86 aligns 8-byte scalars to 4 as the i386 ABI does.
    """
    inferred = infer_pointer_size(btf)
    warn_ptr = None
    if inferred is not None:
        ptr_size, source = inferred, "BTF long int"
        if ptr_size_hint in (2, 4, 8) and ptr_size_hint != inferred:
            warn_ptr = (f"the view's pointer size is {ptr_size_hint} bytes but the BTF's long int has {inferred}; "
                        f"{inferred} is used")
    elif ptr_size_hint in (2, 4, 8):
        ptr_size, source = int(ptr_size_hint), "view"
    else:
        ptr_size, source = 8, "default"
    own_from = btf.first_id if split_only else 1
    scalar_cap = 4 if ptr_size == 4 and str(arch_hint).lower() in X86_32 else 16
    planner = _Planner(btf, ptr_size, should_cancel, own_from, scalar_cap)
    if warn_ptr:
        planner.warn.add(warn_ptr)
    planner.guarded("the type names", planner.name_types)

    defs: List[Tuple[int, str, Definition]] = []
    for type_id, name, _label in planner.order:
        if type_id in planner.shells:
            continue  # a distilled-base type has no members to define: it is only referenced

        def make(type_id=type_id, name=name) -> None:
            found = planner.definition(type_id, name)
            if found is not None:
                defs.append((type_id, name, found))
        planner.guarded(f"type {type_id} ({name})", make)

    wanted_externs = frozenset(extern_names or ()) if split_only else frozenset()
    groups: Dict[str, List[Tuple[tuple, FuncDecl]]] = {}
    extern_groups: Dict[str, List[Tuple[tuple, FuncDecl]]] = {}
    for t in planner.everything:
        if t.kind != KIND_FUNC:
            continue
        if t.id < own_from:
            if t.name not in wanted_externs or t.linkage != LINKAGE_GLOBAL:
                continue
            target = extern_groups
        else:
            target = groups

        def plan_func(t=t, target=target) -> None:
            planner.tick()
            if not t.name:
                planner.skip(t.id, "prototype", f"#{t.id}", "unnamed FUNC")
                return
            if sanitize(t.name) != t.name:
                planner.skip(t.id, "prototype", t.name, "not a C identifier (a compiler clone or a corrupt name)")
                return
            proto = btf.get(t.ref)
            if proto is None or proto.kind != KIND_FUNC_PROTO:
                planner.skip(t.id, "prototype", t.name, "does not point to a FUNC_PROTO")
                return
            func = planner.func_ir(proto, 0)
            if func is None:
                planner.skip(t.id, "prototype", t.name, "invalid parameter list")
                return
            key = (planner.canon(func.ret), tuple(planner.canon(ir) for _n, ir in func.params), func.varargs)
            target.setdefault(t.name, []).append((key, FuncDecl(t.name, func.ret, func.params, func.varargs,
                                                                t.linkage, t.id)))
        planner.guarded(f"function {t.id}", plan_func)
    ambiguous: List[str] = []
    prototypes = _choose(groups, ambiguous)
    externs = _choose(extern_groups, ambiguous)

    variables: List[VarDecl] = []
    datasecs: List[Tuple[str, int]] = []
    for t in planner.everything:
        if t.kind != KIND_DATASEC or t.id < own_from:
            continue

        def plan_section(t=t) -> None:
            datasecs.append((t.name, t.size))
            for info in t.secinfos:
                planner.tick()
                var = btf.get(info.type_id)
                if var is None or var.kind != KIND_VAR:
                    what = var.name if var is not None else f"#{info.type_id}"
                    planner.skip(t.id, "variable", what, f"entry of {t.name} is not a VAR")
                    continue
                if not var.name:
                    planner.skip(t.id, "variable", f"#{var.id}", "unnamed VAR")
                    continue
                if var.linkage == LINKAGE_EXTERN:
                    planner.skip(t.id, "variable", var.name, f"extern ({t.name})")
                    continue
                if t.size and info.offset + info.size > t.size:
                    planner.skip(t.id, "variable", var.name, f"outside the {t.size} bytes of {t.name}")
                    continue
                variables.append(VarDecl(var.name, t.name, info.offset if t.size else None, info.size,
                                         planner.resolve(var.ref), var.linkage))
        planner.guarded(f"section {t.name or t.id}", plan_section)

    chosen = [(name, definition) for type_id, name, definition in defs]
    shell_names = {planner.names[i][1] for i in planner.shells if i in planner.names}
    named_only: Set[str] = set()
    if split_only:
        by_name = {name: definition for name, definition in chosen}
        keep = {name for type_id, name, _d in defs if type_id >= btf.first_id}

        def close() -> None:
            """Add every base type the module's types, prototypes and variables reach (each IR node walked once)."""
            seen: Dict[int, IR] = {}
            queue: List[IR] = []
            for name in list(keep):
                queue.extend(_definition_irs(by_name[name]))
            for decl in prototypes + externs:
                queue.append(decl.ret)
                queue.extend(ir for _n, ir in decl.params)
            queue.extend(var.type for var in variables)
            while queue:
                planner.tick()
                found: Set[str] = set()
                planner.references(queue.pop(), seen, found)
                for name in found:
                    if name in shell_names:
                        named_only.add(name)
                    elif name in by_name and name not in keep:
                        keep.add(name)
                        queue.extend(_definition_irs(by_name[name]))
        planner.guarded("the base types the module uses", close)
        chosen = [(name, definition) for name, definition in chosen if name in keep]
        planner.renamed = [entry for entry in planner.renamed if entry[2] in keep]
    else:
        named_only = shell_names
    chosen = _break_typedef_loops(chosen, planner.warn, planner.tick)

    counts: Dict[str, int] = {}
    for _name, definition in chosen:
        if isinstance(definition, StructDef):
            cls = "union" if definition.union else "struct"
        elif isinstance(definition, EnumDef):
            cls = "enum"
        else:
            cls = "typedef"
        counts[cls] = counts.get(cls, 0) + 1
    return ImportPlan(tuple(chosen), tuple(prototypes), tuple(sorted(ambiguous)), tuple(variables),
                      tuple(planner.renamed), tuple(planner.skipped), ptr_size, source, btf.stats,
                      tuple(btf.warnings) + planner.warn.result(),
                      tuple((cls, counts.get(cls, 0)) for cls in ("struct", "union", "enum", "typedef")),
                      tuple(datasecs), tuple(externs), tuple(sorted(named_only)))
