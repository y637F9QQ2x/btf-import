"""Binary Ninja glue: find BTF in a view or a file, build Binary Ninja types, and apply a plan in one undo step."""

from __future__ import annotations

import dataclasses
import os
import zlib
from contextlib import contextmanager
from typing import Any, Callable, Dict, FrozenSet, Iterator, List, Optional, Set, Tuple

import binaryninja as bn

from .core import locate
from .core.archive import BTF_PREFIXES
from .core.btf import probe_header
from .core.elf import ELF_MAGIC
from .core.errors import AnalysisCancelled, LimitError, ParseError
from .core.locate import OVERLAP, WINDOW, BtfInput, Carver, choose
from .core.model import MAX_BLOB, MAX_DECOMPRESSED
from .core.plan import (IR, Array, Bool, Bytes, Char, Definition, EnumDef, Float, Func, FuncDecl, ImportPlan, Inline,
                        Int, Named, Ptr, Qual, StructDef, TypedefDef, VarDecl, Void)
from .core.report import STATE_KEY, ApplyCounts, OwnedState, clone_base, clone_line, plain, read_state, state_value

__all__ = [
    "LOGGER_NAME", "ApplyOptions", "ApplySummary", "TypeFactory", "apply_plan", "extern_names", "fingerprint",
    "locate_variables", "log", "proto_fingerprint", "read_file_btf", "read_view_btf", "show_message", "show_report",
    "stored_state", "ui_enabled", "view_arch_name", "view_pointer_size",
]

LOGGER_NAME = "BTF Type Import"
MAX_LOGGED_ERRORS = 20
#: Items handled between two cancellation polls while applying.
POLL = 256
#: Names listed in the report per category, at most.
MAX_LISTED = 1000
U64 = (1 << 64) - 1
#: Type nodes one fingerprint label reads, at most (nested types are never turned into one long string).
LABEL_NODES = 64
#: Members of nested structures and enumerations one fingerprint reads to count them, at most: past that, a nested
#: one is labelled by its class and width only, so a type holding a large structure many times stays cheap to check.
NESTED_READS = 4096

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]
ApplySummary = ApplyCounts


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


def view_pointer_size(bv) -> Optional[int]:
    size = getattr(bv, "address_size", None)
    return size if size in (2, 4, 8) else None


def view_arch_name(bv) -> str:
    """The name of the view's architecture (``x86``, ``x86_64``, ...), or ``""``."""
    try:
        return str(getattr(getattr(bv, "arch", None), "name", "") or "")
    except Exception:  # an architecture that cannot be read is treated as unknown
        return ""


#: Symbol types of the functions a module imports (calls into the kernel go through them).
_IMPORT_SYMBOLS = ("ExternalSymbol", "ImportedFunctionSymbol", "ImportAddressSymbol")


def extern_names(bv) -> FrozenSet[str]:
    """Names of the view's imported or external function symbols (a kernel module's calls into the kernel)."""
    getter = getattr(bv, "get_symbols_of_type", None)
    if not callable(getter):
        return frozenset()
    names: Set[str] = set()
    for kind in _IMPORT_SYMBOLS:
        try:
            names.update(str(symbol.name) for symbol in getter(getattr(bn.SymbolType, kind)) or [])
        except Exception:  # a symbol type the API does not know: the others still count
            continue
    return frozenset(names)


def _check(cancelled: Cancelled, where: str) -> None:
    if cancelled is not None and cancelled():
        raise AnalysisCancelled(f"cancelled while {where}")


# --------------------------------------------------------------------------- finding BTF


def _raw_view(bv):
    """The view holding the file's bytes: the parent of a loaded view, or a Raw view itself."""
    parent = getattr(bv, "parent_view", None)
    if parent is not None:
        return parent
    return bv if getattr(bv, "view_type", "") == "Raw" else None


def _from_raw_view(bv, notes: List[str], cancelled: Cancelled = None) -> Optional[BtfInput]:
    raw = _raw_view(bv)
    if raw is None:
        return None
    start = raw.start
    size = raw.end - start
    head = raw.read(start, 4) or b""
    if head == ELF_MAGIC:
        try:
            return locate.from_elf(lambda offset, length: raw.read(start + offset, length) or b"", size, MAX_BLOB,
                                   origin="ELF", should_cancel=cancelled)
        except ParseError as exc:
            notes.append(f"ELF sections: {exc}")
    elif head in BTF_PREFIXES and size <= MAX_BLOB:
        data = raw.read(start, size) or b""
        if len(data) == size:
            return BtfInput(data, None, "the raw BTF file")
    return None


def _from_symbols(bv, notes: List[str], cancelled: Cancelled = None) -> Optional[BtfInput]:
    getter = getattr(bv, "get_symbols_by_name", None)
    if not callable(getter):
        return None
    starts = getter("__start_BTF") or []
    if not starts:
        return None
    stops = getter("__stop_BTF") or []
    start = int(starts[0].address)
    if not stops or int(stops[0].address) <= start:
        notes.append("__start_BTF has no __stop_BTF after it; the view is searched instead")
        return None
    size = int(stops[0].address) - start
    if size > MAX_BLOB:
        notes.append(f"__start_BTF to __stop_BTF spans {size:#x} bytes, more than the {MAX_BLOB:#x} allowed")
        return None
    data = bv.read(start, size) or b""
    if len(data) != size or probe_header(data) is None:
        notes.append(f"__start_BTF at {start:#x} does not start a readable BTF blob; the view is searched instead")
        return None
    return BtfInput(data, None, f"__start_BTF to __stop_BTF ({start:#x})", start)


def _regions(bv) -> List[Tuple[int, int]]:
    """``(start, end)`` of the file-backed bytes of every readable segment (the whole view without segments)."""
    spans = []
    for segment in getattr(bv, "segments", None) or []:
        if not getattr(segment, "readable", True):
            continue
        backed = min(segment.end - segment.start, max(0, int(getattr(segment, "data_length", 0))))
        if backed > 0:
            spans.append((segment.start, segment.start + backed))
    if not spans and bv.end > bv.start:
        spans.append((bv.start, bv.end))
    return spans


def _search(bv, notes: List[str], cancelled: Cancelled, progress: Progress) -> Optional[BtfInput]:
    carver = Carver(lambda address, length: bv.read(address, length) or b"", cancelled)
    for start, end in _regions(bv):
        pos = start
        while pos < end and not carver.limited:
            _check(cancelled, "searching the view")
            if progress is not None:
                progress(f"Searching the view for BTF ({pos:#x})")
            length = min(WINDOW, end - pos)
            carver.feed(bv.read(pos, length) or b"", pos, end)
            if pos + length >= end:
                break
            pos += length - OVERLAP
        if carver.limited:
            break
    notes.extend(carver.warnings)
    for warning in carver.warnings:
        log("warn", plain(warning))
    best = choose(carver.candidates)
    if best is None:
        if carver.candidates:
            notes.append("only split BTF of kernel modules was found: open the module file itself, or the kernel")
            notes += [c.label for c in carver.candidates[:8]]
        return None
    data = bv.read(best.address, best.size) or b""
    others = tuple(c for c in carver.candidates if c is not best)
    return BtfInput(data, None, f"BTF found at {best.address:#x} by searching the view", best.address, others)


def read_view_btf(bv, *, search: bool = True, cancelled: Cancelled = None,
                  progress: Progress = None) -> Tuple[BtfInput, List[str]]:
    """The BTF of ``bv``: ELF sections of its file, then ``__start_BTF``/``__stop_BTF``, then a windowed search.

    Returns the input and notes about what was tried; raises :class:`ParseError` when nothing is found.
    """
    notes: List[str] = []
    for finder in (_from_raw_view, _from_symbols):
        found = finder(bv, notes, cancelled)
        if found is not None:
            return found, notes
    if search:
        found = _search(bv, notes, cancelled, progress)
        if found is not None:
            return found, notes
    else:
        notes.append("searching the view is turned off (btf_import.searchView)")
    raise ParseError("no BTF was found in this view" + ("; " + "; ".join(notes) if notes else ""))


def read_file_btf(path: str, limit: int = MAX_DECOMPRESSED, cancelled: Cancelled = None) -> BtfInput:
    """The BTF of the file at ``path`` (ELF sections are read in place; other files at most ``limit`` bytes).

    Archives may expand to at most ``limit`` bytes in all; ``cancelled`` is polled throughout.
    """
    name = os.path.basename(str(path)) or str(path)
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(0)
            head = handle.read(4)
            if head == ELF_MAGIC:
                def read(offset: int, length: int) -> bytes:
                    handle.seek(offset)
                    return handle.read(length)
                return locate.from_elf(read, size, limit, origin=name, should_cancel=cancelled)
            if size > limit:
                raise LimitError(f"{name} is larger than {limit:#x} bytes")
            handle.seek(0)
            data = handle.read(size)
    except OSError as exc:
        raise ParseError(f"could not read {name}: {exc.strerror or exc}") from None
    except MemoryError:
        raise LimitError(f"not enough memory to read {name}") from None
    found = locate.from_bytes(data, limit, cancelled)
    for warning in found.warnings:
        log("warn", plain(f"{name}: {warning}"))
    return dataclasses.replace(found, origin=f"{name}: {found.origin}")


# --------------------------------------------------------------------------- IR -> Binary Ninja types


_CLASSES = {
    "struct": "StructNamedTypeClass", "union": "UnionNamedTypeClass", "enum": "EnumNamedTypeClass",
    "typedef": "TypedefNamedTypeClass",
}


def _elements(item: Any) -> int:
    """Members, enumerators or parameters of a definition or prototype (the API calls building it takes)."""
    if isinstance(item, StructDef):
        return len(item.members)
    if isinstance(item, EnumDef):
        return len(item.values)
    if isinstance(item, FuncDecl):
        return len(item.params)
    return 0


class TypeFactory:
    """Builds Binary Ninja types from the plan's IR, memoized by IR object identity.

    Every member, enumerator, parameter and new type is an API call;
    ``cancelled`` is polled once per :data:`POLL` of them, counted across
    nested types and across definitions (small types nested in small types
    add up), and raises :class:`AnalysisCancelled`.
    """

    def __init__(self, ptr_size: int, cancelled: Cancelled = None) -> None:
        self.ptr = ptr_size
        self.cancelled = cancelled
        self._memo: Dict[int, Tuple[object, Any]] = {}
        #: API calls counted since the last poll.
        self._calls = 0

    def _step(self, calls: int = 1) -> None:
        """Count ``calls`` API calls about to be made; poll first once more than :data:`POLL` are counted."""
        self._calls += calls
        if self._calls > POLL:
            self._calls = calls
            _check(self.cancelled, "building types")

    def make(self, ir: IR):
        hit = self._memo.get(id(ir))
        if hit is not None and hit[0] is ir:
            return hit[1]
        self._step()
        result = self._make(ir)
        self._memo[id(ir)] = (ir, result)
        return result

    def _make(self, ir: IR):
        if isinstance(ir, Void):
            return bn.Type.void()
        if isinstance(ir, Int):
            return bn.Type.int(ir.size, ir.signed)
        if isinstance(ir, Bool):
            return bn.Type.bool() if ir.size == 1 else bn.Type.int(ir.size, False)
        if isinstance(ir, Char):  # Binary Ninja's char is signed: an unsigned one keeps the name with its sign
            return bn.Type.char() if ir.signed else bn.Type.int(1, False, "char")
        if isinstance(ir, Float):
            return bn.Type.float(ir.size)
        if isinstance(ir, Ptr):
            return bn.Type.pointer_of_width(self.ptr, self.make(ir.target))
        if isinstance(ir, Array):
            return bn.Type.array(self.make(ir.elem), ir.count)
        if isinstance(ir, Named):
            return self.named(ir, False, False)
        if isinstance(ir, Inline):
            return self.struct(ir.definition) if isinstance(ir.definition, StructDef) else self.enum(ir.definition)
        if isinstance(ir, Func):
            return bn.Type.function(self.make(ir.ret), self.params(ir.params), variable_arguments=ir.varargs)
        if isinstance(ir, Qual):
            return self.qualified(ir)
        if isinstance(ir, Bytes):
            return bn.Type.array(bn.Type.int(1, False), ir.size)
        raise TypeError(f"unknown IR node {type(ir).__name__}")

    def named(self, ir: Named, const: bool, volatile: bool):
        cls = getattr(bn.NamedTypeReferenceClass, _CLASSES[ir.cls])
        return bn.Type.named_type_reference(cls, ir.name, alignment=max(1, ir.align), width=ir.size, const=const,
                                            volatile=volatile)

    def qualified(self, ir: Qual):
        inner = ir.inner
        if isinstance(inner, Ptr):
            return bn.Type.pointer_of_width(self.ptr, self.make(inner.target), ir.const, ir.volatile)
        if isinstance(inner, Named):
            return self.named(inner, ir.const, ir.volatile)
        builder = self.make(inner).mutable_copy()
        builder.const = ir.const
        builder.volatile = ir.volatile
        return builder.immutable_copy()

    def params(self, params) -> list:
        built = []
        for name, param_type in params:
            self._step()
            built.append(bn.FunctionParameter(self.make(param_type), name))
        return built

    def struct(self, definition: StructDef):
        variant = bn.StructureVariant.UnionStructureType if definition.union else \
            bn.StructureVariant.StructStructureType
        builder = bn.StructureBuilder.create(None, type=variant, packed=definition.packed, width=definition.size)
        for member in definition.members:
            self._step()
            builder.insert(member.offset, self.make(member.type), member.name, overwrite_existing=False,
                           bit_position=member.bit_position, bit_width=member.bit_width)
        # A member whose Binary Ninja type is wider than its BTF storage (an inline enum of an odd size, a
        # bitfield's storage unit at the end) may grow the builder: the BTF size and alignment are what count.
        builder.width = definition.size
        builder.alignment = max(1, definition.align)
        return builder.immutable_copy()

    def enum(self, definition: EnumDef):
        """One call for the first :data:`POLL` enumerators; the rest are appended to a builder, polled in between."""
        values = definition.values
        first = [(name, value & U64) for name, value in values[:POLL]]
        self._step(len(first))
        built = bn.Type.enumeration(None, members=first, width=definition.size, sign=definition.signed)
        if len(values) <= POLL:
            return built
        builder = built.mutable_copy()
        for index in range(POLL, len(values)):
            self._step()
            name, value = values[index]
            builder.append(name, value & U64)
        return builder.immutable_copy()

    def definition(self, definition: Definition):
        if isinstance(definition, StructDef):
            return self.struct(definition)
        if isinstance(definition, EnumDef):
            return self.enum(definition)
        if isinstance(definition, TypedefDef):
            return self.make(definition.target)
        raise TypeError(f"unknown definition {type(definition).__name__}")

    def prototype(self, decl: FuncDecl, calling_convention: Any = None):
        return bn.Type.function(self.make(decl.ret), self.params(decl.params), calling_convention=calling_convention,
                                variable_arguments=decl.varargs)


def _label(type_obj: Any, budget: List[int], depth: int = 0, count: Optional[int] = None,
           nested: Optional[List[int]] = None) -> str:
    """A short, bounded description of a type: named types by name, structures and enumerations by class and size.

    Nested types are walked node by node (at most ``budget`` nodes, 8
    levels), never turned into one string, so a type that shares parts many
    times cannot make the label large.  A structure or enumeration is also
    labelled by its member count: the caller that read its members passes
    ``count``; otherwise its members are read (each read builds every member
    in Binary Ninja) only while ``nested``, the reads left to the whole
    fingerprint, is above zero, and past that the count is left out.
    """
    if type_obj is None:
        return ""
    if budget[0] <= 0 or depth > 8:
        return "..."
    budget[0] -= 1
    cls = getattr(type_obj, "type_class", None)
    quals = ("c" if bool(getattr(type_obj, "const", False)) else "") + \
        ("v" if bool(getattr(type_obj, "volatile", False)) else "")
    if cls == bn.TypeClass.NamedTypeReferenceClass:
        return f"{quals}ref:{int(getattr(type_obj, 'named_type_class', 0))}:{type_obj.name}"
    if cls == bn.TypeClass.PointerTypeClass:
        return f"{quals}ptr{type_obj.width}:{_label(type_obj.target, budget, depth + 1, nested=nested)}"
    if cls == bn.TypeClass.ArrayTypeClass:
        return f"{quals}arr{type_obj.count}:{_label(type_obj.element_type, budget, depth + 1, nested=nested)}"
    if cls == bn.TypeClass.FunctionTypeClass:
        params = ",".join(_label(p.type, budget, depth + 1, nested=nested) for p in type_obj.parameters)
        varargs = ",..." if bool(type_obj.has_variable_arguments) else ""
        return f"fn:{_label(type_obj.return_value, budget, depth + 1, nested=nested)}({params}{varargs})"
    if cls in (bn.TypeClass.StructureTypeClass, bn.TypeClass.EnumerationTypeClass):
        if count is None and nested is not None and nested[0] > 0:
            members = getattr(type_obj, "members", None)
            count = len(members) if isinstance(members, (list, tuple)) else 0
            nested[0] -= max(1, count)  # an empty one is still one call
        return f"{quals}{int(cls)}:{type_obj.width}" + ("" if count is None else f":{count}")
    return str(type_obj)


def fingerprint(type_obj: Any, cancelled: Cancelled = None) -> int:
    """A CRC-32 of how a type reads back from the view (its class, width and members), for ownership checks.

    Each member contributes its name, offset (or value), bit position and
    width and a bounded label of its type (see :func:`_label`).  The members
    of nested structures and enumerations are read only to count them, at
    most :data:`NESTED_READS` of them in all (plus the one read that passes
    that), so the work is the type's own member count plus a constant; the
    result is the same as 1.0.0 stored for any type below that bound.
    ``cancelled`` is polled once per :data:`POLL` members and raises
    :class:`AnalysisCancelled`.
    """
    if type_obj is None:
        return 0
    try:
        members = getattr(type_obj, "members", None)
        listed = isinstance(members, (list, tuple))
        nested = [NESTED_READS]
        parts = [_label(type_obj, [LABEL_NODES], count=len(members) if listed else 0, nested=nested),
                 str(getattr(type_obj, "width", ""))]
        if listed:
            for index, member in enumerate(members):
                if index and index % POLL == 0:
                    _check(cancelled, "checking types")
                member_type = getattr(member, "type", None)
                label = _label(member_type, [LABEL_NODES], nested=nested) if member_type is not None else ""
                parts.append(f"{getattr(member, 'name', '')}:{getattr(member, 'offset', getattr(member, 'value', ''))}"
                             f":{getattr(member, 'bit_position', 0)}:{getattr(member, 'bit_width', 0)}:{label}")
        return zlib.crc32("\n".join(parts).encode("utf-8", "replace"))
    except AnalysisCancelled:
        raise
    except Exception:  # an unreadable type is never "ours": it is kept
        return 0


def proto_fingerprint(type_obj: Any, cancelled: Cancelled = None) -> int:
    """A CRC-32 of a function type's return type, parameter types and varargs (names and convention left out).

    This is what an applied prototype still reads back as after the view's
    analysis rebuilt the function's type.  Nested structures and enumerations
    are counted as :func:`fingerprint` counts them.  ``cancelled`` is polled
    once per :data:`POLL` parameters.
    """
    if type_obj is None:
        return 0
    try:
        budget = [LABEL_NODES]
        nested = [NESTED_READS]
        parts = [_label(type_obj.return_value, budget, nested=nested)]
        for index, param in enumerate(type_obj.parameters):
            if index and index % POLL == 0:
                _check(cancelled, "checking prototypes")
            parts.append(_label(param.type, budget, nested=nested))
        parts.append("..." if bool(type_obj.has_variable_arguments) else "")
        return zlib.crc32("\n".join(parts).encode("utf-8", "replace"))
    except AnalysisCancelled:
        raise
    except Exception:  # not a readable function type: never "ours"
        return 0


def _memberless(definition: Any) -> bool:
    """A struct or enum definition with nothing in it (a distilled base's size-only shell, a forward enum)."""
    if isinstance(definition, StructDef):
        return not definition.members
    if isinstance(definition, EnumDef):
        return not definition.values
    return False


def _has_members(type_obj: Any) -> bool:
    members = getattr(type_obj, "members", None)
    return isinstance(members, (list, tuple)) and bool(members)


# --------------------------------------------------------------------------- applying a plan


@dataclasses.dataclass(frozen=True)
class ApplyOptions:
    apply_prototypes: bool = True
    type_variables: bool = True
    replace_existing: bool = False


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def stored_state(bv) -> OwnedState:
    """What an earlier run stored in ``bv``; nothing owned when absent, unreadable or from a newer version."""
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return OwnedState()
    try:
        return read_state(getter(STATE_KEY))
    except Exception:  # KeyError when absent; any other failure counts as absent too
        return OwnedState()


def _pace(index: int, total: int, cancelled: Cancelled, progress: Progress, what: str) -> None:
    """Poll ``cancelled`` and report progress once per :data:`POLL` items (the caller polls before the first)."""
    if index and index % POLL == 0:
        _check(cancelled, what.lower())
        if progress is not None:
            progress(f"{what} ({index}/{total})")


def note_clones(bv, missing: List[str], counts: ApplyCounts, cancelled: Cancelled = None,
                progress: Progress = None) -> None:
    """Count the ``missing`` functions that the view has only as compiler clones (``foo.isra.0``, ``foo.cold``).

    Report only: nothing is typed (a clone's signature differs).  The
    missing count stays as it is; ``counts.clones_only`` says how many of
    those the view has as clones, and ``counts.clone_functions`` lists them
    (at most :data:`MAX_LISTED`) with their clone names.
    """
    if not missing:
        return
    wanted = set(missing)
    try:
        functions = list(bv.functions or [])
    except Exception as exc:  # a view that cannot list its functions: the report just has no clone row
        log("debug", f"could not list the view's functions to look for compiler clones: {exc}")
        return
    found: Dict[str, List[str]] = {}
    total = len(functions)
    for index, function in enumerate(functions):
        _pace(index, total, cancelled, progress, "Looking for compiler clones")
        try:
            name = str(function.name)
        except Exception:  # a function without a readable name cannot be a clone of a missing one
            continue
        base = clone_base(name)
        if base is not None and base in wanted:
            found.setdefault(base, []).append(name)
    if not found:
        return
    ordered = [name for name in dict.fromkeys(missing) if name in found]
    counts.clones_only = len(ordered)
    counts.clone_functions = [clone_line(name, found[name]) for name in ordered[:MAX_LISTED]]


def locate_variables(bv, plan: ImportPlan, notes: Optional[List[str]] = None, cancelled: Cancelled = None,
                     progress: Progress = None) -> Tuple[List[Tuple[VarDecl, int]], List[VarDecl]]:
    """``(mapped (variable, address) pairs, unmapped variables)``: by DATASEC section and offset, then by symbol.

    ``cancelled`` is polled once per :data:`POLL` variables (raising
    :class:`AnalysisCancelled`) and ``progress`` told how far it got.
    """
    sections = dict(getattr(bv, "sections", None) or {})
    if notes is not None:
        for name, size in plan.datasecs:
            section = sections.get(name)
            if section is not None and size and section.end - section.start != size:
                notes.append(f"DATASEC {name} is {size:#x} bytes but the view's section is "
                             f"{section.end - section.start:#x} bytes")
    mapped: List[Tuple[VarDecl, int]] = []
    unmapped: List[VarDecl] = []
    total = len(plan.variables)
    for index, var in enumerate(plan.variables):
        _pace(index, total, cancelled, progress, "Locating variables")
        address = None
        section = sections.get(var.section)
        if var.offset is not None and section is not None and section.start + var.offset + var.size <= section.end:
            candidate = section.start + var.offset
            if bv.is_valid_offset(candidate):
                address = candidate
        if address is None:
            symbols = [s for s in (bv.get_symbols_by_name(var.name) or [])
                       if s.type == bn.SymbolType.DataSymbol and bv.is_valid_offset(s.address)]
            if len({s.address for s in symbols}) == 1:
                address = int(symbols[0].address)
        if address is None:
            unmapped.append(var)
        else:
            mapped.append((var, address))
    return mapped, unmapped


class _Errors:
    def __init__(self, counts: ApplyCounts) -> None:
        self.counts = counts

    def add(self, text: str) -> None:
        self.counts.errors += 1
        if self.counts.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.counts.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")


class _Applier:
    def __init__(self, bv, plan: ImportPlan, options: ApplyOptions, owned: OwnedState, counts: ApplyCounts,
                 cancelled: Cancelled, progress: Progress) -> None:
        self.bv = bv
        self.plan = plan
        self.options = options
        self.owned = owned
        self.counts = counts
        self.cancelled = cancelled
        self.progress = progress
        self.factory = TypeFactory(plan.ptr_size, cancelled)
        self.errors = _Errors(counts)
        self.types: Dict[str, int] = {}
        self.functions: Dict[int, int] = {}
        self.variables: Dict[int, int] = {}
        self.released: set = set()
        self._debug_functions: Optional[Set[int]] = None
        #: Work (items plus their members, enumerators and parameters) since the last poll.
        self._work = 0

    def poll(self, index: int, text: str, work: int = 1) -> None:
        """Poll and report progress at every :data:`POLL`-th item, and whenever :data:`POLL` units of work passed.

        ``work`` is what the item at ``index`` takes (1 plus its elements), so
        a few large items are polled between as often as many small ones.
        """
        self._work += work
        if index % POLL == 0 or self._work >= POLL:
            self._work = 0
            _check(self.cancelled, "applying BTF")
            if self.progress is not None:
                self.progress(text)

    def mine(self, owned: Dict[Any, int], key: Any, current: Any,
             measure: Callable[[Any, Cancelled], int] = fingerprint) -> bool:
        """Whether ``current`` is still exactly what an earlier run left at ``key``."""
        recorded = owned.get(key)
        return recorded is not None and recorded == measure(current, self.cancelled)

    def debug_functions(self) -> Set[int]:
        """Addresses of the functions whose type the view's debug information (DWARF, PDB, ...) provides."""
        if self._debug_functions is None:
            found: Set[int] = set()
            try:
                info = getattr(self.bv, "debug_info", None)
                for index, item in enumerate(getattr(info, "functions", None) or ()):
                    if index % POLL == 0:
                        _check(self.cancelled, "reading the debug information")
                    if getattr(item, "function_type", None) is not None and getattr(item, "address", None):
                        found.add(int(item.address))
            except AnalysisCancelled:
                raise
            except Exception as exc:  # no readable debug information: nothing comes from it
                log("debug", f"could not read the debug information's functions: {exc}")
            self._debug_functions = found
        return self._debug_functions

    def debug_variable(self, address: int) -> bool:
        """Whether the view's debug information provides a data variable at ``address``."""
        try:
            info = getattr(self.bv, "debug_info", None)
            return bool(info is not None and info.get_data_variables_by_address(address))
        except Exception:  # no readable debug information
            return False

    # -- types
    def apply_types(self) -> None:
        pending: List[Tuple[str, Any]] = []
        sizes: List[int] = []
        total = len(self.plan.types)
        for index, (name, definition) in enumerate(self.plan.types):
            self.poll(index, f"Building types ({index}/{total})", 1 + _elements(definition))
            try:
                existing = self.bv.get_type_by_name(name)
            except Exception:
                existing = None
            shell_over_full = existing is not None and _memberless(definition) and _has_members(existing)
            if shell_over_full or (existing is not None and not self.options.replace_existing and
                                   not self.mine(self.owned.types, name, existing)):
                # An empty definition (a distilled base's shell) never replaces one with members, even when owned.
                self.counts.types_kept += 1
                self.released.add(name)
                if len(self.counts.kept_types) < MAX_LISTED:
                    self.counts.kept_types.append(name)
                continue
            try:
                pending.append((name, self.factory.definition(definition)))
                sizes.append(1 + _elements(definition))
            except AnalysisCancelled:
                raise
            except Exception as exc:
                self.counts.types_failed += 1
                self.errors.add(f"could not build type {plain(name)}: {exc}")
        if not pending:
            return
        if self.progress is not None:
            self.progress(f"Defining {len(pending)} types")
        try:
            self.bv.define_user_types(pending, self._type_progress)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            log("warn", f"defining all types at once failed ({exc}); defining them one by one")
            for index, (name, type_obj) in enumerate(pending):
                self.poll(index, f"Defining types ({index}/{len(pending)})")
                try:
                    self.bv.define_user_type(name, type_obj)
                except Exception as inner:
                    self.counts.types_failed += 1
                    self.errors.add(f"could not define type {plain(name)}: {inner}")
        _check(self.cancelled, "defining types")
        for index, (name, _type_obj) in enumerate(pending):
            self.poll(index, f"Checking types ({index}/{len(pending)})", sizes[index])
            try:
                found = self.bv.get_type_by_name(name)
            except Exception:
                found = None
            if found is not None:
                self.types[name] = fingerprint(found, self.cancelled)
                self.counts.types_defined += 1

    def _type_progress(self, current: int, total: int) -> bool:
        if self.progress is not None and current % POLL == 0:
            self.progress(f"Defining types ({current}/{total})")
        return not (self.cancelled is not None and self.cancelled())

    # -- prototypes
    def apply_prototypes(self) -> None:
        total = len(self.plan.prototypes)
        missing: List[str] = []
        for index, decl in enumerate(self.plan.prototypes):
            self.poll(index, f"Applying prototypes ({index}/{total})", 1 + _elements(decl))
            try:
                functions = list(self.bv.get_functions_by_name(decl.name) or [])
            except Exception as exc:
                self.errors.add(f"could not look up {plain(decl.name)}: {exc}")
                continue
            if not functions:
                self.counts.prototypes_missing += 1
                missing.append(decl.name)
                if len(self.counts.missing_functions) < MAX_LISTED:
                    self.counts.missing_functions.append(decl.name)
                continue
            for function in functions:
                self.counts.functions_found += 1
                start = int(function.start)
                if not self.options.replace_existing and self.keep_function(function, start):
                    self.counts.prototypes_kept += 1
                    self.released.add(("function", start))
                    continue
                try:
                    func_type = self.factory.prototype(decl, function.calling_convention)
                    function.set_user_type(func_type)
                except AnalysisCancelled:
                    raise
                except Exception as exc:
                    self.counts.prototypes_failed += 1
                    self.errors.add(f"could not set the prototype of {plain(decl.name)} at {start:#x}: {exc}")
                    continue
                self.counts.prototypes_applied += 1
                # The type as built: function.type is the analysis' view of it, which may lag until analysis runs.
                self.functions[start] = proto_fingerprint(func_type, self.cancelled)
        note_clones(self.bv, missing, self.counts, self.cancelled, self.progress)

    def keep_function(self, function: Any, start: int) -> bool:
        """A function typed by the user, another plugin or debug information, and not by an earlier run."""
        if self.mine(self.owned.functions, start, function.type, proto_fingerprint):
            return False
        return bool(function.has_user_type) or start in self.debug_functions()

    def keep_variable(self, existing: Any, address: int) -> bool:
        """A data variable defined by the user, another plugin or debug information, and not by an earlier run."""
        if existing is None or self.mine(self.owned.variables, address, existing.type):
            return False
        return not existing.auto_discovered or self.debug_variable(address)

    # -- variables
    def apply_variables(self, mapped: List[Tuple[VarDecl, int]]) -> None:
        total = len(mapped)
        for index, (var, address) in enumerate(mapped):
            self.poll(index, f"Typing variables ({index}/{total})")
            try:
                existing = self.bv.get_data_var_at(address)
                if not self.options.replace_existing and self.keep_variable(existing, address):
                    self.counts.variables_kept += 1
                    self.released.add(("variable", address))
                else:
                    self.bv.define_user_data_var(address, self.factory.make(var.type))
                    self.counts.variables_typed += 1
                    found = self.bv.get_data_var_at(address)
                    self.variables[address] = fingerprint(found.type if found is not None else None, self.cancelled)
                if self.bv.get_symbol_at(address) is None:
                    self.bv.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, address, plain(var.name, 1024)))
                    self.counts.symbols_defined += 1
            except AnalysisCancelled:
                raise
            except Exception as exc:
                self.counts.variables_failed += 1
                self.errors.add(f"could not type {plain(var.name)} at {address:#x}: {exc}")

    # -- imported kernel functions (a module's calls into the kernel)
    def apply_externs(self) -> None:
        total = len(self.plan.externs)
        for index, decl in enumerate(self.plan.externs):
            self.poll(index, f"Typing imported functions ({index}/{total})", 1 + _elements(decl))
            for symbol, address, function in _import_symbols(self.bv, decl.name):
                self.counts.externs_found += 1
                if function is not None:
                    self._type_import_stub(decl, function, address)
                    continue
                try:
                    existing = self.bv.get_data_var_at(address)
                    if not self.options.replace_existing and self.keep_variable(existing, address):
                        self.counts.externs_kept += 1
                        self.released.add(("variable", address))
                        continue
                    func_type = self.factory.prototype(decl)
                    if symbol.type == bn.SymbolType.ImportAddressSymbol:
                        func_type = bn.Type.pointer_of_width(self.plan.ptr_size, func_type)
                    self.bv.define_user_data_var(address, func_type)
                    self.counts.externs_typed += 1
                    found = self.bv.get_data_var_at(address)
                    self.variables[address] = fingerprint(found.type if found is not None else None, self.cancelled)
                except AnalysisCancelled:
                    raise
                except Exception as exc:
                    self.counts.externs_failed += 1
                    self.errors.add(f"could not type the import {plain(decl.name)} at {address:#x}: {exc}")

    def _type_import_stub(self, decl: FuncDecl, function: Any, address: int) -> None:
        """An imported function's code (a PLT stub) gets the prototype as its function type, not a data variable."""
        if not self.options.replace_existing and self.keep_function(function, address):
            self.counts.externs_kept += 1
            self.released.add(("function", address))
            return
        try:
            func_type = self.factory.prototype(decl, function.calling_convention)
            function.set_user_type(func_type)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            self.counts.externs_failed += 1
            self.errors.add(f"could not type the import {plain(decl.name)} at {address:#x}: {exc}")
            return
        self.counts.externs_typed += 1
        self.functions[address] = proto_fingerprint(func_type, self.cancelled)

    def owned_after(self) -> Tuple[Dict[str, int], Dict[int, int], Dict[int, int]]:
        """This run's items plus the earlier run's items that were neither replaced nor given up."""
        types = {k: v for k, v in self.owned.types.items() if k not in self.released}
        functions = {k: v for k, v in self.owned.functions.items() if ("function", k) not in self.released}
        variables = {k: v for k, v in self.owned.variables.items() if ("variable", k) not in self.released}
        types.update(self.types)
        functions.update(self.functions)
        variables.update(self.variables)
        return types, functions, variables


def _import_symbols(bv, name: str) -> List[Tuple[Any, int, Any]]:
    """``(symbol, address, function)`` of the imported or external function symbols called ``name``.

    An ``ImportedFunctionSymbol`` names code (a PLT stub): it comes with the
    function that starts there, and without one it is left out (its code is
    never covered by a data variable).  The other kinds name data slots and
    come with ``None``.
    """
    kinds = {getattr(bn.SymbolType, kind) for kind in _IMPORT_SYMBOLS}
    stub = bn.SymbolType.ImportedFunctionSymbol
    found = []
    seen: Set[int] = set()
    for symbol in bv.get_symbols_by_name(name) or []:
        address = int(symbol.address)
        if symbol.type not in kinds or address in seen:
            continue
        function = None
        if symbol.type == stub:
            try:
                function = bv.get_function_at(address)
            except Exception:  # a view that cannot say: the stub is left alone
                function = None
            if function is None:
                continue
        seen.add(address)
        found.append((symbol, address, function))
    return found


def apply_plan(bv, plan: ImportPlan, options: ApplyOptions = ApplyOptions(), *, source: str = "",
               cancelled: Cancelled = None, progress: Progress = None) -> ApplyCounts:
    """Define the plan's types, set its prototypes and type its variables in one undo step.

    Existing definitions, function types and data variables set by the user,
    another plugin or debug information are kept unless
    ``options.replace_existing``; what an earlier run of this plugin set (and
    nobody changed since) is replaced.  An empty definition (a distilled
    base's size-only struct) never replaces one with members.  Imported kernel
    functions (``plan.externs``) are typed at their import symbols.  Cancelling reverts every change of the
    run where the API allows; the ownership state is stored only after a
    complete run.
    """
    counts = ApplyCounts(applied=True)
    owned = stored_state(bv)
    try:
        mapped, unmapped = locate_variables(bv, plan, counts.notes, cancelled, progress)
    except AnalysisCancelled:
        counts.cancelled = True
        log("warn", "cancelled while applying BTF; nothing was changed")
        return counts
    counts.unmapped = unmapped
    counts.variables_mapped = len(mapped)
    applier = _Applier(bv, plan, options, owned, counts, cancelled, progress)
    state = _UndoState()
    try:
        with _undo_group(bv) as state:
            applier.apply_types()
            if options.apply_prototypes:
                applier.apply_prototypes()
                applier.apply_externs()
            if options.type_variables:
                applier.apply_variables(mapped)
            _check(cancelled, "applying BTF")
    except AnalysisCancelled:
        counts.cancelled = True
        counts.reverted = state.reverted
        log("warn", "cancelled while applying BTF; every change of this run was undone" if counts.reverted else
            "cancelled while applying BTF; the changes made so far are kept (use Undo to revert them)")
        return counts
    types, functions, variables = applier.owned_after()
    try:
        bv.store_metadata(STATE_KEY, state_value(source, types, functions, variables, counts))
    except Exception as exc:
        log("debug", f"could not store {STATE_KEY}: {exc}")
    return counts


def preview_counts(bv, plan: ImportPlan, cancelled: Cancelled = None, progress: Progress = None) -> ApplyCounts:
    """What a report without changes can say about the view: which functions and variables would be found.

    Every lookup is an API call, so ``cancelled`` is polled once per
    :data:`POLL` of them (raising :class:`AnalysisCancelled`) and ``progress``
    told how far it got.
    """
    counts = ApplyCounts(applied=False)
    mapped, unmapped = locate_variables(bv, plan, counts.notes, cancelled, progress)
    counts.unmapped = unmapped
    counts.variables_mapped = len(mapped)
    total = len(plan.prototypes)
    missing: List[str] = []
    _check(cancelled, "looking up functions")
    for index, decl in enumerate(plan.prototypes):
        _pace(index, total, cancelled, progress, "Looking up functions")
        try:
            found = len(bv.get_functions_by_name(decl.name) or [])
        except Exception:
            found = 0
        if found:
            counts.functions_found += found
        else:
            counts.prototypes_missing += 1
            missing.append(decl.name)
            if len(counts.missing_functions) < MAX_LISTED:
                counts.missing_functions.append(decl.name)
    note_clones(bv, missing, counts, cancelled, progress)
    total = len(plan.externs)
    for index, decl in enumerate(plan.externs):
        _pace(index, total, cancelled, progress, "Looking up imported functions")
        try:
            counts.externs_found += len(_import_symbols(bv, decl.name))
        except Exception:  # a view without symbols finds none
            continue
    return counts
