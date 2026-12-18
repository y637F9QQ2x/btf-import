"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.  The type
system is a small structural model: ``Type`` objects are immutable, builders
are mutable, ``StructureBuilder.insert`` records every call and enforces the
documented ranges (``bit_position`` 0 to 7), enumeration values must fit the
unsigned 64-bit field the core API takes, and the view only accepts immutable
``Type`` objects where the real API reads ``type.handle``.  Module-level lists
record what the plugin did; ``reset()`` clears every piece of shared state.

Behaviour copied from Binary Ninja 6.0.10905 (probed with its real type API):
a ``StructureBuilder`` keeps alignment 1 until ``alignment`` is set; inserting
a plain member past the end grows its width, a bitfield does not; ``str()`` of
a structure or enumeration is just ``struct``/``union``/``enum`` (``struct
const`` when const); ``Type.enumeration`` refuses a missing or zero width.  A
function's ``type`` is the analysis' view of it: ``set_user_type`` shows there
only after ``update_analysis``.  Every ``BackgroundTask`` is recorded in
:data:`TASKS`, so tests can check that each one created was also finished
(in the product an unfinished one stays in the status bar).
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
    FragmentTypeClass = 13


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class StructureVariant(enum.IntEnum):
    ClassStructureType = 0
    StructStructureType = 1
    UnionStructureType = 2


class MemberAccess(enum.IntEnum):
    NoAccess = 0
    PrivateAccess = 1
    ProtectedAccess = 2
    PublicAccess = 3


class MemberScope(enum.IntEnum):
    NoScope = 0
    StaticScope = 1
    VirtualScope = 2
    ThunkScope = 3
    FriendScope = 4


class ReferenceType(enum.IntEnum):
    PointerReferenceType = 0
    ReferenceReferenceType = 1
    RValueReferenceType = 2
    NoReference = 3


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}
TASKS: List["BackgroundTask"] = []  # every BackgroundTask created (the core begins one per object)


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    RESPONSES.clear()
    TASKS.clear()
    STATE["ui"] = False
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        if "default" in props and props["type"] == "string" and not isinstance(props["default"], str):
            raise ValueError(f"setting {key} has a non-string default")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource, "string"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, "string")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]
        TASKS.append(self)  # the real constructor calls BNBeginBackgroundTask; only finish() ends it

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def get_open_filename_input(prompt: str, ext: str = "") -> Optional[str]:
    return _answer("get_open_filename_input", (prompt, ext))


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- types


class QualifiedName:
    """Just enough of ``types.QualifiedName``: hashable, compares equal to its string form."""

    def __init__(self, name: Any = None) -> None:
        if isinstance(name, QualifiedName):
            self.name = list(name.name)
        elif isinstance(name, (list, tuple)):
            self.name = [str(n) for n in name]
        else:
            self.name = [] if name is None else [str(name)]

    def __str__(self) -> str:
        return "::".join(self.name)

    def __repr__(self) -> str:
        return repr(str(self))

    def __hash__(self) -> int:
        return hash(str(self))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return self.name == other.name
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented


@dataclass(frozen=True)
class EnumerationMember:
    name: str
    value: Optional[int] = None


@dataclass
class StructureMember:
    type: "Type"
    name: str
    offset: int
    access: MemberAccess = MemberAccess.NoAccess
    scope: MemberScope = MemberScope.NoScope
    bit_position: int = 0
    bit_width: int = 0

    @property
    def bit_offset(self) -> int:
        return self.offset * 8 + self.bit_position


class CallingConvention:
    def __init__(self, name: str = "sysv", confidence: int = 255) -> None:
        self.name = name
        self.confidence = confidence

    def __repr__(self) -> str:
        return f"<calling convention: {self.name}>"


class FunctionParameter:
    def __init__(self, type: Any, name: str = "", location: Any = None, source: Any = None) -> None:
        if not isinstance(type, (Type, TypeBuilder)):
            raise TypeError("FunctionParameter needs a Type")
        if not isinstance(name, str):
            raise TypeError("parameter names are strings")
        self.type = type
        self.name = name
        self.location = location
        self.location_source = source


def _check_type(value: Any, what: str) -> "Type":
    if not isinstance(value, (Type, TypeBuilder)):
        raise TypeError(f"{what} needs a Type, not {type(value).__name__}")
    return value.immutable_copy()


def _check_u64(value: Any, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 1 << 64:
        raise OverflowError(f"{what} must fit an unsigned 64-bit integer: {value!r}")
    return value


class Type:
    """An immutable type of the fake model; ``kind`` mirrors ``TypeClass``."""

    def __init__(self, type_class: TypeClass, width: int, *, alignment: int = 1, signed: bool = False,
                 const: bool = False, volatile: bool = False, target: Optional["Type"] = None, count: int = 0,
                 members: Sequence[StructureMember] = (), variant: Optional[StructureVariant] = None,
                 packed: bool = False, enum_members: Sequence[Tuple[str, int]] = (),
                 ntr_class: Optional[NamedTypeReferenceClass] = None, name: str = "", params: Sequence[Any] = (),
                 varargs: bool = False, calling_convention: Optional[CallingConvention] = None,
                 inserts: Sequence[dict] = ()) -> None:
        self.type_class = type_class
        self.width = width
        self.alignment = alignment
        self.signed = signed
        self.const = const
        self.volatile = volatile
        self.target = target
        self.count = count
        self._members = list(members)
        self.variant = variant
        self.packed = packed
        self.enum_members = list(enum_members)
        self.ntr_class = ntr_class
        self.type_name = name
        self.parameters = list(params)
        self.varargs = varargs
        self.calling_convention = calling_convention
        self.inserts = list(inserts)
        self.confidence = 255

    def _key(self) -> tuple:
        return (self.type_class, self.width, self.signed, self.const, self.volatile,
                self.target._key() if self.target is not None else None, self.count,
                tuple((m.name, m.offset, m.bit_position, m.bit_width, m.type._key()) for m in self._members),
                self.variant, self.packed, tuple(self.enum_members), self.ntr_class, self.type_name,
                tuple((p.name, p.type._key()) for p in self.parameters), self.varargs)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Type) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    @property
    def handle(self) -> int:
        return id(self)

    @property
    def members(self) -> list:
        """Structure members, or for an enumeration ``EnumerationMember`` objects with the value read back."""
        if self.type_class == TypeClass.EnumerationTypeClass:
            bits = 8 * max(1, self.width)
            result = []
            for name, value in self.enum_members:
                value &= (1 << bits) - 1
                if self.signed and value >= 1 << (bits - 1):
                    value -= 1 << bits
                result.append(EnumerationMember(name, value))
            return result
        return list(self._members)

    @property
    def name(self) -> QualifiedName:
        if self.type_class != TypeClass.NamedTypeReferenceClass:
            raise NotImplementedError("Name not implemented for this type")
        return QualifiedName(self.type_name)

    def _only(self, type_class: TypeClass, attribute: str) -> None:
        """The real API defines these on one Type subclass each: other classes have no such attribute."""
        if self.type_class != type_class:
            raise AttributeError(f"a {self.type_class.name} type has no attribute {attribute!r}")

    @property
    def named_type_class(self) -> Optional[NamedTypeReferenceClass]:
        self._only(TypeClass.NamedTypeReferenceClass, "named_type_class")
        return self.ntr_class

    @property
    def element_type(self) -> Optional["Type"]:
        self._only(TypeClass.ArrayTypeClass, "element_type")
        return self.target

    @property
    def return_value(self) -> Optional["Type"]:
        self._only(TypeClass.FunctionTypeClass, "return_value")
        return self.target

    @property
    def has_variable_arguments(self) -> bool:
        self._only(TypeClass.FunctionTypeClass, "has_variable_arguments")
        return self.varargs

    def immutable_copy(self) -> "Type":
        return self

    def mutable_copy(self) -> "TypeBuilder":
        if self.type_class == TypeClass.StructureTypeClass:
            builder = StructureBuilder.create(None, self.variant or StructureVariant.StructStructureType,
                                              self.packed, self.width)
            builder._members = list(self._members)
            builder._alignment = self.alignment
            builder._const, builder._volatile = self.const, self.volatile
            return builder
        if self.type_class == TypeClass.EnumerationTypeClass:
            return EnumerationBuilder(self)
        return TypeBuilder(self)

    def _copy(self, **changes: Any) -> "Type":
        fields = dict(alignment=self.alignment, signed=self.signed, const=self.const, volatile=self.volatile,
                      target=self.target, count=self.count, members=self._members, variant=self.variant,
                      packed=self.packed, enum_members=self.enum_members, ntr_class=self.ntr_class,
                      name=self.type_name, params=self.parameters, varargs=self.varargs,
                      calling_convention=self.calling_convention, inserts=self.inserts)
        fields.update(changes)
        return Type(self.type_class, self.width, **fields)

    # -- constructors of the public API
    @staticmethod
    def void() -> "Type":
        return Type(TypeClass.VoidTypeClass, 0)

    @staticmethod
    def bool() -> "Type":
        return Type(TypeClass.BoolTypeClass, 1, alignment=1)

    @staticmethod
    def char(alternate_name: str = "") -> "Type":
        return Type(TypeClass.IntegerTypeClass, 1, alignment=1, signed=True, name=alternate_name or "char")

    @staticmethod
    def int(width: int, sign: Any = True, alternate_name: str = "") -> "Type":
        if not isinstance(width, int) or width < 0:
            raise ValueError("integer widths are non-negative integers")
        return Type(TypeClass.IntegerTypeClass, width, alignment=max(1, min(width, 16)), signed=bool(sign),
                    name=alternate_name)

    @staticmethod
    def float(width: int, alternate_name: str = "") -> "Type":
        if not isinstance(width, int) or width <= 0:
            raise ValueError("float widths are positive integers")
        return Type(TypeClass.FloatTypeClass, width, alignment=max(1, min(width, 16)), name=alternate_name)

    @staticmethod
    def pointer_of_width(width: int, type: Any, const: Any = False, volatile: Any = False,
                         ref_type: ReferenceType = ReferenceType.PointerReferenceType) -> "Type":
        target = _check_type(type, "pointer_of_width")
        return Type(TypeClass.PointerTypeClass, width, alignment=width, target=target, const=bool(const),
                    volatile=bool(volatile))

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        elem = _check_type(type, "Type.array")
        _check_u64(count, "array count")
        return Type(TypeClass.ArrayTypeClass, elem.width * count, alignment=elem.alignment, target=elem, count=count)

    @staticmethod
    def function(ret: Any = None, params: Optional[Sequence[Any]] = None, calling_convention: Any = None,
                 variable_arguments: Any = False, stack_adjust: Any = 0) -> "Type":
        result = Type.void() if ret is None else _check_type(ret, "Type.function return")
        converted = []
        for param in params or []:
            if isinstance(param, FunctionParameter):
                converted.append(FunctionParameter(param.type.immutable_copy(), param.name))
            elif isinstance(param, (Type, TypeBuilder)):
                converted.append(FunctionParameter(param.immutable_copy(), ""))
            elif isinstance(param, tuple) and len(param) == 2 and isinstance(param[0], str):
                converted.append(FunctionParameter(_check_type(param[1], "parameter"), param[0]))
            else:
                raise ValueError(f"unsupported parameter {param!r}")
        if calling_convention is not None and not isinstance(calling_convention, CallingConvention):
            raise TypeError("calling_convention must be a CallingConvention")
        return Type(TypeClass.FunctionTypeClass, 0, target=result, params=converted, varargs=bool(variable_arguments),
                    calling_convention=calling_convention)

    @staticmethod
    def named_type_reference(type_class: NamedTypeReferenceClass, name: Any, type_id: Optional[str] = None,
                             alignment: int = 1, width: int = 0, const: Any = False, volatile: Any = False) -> "Type":
        if not isinstance(type_class, NamedTypeReferenceClass):
            raise ValueError("named_type_class must be a NamedTypeReferenceClass")
        if not isinstance(alignment, int) or not isinstance(width, int) or alignment < 0 or width < 0:
            raise ValueError("alignment and width are non-negative integers")
        return Type(TypeClass.NamedTypeReferenceClass, width, alignment=alignment, ntr_class=type_class,
                    name=str(QualifiedName(name)), const=bool(const), volatile=bool(volatile))

    @staticmethod
    def enumeration(arch: Any = None, members: Optional[Sequence[Any]] = None, width: Optional[int] = None,
                    sign: Any = False) -> "Type":
        if width is None:
            if arch is None:
                raise ValueError("One of the following parameters must not be None: (arch, width)")
            width = arch.address_size
        if width == 0:
            raise ValueError("enumeration width must not be 0")
        values = []
        for member in members or []:
            if not (isinstance(member, tuple) and len(member) == 2 and isinstance(member[0], str)):
                raise ValueError(f"Member type {member} not supported")
            values.append((member[0], _check_u64(member[1], "enumeration value")))
        return Type(TypeClass.EnumerationTypeClass, width, alignment=width, signed=bool(sign), enum_members=values)

    def __str__(self) -> str:
        quals = ("const " if self.const else "") + ("volatile " if self.volatile else "")
        cls = self.type_class
        if cls == TypeClass.VoidTypeClass:
            return quals + "void"
        if cls == TypeClass.BoolTypeClass:
            return quals + "bool"
        if cls == TypeClass.IntegerTypeClass:
            return quals + (self.type_name or f"{'' if self.signed else 'u'}int{8 * self.width}_t")
        if cls == TypeClass.FloatTypeClass:
            return quals + {4: "float", 8: "double"}.get(self.width, f"float{8 * self.width}")
        if cls == TypeClass.PointerTypeClass:
            return f"{self.target}*" + (" const" if self.const else "") + (" volatile" if self.volatile else "")
        if cls == TypeClass.ArrayTypeClass:
            return f"{self.target}[{self.count:#x}]"
        if cls == TypeClass.NamedTypeReferenceClass:
            prefix = {NamedTypeReferenceClass.StructNamedTypeClass: "struct ",
                      NamedTypeReferenceClass.UnionNamedTypeClass: "union ",
                      NamedTypeReferenceClass.EnumNamedTypeClass: "enum "}.get(self.ntr_class, "")
            return quals + prefix + self.type_name
        suffix = (" const" if self.const else "") + (" volatile" if self.volatile else "")
        if cls == TypeClass.StructureTypeClass:
            return ("union" if self.variant == StructureVariant.UnionStructureType else "struct") + suffix
        if cls == TypeClass.EnumerationTypeClass:
            return "enum" + suffix
        if cls == TypeClass.FunctionTypeClass:
            params = ", ".join(str(p.type) for p in self.parameters)
            if self.varargs:
                params = params + ", ..." if params else "..."
            return f"{self.target} ({params})"
        return "?"

    def __repr__(self) -> str:
        return f"<type: {self}>"


class TypeBuilder:
    """A mutable copy of a fake ``Type``: ``const`` and ``volatile`` can be set."""

    def __init__(self, base: Type) -> None:
        self._base = base
        self._const = base.const
        self._volatile = base.volatile

    @property
    def const(self) -> bool:
        return self._const

    @const.setter
    def const(self, value: Any) -> None:
        self._const = bool(value)

    @property
    def volatile(self) -> bool:
        return self._volatile

    @volatile.setter
    def volatile(self, value: Any) -> None:
        self._volatile = bool(value)

    def immutable_copy(self) -> Type:
        return self._base._copy(const=self._const, volatile=self._volatile)

    def mutable_copy(self) -> "TypeBuilder":
        return self


class EnumerationBuilder(TypeBuilder):
    """``EnumerationType.mutable_copy()``: enumerators are appended one call at a time."""

    def __init__(self, base: Type) -> None:
        super().__init__(base)
        self._enum_members = list(base.enum_members)

    def append(self, name: str, value: Optional[int] = None) -> "EnumerationBuilder":
        if not isinstance(name, str):
            raise ValueError(f"Member type {name} not supported")
        if value is None:
            value = self._enum_members[-1][1] + 1 if self._enum_members else 0
        self._enum_members.append((name, _check_u64(value, "enumeration value")))
        return self

    @property
    def members(self) -> List[EnumerationMember]:
        return self._base._copy(enum_members=self._enum_members).members

    def immutable_copy(self) -> Type:
        return self._base._copy(const=self._const, volatile=self._volatile, enum_members=list(self._enum_members))


class StructureBuilder(TypeBuilder):
    def __init__(self, variant: StructureVariant, packed: bool, width: Optional[int]) -> None:
        self._variant = variant
        self._packed = bool(packed)
        self._width = width
        self._alignment = 1
        self._members: List[StructureMember] = []
        self.inserts: List[dict] = []
        self._const = False
        self._volatile = False

    @classmethod
    def create(cls, members: Optional[Sequence[Any]] = None,
               type: StructureVariant = StructureVariant.StructStructureType, packed: bool = False,
               width: Optional[int] = None, platform: Any = None, confidence: int = 255) -> "StructureBuilder":
        if not isinstance(type, StructureVariant):
            raise ValueError("type must be a StructureVariant")
        if width is not None and (not isinstance(width, int) or width < 0):
            raise ValueError("width is a non-negative integer")
        builder = cls(type, packed, width)
        for member in members or []:
            raise ValueError(f"members are inserted one by one in these tests, not {member!r}")
        return builder

    @property
    def members(self) -> List[StructureMember]:
        return list(self._members)

    @property
    def width(self) -> int:
        if self._width is not None:
            return self._width
        return max((m.offset + m.type.width for m in self._members), default=0)

    @width.setter
    def width(self, value: int) -> None:
        if not isinstance(value, int) or value < 0:
            raise ValueError("width is a non-negative integer")
        self._width = value

    @property
    def alignment(self) -> int:
        return self._alignment

    @alignment.setter
    def alignment(self, value: int) -> None:
        if not isinstance(value, int) or value < 0:
            raise ValueError("alignment is a non-negative integer")
        self._alignment = value

    @property
    def packed(self) -> bool:
        return self._packed

    @property
    def type(self) -> StructureVariant:
        return self._variant

    def insert(self, offset: int, type: Any, name: str = "", overwrite_existing: bool = True,
               access: MemberAccess = MemberAccess.NoAccess, scope: MemberScope = MemberScope.NoScope,
               bit_position: int = 0, bit_width: int = 0) -> None:
        member_type = _check_type(type, "StructureBuilder.insert")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("member offsets are non-negative integers")
        if not isinstance(name, str):
            raise TypeError("member names are strings")
        if not isinstance(bit_position, int) or not 0 <= bit_position <= 7:
            raise ValueError("bit_position must be in range 0 to 7")
        if not isinstance(bit_width, int) or bit_width < 0:
            raise ValueError("bit_width is a non-negative integer")
        self.inserts.append(dict(offset=offset, type=member_type, name=name, overwrite_existing=overwrite_existing,
                                 bit_position=bit_position, bit_width=bit_width))
        if not bit_width and self._width is not None and offset + member_type.width > self._width:
            self._width = offset + member_type.width  # a plain member past the end grows the structure
        if bit_width and bit_position == 0 and bit_width == 8 * member_type.width:
            bit_width = 0  # Binary Ninja 6.0 stores a bitfield as wide as its type as a plain member
        if overwrite_existing:
            end = offset + max(member_type.width, 1)
            self._members = [m for m in self._members if m.offset + max(m.type.width, 1) <= offset or m.offset >= end]
        self._members.append(StructureMember(member_type, name, offset, access, scope, bit_position, bit_width))

    def immutable_copy(self) -> Type:
        return Type(TypeClass.StructureTypeClass, self.width, alignment=self._alignment, members=self._members,
                    variant=self._variant, packed=self._packed, const=self._const, volatile=self._volatile,
                    inserts=self.inserts)


# --------------------------------------------------------------------------- core objects


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class Platform:
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        if not isinstance(addr, int) or not 0 <= addr < 1 << 64:
            raise OverflowError("symbol addresses are unsigned 64-bit integers")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None) -> None:
        self._start = start
        self._length = length
        self._data_length = length if data_length is None else data_length  # test setup: the file-backed part
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return self._length

    @property
    def end(self) -> int:
        return self._start + self._length


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "") -> None:
        self.filename = filename
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id


class CoreDataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self._address = address
        self._type = type_obj
        self._auto_discovered = auto_discovered

    @property
    def address(self) -> int:
        return self._address

    @property
    def type(self) -> Type:
        return self._type

    @property
    def auto_discovered(self) -> bool:
        return self._auto_discovered


class DataVariable(CoreDataVariable):
    pass


class DataVariableAndName(CoreDataVariable):
    def __init__(self, addr: int, var_type: Type, var_name: str, auto_discovered: bool) -> None:
        super().__init__(addr, var_type, auto_discovered)
        self.name = var_name


@dataclass
class DebugFunctionInfo:
    address: Optional[int] = None
    short_name: Optional[str] = None
    full_name: Optional[str] = None
    raw_name: Optional[str] = None
    function_type: Optional[Type] = None
    platform: Any = None
    components: List[str] = field(default_factory=list)
    local_variables: List[Any] = field(default_factory=list)


class DebugInfo:
    """What debug-info parsers (DWARF, PDB, ...) provided for a view; tests fill it with the real add_* calls."""

    def __init__(self, handle: Any = None) -> None:
        self._functions: List[DebugFunctionInfo] = []
        self._data_variables: List[DataVariableAndName] = []

    @property
    def functions(self) -> Iterator[DebugFunctionInfo]:
        return iter(list(self._functions))

    @property
    def data_variables(self) -> Iterator[DataVariableAndName]:
        return iter(list(self._data_variables))

    def add_function(self, new_func: DebugFunctionInfo) -> bool:
        if not isinstance(new_func, DebugFunctionInfo):
            raise ValueError("add_function needs a DebugFunctionInfo")
        self._functions.append(new_func)
        return True

    def add_data_variable(self, address: int, new_type: Type, name: Optional[str] = None,
                          components: Optional[List[str]] = None) -> bool:
        if not isinstance(address, int) or not isinstance(new_type, Type):
            return False
        self._data_variables.append(DataVariableAndName(address, new_type, name or "", True))
        return True

    def get_data_variables_by_address(self, address: int) -> List[Tuple[str, str, Type]]:
        return [("test parser", var.name, var.type) for var in self._data_variables if var.address == address]


class Function:
    def __init__(self, view: "BinaryView", start: int, calling_convention: Optional[CallingConvention] = None) -> None:
        self._view = view
        self._start = start
        self._calling_convention = calling_convention if calling_convention is not None else CallingConvention()
        self._type: Optional[Type] = None
        self._pending: Optional[Type] = None
        self._user_type = False
        self.set_type_hook: Optional[Callable[[Type], None]] = None

    @property
    def view(self) -> "BinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def symbol(self) -> CoreSymbol:
        found = self._view.get_symbol_at(self._start)
        return found if found is not None else CoreSymbol(SymbolType.FunctionSymbol, self._start,
                                                          f"sub_{self._start:x}", auto=True)

    @property
    def name(self) -> str:
        return self.symbol.name

    @property
    def calling_convention(self) -> Optional[CallingConvention]:
        return self._calling_convention

    @property
    def type(self) -> Optional[Type]:
        """The analysis' type of the function: a user type shows here only after the view's analysis ran."""
        return self._type

    @property
    def has_user_type(self) -> bool:
        return self._user_type

    def set_user_type(self, value: Any) -> None:
        value = _check_type(value, "set_user_type")
        if value.type_class != TypeClass.FunctionTypeClass:
            raise TypeError("a function's type must be a function type")
        if self.set_type_hook is not None:
            self.set_type_hook(value)
        self._view.mutations.append(("function_type", self._start))
        self._pending = value
        self._user_type = True

    def _analyze(self) -> None:
        if self._pending is not None:
            self._type, self._pending = self._pending, None

    def set_auto_type_for_test(self, value: Type) -> None:
        """Test helper (not part of the real API): a type from analysis or debug info."""
        self._type = value
        self._pending = None
        self._user_type = False

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


class BinaryView:
    """Bytearray-backed view with the subset of ``BinaryView`` used by the plugin."""

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 segments: Optional[Sequence[Segment]] = None, sections: Optional[Sequence[Section]] = None,
                 view_type: str = "ELF", filename: str = "sample.bin",
                 parent_view: Optional["BinaryView"] = None) -> None:
        self._data = bytearray(data)
        self._start = start
        self.arch = arch if arch is not None else Architecture()
        self.view_type = view_type
        self.file = FileMetadata(filename)
        self.parent_view = parent_view
        self._segments = list(segments) if segments is not None else [Segment(start, len(data))]
        self._sections = {s.name: s for s in (sections or [])}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self.user_types: Dict[QualifiedName, Type] = {}
        self.auto_types: Dict[QualifiedName, Type] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.undo_groups = 0
        self.open_undo: Optional[str] = None
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.reverted = 0
        self.define_types_hook: Optional[Callable[[List[tuple]], None]] = None
        self.define_type_hook: Optional[Callable[[Any, Type], None]] = None
        self.data_var_hook: Optional[Callable[[int, Type], None]] = None
        self.bulk_calls: List[int] = []
        self._snapshots: List[tuple] = []
        self._debug_info = DebugInfo()

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        functions = {a: (f._type, f._pending, f._user_type) for a, f in self._functions.items()}
        return (dict(self._user_symbols), dict(self.user_types), dict(self.data_vars), dict(self._metadata),
                functions)

    def _restore(self, snap: tuple) -> None:
        self._user_symbols, self.user_types, self.data_vars, self._metadata, functions = snap
        for addr, (func_type, pending, user) in functions.items():
            function = self._functions[addr]
            function._type, function._pending, function._user_type = func_type, pending, user
        self.reverted += 1

    # -- analysis (user function types become the analysis' types)
    def update_analysis(self) -> None:
        for function in self._functions.values():
            function._analyze()

    def update_analysis_and_wait(self) -> None:
        self.update_analysis()

    @property
    def debug_info(self) -> DebugInfo:
        return self._debug_info

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    def __len__(self) -> int:
        return len(self._data)

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    def read(self, addr: int, length: int) -> bytes:
        if not isinstance(addr, int) or not isinstance(length, int) or length < 0:
            raise TypeError("read needs an address and a length")
        self.reads.append((addr, length))
        lo = max(addr, self._start) - self._start
        hi = min(addr + length, self.end) - self._start
        return bytes(self._data[lo:hi]) if hi > lo and addr >= self._start else b""

    def is_valid_offset(self, addr: int) -> bool:
        return any(s.start <= addr < s.end for s in self._segments)

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments)

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    # -- functions
    def add_fake_function(self, start: int, name: Optional[str] = None,
                          calling_convention: Optional[CallingConvention] = None) -> Function:
        """Test helper (not part of the real API): a function found by analysis, optionally named."""
        func = Function(self, start, calling_convention)
        self._functions[start] = func
        if name is not None:
            self._auto_symbols[start] = CoreSymbol(SymbolType.FunctionSymbol, start, name, auto=True)
        return func

    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[Function]:
        return self._functions.get(addr)

    def get_functions_by_name(self, name: str, plat: Any = None,
                              ordered_filter: Optional[List[SymbolType]] = None) -> List[Function]:
        return [f for a, f in sorted(self._functions.items()) if f.symbol.name == name]

    # -- symbols
    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        return self._user_symbols.get(addr) or self._auto_symbols.get(addr)

    def get_symbols_by_name(self, name: str, namespace: Any = None,
                            ordered_filter: Optional[List[SymbolType]] = None) -> List[CoreSymbol]:
        found = list(self._user_symbols.values()) + [s for a, s in self._auto_symbols.items()
                                                     if a not in self._user_symbols]
        return [s for s in found if s.name == name]

    def get_symbols_of_type(self, sym_type: SymbolType, start: Optional[int] = None, length: Optional[int] = None,
                            namespace: Any = None) -> List[CoreSymbol]:
        found = list(self._user_symbols.values()) + [s for a, s in self._auto_symbols.items()
                                                     if a not in self._user_symbols]
        end = None if start is None or length is None else start + length
        return [s for s in found if s.type == sym_type and (start is None or s.address >= start) and
                (end is None or s.address < end)]

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(md))

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        self.undo_groups += 1
        self.open_undo = "transaction"
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        finally:
            self.open_undo = None

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.open_undo = f"undo-{self.undo_groups}"
        self._snapshots.append(self._snapshot())
        return self.open_undo

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        self.open_undo = None
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        self.open_undo = None
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types
    def _check_name(self, name: Any) -> QualifiedName:
        if not isinstance(name, (str, QualifiedName)) or not str(name):
            raise TypeError(f"type names are non-empty strings: {name!r}")
        return QualifiedName(name)

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if not isinstance(type_obj, Type):
            raise TypeError("define_user_type needs an immutable Type")
        qualified = self._check_name(name)
        if self.define_type_hook is not None:
            self.define_type_hook(qualified, type_obj)
        self.user_types[qualified] = type_obj
        self.mutations.append(("type", str(qualified)))

    def define_user_types(self, types: Sequence[Tuple[Any, Any]], progress_func: Optional[Callable]) -> None:
        checked = []
        for name, type_obj in types:
            if not isinstance(type_obj, Type):
                raise AttributeError("'TypeBuilder' object has no attribute 'handle'")
            checked.append((self._check_name(name), type_obj))
        self.bulk_calls.append(len(checked))
        if self.define_types_hook is not None:
            self.define_types_hook(checked)
        total = len(checked)
        for index, (name, type_obj) in enumerate(checked):
            if progress_func is not None and not progress_func(index, total):
                return
            self.user_types[name] = type_obj
            self.mutations.append(("type", str(name)))
        if progress_func is not None:
            progress_func(total, total)

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        qualified = QualifiedName(name)
        return self.user_types.get(qualified) or self.auto_types.get(qualified)

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, (Type, TypeBuilder)):
            raise TypeError("define_user_data_var needs a Type")
        var_type = var_type.immutable_copy()
        if self.data_var_hook is not None:
            self.data_var_hook(addr, var_type)
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    # -- reports
    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView
