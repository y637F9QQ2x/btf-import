"""Plugin registration (commands, settings) and the command implementations.

Every command runs as a cancellable background task; only one task runs per
view at a time.  The changes of one import are a single undo step.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple, Union

import binaryninja as bn

from . import bn_adapter as adapter
from .core import locate
from .core.errors import AnalysisCancelled, ParseError
from .core.plan import build_plan
from .core.report import ApplyCounts, markdown_report, plain, plaintext_report

__all__ = ["COMMANDS", "MENU", "SETTINGS", "SETTINGS_GROUP", "ImportTask", "Options", "import_from_file",
           "import_from_view", "register", "show_report_command"]

MENU = "BTF Type Import"
SETTINGS_GROUP = "btf_import"
FILE_FILTER = "BTF, ELF or archive (*)"
#: Longest message (from input-derived text) logged or shown at once.
MAX_MESSAGE = 2000
#: Notes about the input (base used, other blobs found, size mismatches) also written to the log.
MAX_LOGGED_NOTES = 20

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("baseFile", {
        "title": "Base BTF file",
        "type": "string",
        "default": "",
        "description": ("The kernel BTF that split BTF (a kernel module's .BTF) extends: a vmlinux, a raw "
                        "/sys/kernel/btf/vmlinux copy or a BTFHub archive. A module without .BTF.base needs it (when "
                        "empty the import asks for the file); a module with .BTF.base is relocated onto it so the "
                        "kernel types it uses are defined in full."),
    }),
    ("searchView", {
        "title": "Search the view for BTF",
        "type": "boolean",
        "default": True,
        "description": ("When the file has no .BTF section and no __start_BTF/__stop_BTF symbols, search the "
                        "view's bytes for BTF headers (raw kernel Images and memory dumps)."),
    }),
    ("applyPrototypes", {
        "title": "Apply function prototypes",
        "type": "boolean",
        "default": True,
        "description": "Set the BTF prototype of every function whose name matches a BTF FUNC exactly.",
    }),
    ("typeVariables", {
        "title": "Type variables",
        "type": "boolean",
        "default": True,
        "description": ("Type the variables of the BTF DATASECs (per-CPU variables included) where the view "
                        "maps them, and name them where no symbol exists."),
    }),
    ("replaceExisting", {
        "title": "Replace existing definitions",
        "type": "boolean",
        "default": False,
        "description": ("Also replace the types already in the view (debug information's included) and the "
                        "function types and data variables that you, another plugin or debug information set. What an "
                        "earlier import defined, and nobody changed since, is always replaced."),
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after an import.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    base_file: str = ""
    search_view: bool = True
    apply_prototypes: bool = True
    type_variables: bool = True
    replace_existing: bool = False
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read_bool(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return bool(_DEFAULTS[name])

        def read_string(name: str) -> str:
            try:
                if not settings.contains(_key(name)):
                    return str(_DEFAULTS[name])
                return str(settings.get_string(_key(name), bv) or "").strip()
            except Exception:
                return str(_DEFAULTS[name])

        return cls(base_file=read_string("baseFile"), search_view=read_bool("searchView"),
                   apply_prototypes=read_bool("applyPrototypes"), type_variables=read_bool("typeVariables"),
                   replace_existing=read_bool("replaceExisting"), show_report=read_bool("showReport"))

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(apply_prototypes=self.apply_prototypes, type_variables=self.type_variables,
                                    replace_existing=self.replace_existing)


def _file_name(bv) -> str:
    text = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return text.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, make: Union["_Task", Callable[[], "_Task"]]) -> Optional["_Task"]:
    """Start a task unless another task of this plugin is running on ``bv``.

    ``make`` builds the task and is called only once the per-view guard is
    held: creating a background task begins it in Binary Ninja's status bar,
    and only ``finish()`` ends it, so no task is created that will not run.
    A task passed in already built is finished when it cannot start.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        if isinstance(make, _Task):
            make.finish()
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    task: Optional[_Task] = None
    try:
        task = make if isinstance(make, _Task) else make()
        task.guard = key
        task.start()
    except Exception:
        if task is not None:
            task.finish()
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        raise
    return task


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False
        self.error: Optional[str] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def _stop_if_cancelled(self, where: str) -> None:
        if self._cancelled():
            raise AnalysisCancelled(f"cancelled while {where}")

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled as exc:
            adapter.log("warn", f"cancelled: {exc}")
        except ParseError as exc:
            self.error = str(exc)
            _notify(plain(f"{_file_name(self.bv)}: {exc}", MAX_MESSAGE), level="error")
        except Exception:
            self.error = "internal error"
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


class ImportTask(_Task):
    """Find BTF (in the view or the file ``path``), plan the import, and apply it (``apply``) or only report it."""

    def __init__(self, bv, source: str = "view", path: Optional[str] = None, apply: bool = True,
                 options: Optional[Options] = None) -> None:
        if source not in ("view", "file"):
            raise ValueError("source is 'view' or 'file'")  # before the background task exists
        super().__init__(bv, "importing BTF" if apply else "reading BTF", options)
        self.source = source
        self.path = path
        self.apply = apply
        self.counts: Optional[ApplyCounts] = None
        self.plan = None
        self.btf = None

    def _base(self, inp: locate.BtfInput, notes: List[str]) -> Optional[bytes]:
        if inp.base is not None:
            notes.append("Base: the input's own .BTF.base (distilled base)")
            if not self.options.base_file:
                notes.append("The distilled base has the kernel types' sizes but not their members: they are "
                             "referenced by name only. Import the kernel's BTF first, or set btf_import.baseFile "
                             "to it, to have them defined.")
                return None
            try:
                full = adapter.read_file_btf(self.options.base_file, cancelled=self._cancelled)
            except ParseError as exc:
                notes.append(f"Base file: {exc}; the distilled base is used as it is")
                return None
            notes.append(f"Base file: {full.origin}")
            notes += [f"Base file: {warning}" for warning in full.warnings]
            return full.main
        if not locate.needs_base(inp, self._cancelled):
            return None
        path = self.options.base_file
        if not path:
            if not adapter.ui_enabled():
                raise ParseError("this is split BTF (a kernel module's), which needs its kernel's BTF as a base: set "
                                 "btf_import.baseFile to the kernel's vmlinux, a copy of /sys/kernel/btf/vmlinux or "
                                 "a BTFHub archive")
            path = bn.get_open_filename_input("Base BTF of this kernel module (the kernel's vmlinux or its BTF)",
                                              FILE_FILTER)
            if not path:
                raise AnalysisCancelled("no base BTF was chosen")
        base = adapter.read_file_btf(str(path), cancelled=self._cancelled)
        notes.append(f"Base: {base.origin}")
        notes += [f"Base: {warning}" for warning in base.warnings]
        return base.main

    def _run(self) -> None:
        self._progress("Locating BTF")
        notes: List[str] = []
        if self.source == "file":
            inp = adapter.read_file_btf(str(self.path), cancelled=self._cancelled)
        else:
            inp, found_notes = adapter.read_view_btf(self.bv, search=self.options.search_view,
                                                     cancelled=self._cancelled, progress=self._progress)
            notes += found_notes
        notes += list(inp.warnings)
        notes += [f"Also found: {c.label}" for c in inp.candidates[:16]]
        base = self._base(inp, notes)
        self._progress("Parsing BTF")
        btf = locate.load(inp, base, self._cancelled, notes)
        self._progress("Planning the import")
        split = btf.base is not None
        plan = build_plan(btf, ptr_size_hint=adapter.view_pointer_size(self.bv), split_only=split,
                          should_cancel=self._cancelled, extern_names=adapter.extern_names(self.bv) if split else None,
                          arch_hint=adapter.view_arch_name(self.bv))
        self._stop_if_cancelled("planning the import")
        if self.apply:
            counts = adapter.apply_plan(self.bv, plan, self.options.apply_options(), source=inp.origin,
                                        cancelled=self._cancelled, progress=self._progress)
        else:
            self._progress("Looking up functions and variables")
            counts = adapter.preview_counts(self.bv, plan, cancelled=self._cancelled, progress=self._progress)
            self._stop_if_cancelled("preparing the report")  # a report the user cancelled is not shown
        counts.notes[:0] = notes
        for note in counts.notes[:MAX_LOGGED_NOTES]:
            adapter.log("info", plain(note, MAX_MESSAGE))
        self.btf, self.plan, self.counts = btf, plan, counts
        name = plain(_file_name(self.bv))
        origin = plain(inp.origin, MAX_MESSAGE)
        if counts.cancelled:
            adapter.log("warn", f"{name}: the import was cancelled")
        elif self.apply:
            adapter.log("info", f"{name}: {counts.types_defined} types defined, {counts.prototypes_applied} "
                                f"prototypes and {counts.variables_typed} variables applied from {origin}")
        else:
            adapter.log("info", f"{name}: {len(plan.types)} types, {len(plan.prototypes)} prototypes and "
                                f"{len(plan.variables)} variables in {origin} (no changes made)")
        if self.options.show_report:
            title = f"{MENU}: {name}"
            adapter.show_report(self.bv, title, markdown_report(title, inp.origin, btf, plan, counts),
                                plaintext_report(title, inp.origin, btf, plan, counts))
        self.completed = not counts.cancelled


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def _need_view(bv, command: str) -> None:
    if bv is None:
        raise ValueError(f"{command} needs an open view")


def import_from_view(bv) -> Optional[ImportTask]:
    """Command: find the view's BTF and apply it."""
    _need_view(bv, "Import BTF from View")
    return _launch(bv, lambda: ImportTask(bv, "view"))  # type: ignore[return-value]


def import_from_file(bv) -> Optional[ImportTask]:
    """Command: ask for a BTF file (raw, ELF, gzip, xz, tar) and apply it to the view."""
    _need_view(bv, "Import BTF from File")
    path = bn.get_open_filename_input("BTF to import (raw BTF, vmlinux, .ko, eBPF .o, .gz, .xz, .tar)", FILE_FILTER)
    if not path:
        return None
    return _launch(bv, lambda: ImportTask(bv, "file", str(path)))  # type: ignore[return-value]


def show_report_command(bv) -> Optional[ImportTask]:
    """Command: read the view's BTF and report what an import would do, without changing the view."""
    _need_view(bv, "Show BTF Report")
    options = dataclasses.replace(Options.from_settings(bv), show_report=True)
    return _launch(bv, lambda: ImportTask(bv, "view", apply=False, options=options))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


COMMANDS = (
    ("Import BTF from View", "Apply the view's BTF: types, function prototypes and variables", import_from_view,
     _has_view),
    ("Import BTF from File...", "Apply the BTF of a file (raw BTF, ELF, gzip, xz or tar) to the view",
     import_from_file, _has_view),
    ("Show BTF Report (No Changes)", "Report the view's BTF and what an import would apply, without changes",
     show_report_command, _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for name, description, action, check in COMMANDS:
        bn.PluginCommand.register(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
