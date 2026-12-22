"""The Markdown and plain-text reports, text escaping, and the ownership state stored in the view.

Every name that comes from the input goes through :func:`plain` (no control
characters, bounded length) and, in Markdown, :func:`md_escape` (no Markdown
or HTML markup), so a crafted name cannot break the report.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from .model import KIND_NAMES, LINKAGE_NAMES, NR_KINDS, Btf
from .plan import ImportPlan, VarDecl, describe

__all__ = ["STATE_FORMAT", "STATE_KEY", "STATE_VERSION", "ApplyCounts", "OwnedState", "clone_base", "clone_line",
           "markdown_report", "md_escape", "plain", "plaintext_report", "read_state", "state_value"]

STATE_KEY = "btf_import.state"
STATE_FORMAT = "btf-import-state"
STATE_VERSION = 1
MAX_TEXT = 200
#: Rows of the per-CPU table, warnings, and names listed per section of the report.
MAX_PERCPU_ROWS = 500
MAX_WARNINGS_SHOWN = 50
MAX_LISTED = 100
#: The report section that lists functions the view has only as compiler clones.
CLONES_HEADING = "Functions present only as compiler clones (not typed)"
#: How the report says each kind (0 to 22) is used.
KIND_FATE = ("ignored", "base types", "pointers", "arrays", "defined", "defined", "defined", "named references",
             "defined", "qualifiers", "qualifiers", "dropped", "prototypes", "function types", "variables",
             "variables", "base types", "counted only", "counted only (dropped)", "defined", "counted only",
             "counted only", "counted only")
#: Characters escaped with a backslash in Markdown (``<``, ``>`` and ``&`` become HTML entities).
_MD_SPECIAL = frozenset("\\`*_[]|#")
#: The suffixes GCC gives the clones it makes of a function (``.isra.0``, ``.constprop.1``, ``.part.0``, ``.cold``).
_CLONE_SUFFIX = re.compile(r"(?:\.(?:isra|constprop|part|cold)(?:\.[0-9]+)?)+")
#: Clone names shown per function in the report, at most.
MAX_CLONES_SHOWN = 4


def plain(text: Any, limit: int = MAX_TEXT) -> str:
    """``text`` on one line: control and format characters become spaces, at most ``limit`` characters."""
    value = str(text)
    if len(value) > 4 * limit:
        value = value[:4 * limit]
    cleaned = "".join(" " if unicodedata.category(c) in ("Cc", "Cf", "Zl", "Zp") else c for c in value)
    if len(cleaned) > limit:
        cleaned = cleaned[:max(0, limit - 3)] + "..."
    return cleaned


def md_escape(text: Any, limit: int = MAX_TEXT) -> str:
    """``text`` made safe for a Markdown paragraph or table cell (markup characters are escaped)."""
    out = []
    for char in plain(text, limit):
        if char == "&":
            out.append("&amp;")
        elif char == "<":
            out.append("&lt;")
        elif char == ">":
            out.append("&gt;")
        elif char in _MD_SPECIAL:
            out.append("\\" + char)
        else:
            out.append(char)
    return "".join(out)


def clone_base(name: str) -> Optional[str]:
    """The function a compiler clone name was made from (``foo`` for ``foo.isra.0`` or ``foo.part.0.cold``), else None."""
    dot = name.find(".")
    if dot <= 0 or len(name) > 4 * MAX_TEXT:
        return None
    return name[:dot] if _CLONE_SUFFIX.fullmatch(name, dot) else None


def clone_line(name: str, clones: Sequence[str]) -> str:
    """One report entry: a function missing from the view and the compiler clones of it that the view has."""
    unique = sorted(set(clones))
    shown = ", ".join(unique[:MAX_CLONES_SHOWN])
    more = f" and {len(unique) - MAX_CLONES_SHOWN} more" if len(unique) > MAX_CLONES_SHOWN else ""
    return f"{name} (as {shown}{more})"


@dataclass
class ApplyCounts:
    """What applying a plan did (filled by the Binary Ninja adapter; all zero for a report without changes)."""

    applied: bool = False
    types_defined: int = 0
    types_kept: int = 0
    types_failed: int = 0
    prototypes_applied: int = 0
    prototypes_kept: int = 0
    prototypes_missing: int = 0
    prototypes_failed: int = 0
    variables_typed: int = 0
    variables_kept: int = 0
    variables_failed: int = 0
    symbols_defined: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False
    #: Functions with a prototype that matched a function of the view (applied or not).
    functions_found: int = 0
    #: Variables whose address in the view is known (typed or not).
    variables_mapped: int = 0
    #: Imported kernel functions (a module's external symbols) found by name, typed, kept and failed.
    externs_found: int = 0
    externs_typed: int = 0
    externs_kept: int = 0
    externs_failed: int = 0
    kept_types: List[str] = field(default_factory=list)
    missing_functions: List[str] = field(default_factory=list)
    unmapped: List[VarDecl] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    #: Of the functions missing from the view, those it has only as compiler clones (not typed), and their entries.
    clones_only: int = 0
    clone_functions: List[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        names = ("types_defined", "types_kept", "types_failed", "prototypes_applied", "prototypes_kept",
                 "prototypes_missing", "prototypes_failed", "variables_typed", "variables_kept", "variables_failed",
                 "symbols_defined", "errors")
        return {name: int(getattr(self, name)) for name in names}


@dataclass(frozen=True)
class OwnedState:
    """What an earlier run of the plugin defined in a view, with a fingerprint of each item as it left it.

    An item is replaced by the next run only while its fingerprint still
    matches; a type, prototype or variable changed since is left alone.
    """

    types: Mapping[str, int] = field(default_factory=dict)
    functions: Mapping[int, int] = field(default_factory=dict)
    variables: Mapping[int, int] = field(default_factory=dict)
    source: str = ""


def _u32(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 1 << 32


def _u64(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 1 << 64


def state_value(source: str, owned_types: Mapping[str, int], function_addrs: Mapping[int, int],
                variable_addrs: Mapping[int, int], counts: ApplyCounts) -> dict:
    """The versioned summary stored under :data:`STATE_KEY`: ``[name or address, fingerprint]`` pairs."""
    return {
        "format": STATE_FORMAT,
        "version": STATE_VERSION,
        "source": plain(source),
        "types": [[str(name), int(fp)] for name, fp in sorted(owned_types.items()) if _u32(fp)],
        "functions": [[int(a), int(fp)] for a, fp in sorted(function_addrs.items()) if _u64(a) and _u32(fp)],
        "variables": [[int(a), int(fp)] for a, fp in sorted(variable_addrs.items()) if _u64(a) and _u32(fp)],
        "counts": counts.as_dict(),
    }


def _pairs(value: Any, key_ok) -> dict:
    result = {}
    if not isinstance(value, (list, tuple)):
        return result
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 2 and key_ok(item[0]) and _u32(item[1]):
            result[item[0]] = item[1]
    return result


def read_state(value: Any) -> OwnedState:
    """The ownership recorded by an earlier run; missing, corrupt or newer state means "nothing owned"."""
    if not isinstance(value, dict) or value.get("format") != STATE_FORMAT:
        return OwnedState()
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= STATE_VERSION:
        return OwnedState()
    source = value.get("source")
    return OwnedState(_pairs(value.get("types"), lambda k: isinstance(k, str)),
                      _pairs(value.get("functions"), _u64), _pairs(value.get("variables"), _u64),
                      source if isinstance(source, str) else "")


# --------------------------------------------------------------------------- report rows


def _header_rows(btf: Btf) -> List[Tuple[str, str]]:
    h = btf.header
    rows = [("Byte order", "big endian" if h.big_endian else "little endian"),
            ("Header length", f"{h.hdr_len} bytes" + (" (with the layout section field)" if h.hdr_len >= 32 else "")),
            ("Type section", f"{h.type_len} bytes"), ("String section", f"{h.str_len} bytes"),
            ("Layout section", f"{h.layout_len // 4} entries" if h.layout_len else "none"),
            ("Types", f"{btf.count} (ids {btf.first_id} to {btf.last_id})" if btf.count else "0")]
    if btf.base is not None:
        rows.append(("Base", f"{btf.base.count} types (split BTF on top of it)"))
    return rows


def _kind_rows(btf: Btf) -> List[Tuple[str, str, str]]:
    stats = btf.stats
    rows = [(KIND_NAMES[kind], str(stats.count(kind)), KIND_FATE[kind])
            for kind in range(1, NR_KINDS) if stats.count(kind)]
    rows += [(f"kind {kind} (unknown)", str(count), "skipped through the layout section")
             for kind, count in stats.unknown]
    if stats.bitfields:
        rows.append(("Bitfield members", str(stats.bitfields), "defined with bit positions and widths"))
    if stats.locsec_sites:
        rows.append(("LOCSEC inline sites", str(stats.locsec_sites), "counted only"))
    for tag, count in stats.type_tags:
        rows.append((f"TYPE_TAG {plain(tag, 40)}", str(count), "dropped"))
    return rows


def _summary_rows(plan: ImportPlan, counts: ApplyCounts) -> List[Tuple[str, str]]:
    defined = ", ".join(f"{n} {cls}" for cls, n in plan.type_counts if n) or "none"
    rows = [("Types planned", f"{len(plan.types)} ({defined})")]
    if counts.applied:
        rows += [("Types defined", str(counts.types_defined)),
                 ("Existing definitions kept", str(counts.types_kept)),
                 ("Types that failed", str(counts.types_failed))]
    rows += [("Prototypes planned", str(len(plan.prototypes))),
             ("Functions found by name", str(counts.functions_found)),
             ("Functions missing from the view", str(counts.prototypes_missing))]
    if counts.clones_only:
        rows += [("Of these, present only as compiler clones (not typed)", str(counts.clones_only))]
    rows += [("Names with differing prototypes (skipped)", str(len(plan.ambiguous)))]
    if counts.applied:
        rows += [("Prototypes applied", str(counts.prototypes_applied)),
                 ("Existing function types kept", str(counts.prototypes_kept)),
                 ("Prototypes that failed", str(counts.prototypes_failed))]
    rows += [("Variables planned", str(len(plan.variables))),
             ("Variables found in the view", str(counts.variables_mapped)),
             ("Variables not mapped", str(len(counts.unmapped)))]
    if counts.applied:
        rows += [("Variables typed", str(counts.variables_typed)),
                 ("Existing data variables kept", str(counts.variables_kept)),
                 ("Variables that failed", str(counts.variables_failed)),
                 ("Symbols defined", str(counts.symbols_defined))]
    if plan.externs or counts.externs_found:
        rows += [("Imported kernel functions planned", str(len(plan.externs))),
                 ("Imported kernel functions found by name", str(counts.externs_found))]
        if counts.applied:
            rows += [("Imported kernel functions typed", str(counts.externs_typed)),
                     ("Existing types of imported functions kept", str(counts.externs_kept)),
                     ("Imported kernel functions that failed", str(counts.externs_failed))]
    if plan.named_only:
        rows += [("Kernel types referenced by name only", str(len(plan.named_only)))]
    rows += [("Pointer size", f"{plan.ptr_size} bytes (from the {plan.ptr_size_source})")]
    return rows


def _status(counts: ApplyCounts) -> str:
    if counts.cancelled:
        return ("Cancelled; every change of this run was undone." if counts.reverted else
                "Cancelled; the changes made so far are kept (use Undo to revert them).")
    if counts.applied:
        return "Applied to the view as one undo step."
    return "Report only: nothing in the view was changed."


def _percpu(counts: ApplyCounts) -> List[VarDecl]:
    rows = sorted(counts.unmapped, key=lambda v: (v.section, v.offset if v.offset is not None else -1, v.name))
    return rows[:MAX_PERCPU_ROWS]


def _listed(items: Sequence[str]) -> Tuple[List[str], int]:
    return list(items[:MAX_LISTED]), max(0, len(items) - MAX_LISTED)


def markdown_report(title: str, source: str, btf: Btf, plan: ImportPlan, counts: Optional[ApplyCounts] = None) -> str:
    counts = counts or ApplyCounts()
    out = [f"# {md_escape(title)}", "", _status(counts), "", "## Source", "", f"- Input: {md_escape(source)}"]
    if btf.base is not None:
        out.append("- Split BTF: only its own types and the base types they use are defined.")
    for note in counts.notes[:MAX_LISTED]:
        out.append(f"- {md_escape(note)}")
    out += ["", "## Header", "", "| Field | Value |", "|---|---|"]
    out += [f"| {md_escape(k)} | {md_escape(v)} |" for k, v in _header_rows(btf)]
    out += ["", "## Kinds", "", "| Kind | Count | Use |", "|---|---:|---|"]
    out += [f"| {md_escape(k)} | {c} | {md_escape(u)} |" for k, c, u in _kind_rows(btf)]
    out += ["", "## Summary", "", "| | Count |", "|---|---:|"]
    out += [f"| {md_escape(k)} | {md_escape(v)} |" for k, v in _summary_rows(plan, counts)]
    if counts.errors:
        out += ["", f"{counts.errors} API calls failed; the first ones are in the log."]
    sections = [("Existing definitions kept", counts.kept_types),
                ("Functions missing from the view", counts.missing_functions),
                (CLONES_HEADING, counts.clone_functions),
                ("Names with differing prototypes", list(plan.ambiguous)),
                ("Kernel types referenced by name only", list(plan.named_only))]
    for heading, names in sections:
        if names:
            shown, more = _listed(names)
            out += ["", f"## {heading}", "", ", ".join(md_escape(n, 120) for n in shown)]
            if more:
                out.append(f"\nand {more} more.")
    if plan.renamed:
        out += ["", "## Renamed", "", "| Kind | BTF name | Binary Ninja name |", "|---|---|---|"]
        out += [f"| {md_escape(kind)} | {md_escape(old)} | {md_escape(new)} |"
                for kind, old, new in plan.renamed[:MAX_LISTED]]
        if len(plan.renamed) > MAX_LISTED:
            out.append(f"\nand {len(plan.renamed) - MAX_LISTED} more.")
    if plan.skipped:
        out += ["", "## Skipped", "", "| What | Name | Why |", "|---|---|---|"]
        out += [f"| {md_escape(what)} | {md_escape(name)} | {md_escape(why)} |"
                for what, name, why in plan.skipped[:MAX_LISTED]]
        if len(plan.skipped) > MAX_LISTED:
            out.append(f"\nand {len(plan.skipped) - MAX_LISTED} more.")
    rows = _percpu(counts)
    if rows:
        out += ["", "## Variables not mapped", "",
                "These variables have no address in the view, for example per-CPU variables when the view does "
                "not map `.data..percpu` at its link address (many x86-64 kernels link it at 0).", "",
                "| Section | Offset | Name | Type |", "|---|---:|---|---|"]
        out += [f"| {md_escape(v.section)} | {_offset(v)} | {md_escape(v.name)} | {md_escape(describe(v.type))} |"
                for v in rows]
        if len(counts.unmapped) > len(rows):
            out.append(f"\nand {len(counts.unmapped) - len(rows)} more.")
    if plan.warnings:
        out += ["", "## Warnings", ""]
        out += [f"- {md_escape(w)}" for w in plan.warnings[:MAX_WARNINGS_SHOWN]]
        if len(plan.warnings) > MAX_WARNINGS_SHOWN:
            out.append(f"- and {len(plan.warnings) - MAX_WARNINGS_SHOWN} more")
    return "\n".join(out) + "\n"


def _offset(var: VarDecl) -> str:
    return f"{var.offset:#x}" if var.offset is not None else "unknown"


def plaintext_report(title: str, source: str, btf: Btf, plan: ImportPlan,
                     counts: Optional[ApplyCounts] = None) -> str:
    counts = counts or ApplyCounts()
    out = [plain(title), _status(counts), "", f"Input: {plain(source)}"]
    out += [f"  {plain(note)}" for note in counts.notes[:MAX_LISTED]]
    out += ["", "Header:"] + [f"  {k}: {plain(v)}" for k, v in _header_rows(btf)]
    out += ["", "Kinds:"] + [f"  {k}: {c} ({u})" for k, c, u in _kind_rows(btf)]
    out += ["", "Summary:"] + [f"  {k}: {plain(v)}" for k, v in _summary_rows(plan, counts)]
    for heading, names in (("Existing definitions kept", counts.kept_types),
                           ("Functions missing from the view", counts.missing_functions),
                           (CLONES_HEADING, counts.clone_functions),
                           ("Names with differing prototypes", list(plan.ambiguous)),
                           ("Kernel types referenced by name only", list(plan.named_only))):
        if names:
            shown, more = _listed(names)
            out += ["", f"{heading}:"] + [f"  {plain(n)}" for n in shown] + ([f"  and {more} more"] if more else [])
    if plan.renamed:
        out += ["", "Renamed:"] + [f"  {kind} {plain(old)} -> {plain(new)}" for kind, old, new in
                                   plan.renamed[:MAX_LISTED]]
        if len(plan.renamed) > MAX_LISTED:
            out.append(f"  and {len(plan.renamed) - MAX_LISTED} more")
    if plan.skipped:
        out += ["", "Skipped:"] + [f"  {what} {plain(name)}: {plain(why)}" for what, name, why in
                                   plan.skipped[:MAX_LISTED]]
        if len(plan.skipped) > MAX_LISTED:
            out.append(f"  and {len(plan.skipped) - MAX_LISTED} more")
    rows = _percpu(counts)
    if rows:
        out += ["", "Variables not mapped:"]
        out += [f"  {plain(v.section)} {_offset(v)} {plain(v.name)} : {plain(describe(v.type))}" for v in rows]
        if len(counts.unmapped) > len(rows):
            out.append(f"  and {len(counts.unmapped) - len(rows)} more")
    if plan.warnings:
        out += ["", "Warnings:"] + [f"  {plain(w)}" for w in plan.warnings[:MAX_WARNINGS_SHOWN]]
        if len(plan.warnings) > MAX_WARNINGS_SHOWN:
            out.append(f"  and {len(plan.warnings) - MAX_WARNINGS_SHOWN} more")
    return "\n".join(out) + "\n"


def linkage_name(linkage: int) -> str:
    return LINKAGE_NAMES[linkage] if 0 <= linkage < len(LINKAGE_NAMES) else str(linkage)
