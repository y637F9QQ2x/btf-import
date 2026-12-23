"""Finding BTF: ELF sections, containers, and validated headers carved out of raw memory.

The view adapter reads the view in overlapping windows and hands each one to a
:class:`Carver`; every hit of the BTF magic is checked with
:func:`~.btf.probe_header` first and only then walked once with
:func:`~.btf.survey`, at most :data:`~.model.MAX_CANDIDATES` times per search
(only the blob that is chosen is parsed, by :func:`load`).  :func:`from_bytes`
searches the same way, with :func:`carve`, through file data that is not BTF,
ELF or a container (a raw arm64 ``Image`` or a memory dump) and through a
decompressed stream that is neither BTF nor ELF (an ``Image.gz``).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple, Union

from . import btf as btf_reader
from .archive import Budget, container_kind, decompressed_streams, unpack
from .elf import extract, find_sections
from .errors import AnalysisCancelled, LimitError, ParseError
from .model import MAX_BLOB, MAX_CANDIDATES, MAX_HEADER, Btf

__all__ = ["OVERLAP", "PREFIXES", "WINDOW", "BtfInput", "Candidate", "Carver", "carve", "choose", "from_bytes",
           "from_elf", "load", "needs_base", "scan_window", "validate"]

Data = Union[bytes, bytearray, memoryview]
ReadAt = Callable[[int, int], bytes]
ShouldCancel = Optional[Callable[[], bool]]

PREFIXES = (b"\x9f\xeb\x01\x00", b"\xeb\x9f\x01\x00")
#: Bytes the adapter reads per window, and how much consecutive windows overlap (a prefix minus one byte).
WINDOW = 4 << 20
OVERLAP = len(PREFIXES[0]) - 1
#: Magic hits checked with the cheap header probe per search, at most.
MAX_PROBES = 1 << 20
#: Magic hits probed between two cancellation polls.
PROBE_POLL = 1024
#: How the note of :func:`_carved` starts when the search found only split BTF.
SPLIT_ONLY = "only split BTF of kernel modules was found by searching: "


@dataclass(frozen=True, slots=True)
class Candidate:
    """A blob found while searching: where, how large, and whether it is a split blob."""

    address: Optional[int]
    size: int
    split: bool
    types: int
    label: str = ""


@dataclass(frozen=True)
class BtfInput:
    """The BTF to import: the main blob, its base when the input carries one, and where both came from."""

    main: bytes
    base: Optional[bytes]
    origin: str
    address: Optional[int] = None
    #: Other blobs the search found (listed in the report, not imported).
    candidates: Tuple[Candidate, ...] = ()
    #: What was left out while reading the input (ignored streams, unread or unusable members), for the log and report.
    warnings: Tuple[str, ...] = ()


def scan_window(window: Data, window_addr: int) -> Tuple[int, ...]:
    """Addresses of every BTF magic prefix inside one window (``bytes.find`` on that window only)."""
    data = bytes(window)
    hits = []
    for prefix in PREFIXES:
        start = 0
        while True:
            found = data.find(prefix, start)
            if found < 0:
                break
            hits.append(window_addr + found)
            start = found + 1
    return tuple(sorted(hits))


def _probe(read_at: ReadAt, address: int, region_end: int):
    available = region_end - address
    if available < 24:
        return None
    head = read_at(address, min(available, MAX_HEADER))
    header = btf_reader.probe_header(head or b"")
    if header is None or header.total_size > available or header.total_size > MAX_BLOB:
        return None
    return header


def validate(read_at: ReadAt, address: int, region_end: int, should_cancel: ShouldCancel = None,
             warnings: Optional[List[str]] = None) -> Optional[Candidate]:
    """The blob at ``address`` if its header is valid, it fits before ``region_end`` and it parses; else ``None``.

    A blob that is skipped only because it is over a limit (too many types or
    members) is still ``None``, and ``warnings`` (when given) says so.
    """
    header = _probe(read_at, address, region_end)
    if header is None:
        return None
    data = read_at(address, header.total_size) or b""
    if len(data) < header.total_size:
        return None
    try:
        count, split = btf_reader.survey(data, should_cancel)
        if not split:
            btf_reader.parse_header(data, split=False)  # a standalone blob's strings start with NUL
    except AnalysisCancelled:
        raise
    except LimitError as exc:
        if warnings is not None:
            warnings.append(f"BTF at {address:#x} skipped: {exc}")
        return None
    except ParseError:
        return None
    kind = "split BTF" if split else "BTF"
    return Candidate(address, header.total_size, split, count, f"{kind} at {address:#x} ({count} types)")


class Carver:
    """Collects the valid blobs of a window-by-window search (one instance per search)."""

    def __init__(self, read_at: ReadAt, should_cancel: ShouldCancel = None, *,
                 max_candidates: int = MAX_CANDIDATES, max_probes: int = MAX_PROBES) -> None:
        self.read_at = read_at
        self.should_cancel = should_cancel
        self.max_candidates = max_candidates
        self.max_probes = max_probes
        self.candidates: List[Candidate] = []
        self.parses = 0
        self.probes = 0
        self.warnings: List[str] = []
        self.limited = False
        self._seen: Set[int] = set()

    def _inside_found(self, address: int) -> bool:
        return any(c.address is not None and c.address <= address < c.address + c.size for c in self.candidates)

    def feed(self, window: Data, window_addr: int, region_end: int) -> None:
        """Check every magic hit of ``window`` (which starts at ``window_addr``; its region ends at ``region_end``)."""
        for address in scan_window(window, window_addr):
            if self.limited:
                return
            if address in self._seen or self._inside_found(address):
                continue
            self._seen.add(address)
            self.probes += 1
            if self.should_cancel is not None and self.probes % PROBE_POLL == 0 and self.should_cancel():
                raise AnalysisCancelled("cancelled while searching for BTF")
            if self.probes > self.max_probes:
                self._limit(f"more than {self.max_probes} BTF magic values; the search stopped early")
                return
            if _probe(self.read_at, address, region_end) is None:
                continue
            if self.parses >= self.max_candidates:
                self._limit(f"more than {self.max_candidates} BTF header candidates; the search stopped early "
                            "and the best blob found so far is used")
                return
            self.parses += 1
            found = validate(self.read_at, address, region_end, self.should_cancel, self.warnings)
            if found is not None:
                self.candidates.append(found)

    def _limit(self, text: str) -> None:
        self.limited = True
        self.warnings.append(str(LimitError(text)))


def choose(candidates) -> Optional[Candidate]:
    """The largest self-contained (not split) candidate; ``None`` when there is none."""
    whole = [c for c in candidates if not c.split]
    if not whole:
        return None
    return max(whole, key=lambda c: (c.size, -(c.address or 0)))


def from_elf(read: ReadAt, size: int, limit: int = MAX_BLOB, origin: str = "ELF", should_cancel: ShouldCancel = None,
             budget: Optional[Budget] = None) -> BtfInput:
    """``.BTF`` (and ``.BTF.base``, the distilled base of a module) of the ELF file read through ``read``.

    With ``budget`` (shared with the containers around the file) the sections
    count towards it as well as being capped at ``limit`` each.
    """
    sections = find_sections(read, size, should_cancel=should_cancel)
    if ".BTF" not in sections:
        raise ParseError("the ELF file has no .BTF section")
    found: List[Optional[bytes]] = []
    for name in (".BTF", ".BTF.base"):
        if name not in sections:
            found.append(None)
            continue
        cap = limit if budget is None else min(limit, budget.room())
        data = extract(read, sections[name], cap)
        if budget is not None:
            budget.take(len(data), f"the ELF sections of the input are larger than {budget.limit} bytes in all")
        found.append(data)
    main, base = found
    where = f"{origin} section .BTF" + (" with its distilled base .BTF.base" if base is not None else "")
    return BtfInput(main, base, where)


def _bytes_reader(data: bytes) -> ReadAt:
    def read(offset: int, length: int) -> bytes:
        return data[offset:offset + length] if offset >= 0 else b""
    return read


def carve(data: Data, should_cancel: ShouldCancel = None, *, max_candidates: int = MAX_CANDIDATES,
          max_probes: int = MAX_PROBES) -> Carver:
    """A :class:`Carver` fed with ``data`` in overlapping windows, as the view search does (offsets as addresses)."""
    raw = bytes(data)
    carver = Carver(_bytes_reader(raw), should_cancel, max_candidates=max_candidates, max_probes=max_probes)
    view = memoryview(raw)
    pos = 0
    end = len(raw)
    while pos < end and not carver.limited:
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("cancelled while searching for BTF")
        length = min(WINDOW, end - pos)
        carver.feed(view[pos:pos + length], pos, end)
        if pos + length >= end:
            break
        pos += length - OVERLAP
    return carver


def _carved(payloads: List[Tuple[str, bytes]], should_cancel: ShouldCancel, notes: List[str]) -> Optional[BtfInput]:
    """The largest whole blob :func:`carve` finds in the ``(where, data)`` payloads; ``None`` when there is none.

    ``notes`` receives the searches' limit warnings and, when only split BTF
    was found, a line that lists it.
    """
    found: List[Tuple[Candidate, str, bytes, int]] = []
    for where, payload in payloads:
        carver = carve(payload, should_cancel)
        notes.extend(carver.warnings)
        for c in carver.candidates:
            offset = c.address or 0
            kind = "split BTF" if c.split else "BTF"
            label = f"{kind} at offset {offset:#x} of {where} ({c.types} types)"
            found.append((dataclasses.replace(c, address=None, label=label), where, payload, offset))
    whole = [item for item in found if not item[0].split]
    if not whole:
        if found:
            notes.append(SPLIT_ONLY + "; ".join(item[0].label for item in found[:8]))
        return None
    best = max(whole, key=lambda item: (item[0].size, -item[3]))
    candidate, where, payload, offset = best
    others = tuple(item[0] for item in found if item is not best)
    return BtfInput(payload[offset:offset + candidate.size], None,
                    f"BTF found at offset {offset:#x} of {where} by searching it", None, others)


def _search_streams(raw: bytes, kind: str, limit: int, should_cancel: ShouldCancel, notes: List[str],
                    lost: Optional[List[str]] = None) -> Optional[BtfInput]:
    """The BTF :func:`carve` finds in the decompressed streams of a container that held nothing usable, or ``None``.

    The second walk repeats the first pass's notes about the containers;
    ``notes`` (the first pass's other findings) come before them in the
    warnings of the result.  When nothing whole is found, ``lost`` (when
    given) receives what the search had to say (streams left out, search
    limits, split BTF it found, and the repeated notes about the containers).
    """
    said: List[str] = []
    carved = None
    try:
        streams = decompressed_streams(raw, Budget(limit, should_cancel), notes=said)
    except ParseError:  # the first pass's error stands
        streams = []
    if streams:
        named = [(f"{kind} member {name}" if name else f"the decompressed {kind} data", data) for name, data in streams]
        carved = _carved(named, should_cancel, said)
    if carved is None:
        if lost is not None:
            lost.extend(said)
        return None
    return dataclasses.replace(carved, warnings=tuple(notes) + tuple(said))


def _fresh(lost: List[str], known: List[str]) -> List[str]:
    """The notes of ``lost`` that are not in ``known`` (the second walk repeats the first one's), once each."""
    fresh: List[str] = []
    for note in lost:
        if note not in known and note not in fresh:
            fresh.append(note)
    return fresh


def _with_notes(message: str, notes: List[str]) -> str:
    """``message`` followed by the first four ``notes`` (and how many more there are)."""
    return (message + "".join(f"; {note}" for note in notes[:4])
            + (f"; and {len(notes) - 4} more notes" if len(notes) > 4 else ""))


def from_bytes(data: Data, limit: int = MAX_BLOB, should_cancel: ShouldCancel = None) -> BtfInput:
    """The BTF in a raw blob, an ELF file, or an xz/gzip/tar container (the best payload; the others are listed).

    One budget of ``limit`` bytes covers everything the containers and the ELF
    sections inside them produce, and ``should_cancel`` is polled throughout.
    Data that is none of these (a raw kernel ``Image``, a memory dump), and a
    decompressed stream that is neither BTF nor ELF (an ``Image.gz``) when the
    container holds nothing else usable, are searched for validated BTF
    headers with :func:`carve` (the same caps as the view search; the
    container is decompressed a second time for that, under a budget of its
    own, only when the first pass found nothing usable).  zstd data is refused
    with a message that says how to decompress it.
    """
    raw = bytes(data)
    kind = container_kind(raw)
    if kind == "btf":
        return BtfInput(raw, None, "raw BTF data")
    if kind == "elf":
        return from_elf(_bytes_reader(raw), len(raw), limit, should_cancel=should_cancel)
    if kind == "unknown":
        said: List[str] = []
        carved = _carved([("the data", raw)], should_cancel, said)
        if carved is None:
            split_only = any(note.startswith(SPLIT_ONLY) for note in said)
            raise ParseError("not BTF, ELF, xz, gzip or tar data" + ("" if split_only else
                             ", and no BTF header was found in it") + "".join(f"; {note}" for note in said[:4]))
        return dataclasses.replace(carved, warnings=tuple(said))
    budget = Budget(limit, should_cancel)
    usable: List[Tuple[Tuple[bool, bool, int], str, BtfInput, Candidate]] = []
    problems = []
    notes: List[str] = []
    try:
        payloads = unpack(raw, budget, notes=notes)
    except LimitError:
        raise
    except ParseError as exc:
        lost: List[str] = []
        searched = _search_streams(raw, kind, limit, should_cancel, [], lost)
        if searched is None:
            fresh = _fresh(lost, notes)
            if not fresh:
                raise
            raise ParseError(_with_notes(exc.message, fresh), exc.offset) from None
        return searched
    for name, payload in payloads:
        label = name or "(unnamed)"
        budget.poll("reading the archive")
        try:
            if container_kind(payload) == "elf":
                found = from_elf(_bytes_reader(payload), len(payload), limit, origin=f"{kind} member {label}:",
                                 should_cancel=should_cancel, budget=budget)
            else:
                found = BtfInput(payload, None, f"{kind} member {label}")
            split = found.base is None and btf_reader.looks_split(found.main, should_cancel)
        except LimitError:
            raise
        except ParseError as exc:
            problems.append(f"{label}: {exc}")
            continue
        candidate = Candidate(None, len(found.main), split, 0, label)
        usable.append(((not name.lower().endswith(".btf"), split, -len(found.main)), label, found, candidate))
    problem_notes = [f"{kind} member {problem} (not used)" for problem in problems]
    if not usable:
        lost = []
        searched = _search_streams(raw, kind, limit, should_cancel, problem_notes, lost)
        if searched is not None:
            return searched
        more = f"; and {len(problems) - 4} more" if len(problems) > 4 else ""
        raise ParseError(_with_notes("no usable BTF in the archive" + (": " + "; ".join(problems[:4]) + more
                                                                       if problems else ""),
                                     notes + _fresh(lost, notes)))
    usable.sort(key=lambda item: item[0])
    _key, _label, best, _candidate = usable[0]
    others = tuple(item[3] for item in usable[1:])
    if all(item[3].split for item in usable):
        # Only split BTF without its base: whole BTF in a decompressed image (an Image.gz beside a .ko) is
        # self-contained, so it wins, and the module stays listed.
        lost = []
        searched = _search_streams(raw, kind, limit, should_cancel, problem_notes, lost)
        if searched is not None:
            modules = tuple(item[3] for item in usable)
            return dataclasses.replace(searched, candidates=searched.candidates + modules)
        # The split module stands; what the search left out (streams over the cap, search limits) is still said.
        # Its split-only line repeats what the result already shows, so it is not added.
        problem_notes += [note for note in _fresh(lost, notes + problem_notes) if not note.startswith(SPLIT_ONLY)]
    warnings = tuple(notes) + tuple(problem_notes)
    return BtfInput(best.main, best.base, best.origin, None, others, warnings)


def needs_base(inp: BtfInput, should_cancel: ShouldCancel = None) -> bool:
    """Whether ``inp`` is a split blob that came without its base."""
    return inp.base is None and btf_reader.looks_split(inp.main, should_cancel)


def _parse_base(data: bytes, should_cancel: ShouldCancel) -> Btf:
    if btf_reader.looks_split(data, should_cancel):
        raise ParseError("the base BTF is itself split BTF")
    return btf_reader.parse(data, should_cancel=should_cancel)


def load(inp: BtfInput, base_data: Optional[bytes] = None, should_cancel: ShouldCancel = None,
         notes: Optional[List[str]] = None) -> Btf:
    """Parse ``inp``: on top of its own base, else on ``base_data`` (a split blob's base), else standalone.

    The input's own ``.BTF.base`` is a distilled base (sizes, no members): the
    split blob is parsed on it and, when ``base_data`` (the kernel's full BTF)
    is given too, relocated onto that with libbpf's rule (see
    :func:`~.btf.relocate`).  When that fails
    the distilled base is kept and ``notes`` says why.  A ``base_data`` alone
    must pass :func:`~.btf.check_base`.  A split blob without any base raises
    :class:`ParseError`.  ``notes`` (when given) receives a line about a
    relocation.
    """
    said = notes if notes is not None else []
    split = btf_reader.looks_split(inp.main, should_cancel)
    if not split:
        return btf_reader.parse(inp.main, should_cancel=should_cancel)
    if inp.base is None and base_data is None:
        raise ParseError("this is split BTF (a kernel module's), which needs the BTF of its kernel as a base")
    if inp.base is None:
        base = _parse_base(base_data, should_cancel)
        if btf_reader.looks_distilled(base):
            base = dataclasses.replace(base, distilled=True)
        btf_reader.check_base(inp.main, base, should_cancel)
        return btf_reader.parse(inp.main, base=base, should_cancel=should_cancel)
    distilled = dataclasses.replace(_parse_base(inp.base, should_cancel), distilled=True)
    btf_reader.check_base(inp.main, distilled, should_cancel)
    module = btf_reader.parse(inp.main, base=distilled, should_cancel=should_cancel)
    if base_data is not None:
        try:
            full = _parse_base(base_data, should_cancel)
            relocated = btf_reader.relocate(module, full, should_cancel)
        except ParseError as exc:
            said.append(f"the base file could not be used ({exc}); the kernel types are referenced by name only")
        else:
            said.append(f"the distilled base was relocated onto the base file ({full.count} types): the kernel types "
                        "the module uses are defined in full")
            return relocated
    return module
