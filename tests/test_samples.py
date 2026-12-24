"""Opt-in checks on real BTF (nothing here is bundled; every test is skipped unless its variable is set).

* ``BTF_IMPORT_SAMPLES=<dir>``: every ``*.btf``, ``vmlinux*``, ``*.ko`` and ``*.tar.xz`` below the directory is
  parsed and planned. Every named struct's planned members must reproduce the BTF bit offsets and sizes, and
  every bitfield must be planned unless it sits in an anonymous type that nothing planned refers to.
  Split blobs without their own ``.BTF.base`` use the largest whole blob of the directory as their base.
* ``BTF_IMPORT_BPFTOOL_RAW=<dir>``: every ``X.btf`` next to ``X.btf.txt`` (``bpftool btf dump file X.btf format
  raw``) is compared type by type with bpftool's dump.
* ``BTF_IMPORT_PERF=1``: the largest ``BTF_IMPORT_SAMPLES`` blob is parsed and planned in under 120 CPU seconds.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import pytest

from btf_import.core import btf as reader, locate
from btf_import.core.errors import ParseError
from btf_import.core.model import (KIND_DATASEC, KIND_ENUM, KIND_ENUM64, KIND_FUNC, KIND_NAMES, KIND_STRUCT,
                                   KIND_TYPEDEF, KIND_UNION, KIND_VAR, LINKAGE_NAMES)
from btf_import.core.plan import Array, Func, Inline, Ptr, Qual, StructDef, build_plan, sanitize

SAMPLES = os.environ.get("BTF_IMPORT_SAMPLES", "")
BPFTOOL_RAW = os.environ.get("BTF_IMPORT_BPFTOOL_RAW", "")
PERF = os.environ.get("BTF_IMPORT_PERF", "") == "1"


# --------------------------------------------------------------------------- helpers (also usable by hand)


def _sample_files(directory: str) -> list:
    found = []
    for path in sorted(Path(directory).rglob("*")):
        name = path.name.lower()
        if path.is_file() and (name.endswith((".btf", ".ko", ".tar.xz")) or name.startswith("vmlinux")):
            found.append(path)
    return found


def _input(path: Path) -> locate.BtfInput:
    data = path.read_bytes()
    return locate.from_bytes(data)


def planned_bitfields(plan) -> int:
    """Bitfield members in the plan's types, prototypes and variable types (each struct definition once)."""
    stack = [definition for _name, definition in plan.types if isinstance(definition, StructDef)]
    for decl in plan.prototypes:
        stack.append(Func(decl.ret, decl.params, decl.varargs))
    stack += [var.type for var in plan.variables]
    seen = set()
    count = 0
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, StructDef):
            count += sum(1 for m in node.members if m.bit_width)
            stack += [m.type for m in node.members]
        elif isinstance(node, Inline):
            stack.append(node.definition)
        elif isinstance(node, Ptr):
            stack.append(node.target)
        elif isinstance(node, Array):
            stack.append(node.elem)
        elif isinstance(node, Qual):
            stack.append(node.inner)
        elif isinstance(node, Func):
            stack += [node.ret] + [t for _n, t in node.params]
    return count


def _references(t) -> list:
    refs = [t.ref, t.array_elem] + [m.type_id for m in t.members] + [p.type_id for p in t.params]
    return refs + [s.type_id for s in t.secinfos]


def _bitfields(btf, t) -> int:
    if t.kflag:
        return sum(1 for m in t.members if m.bitfield_size)
    return sum(1 for m in t.members if reader.legacy_bitfield(btf, m) is not None)


def orphan_bitfields(btf) -> int:
    """Bitfields in struct and union types that no named type, FUNC or VAR reaches (nothing can show them)."""
    roots = [t.id for t in btf.all_types() if (t.name and t.kind in (KIND_STRUCT, KIND_UNION, KIND_ENUM,
                                                                      KIND_ENUM64, KIND_TYPEDEF, KIND_FUNC))
             or t.kind in (KIND_VAR, KIND_DATASEC)]
    reached = set()
    while roots:
        type_id = roots.pop()
        if type_id in reached:
            continue
        reached.add(type_id)
        found = btf.get(type_id)
        if found is not None:
            roots += [r for r in _references(found) if r and r not in reached]
    return sum(_bitfields(btf, t) for t in btf.all_types()
               if t.kind in (KIND_STRUCT, KIND_UNION) and t.id not in reached)


def _placements(btf, t) -> list:
    rows = []
    for member in t.members:
        if t.kflag:
            rows.append((member.bit_offset, member.bitfield_size))
        else:
            legacy = reader.legacy_bitfield(btf, member)
            rows.append(legacy if legacy is not None else (member.bit_offset, 0))
    return rows


def check_named_structs(btf, plan) -> int:
    """Every named struct and union of ``btf`` is planned with its BTF size and member bit placements."""
    definitions = {name: d for name, d in plan.types if isinstance(d, StructDef)}
    renamed = {}
    for _label, old, new in plan.renamed:
        renamed.setdefault(old, []).append(new)
    checked = 0
    for t in btf.all_types():
        if t.kind not in (KIND_STRUCT, KIND_UNION) or not t.name:
            continue
        expected = _placements(btf, t)
        candidates = [definitions[n] for n in [sanitize(t.name)] + renamed.get(t.name, []) if n in definitions]
        matches = [d for d in candidates if d.size == t.size and
                   [(m.offset * 8 + m.bit_position, m.bit_width) for m in d.members] == expected]
        assert matches, (t.id, t.name)
        checked += 1
    return checked


def _load_all(directory: str):
    inputs = []
    for path in _sample_files(directory):
        try:
            inputs.append((path, _input(path)))
        except ParseError as exc:
            print(f"skipped {path.name}: {exc}")
    bases = sorted((inp for _p, inp in inputs if not locate.needs_base(inp)), key=lambda inp: -len(inp.main))
    for path, inp in inputs:
        base = bases[0].main if locate.needs_base(inp) and bases else None
        if locate.needs_base(inp) and base is None:
            print(f"skipped {path.name}: split BTF without a base in the directory")
            continue
        yield path, locate.load(inp, base)


# --------------------------------------------------------------------------- tests


@pytest.mark.skipif(not SAMPLES, reason="set BTF_IMPORT_SAMPLES to a directory of BTF samples")
def test_samples_plan_exact_layouts():
    processed = 0
    for path, btf in _load_all(SAMPLES):
        plan = build_plan(btf, split_only=btf.split)
        counts = {KIND_NAMES[k]: c for k, c in enumerate(btf.stats.counts) if c}
        print(f"{path.name}: {btf.count} types {counts}, {btf.stats.bitfields} bitfields, {len(plan.types)} "
              f"types, {len(plan.prototypes)} prototypes, {len(plan.variables)} variables planned")
        assert not any("internal error" in w for w in plan.warnings)
        if not btf.split:
            assert check_named_structs(btf, plan) == sum(1 for t in btf.types if t.kind in (KIND_STRUCT, KIND_UNION)
                                                         and t.name)
            assert planned_bitfields(plan) + orphan_bitfields(btf) == btf.stats.bitfields
            assert len(plan.prototypes) + len(plan.ambiguous) + sum(
                1 for what, _n, _w in plan.skipped if what == "prototype") >= len(
                {t.name for t in btf.types if t.kind == KIND_FUNC})
        processed += 1
    assert processed


_HEADER = re.compile(r"^\[(\d+)\] (\w+) '(.*?)'(.*)$")
_PAIR = re.compile(r"(\w+)=(\S+?),?(?=\s|$)")


def parse_bpftool_raw(text: str) -> dict:
    """``bpftool btf dump ... format raw`` as ``{id: {"kind", "name", "attrs", "elements"}}``."""
    types: dict = {}
    current = None
    for line in text.splitlines():
        match = _HEADER.match(line)
        if match:
            current = {"kind": match.group(2), "name": "" if match.group(3) == "(anon)" else match.group(3),
                       "attrs": dict(_PAIR.findall(match.group(4))), "elements": []}
            types[int(match.group(1))] = current
        elif line.startswith("\t") and current is not None:
            element = line.strip()
            name = re.match(r"^'(.*?)'", element)
            current["elements"].append((name.group(1) if name else "", dict(_PAIR.findall(element))))
    return types


@pytest.mark.skipif(not BPFTOOL_RAW, reason="set BTF_IMPORT_BPFTOOL_RAW to a directory of X.btf + X.btf.txt pairs")
def test_types_match_bpftool_raw_dumps():
    pairs = [(p, p.with_name(p.name + ".txt")) for p in sorted(Path(BPFTOOL_RAW).glob("*.btf"))]
    pairs = [(b, t) for b, t in pairs if t.is_file()]
    assert pairs, "no X.btf with X.btf.txt next to it"
    for blob, dump in pairs:
        btf = reader.parse(blob.read_bytes())
        expected = parse_bpftool_raw(dump.read_text(encoding="utf-8", errors="replace"))
        assert len(expected) == btf.count, blob.name
        for type_id, record in expected.items():
            t = btf.get(type_id)
            assert t.kind_name == record["kind"] and t.name == record["name"], (blob.name, type_id)
            attrs = record["attrs"]
            if "size" in attrs:
                assert t.size == int(attrs["size"]), (type_id, "size")
            if t.kind in (KIND_STRUCT, KIND_UNION):
                got = [(m.name, m.type_id, m.bit_offset, m.bitfield_size) for m in t.members]
                want = [(n, int(a["type_id"]), int(a["bits_offset"]), int(a.get("bitfield_size", 0)))
                        for n, a in record["elements"]]
                assert got == want, (type_id, "members")
            elif t.kind in (KIND_ENUM, KIND_ENUM64):
                assert [(v.name, v.value) for v in t.values] == [(n, int(a["val"])) for n, a in record["elements"]]
            elif t.kind == KIND_FUNC:
                assert LINKAGE_NAMES[t.linkage] == attrs["linkage"], (type_id, "linkage")
            elif t.kind == KIND_DATASEC:
                assert [(s.type_id, s.offset, s.size) for s in t.secinfos] == [
                    (int(a["type_id"]), int(a["offset"]), int(a["size"])) for _n, a in record["elements"]]


@pytest.mark.skipif(not (PERF and SAMPLES), reason="set BTF_IMPORT_PERF=1 and BTF_IMPORT_SAMPLES")
def test_the_largest_sample_parses_and_plans_quickly():
    largest = max(_sample_files(SAMPLES), key=lambda p: p.stat().st_size)
    inp = _input(largest)
    # A CPU-time algorithmic-regression guard, not a benchmark: process_time() ignores other processes' load.
    started = time.process_time()
    btf = locate.load(inp) if not locate.needs_base(inp) else None
    if btf is None:
        pytest.skip("the largest sample is split BTF")
    build_plan(btf)
    assert time.process_time() - started < 120
