"""Targeted adversarial inputs: each one finishes quickly and either raises ParseError/LimitError or degrades."""

from __future__ import annotations

import faulthandler
import os
import struct
import sys
import time
import zlib

import pytest

from btf_import.core import archive, btf as reader, elf, locate, plan as P
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError
from btf_import.core.model import MAX_DEPTH
from btf_import.core.plan import Array, Bytes, Func, Inline, Ptr, Qual, Void, build_plan

from btfgen import (ARRAY, CONST, SIGNED, STRUCT, TYPEDEF, BtfBuilder, elf_file, gzip_bytes, kernel_corpus,
                    split_corpus, tar_bytes, xz_bytes)

#: A loose bound that only catches algorithmic blow-ups (not a benchmark).
BOUND = 20.0
#: Elapsed-time bounds are machine-dependent and asserted only when BTF_IMPORT_PERF is 1.
PERF = os.environ.get("BTF_IMPORT_PERF", "") == "1"
#: Seconds one test may run before the watchdog dumps every stack to help find a hang.  It never ends the run
#: and asserts nothing, so a slow runner cannot fail the suite (no time bound runs by default).
WATCHDOG = 300.0


@pytest.fixture(autouse=True)
def _watchdog():
    stream = sys.__stderr__
    if stream is None:  # no console (pythonw): run without the watchdog
        yield
        return
    faulthandler.dump_traceback_later(WATCHDOG, exit=False, file=stream)
    yield
    faulthandler.cancel_dump_traceback_later()


def planned(builder: BtfBuilder):
    started = time.process_time()
    result = build_plan(reader.parse(builder.build()))
    if PERF:
        assert time.process_time() - started < BOUND
    assert not any("internal error" in w for w in result.warnings)
    return result


def members_of(result, name):
    return {m.name: m.type for m in dict(result.types)[name].members}


def test_const_self_cycle_and_typedef_mutual_cycle():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    self_const = b.raw("", CONST, 0, False, 2)  # id 2 points at itself
    td_a = b.typedef("", b.next_id + 1)  # unnamed typedefs resolve through: a loop
    b.typedef("", td_a)
    b.struct("holder", 8, [("c", self_const, 0), ("t", td_a, 32)])
    result = planned(b)
    assert members_of(result, "holder") == {"c": Bytes(0), "t": Bytes(0)}
    assert any("modifier chain is longer" in w for w in result.warnings)


def test_ten_thousand_deep_chains_do_not_recurse_without_bound():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    first_const = b.next_id
    for n in range(10000):
        b.const(b.next_id + 1 if n < 9999 else 1)
    first_ptr = b.next_id
    for n in range(10000):
        b.ptr(b.next_id + 1 if n < 9999 else 1)
    first_typedef = b.next_id
    for n in range(10000):
        b.typedef("", b.next_id + 1 if n < 9999 else 1)
    b.struct("deep", 24, [("c", first_const, 0), ("p", first_ptr, 64), ("t", first_typedef, 128)])
    result = planned(b)
    members = members_of(result, "deep")
    assert members["c"] == Void() or members["c"] == Bytes(0)
    pointer = members["p"]
    depth = 0
    while isinstance(pointer, Ptr):
        pointer, depth = pointer.target, depth + 1
    assert pointer == Void() and depth <= 65


def test_anonymous_by_value_self_containment_and_pointer_self_reference():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    anon = b.next_id
    b.struct("", 8, [("me", anon, 0)])  # contains itself by value
    pointer_anon = b.next_id
    b.struct("", 8, [("next", b.next_id + 1, 0)])
    b.ptr(pointer_anon)
    b.struct("outer", 16, [("a", anon, 0), ("b", pointer_anon, 64)])
    result = planned(b)
    members = members_of(result, "outer")
    assert isinstance(members["a"], Inline) and members["a"].definition.members[0].type == Bytes(8)
    inner = members["b"].definition.members[0].type
    assert isinstance(inner, Ptr) and inner.target == Bytes(8)
    assert any("contains itself" in w for w in result.warnings)


def test_nested_anonymous_structs_and_arrays_beyond_the_depth_cap():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    for n in range(300):
        b.struct("", 4, [("x", b.next_id - 1, 0)])
    nested = b.next_id - 1
    for n in range(300):
        b.array(b.next_id - 1, 1)
    arrays = b.next_id - 1
    b.struct("top", 8, [("s", nested, 0), ("a", arrays, 32)])
    result = planned(b)
    assert "top" in dict(result.types) and any("deeper than" in w for w in result.warnings)


def test_vlen_far_beyond_the_section():
    b = BtfBuilder()
    b.raw("s", STRUCT, 0xFFFFFF, True, 4, b"\x00" * 12)
    with pytest.raises(ParseError, match="vlen 16777215"):
        reader.parse(b.build())


def test_array_sizes_beyond_two_to_the_32():
    b = BtfBuilder()
    i = b.int_("long", 8, SIGNED)
    huge = b.array(i, 0xFFFFFFFF)
    nested = b.array(b.array(i, 1 << 16), 1 << 16)
    b.struct("arrays", 16, [("h", huge, 0), ("n", nested, 64)])
    result = planned(b)
    assert members_of(result, "arrays") == {"h": Bytes(0), "n": Bytes(0)}


def test_name_offsets_out_of_range_and_names_without_an_end():
    b = BtfBuilder()
    b.raw(0xFFFFFFFF, 1, 0, False, 4, b.u32(32))
    b.struct("x" * 5000, 4, [("a", 1, 0)])
    parsed = reader.parse(b.build())
    assert parsed.get(1).name == "" and parsed.get(2).name == ""
    assert len(parsed.warnings) == 2 and planned(b) is not None


@pytest.mark.parametrize("hdr_len, message", [(28, "invalid BTF header length"), (0xFFFFFFF0, "implausible")])
def test_hostile_header_lengths(hdr_len, message):
    data = bytearray(kernel_corpus().data)
    struct.pack_into("<I", data, 4, hdr_len)
    with pytest.raises(ParseError, match=message):
        reader.parse(bytes(data))
    assert reader.probe_header(bytes(data)) is None


def test_overlapping_sections():
    data = bytearray(kernel_corpus(layout=False).data)
    type_len = struct.unpack_from("<I", data, 12)[0]
    struct.pack_into("<I", data, 16, type_len - 4)  # strings start inside the types
    with pytest.raises(ParseError, match="overlap"):
        reader.parse(bytes(data))


def test_layout_entries_for_unknown_kinds():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.unknown(40, 3, b"\x00" * (255 + 3 * 255))
    parsed = reader.parse(b.build(extra_layout={40: (255, 255)}))
    assert parsed.stats.unknown == ((40, 1),)
    b = BtfBuilder()
    b.unknown(40, 0xFFFF, b"")
    with pytest.raises(ParseError, match="runs past the type section"):
        reader.parse(b.build(extra_layout={40: (255, 255)}))
    b = BtfBuilder()
    b.unknown(127, 0, b"")
    with pytest.raises(ParseError, match="unknown BTF kind 127 without a layout entry"):
        reader.parse(b.build(layout=True))


def test_too_many_types():
    b = BtfBuilder()
    for _ in range(300):
        b.int_("int", 4, SIGNED)
    with pytest.raises(LimitError):
        reader.parse(b.build(), max_types=200)


def test_a_wrong_base_for_split_btf():
    kernel = kernel_corpus()
    module = split_corpus(kernel)
    other = BtfBuilder()
    for n in range(kernel.builder.next_id - 1):
        other.int_(f"name_{n}", 4, SIGNED)
    with pytest.raises(ParseError, match="base does not match"):
        locate.load(locate.BtfInput(module.data, None, "m"), other.build())


def test_types_pointing_at_non_data_kinds_degrade():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    func = b.func("f", b.func_proto(i, []))
    var = b.var("v", i)
    ds = b.datasec(".data", 4, [(var, 0, 4)])
    loc = b.locsec("inline.text", [(func, 0, 0)])
    b.raw("", TYPEDEF, 0, False, 9999)
    b.struct("weird", 8, [("a", b.ptr(func), 0), ("b", b.ptr(var), 0), ("c", b.ptr(ds), 0),
                          ("d", b.ptr(loc), 0), ("e", b.ptr(b.next_id - 6), 0)])
    result = planned(b)
    assert set(members_of(result, "weird").values()) == {Ptr(Void())}


def test_hostile_elf_and_archives():
    data = bytearray(elf_file([(".BTF", kernel_corpus().data)]))
    struct.pack_into("<H", data, 0x3C, 0)
    shoff = struct.unpack_from("<Q", data, 0x28)[0]
    struct.pack_into("<Q", data, shoff + 32, 1 << 40)  # section 0 claims 2^40 sections
    with pytest.raises(LimitError):
        elf.find_sections(lambda o, n: bytes(data[o:o + n]), len(data))
    bomb = xz_bytes(bytes(8 << 20))
    with pytest.raises(LimitError):
        archive.unpack(bomb, 1 << 20)
    with pytest.raises(LimitError):
        archive.unpack(gzip_bytes(bytes(8 << 20)), 1 << 20)
    with pytest.raises(LimitError):
        archive.tar_members(tar_bytes([(f"f{n}", b"") for n in range(archive.MAX_TAR_MEMBERS + 1)]), 1 << 20)


def test_an_array_of_a_missing_type_and_an_array_record_cut_short():
    b = BtfBuilder()
    b.raw("", ARRAY, 0, False, 0, b"\x00" * 8)  # 8 of the 12 bytes
    with pytest.raises(ParseError):
        reader.parse(b.build())
    b = BtfBuilder()
    b.array(77, 4)
    b.struct("s", 4, [("a", 1, 0)])
    assert members_of(planned(b), "s") == {"a": Bytes(0)}


# --------------------------------------------------------------------------- shapes that used to explode
#
# Each size below took minutes, a day, or raised RecursionError before the planner memoized every
# resolution with its height, walked the IR as a DAG and numbered prototypes by structure; each now
# finishes in milliseconds, so BOUND only catches a return of the exponential.


def _fan(b: BtfBuilder, levels: int, self_last: bool = False) -> int:
    """Anonymous S_i holding two S_(i+1) by value: a DAG whose tree expansion has 2^levels leaves."""
    first = b.next_id
    for level in range(levels):
        b.struct("", 8, [("a", first + level + 1, 0), ("b", first + level + 1, 0)])
    if self_last:
        b.struct("", 8, [("me", b.next_id, 0)])  # the last one contains itself
    else:
        b.struct("", 8, [("v", 1, 0), ("w", 1, 32)])
    return first


def _ir_height(ir, memo=None) -> int:
    memo = {} if memo is None else memo
    if id(ir) in memo:
        return memo[id(ir)]
    kids = []
    if isinstance(ir, Ptr):
        kids = [ir.target]
    elif isinstance(ir, Array):
        kids = [ir.elem]
    elif isinstance(ir, Qual):
        kids = [ir.inner]
    elif isinstance(ir, Func):
        kids = [ir.ret] + [t for _n, t in ir.params]
    elif isinstance(ir, Inline) and hasattr(ir.definition, "members"):
        kids = [m.type for m in ir.definition.members]
    height = 1 + max((_ir_height(k, memo) for k in kids), default=0)
    memo[id(ir)] = height
    return height


def test_a_fan_of_anonymous_structs_whose_last_contains_itself():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.struct("top", 8, [("s", _fan(b, 40, self_last=True), 0)])
    result = planned(b)
    assert "top" in dict(result.types) and any("contains itself" in w or "deeper than" in w for w in result.warnings)


def test_pointer_to_prototype_fans_past_the_depth_cap():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    first = b.next_id
    for level in range(40):
        following = first + 2 * (level + 1) + 1
        b.func_proto(i, [("a", following), ("b", following)])
        b.ptr(b.next_id - 1)
    for _n in range(80):
        b.ptr(b.next_id + 1)
    b.ptr(i)
    b.struct("top", 8, [("p", first + 1, 0)])
    result = planned(b)
    assert _ir_height(dict(result.types)["top"].members[0].type) <= MAX_DEPTH + 2


def test_split_closure_walks_a_dag_once():
    kernel = kernel_corpus()
    module = BtfBuilder(base=kernel.builder)
    module.struct("modtop", 8, [("s", _fan(module, 30), 0)])
    started = time.process_time()
    result = build_plan(reader.parse(module.build(), base=reader.parse(kernel.data)), split_only=True)
    if PERF:
        assert time.process_time() - started < BOUND
    assert [n for n, _d in result.types] == ["modtop"]


def test_prototypes_sharing_a_deep_dag_are_compared_by_structure():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    first = _fan(b, 30)
    b.func("f", b.func_proto(i, [("s", first)]))
    b.func("f", b.func_proto(i, [("s", first)]))  # the same prototype twice (two FUNC_PROTO ids)
    b.func("g", b.func_proto(i, [("s", first)]))
    b.func("g", b.func_proto(i, [("t", i)]))  # differs: ambiguous
    result = planned(b)
    assert [f.name for f in result.prototypes] == ["f"] and result.ambiguous == ("g",)


def test_memoized_types_never_stitch_past_the_depth_cap():
    """Typedefs into one long pointer chain, the deepest planned first: no IR may nest deeper than the cap."""
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    chain = b.next_id
    for n in range(3000):
        b.ptr(chain + n + 1 if n < 2999 else i)
    for j in range(70):
        b.typedef(f"t{j}", chain + 40 * (70 - j))
    b.func("g", b.func_proto(i, [("p", chain)]))
    result = planned(b)
    heights = {}
    assert all(_ir_height(d.target, heights) <= MAX_DEPTH + 2 for _n, d in result.types)
    assert _ir_height(result.prototypes[0].params[0][1], heights) <= MAX_DEPTH + 2


def test_a_flood_of_same_named_structs_is_linear():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    b.struct("x", 4 * 20000, [(f"m{n}", i, 32 * n) for n in range(20000)])
    for _n in range(5000):
        b.struct("x", 0, [])
    result = planned(b)
    assert len(result.types) == 5001 and len(result.renamed) == 5000


def test_same_layout_structs_with_different_member_types_stay_apart():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    one = b.struct("one", 4, [("v", i, 0)])
    two = b.struct("two", 4, [("v", i, 0)])
    first = b.struct("attr", 8, [("show", b.ptr(b.func_proto(i, [("o", b.ptr(one))])), 0)])
    second = b.struct("attr", 8, [("show", b.ptr(b.func_proto(i, [("o", b.ptr(two))])), 0)])
    result = planned(b)
    names = [n for n, _d in result.types]
    assert "attr" in names and f"attr__btf{second}" in names and first


def test_one_huge_record_can_be_cancelled_and_is_capped():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    b.struct("wide", 4, [(f"m{n}", i, 0) for n in range(300000)])
    data = b.build()
    polls = []

    def cancel_on_the_third_poll():
        polls.append(1)
        return len(polls) >= 3

    with pytest.raises(AnalysisCancelled):
        reader.parse(data, should_cancel=cancel_on_the_third_poll)
    for walk in (lambda c: reader.survey(data, c), lambda c: reader.looks_split(data, c)):
        polls.clear()
        with pytest.raises(AnalysisCancelled):
            walk(cancel_on_the_third_poll)
    with pytest.raises(LimitError, match="more than 1000 members"):
        reader.parse(data, max_elements=1000)


def test_archives_share_one_budget_and_refuse_dictionary_bombs():
    member = xz_bytes(bytes(1 << 20))
    many = tar_bytes([(f"m{n}.xz", member) for n in range(64)])
    started = time.process_time()
    with pytest.raises(LimitError):
        archive.unpack(many, 4 << 20)
    with pytest.raises(LimitError):
        locate.from_bytes(many, 4 << 20)
    if PERF:
        assert time.process_time() - started < BOUND
    bomb = bytearray(xz_bytes(b"x" * 100))
    size = (bomb[12] + 1) * 4
    bomb[16] = 40  # LZMA2 dictionary of 4 GiB
    struct.pack_into("<I", bomb, 12 + size - 4, zlib.crc32(bytes(bomb[12:12 + size - 4])))
    with pytest.raises(LimitError, match="MiB of memory"):
        archive.decompress_xz(bytes(bomb), 1 << 20)


def test_many_magic_values_in_one_window_poll_for_cancellation():
    flood = b"\x9f\xeb\x01\x00" * 20000
    carver = locate.Carver(lambda address, length: flood[address:address + length], lambda: True)
    with pytest.raises(AnalysisCancelled):
        carver.feed(flood, 0, len(flood))
    assert carver.probes == locate.PROBE_POLL


def test_a_huge_section_header_entry_size_is_refused():
    data = bytearray(elf_file([(".BTF", kernel_corpus().data)]))
    struct.pack_into("<H", data, 0x3A, 0xFFFF)
    struct.pack_into("<H", data, 0x3C, 1)
    with pytest.raises(LimitError, match="above 4096"):
        elf.find_sections(lambda o, n: bytes(data[o:o + n]), len(data))


# --------------------------------------------------------------------------- same-named fan-out and relocation lookups


def test_same_named_structs_over_a_four_level_anonymous_fan_out(monkeypatch):
    """Two same-named S over A1 > A2 > A3 (N members each): comparing them is linear, not N^4 (minutes at N=300)."""
    n = 300
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    a3 = b.struct("", 4, [(f"m{k}", i, 0) for k in range(n)])
    a2 = b.struct("", 4, [(f"m{k}", a3, 0) for k in range(n)])
    a1 = b.struct("", 4, [(f"m{k}", a2, 0) for k in range(n)])
    b.struct("S", 4, [(f"m{k}", a1, 0) for k in range(n)])
    b.struct("S", 4, [(f"m{k}", a1, 0) for k in range(n)])
    planners = []

    class Recording(P._Planner):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            planners.append(self)

    monkeypatch.setattr(P, "_Planner", Recording)
    result = planned(b)
    assert [name for name, _d in result.types] == ["S"] and result.renamed == ()
    table = planners[0].key_table
    assert 0 < len(table) <= 5 * n  # numbered keys: O(total members)

    def atoms(value) -> int:
        return sum(atoms(part) for part in value) if isinstance(value, tuple) else 1

    assert sum(atoms(key) for key in table) <= 10 * 5 * n  # keys hold their children's numbers, not their keys


def test_relocation_looks_each_distilled_type_up_in_constant_time(monkeypatch):
    """W distilled structs named x and K full-base structs named x: O(W + K) work, not W x K."""
    w = k = 3000
    d = BtfBuilder()
    shells = [d.struct("x", 1, []) for _n in range(w)]
    m = BtfBuilder(base=d)
    m.struct("holder", w, [(f"f{n}", shell, 8 * n) for n, shell in enumerate(shells)])
    full = BtfBuilder()
    i = full.int_("int", 4, SIGNED)
    for _n in range(k):
        full.struct("x", 2, [("v", i, 0)])
    indexes = []

    class Recording(reader._RelocIndex):
        def __init__(self):
            super().__init__()
            indexes.append(self)

    monkeypatch.setattr(reader, "_RelocIndex", Recording)
    polls = []
    split = reader.parse(m.build(), base=reader.parse(d.build()))
    with pytest.raises(ParseError, match=f"{w} of the types the module uses are not in it"):
        reader.relocate(split, reader.parse(full.build()), lambda: polls.append(1) or False)
    assert indexes[0].probes <= w + k + 2
    full.struct("x", 1, [("c", i, 0)])  # one of the size the module embeds: every x maps to it
    moved = reader.relocate(split, reader.parse(full.build()), lambda: polls.append(1) or False)
    assert {mm.type_id for mm in moved.get(moved.first_id).members} == {moved.base.last_id}
    assert indexes[1].probes <= w + k + 3 and polls
