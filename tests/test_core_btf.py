from __future__ import annotations

import dataclasses
import struct

import pytest

from btf_import.core import btf as reader
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError
from btf_import.core.model import KIND_ENUM64, KIND_FUNC, KIND_INT, KIND_LOCSEC, KIND_TYPE_TAG, NR_KINDS

from btfgen import (BOOL, CHAR, ENUM, EXTERN, GLOBAL, INT, SIGNED, STATIC, STRUCT, BtfBuilder, kernel_corpus,
                    split_corpus)


@pytest.fixture(scope="module")
def corpus():
    return kernel_corpus()


@pytest.fixture(scope="module")
def parsed(corpus):
    return reader.parse(corpus.data)


def test_every_kind_round_trips(corpus, parsed):
    i = corpus.ids
    assert parsed.count == corpus.builder.next_id - 1 and parsed.warnings == ()
    assert all(parsed.stats.count(kind) for kind in range(1, NR_KINDS))
    char = parsed.get(i["char"])
    assert (char.kind, char.size, char.int_encoding, char.int_bits, char.int_offset) == (KIND_INT, 1, SIGNED | CHAR,
                                                                                       8, 0)
    assert parsed.get(i["bool"]).int_encoding == BOOL
    assert (parsed.get(i["int6"]).int_bits, parsed.get(i["int6"]).int_offset) == (6, 2)
    comm = parsed.get(i["comm"])
    assert (comm.array_elem, comm.array_index, comm.nelems) == (i["char"], i["int"], 16)
    flags = parsed.get(i["page_flags"])
    assert flags.kflag and [(m.name, m.bit_offset, m.bitfield_size) for m in flags.members] == [
        ("a", 0, 3), ("b", 3, 5), ("c", 35, 3), ("d", 40, 0)]
    legacy = parsed.get(i["legacy_bits"])
    assert not legacy.kflag and [(m.bit_offset, m.bitfield_size) for m in legacy.members] == [(0, 0), (4, 0)]
    assert parsed.get(i["u_val"]).kind == 5 and parsed.get(i["anon_xy"]).name == ""
    assert [(v.name, v.value) for v in parsed.get(i["pid_type"]).values] == [("PIDTYPE_PID", 0), ("PIDTYPE_TGID", 1),
                                                                            ("PIDTYPE_MAX", 4)]
    assert [v.value for v in parsed.get(i["signed_e"]).values] == [-1, 1]
    big = parsed.get(i["big_flags"])
    assert big.kind == KIND_ENUM64 and [v.value for v in big.values] == [1 << 40, -2]
    assert not parsed.get(i["opaque"]).kflag and parsed.get(i["opaque"]).size == 0
    printk = parsed.get(i["printk"])
    assert printk.kind == KIND_FUNC and printk.linkage == GLOBAL and printk.ref == i["printk_proto"]
    assert parsed.get(i["static_fn"]).linkage == STATIC
    proto = parsed.get(i["printk_proto"])
    assert proto.ref == i["int"] and [(p.name, p.type_id) for p in proto.params] == [("fmt", i["pcc"]), ("", 0)]
    assert parsed.get(i["ext"]).linkage == EXTERN and parsed.get(i["jiffies"]).ref == i["u64"]
    percpu = parsed.get(i["percpu"])
    assert percpu.name == ".data..percpu" and percpu.size == 0x100
    assert [(s.type_id, s.offset, s.size) for s in percpu.secinfos] == [(i["cpu_number"], 0, 4),
                                                                       (i["runqueues"], 0x40, 16)]
    assert parsed.get(i["dbl"]).size == 8 and parsed.get(i["noinline"]).component_idx == -1
    assert parsed.get(i["user_tag"]).kind == KIND_TYPE_TAG and parsed.get(i["locsec"]).kind == KIND_LOCSEC
    assert parsed.get(i["lp"]).size == 8 and parsed.get(i["lp"]).vlen == 2
    stats = parsed.stats
    assert stats.bitfields == 5 and stats.locsec_sites == 2 and stats.type_tags == (("user", 1),)
    assert stats.decl_tags == 1 and stats.unknown == ()


def test_layout_section_present_and_absent():
    with_layout = reader.parse(kernel_corpus(layout=True).data)
    without = reader.parse(kernel_corpus(layout=False).data)
    assert with_layout.header.hdr_len == 32 and len(with_layout.layout) == NR_KINDS
    assert without.header.hdr_len == 24 and without.layout == () and without.header.layout_len == 0
    assert [t.name for t in with_layout.types] == [t.name for t in without.types]


def test_big_endian_blobs_parse_the_same(corpus, parsed):
    big = reader.parse(kernel_corpus(big_endian=True).data)
    assert big.header.big_endian and not parsed.header.big_endian
    assert [(t.kind, t.name, t.size, t.ref, t.members, t.values, t.secinfos) for t in big.types] == \
        [(t.kind, t.name, t.size, t.ref, t.members, t.values, t.secinfos) for t in parsed.types]


def test_unknown_kinds_are_skipped_only_through_the_layout():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.unknown(23, 2, b"\x00" * 4 + b"\x00" * 16)  # info_sz 4, two 8-byte elements
    b.int_("unsigned int", 4)
    parsed = reader.parse(b.build(extra_layout={23: (4, 8)}))
    assert parsed.count == 3 and parsed.stats.unknown == ((23, 1),) and parsed.get(3).name == "unsigned int"
    assert parsed.get(2).kind_name == "KIND_23"
    with pytest.raises(ParseError, match="unknown BTF kind 23 without a layout entry"):
        reader.parse(b.build(layout=True))
    with pytest.raises(ParseError, match="unknown BTF kind 23"):
        reader.parse(b.build())


def test_a_layout_entry_that_disagrees_with_a_known_kind_is_refused():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    with pytest.raises(ParseError, match="layout entry of INT"):
        reader.parse(b.build(extra_layout={1: (8, 0)}))


def _header(data: bytes, **fields) -> bytes:
    names = ("magic", "version", "flags", "hdr_len", "type_off", "type_len", "str_off", "str_len")
    values = dict(zip(names, struct.unpack_from("<HBBIIIII", data)))
    values.update(fields)
    return struct.pack("<HBBIIIII", *(values[n] for n in names)) + data[24:]


def _small() -> bytes:
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.ptr(1)
    return b.build()


@pytest.mark.parametrize("change, message", [
    (dict(magic=0x1234), "no BTF magic"),
    (dict(version=2), "unsupported BTF version"),
    (dict(flags=1), "header flags"),
    (dict(hdr_len=28), "invalid BTF header length 28"),
    (dict(hdr_len=8), "invalid BTF header length 8"),
    (dict(hdr_len=5000), "implausible"),
    (dict(type_off=2), "not 4-byte aligned"),
    (dict(str_len=1000), "past the"),
    (dict(str_off=4), "overlap"),
])
def test_header_checks(change, message):
    with pytest.raises(ParseError, match=message):
        reader.parse(_header(_small(), **change))


def test_header_lengths_beyond_32_need_zero_padding():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    padded = b.build(hdr_len=40)
    assert reader.parse(padded).header.hdr_len == 40
    nonzero = b.build(hdr_len=40, header_padding=b"\x00" * 7 + b"\x01")
    with pytest.raises(ParseError, match="nonzero"):
        reader.parse(nonzero)


def test_string_section_rules():
    data = bytearray(_small())
    hdr = reader.parse_header(bytes(data))
    end = hdr.hdr_len + hdr.str_off + hdr.str_len
    data[end - 1] = ord("x")
    with pytest.raises(ParseError, match="does not end with NUL"):
        reader.parse(bytes(data))
    data = bytearray(_small())
    data[hdr.hdr_len + hdr.str_off] = ord("x")
    with pytest.raises(ParseError, match="does not start with NUL"):
        reader.parse(bytes(data))
    assert reader.parse_header(bytes(data), split=True).str_len == hdr.str_len
    empty = _header(_small(), str_len=0)
    with pytest.raises(ParseError, match="empty BTF string section"):
        reader.parse(empty)
    with pytest.raises(ParseError, match="too short"):
        reader.parse(b"\x9f\xeb\x01\x00")


def test_layout_section_rules():
    data = bytearray(kernel_corpus().data)
    struct.pack_into("<I", data, 28, 6)  # layout_len not a multiple of 4
    with pytest.raises(ParseError, match="aligned 4-byte entries"):
        reader.parse(bytes(data))
    struct.pack_into("<I", data, 28, 4 * 129)
    with pytest.raises(ParseError, match="more than 128 entries"):
        reader.parse(bytes(data))


def test_probe_header():
    data = _small()
    header = reader.probe_header(data)
    assert header is not None and header.total_size == len(data)
    assert reader.probe_header(b"\x00" * 64) is None and reader.probe_header(data, 1) is None
    assert reader.probe_header(BtfBuilder().build()) is None  # no types: not worth carving
    assert reader.probe_header(b"junk" + data, 4).total_size == len(data)


def test_truncated_records_and_inflated_vlen():
    data = _small()
    hdr = reader.parse_header(data)
    cut = _header(data, type_len=hdr.type_len - 4, str_off=hdr.str_off - 4)
    cut = cut[:hdr.hdr_len + hdr.type_len - 4] + cut[hdr.hdr_len + hdr.type_len:]
    with pytest.raises(ParseError):
        reader.parse(cut)
    b = BtfBuilder()
    b.raw("s", STRUCT, 0xFFFFFF, False, 4, b"")
    with pytest.raises(ParseError, match="vlen 16777215"):
        reader.parse(b.build())
    b = BtfBuilder()
    b.raw("e", ENUM, 3, False, 4, b"\x00" * 8)
    with pytest.raises(ParseError, match="runs past the type section"):
        reader.parse(b.build())


def test_wide_kind_and_vlen_fields():
    """Kind is 7 bits and vlen 24 bits: a reader with 5/16-bit masks would see INT and a short struct."""
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    members = [(f"m{n}", 1, 0) for n in range(0x10001)]
    b.struct("wide", 4, members)
    parsed = reader.parse(b.build())
    assert parsed.get(2).vlen == 0x10001 and len(parsed.get(2).members) == 0x10001
    b = BtfBuilder()
    b.raw("", 0x21, 0, False, 0)  # kind 33 = 0x21: 0x01 (INT) under a 5-bit mask
    with pytest.raises(ParseError, match="kind 33"):
        reader.parse(b.build())


def test_names_outside_the_string_section_become_warnings():
    b = BtfBuilder()
    b.raw(0x7FFF, INT, 0, False, 4, b.u32(32))
    parsed = reader.parse(b.build())
    assert parsed.get(1).name == "" and "outside the string section" in parsed.warnings[0]


def test_warnings_are_capped():
    b = BtfBuilder()
    for _ in range(reader.MAX_WARNINGS + 5):
        b.raw(0x7FFF, INT, 0, False, 4, b.u32(32))
    parsed = reader.parse(b.build())
    assert len(parsed.warnings) == reader.MAX_WARNINGS + 1 and parsed.warnings[-1] == "5 more warnings are not listed"


def test_split_blobs(corpus, parsed):
    module = split_corpus(corpus)
    assert reader.looks_split(module.data) and not reader.looks_split(corpus.data)
    assert reader.survey(module.data) == (module.builder.next_id - module.builder.first_id, True)
    reader.check_base(module.data, parsed)
    split = reader.parse(module.data, base=parsed)
    kvm = split.get(module.ids["kvm"])
    assert kvm.name == "kvm" and [m.name for m in kvm.members] == ["tasks", "vcpus"]
    assert split.get(module.ids["kvm_init"]).name == "kvm_init" and split.str_start == parsed.header.str_len
    assert split.get(module.ids["vmx_e"]).values[0].name == "VMX_ON"
    with pytest.raises(TypeError):
        reader.parse(module.data, base="base")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        reader.check_base(module.data, None)  # type: ignore[arg-type]


def test_a_wrong_base_is_refused(corpus):
    module = split_corpus(corpus)
    shifted = BtfBuilder()
    shifted.s("padding_string_that_shifts_every_offset")
    for _ in range(corpus.builder.next_id - 1):
        shifted.int_("int", 4, SIGNED)
    with pytest.raises(ParseError, match="base does not match"):
        reader.check_base(module.data, reader.parse(shifted.build()))
    small = BtfBuilder()
    small.int_("int", 4, SIGNED)
    with pytest.raises(ParseError, match="base does not match"):
        reader.check_base(module.data, reader.parse(small.build()))
    big_base = reader.parse(kernel_corpus(big_endian=True).data)
    with pytest.raises(ParseError, match="byte orders differ"):
        reader.check_base(module.data, big_base)


def test_a_split_blob_without_its_base_still_parses_with_warnings(corpus):
    module = split_corpus(corpus)
    count, split = reader.survey(module.data)
    assert split and count == 7


def test_infer_pointer_size():
    assert reader.infer_pointer_size(reader.parse(kernel_corpus(8).data)) == 8
    assert reader.infer_pointer_size(reader.parse(kernel_corpus(4).data)) == 4
    assert reader.infer_pointer_size(reader.parse(_small())) is None


def test_strip_follows_modifiers_and_stops_on_loops(corpus, parsed):
    assert reader.strip(parsed, corpus.ids["u64"]).name == "long long unsigned int"
    assert reader.strip(parsed, corpus.ids["pcc"]).kind == 2
    b = BtfBuilder()
    b.const(2)
    b.typedef("loop", 1)
    assert reader.strip(reader.parse(b.build()), 1) is None


def test_cancellation_and_the_type_cap():
    b = BtfBuilder()
    for n in range(5000):
        b.int_("int", 4, SIGNED)
    data = b.build()
    with pytest.raises(AnalysisCancelled):
        reader.parse(data, should_cancel=lambda: True)
    assert reader.parse(data, should_cancel=lambda: False).count == 5000
    with pytest.raises(LimitError, match="more than 100 BTF types"):
        reader.parse(data, max_types=100)
    with pytest.raises(TypeError):
        reader.parse("not bytes")  # type: ignore[arg-type]


def test_limits_on_the_blob_size(monkeypatch):
    monkeypatch.setattr(reader, "MAX_BLOB", 16)
    with pytest.raises(LimitError):
        reader.parse_header(_small())
    assert reader.probe_header(_small()) is None


def test_kind_zero_records_are_kept_and_never_used_as_data():
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.raw("", 0, 0, False, 0)
    b.struct("s", 4, [("a", 2, 0)])
    parsed = reader.parse(b.build())
    assert parsed.stats.count(0) == 1 and parsed.get(2).kind == 0
    from btf_import.core.plan import Bytes, build_plan

    plan = build_plan(parsed)
    assert dict(plan.types)["s"].members[0].type == Bytes(0)
    assert any("(UNKN) is not a data type" in w for w in plan.warnings)


def test_layout_entries_of_the_provisional_kinds_are_trusted_with_a_warning():
    """Kinds 20 to 22 are still in the Linux 7.4 release candidates: a changed entry sizes their records."""
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.raw("", 20, 2, False, 8, bytes(8 + 2 * 8))  # LOC_PARAM laid out as (8, 8) instead of (4, 4)
    b.struct("s", 4, [("a", 1, 0)])
    data = b.build(extra_layout={20: (8, 8)})
    parsed = reader.parse(data)
    assert parsed.get(2).kind == 20 and parsed.get(3).name == "s"
    assert any("differs from the Linux 7.4 release candidates" in w for w in parsed.warnings)
    assert reader.survey(data) == (3, False)
    with pytest.raises(ParseError, match="layout entry of INT"):
        reader.parse(b.build(extra_layout={1: (8, 0), 20: (8, 8)}))


def test_the_element_cap(monkeypatch):
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    b.struct("s", 16, [(f"m{n}", 1, 32 * n) for n in range(4)])
    data = b.build()
    with pytest.raises(LimitError, match="more than 3 members"):
        reader.parse(data, max_elements=3)
    assert reader.parse(data, max_elements=4).get(2).vlen == 4
    monkeypatch.setattr(reader, "MAX_ELEMENTS", 3)
    with pytest.raises(LimitError):
        reader.survey(data)
    with pytest.raises(LimitError):
        reader.parse(data)


def test_cancellation_inside_every_kind_of_record():
    kernel = kernel_corpus()
    base = reader.parse(kernel.data)
    b = BtfBuilder(base=kernel.builder)
    i = kernel.ids["int"]
    b.func_proto(i, [(f"p{n}", i) for n in range(5000)])
    var = b.var("v", i)
    b.datasec(".data", 4, [(var, 0, 4)] * 5000)
    b.enum("e", 4, [(f"E{n}", n) for n in range(5000)])
    b.enum64("e64", 8, [(f"F{n}", n) for n in range(5000)])
    data = b.build()
    for walk in (lambda c: reader.parse(data, base=base, should_cancel=c), lambda c: reader.survey(data, c),
                 lambda c: reader.check_base(data, base, c)):
        polls = []
        with pytest.raises(AnalysisCancelled):
            walk(lambda: polls.append(1) or len(polls) > 1)


def test_legacy_bits_are_looked_up_once_per_type(corpus, parsed):
    memo = {}
    assert reader.legacy_bits(parsed, corpus.ids["int6"], memo) == (2, 6)
    assert memo == {corpus.ids["int6"]: (2, 6)}
    memo[corpus.ids["int6"]] = (0, 1)
    assert reader.legacy_bits(parsed, corpus.ids["int6"], memo) == (0, 1)  # the memo answers
    assert reader.legacy_bits(parsed, corpus.ids["int"]) is None
    member = parsed.get(corpus.ids["legacy_bits"]).members[1]
    assert reader.legacy_bitfield(parsed, member) == (6, 6)


def _distilled(kernel):
    """A distilled base for :func:`split_corpus`-style modules: the named types they use, sizes only."""
    d = BtfBuilder()
    ids = {"int": d.int_("int", 4, SIGNED), "list_head": d.struct("list_head", 16, []),
           "opaque": d.fwd("opaque"), "pid_type": d.enum("pid_type", 4, []), "double": d.float_("double", 8)}
    return d, ids


def _module_on(d, ids):
    m = BtfBuilder(base=d)
    kvm = m.struct("kvm", 40, [("tasks", ids["list_head"], 0), ("vcpus", ids["int"], 128),
                               ("o", m.ptr(ids["opaque"]), 192), ("t", ids["pid_type"], 256),
                               ("d", ids["double"], 256 + 64)])
    m.func("kvm_init", m.func_proto(ids["int"], [("kvm", m.ptr(kvm))]))
    return m, kvm


def test_relocating_a_module_from_its_distilled_base_onto_the_full_base():
    kernel = kernel_corpus()
    full = reader.parse(kernel.data)
    d, ids = _distilled(kernel)
    assert reader.looks_distilled(reader.parse(d.build())) and not reader.looks_distilled(full)
    m, kvm = _module_on(d, ids)
    split = reader.parse(m.build(), base=dataclasses.replace(reader.parse(d.build()), distilled=True))
    moved = reader.relocate(split, full)
    assert moved.base is full and moved.first_id == full.last_id + 1 and moved.count == split.count
    kvm_type = moved.get(kvm - split.first_id + moved.first_id)
    targets = [m.type_id for m in kvm_type.members]
    assert targets[0] == kernel.ids["list_head"] and targets[1] == kernel.ids["int"]
    assert full.get(moved.get(targets[2]).ref).name == "opaque" and targets[3] == kernel.ids["pid_type"]
    assert targets[4] == kernel.ids["dbl"]
    proto = moved.get(moved.last_id).ref
    assert moved.get(moved.get(proto).params[0].type_id).ref == kvm_type.id


def test_relocation_refuses_what_does_not_match():
    kernel = kernel_corpus()
    full = reader.parse(kernel.data)
    d, ids = _distilled(kernel)
    ids["ghost"] = d.struct("ghost_t", 8, [])
    m = BtfBuilder(base=d)
    m.struct("uses", 8, [("g", ids["ghost"], 0)])
    split = reader.parse(m.build(), base=reader.parse(d.build()))
    with pytest.raises(ParseError, match="1 of the types the module uses are not in it .the first: struct ghost_t"):
        reader.relocate(split, full)
    with pytest.raises(ParseError, match="byte orders differ"):
        reader.relocate(split, reader.parse(kernel_corpus(big_endian=True).data))
    with pytest.raises(ParseError, match="only split BTF"):
        reader.relocate(full, full)
    with pytest.raises(ParseError, match="itself split"):
        reader.relocate(split, split)
    with pytest.raises(TypeError):
        reader.relocate(split, None)  # type: ignore[arg-type]
    dangling = BtfBuilder(base=d)
    dangling.ptr(4000)  # past every base id and the module's own: moved along, still dangling
    dangling.ptr(ids["opaque"])  # a FWD with no definition in this full base: the FWD itself matches
    moved = reader.relocate(reader.parse(dangling.build(), base=reader.parse(d.build())), full)
    assert moved.get(moved.first_id).ref > moved.last_id
    assert full.get(moved.get(moved.first_id + 1).ref).name == "opaque"


# --------------------------------------------------------------------------- libbpf's relocation rule


def _task_struct_kernel(*sizes):
    """A full base with ``int`` and one ``struct task_struct`` (with a member) per size in ``sizes``."""
    full = BtfBuilder()
    i = full.int_("int", 4, SIGNED)
    ids = [full.struct("task_struct", size, [("pid", i, 0)]) for size in sizes]
    return reader.parse(full.build()), ids


def _module_using_task_struct(size, by_value):
    """A distilled base (``int``, a ``task_struct`` shell of ``size``) and a module using it by pointer or by value."""
    d = BtfBuilder()
    i = d.int_("int", 4, SIGNED)
    task = d.struct("task_struct", size, [])
    m = BtfBuilder(base=d)
    pointer = m.ptr(task)
    m.func("mod_fn", m.func_proto(i, [("p", pointer)]))
    if by_value:  # through a typedef, a const and an array, as libbpf follows them
        m.struct("holder", 2 * size, [("t", m.array(m.const(m.typedef("task_t", task)), 2), 0)])
    return reader.parse(m.build(), base=dataclasses.replace(reader.parse(d.build()), distilled=True)), pointer


def test_a_struct_used_by_pointer_relocates_whatever_its_size():
    """libbpf checks a struct's size only when the module embeds it or its name is ambiguous in the base."""
    full, (task,) = _task_struct_kernel(9152)
    split, pointer = _module_using_task_struct(9088, by_value=False)
    moved = reader.relocate(split, full)
    assert moved.get(pointer - split.first_id + moved.first_id).ref == task
    embedded, _pointer = _module_using_task_struct(9088, by_value=True)
    with pytest.raises(ParseError, match="not in it .the first: struct task_struct"):
        reader.relocate(embedded, full)
    same_size, _pointer = _module_using_task_struct(9152, by_value=True)
    assert reader.relocate(same_size, full).base is full


def test_an_ambiguous_struct_name_is_matched_by_size_and_refused_when_the_size_does_not_decide():
    full, (small, large) = _task_struct_kernel(64, 9088)
    split, pointer = _module_using_task_struct(9088, by_value=False)
    moved = reader.relocate(split, full)
    assert moved.get(pointer - split.first_id + moved.first_id).ref == large != small
    twins, _ids = _task_struct_kernel(9088, 9088)
    with pytest.raises(ParseError, match="task_struct .9088 bytes. has 2 candidates of that size"):
        reader.relocate(split, twins)
    unmatched, _ids = _task_struct_kernel(64, 128)
    with pytest.raises(ParseError, match="not in it"):
        reader.relocate(split, unmatched)


def test_integers_match_by_encoding_and_prefer_full_width_ones():
    full = BtfBuilder()
    full.int_("unsigned int", 4, 0, bits=4)  # a legacy bitfield integer first
    whole = full.int_("unsigned int", 4)
    signed_char = full.int_("char", 1, SIGNED | CHAR)
    d = BtfBuilder()
    uint = d.int_("unsigned int", 4)
    char = d.int_("char", 1, CHAR)  # an unsigned char: the base's char is signed
    m = BtfBuilder(base=d)
    m.ptr(uint)
    parsed_full = reader.parse(full.build())
    moved = reader.relocate(reader.parse(m.build(), base=reader.parse(d.build())), parsed_full)
    assert moved.get(moved.first_id).ref == whole
    m.ptr(char)
    with pytest.raises(ParseError, match="not in it .the first: int char"):
        reader.relocate(reader.parse(m.build(), base=reader.parse(d.build())), parsed_full)
    assert signed_char


def test_enums_match_by_name_and_size_and_prefer_the_one_with_enumerators():
    """A distilled ENUM stands for a full-base ENUM or ENUM64 of the same name and size (libbpf's rule)."""
    full = BtfBuilder()
    full.enum("mode", 4, [])  # a forward declaration first
    mode = full.enum("mode", 4, [("A", 1)])
    full.enum("wide", 4, [("C", 1)])  # the same name with another size
    wide = full.enum64("wide", 8, [("B", 1 << 40)])
    d = BtfBuilder()
    d_mode, d_wide = d.enum("mode", 4, []), d.enum("wide", 8, [])
    m = BtfBuilder(base=d)
    m.struct("holder", 16, [("m", d_mode, 0), ("w", d_wide, 64)])
    moved = reader.relocate(reader.parse(m.build(), base=reader.parse(d.build())), reader.parse(full.build()))
    assert [member.type_id for member in moved.get(moved.first_id).members] == [mode, wide]


def test_embedded_structs_are_found_through_loops_and_dangling_references():
    full, (task,) = _task_struct_kernel(16)
    d = BtfBuilder()
    shell = d.struct("task_struct", 16, [])
    m = BtfBuilder(base=d)
    loop = m.typedef("loop_a", m.next_id + 1)
    m.typedef("loop_b", loop)
    m.struct("holder", 48, [("a", loop, 0), ("b", 999, 0), ("c", m.ptr(shell), 0), ("d", shell, 128),
                            ("e", shell, 256)])
    split = reader.parse(m.build(), base=reader.parse(d.build()))
    assert reader._embedded_composites(split, reader._Poller(None, "test")) == {shell}
    assert reader.relocate(split, full).get(split.last_id - split.first_id + full.last_id + 1).members[3].type_id \
        == task
