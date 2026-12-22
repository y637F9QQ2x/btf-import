from __future__ import annotations

import dataclasses

import pytest

from btf_import.core import plan as P
from btf_import.core.btf import parse
from btf_import.core.errors import AnalysisCancelled

from btfgen import (BOOL, CHAR, EXTERN, FUNC, GLOBAL, SIGNED, STATIC, BtfBuilder, distilled_corpus, kernel_corpus,
                    split_corpus)


@pytest.fixture(scope="module")
def corpus():
    return kernel_corpus()


@pytest.fixture(scope="module")
def planned(corpus):
    return P.build_plan(parse(corpus.data), ptr_size_hint=8)


def defs(result):
    return dict(result.types)


def build(builder: BtfBuilder, **kwargs):
    return P.build_plan(parse(builder.build()), **kwargs)


def base_types(b: BtfBuilder):
    ids = {"int": b.int_("int", 4, SIGNED), "uint": b.int_("unsigned int", 4), "char": b.int_("char", 1, SIGNED | CHAR),
           "long": b.int_("long int", 8, SIGNED), "u64": b.int_("long long unsigned int", 8)}
    return ids


def test_the_corpus_plan(planned):
    names = [name for name, _d in planned.types]
    assert names[:9] == ["list_head", "page_flags", "legacy_bits", "u_val", "outer", "task_struct", "pkt", "foo",
                         f"list_head__btf{51}"]
    assert dict(planned.type_counts) == {"struct": 9, "union": 1, "enum": 5, "typedef": 5}
    assert planned.ptr_size == 8 and planned.ptr_size_source == "BTF long int" and planned.warnings == ()
    assert planned.datasecs == ((".data..percpu", 0x100), (".data", 0x20))


def test_naming_collisions_and_renames(planned):
    d = defs(planned)
    assert ("struct", "list_head", "list_head__btf51") in planned.renamed
    assert ("enum", "foo", "foo__enum") in planned.renamed
    assert isinstance(d["foo"], P.StructDef) and isinstance(d["foo__enum"], P.EnumDef)
    assert "list_head" in d and d["list_head__btf51"].size == 4
    assert "bool" not in d and "uint8_t" not in d  # reserved typedef names
    assert ("typedef", "bool", "reserved name, references use its target") in planned.skipped


def test_identical_duplicates_share_one_definition():
    b = BtfBuilder()
    i = base_types(b)
    first = b.struct("pair", 8, [("a", i["int"], 0), ("b", i["int"], 32)])
    second = b.struct("pair", 8, [("a", i["int"], 0), ("b", i["int"], 32)])
    holder = b.struct("holder", 16, [("x", first, 0), ("y", second, 64)])
    result = build(b)
    d = defs(result)
    assert [n for n, _d in result.types].count("pair") == 1 and result.renamed == ()
    assert [m.type for m in d["holder"].members] == [P.Named("struct", "pair", 8, 4)] * 2
    assert holder


def test_typedef_rules():
    b = BtfBuilder()
    i = base_types(b)
    foo = b.struct("foo", 4, [("v", i["int"], 0)])
    b.typedef("foo", foo)  # self-alias: not defined
    td_int = b.typedef("bar", i["int"])
    b.struct("bar", 4, [("w", i["int"], 0)])  # struct bar is named first (structs before typedefs)
    bool_int = b.int_("_Bool", 1, BOOL)
    bool_td = b.typedef("bool", bool_int)
    uses = b.struct("uses", 8, [("flag", bool_td, 0), ("t", td_int, 32)])
    anon = b.struct("", 4, [("counter", i["int"], 0)])
    atomic = b.typedef("atomic_t", anon)
    b.typedef("atomic2_t", anon)  # a second typedef of the same anonymous struct: a plain typedef
    holder = b.struct("holder", 4, [("a", atomic, 0)])
    anon_e = b.enum("", 4, [("RED", 0)])
    b.typedef("color_t", anon_e)
    loop_a = b.typedef("loop_a", b.next_id + 1)
    b.typedef("loop_b", loop_a)
    result = build(b)
    d = defs(result)
    assert "foo" in d and isinstance(d["foo"], P.StructDef)
    assert ("typedef", "bar", "bar__typedef") in result.renamed and isinstance(d["bar__typedef"], P.TypedefDef)
    assert [m.type for m in d["uses"].members] == [P.Bool(1), P.Named("typedef", "bar__typedef", 4, 4)]
    assert isinstance(d["atomic_t"], P.StructDef) and d["atomic_t"].name == "atomic_t"
    assert d["holder"].members[0].type == P.Named("struct", "atomic_t", 4, 4)
    assert d["atomic2_t"] == P.TypedefDef("atomic2_t", P.Named("struct", "atomic_t", 4, 4))
    assert isinstance(d["color_t"], P.EnumDef) and d["color_t"].values == (("RED", 0),)
    assert d["loop_a"].target == P.Void() and d["loop_b"].target == P.Void()
    assert any("refers to itself" in w for w in result.warnings)
    assert uses and holder


def test_anonymous_enums_are_named_after_their_first_enumerator():
    b = BtfBuilder()
    b.enum("", 4, [("TASK_COMM_LEN", 16)])
    b.enum("", 4, [("TASK_COMM_LEN", 16), ("OTHER", 1)])
    third = b.enum("", 4, [])
    result = build(b)
    names = [n for n, _d in result.types]
    assert names == ["anon_enum_TASK_COMM_LEN", "anon_enum_TASK_COMM_LEN__btf2", f"anon_enum__btf{third}"]


def test_empty_enums_forward_declare_full_ones():
    b = BtfBuilder()
    i = base_types(b)
    fwd = b.enum("state", 4, [])
    b.enum("state", 4, [("ON", 1)])
    lonely = b.enum("lonely", 4, [])
    s = b.struct("s", 8, [("a", fwd, 0), ("b", lonely, 32)])
    result = build(b)
    d = defs(result)
    assert d["state"].values == (("ON", 1),) and d["lonely"].values == ()
    assert [m.type for m in d["s"].members] == [P.Named("enum", "state", 4, 4), P.Named("enum", "lonely", 4, 4)]
    assert i and s


def test_inline_anonymous_members_and_flexible_arrays(planned):
    d = defs(planned)
    member = d["outer"].members[0]
    assert member.name == "" and isinstance(member.type, P.Inline) and member.type.definition.name is None
    assert [m.name for m in member.type.definition.members] == ["x", "y"]
    flex = d["task_struct"].members[-1]
    assert (flex.name, flex.offset, flex.type) == ("flex", 68, P.Array(P.Int(4, True), 0))


def test_bitfield_placement(planned):
    d = defs(planned)
    assert [(m.name, m.offset, m.bit_position, m.bit_width) for m in d["page_flags"].members] == [
        ("a", 0, 0, 3), ("b", 0, 3, 5), ("c", 4, 3, 3), ("d", 5, 0, 0)]
    assert [(m.offset, m.bit_position, m.bit_width) for m in d["legacy_bits"].members] == [(0, 0, 4), (0, 6, 6)]
    assert all(m.type == P.Int(4, False) for m in d["legacy_bits"].members)


def test_the_packed_rule(planned):
    d = defs(planned)
    assert d["pkt"].packed and d["pkt"].align == 1 and d["pkt"].size == 7
    assert not d["task_struct"].packed and d["task_struct"].align == 8
    b = BtfBuilder()
    i = base_types(b)
    b.struct("i386_style", 12, [("a", i["int"], 0), ("b", i["u64"], 32)])  # u64 at offset 4
    b.struct("odd_size", 5, [("a", i["int"], 0)])
    b.struct("natural", 16, [("a", i["int"], 0), ("b", i["u64"], 64)])
    result = defs(build(b))
    assert result["i386_style"].packed and result["odd_size"].packed and not result["natural"].packed


def test_members_outside_the_struct_are_dropped():
    b = BtfBuilder()
    i = base_types(b)
    b.struct("bad", 4, [("ok", i["int"], 0), ("beyond", i["int"], 32), ("wide", i["int"], 0, 40),
                        ("outside", i["int"], 30, 4), ("odd", i["int"], 3), ("zero", b.next_id + 1, 32),
                        ("broken", 999, 0)])
    b.array(i["int"], 0)
    result = build(b)
    members = defs(result)["bad"].members
    assert [m.name for m in members] == ["ok", "zero", "broken"]
    assert members[2].type == P.Bytes(0) and members[1].type == P.Array(P.Int(4, True), 0)
    text = "\n".join(result.warnings)
    for needle in ("member beyond lies outside", "bitfield wide is wider", "bitfield outside lies outside",
                   "member odd is not byte-aligned", "type id 999 does not exist",
                   "member broken has no valid size"):
        assert needle in text, needle


def test_modifiers_and_tags_fold(corpus, planned):
    d = defs(planned)
    task = {m.name: m.type for m in d["task_struct"].members}
    assert task["state"] == P.Qual(P.Int(8, True), False, True)
    assert task["ubuf"] == P.Ptr(P.Char())  # TYPE_TAG user dropped
    assert task["fn"] == P.Ptr(P.Func(P.Int(4, True), (("arg", P.Ptr(P.Named("struct", "opaque", 0, 1))),), False))
    b = BtfBuilder()
    i = base_types(b)
    cv = b.const(b.volatile(b.restrict(b.const(i["int"]))))
    const_void = b.const(0)
    vptr = b.ptr(0)
    s = b.struct("q", 24, [("cv", cv, 0), ("cvoid_p", b.ptr(const_void), 64), ("vp", vptr, 128)])
    d = defs(build(b))
    assert [m.type for m in d["q"].members] == [P.Qual(P.Int(4, True), True, True),
                                                P.Ptr(P.Qual(P.Void(), True, False)), P.Ptr(P.Void())]
    assert s


def test_prototypes(planned):
    protos = {f.name: f for f in planned.prototypes}
    assert set(protos) == {"schedule_tail", "_printk", "do_static", "same_fn"}
    assert planned.ambiguous == ("dup_fn",)
    assert protos["schedule_tail"].ret == P.Void() and protos["schedule_tail"].params == (
        ("prev", P.Ptr(P.Named("struct", "task_struct", 72, 8))),)
    assert protos["_printk"].varargs and protos["_printk"].params == (("fmt", P.Ptr(P.Qual(P.Char(), True, False))),)
    assert protos["do_static"].linkage == STATIC and protos["schedule_tail"].linkage == GLOBAL
    skipped = {(what, name): why for what, name, why in planned.skipped}
    assert skipped[("prototype", "bad_fn")] == "does not point to a FUNC_PROTO"
    assert "compiler clone" in skipped[("prototype", "do_static.isra.0")]


def test_odd_prototypes():
    b = BtfBuilder()
    i = base_types(b)
    bad = b.func_proto(i["int"], [("a", 0), ("b", i["int"])])
    b.func("void_in_the_middle", bad)
    b.raw("", FUNC, GLOBAL, False, b.func_proto(0, []))
    result = build(b)
    skipped = {name: why for what, name, why in result.skipped}
    assert skipped["void_in_the_middle"] == "invalid parameter list" and skipped["#9"] == "unnamed FUNC"
    assert result.prototypes == ()


def test_variables(planned):
    variables = {v.name: v for v in planned.variables}
    assert set(variables) == {"cpu_number", "runqueues", "jiffies_64"}
    assert (variables["runqueues"].section, variables["runqueues"].offset, variables["runqueues"].size) == (
        ".data..percpu", 0x40, 16)
    assert variables["runqueues"].type == P.Named("struct", "list_head", 16, 8)
    skipped = {(what, name): why for what, name, why in planned.skipped}
    assert skipped[("variable", "CONFIG_X")] == "extern (.data)"
    assert skipped[("variable", "outside_var")] == "outside the 32 bytes of .data"


def test_datasecs_without_sizes_and_odd_entries():
    b = BtfBuilder()
    i = base_types(b)
    v = b.var("counter", i["int"])
    unnamed = b.var("", i["int"])
    f = b.func("helper", b.func_proto(0, []))
    b.datasec(".bss", 0, [(v, 0, 4), (unnamed, 0, 4), (f, 0, 0), (999, 0, 4)])
    result = build(b)
    assert result.variables == (P.VarDecl("counter", ".bss", None, 4, P.Int(4, True), GLOBAL),)
    reasons = [why for what, _n, why in result.skipped if what == "variable"]
    assert reasons == ["unnamed VAR", "entry of .bss is not a VAR", "entry of .bss is not a VAR"]


def test_split_plans_keep_module_types_and_the_base_types_they_use(corpus):
    base = parse(corpus.data)
    module = split_corpus(corpus)
    result = P.build_plan(parse(module.data, base=base), split_only=True)
    assert [n for n, _d in result.types] == ["list_head", "kvm", "vmx_mode"]
    assert [f.name for f in result.prototypes] == ["kvm_init"]
    assert [v.name for v in result.variables] == ["kvm_debug"]
    assert result.renamed == () and result.skipped == ()  # the base's renames and skips are not the module's
    full = P.build_plan(parse(module.data, base=base))
    assert len(full.types) > len(result.types) and "schedule_tail" in {f.name for f in full.prototypes}


def test_pointer_size_inference():
    assert P.build_plan(parse(kernel_corpus(4).data)).ptr_size == 4
    mismatch = P.build_plan(parse(kernel_corpus(4).data), ptr_size_hint=8)
    assert mismatch.ptr_size == 4 and "the view's pointer size is 8 bytes" in mismatch.warnings[0]
    b = BtfBuilder()
    b.int_("int", 4, SIGNED)
    assert build(b, ptr_size_hint=4).ptr_size == 4 and build(b, ptr_size_hint=4).ptr_size_source == "view"
    assert build(b).ptr_size == 8 and build(b, ptr_size_hint=3).ptr_size_source == "default"


def test_degraded_types_never_raise():
    b = BtfBuilder()
    odd_int = b.int_("int24", 3, SIGNED)
    odd_float = b.float_("float3", 3)
    odd_enum = b.enum("odd", 3, [("A", 1)])
    fwd = b.fwd("ghost")
    b.enum("ghost", 4, [("GHOST", 0)])
    union_fwd = b.fwd("u_only", union=True)
    loc = b.loc_param(4, 0, [])
    unknown_holder = b.struct("holder", 32, [("i", odd_int, 0), ("f", odd_float, 32), ("e", odd_enum, 64),
                                             ("g", b.ptr(fwd), 128), ("u", b.ptr(union_fwd), 192),
                                             ("l", loc, 0)])
    result = build(b)
    d = defs(result)
    members = {m.name: m.type for m in d["holder"].members}
    assert members["i"] == P.Bytes(3) and members["f"] == P.Bytes(3)
    assert members["e"] == P.Named("enum", "odd", 3, 1) and d["odd"].size == 4
    assert members["g"] == P.Ptr(P.Named("struct", "ghost__struct", 0, 1))
    assert members["u"] == P.Ptr(P.Named("union", "u_only", 0, 1)) and members["l"] == P.Bytes(0)
    assert unknown_holder and not any("internal error" in w for w in result.warnings)


def test_internal_errors_are_contained(monkeypatch):
    b = BtfBuilder()
    i = base_types(b)
    b.struct("fine", 4, [("a", i["int"], 0)])
    original = P._Planner.struct_def

    def explode(self, t, name, depth):
        if name == "fine":
            raise RuntimeError("boom")
        return original(self, t, name, depth)

    monkeypatch.setattr(P._Planner, "struct_def", explode)
    result = build(b)
    assert result.types == () and any("internal error while planning type" in w for w in result.warnings)


def test_cancellation():
    b = BtfBuilder()
    for _ in range(5000):
        b.int_("int", 4, SIGNED)
    with pytest.raises(AnalysisCancelled):
        P.build_plan(parse(b.build()), should_cancel=lambda: True)


def test_sanitize_and_describe():
    assert P.sanitize("a.b-c") == "a_b_c" and P.sanitize("9lives") == "_9lives" and P.sanitize("") == ""
    assert len(P.sanitize("x" * 1000)) == P.MAX_IDENT
    func = P.Func(P.Void(), tuple((f"p{n}", P.Int(4, True)) for n in range(9)), True)
    assert P.describe(func).endswith("int32_t, ..., ...)")
    assert P.describe(P.Func(P.Int(4, False), (), True)) == "uint32_t (*)(...)"
    assert P.describe(P.Func(P.Void(), (), False)) == "void (*)(void)"
    assert P.describe(P.Array(P.Float(8), 2)) == "double[2]" and P.describe(P.Float(16)) == "float128"
    assert P.describe(P.Qual(P.Bool(1), True, True)) == "const volatile bool"
    assert P.describe(P.Bytes(3)) == "uint8_t[3]" and P.describe(P.Named("typedef", "u8", 1, 1)) == "u8"
    assert P.describe(P.Inline(P.EnumDef(None, 4, False, ()))) == "enum {...}"
    assert P.describe(P.Inline(P.StructDef(None, True, 4, 4, False, ()))) == "union {...}"
    deep = P.Void()
    for _ in range(30):
        deep = P.Ptr(deep)
    assert P.describe(deep).startswith("...") and P.describe(object()) == "?"  # type: ignore[arg-type]


def test_enum64_values_keep_their_sign(planned):
    d = defs(planned)
    assert d["big_flags"].values == (("BIG_A", 1 << 40), ("BIG_NEG", -2)) and d["big_flags"].signed
    assert d["big_flags"].size == 8 and d["pid_type"].values[-1] == ("PIDTYPE_MAX", 4)


def test_externs_and_static_variables_linkage():
    b = BtfBuilder()
    i = base_types(b)
    a = b.var("a_static", i["int"], STATIC)
    e = b.var("an_extern", i["int"], EXTERN)
    b.datasec(".data", 8, [(a, 0, 4), (e, 4, 4)])
    result = build(b)
    assert [(v.name, v.linkage) for v in result.variables] == [("a_static", STATIC)]


def test_more_resolution_paths():
    b = BtfBuilder()
    i = base_types(b)
    inner_const = b.const(i["int"])
    hidden = b.typedef("", inner_const)  # unnamed typedefs resolve through
    outer = b.volatile(hidden)
    real = b.struct("real", 4, [("v", i["int"], 0)])
    fwd = b.fwd("real")
    bad_proto = b.func_proto(i["int"], [("a", 0), ("b", i["int"])])
    taken = b.struct("x__btf999", 4, [("v", i["int"], 0)])
    b.struct("holder", 32, [("q", outer, 0), ("f", b.ptr(fwd), 64), ("p", b.ptr(bad_proto), 128)])
    result = build(b)
    members = {m.name: m.type for m in defs(result)["holder"].members}
    assert members["q"] == P.Qual(P.Int(4, True), True, True)
    assert members["f"] == P.Ptr(P.Named("struct", "real", 4, 4))
    assert members["p"] == P.Ptr(P.Void())
    assert P.describe(P.Char()) == "char" and real and taken


def test_names_that_are_already_taken_get_a_numbered_suffix():
    b = BtfBuilder()
    i = base_types(b)
    b.struct("x", 4, [("v", i["int"], 0)])
    b.struct(f"x__btf{b.next_id + 1}", 4, [("v", i["int"], 0)])
    third = b.struct("x", 8, [("v", i["int"], 0)])
    result = build(b)
    assert ("struct", "x", f"x__btf{third}_1") in result.renamed


def test_planning_warnings_are_capped():
    b = BtfBuilder()
    odd = [b.int_(f"odd{n}", 3) for n in range(P.MAX_WARNINGS + 20)]
    b.struct("many", 4 * len(odd), [(f"m{n}", t, 32 * n) for n, t in enumerate(odd)])
    result = build(b)
    assert len(result.warnings) == P.MAX_WARNINGS + 1 and result.warnings[-1].endswith("more warnings are not listed")


def test_a_distilled_base_is_referenced_by_name_never_defined(corpus):
    base, module = distilled_corpus(corpus)
    parsed = parse(module.data, base=dataclasses.replace(parse(base.data), distilled=True))
    result = P.build_plan(parsed, split_only=True)
    d = defs(result)
    assert list(d) == ["kvm"] and result.named_only == ("list_head", "pid_type")
    members = {m.name: m.type for m in d["kvm"].members}
    assert members["tasks"] == P.Named("struct", "list_head", 16, 8)
    assert members["t"] == P.Named("enum", "pid_type", 4, 4) and members["o"] == P.Ptr(P.Named("struct", "opaque", 0, 1))
    assert d["kvm"].align == 8 and not d["kvm"].packed
    everything = P.build_plan(parsed)
    assert "list_head" not in dict(everything.types) and everything.named_only == ("list_head", "pid_type")
    undistilled = P.build_plan(parse(module.data, base=parse(base.data)), split_only=True)
    assert "list_head" in dict(undistilled.types) and undistilled.named_only == ()


def test_imported_kernel_functions_are_planned_for_a_module(corpus):
    parsed = parse(split_corpus(corpus).data, base=parse(corpus.data))
    result = P.build_plan(parsed, split_only=True, extern_names={"_printk", "do_static", "schedule_tail", "nope"})
    assert sorted(f.name for f in result.externs) == ["_printk", "schedule_tail"]  # do_static is static
    assert "task_struct" in dict(result.types)  # reached only through schedule_tail's parameter
    assert P.build_plan(parsed, split_only=True).externs == ()
    assert P.build_plan(parsed, extern_names={"_printk"}).externs == ()  # only for split plans


def test_the_i386_abi_aligns_eight_byte_scalars_to_four():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    b.int_("long int", 4, SIGNED)
    u64 = b.int_("long long unsigned int", 8)
    b.struct("i386_style", 12, [("a", i, 0), ("b", u64, 32)])
    b.struct("with_double", 12, [("a", i, 0), ("d", b.float_("double", 8), 32)])
    x86 = defs(build(b, arch_hint="x86"))
    assert not x86["i386_style"].packed and x86["i386_style"].align == 4 and not x86["with_double"].packed
    other = defs(build(b, arch_hint="armv7"))
    assert other["i386_style"].packed and other["i386_style"].align == 1


def test_the_work_budget_stops_hostile_graphs(monkeypatch):
    monkeypatch.setattr(P, "STEPS_PER_TYPE", 0)
    monkeypatch.setattr(P, "STEPS_FLOOR", 2)
    b = BtfBuilder()
    i = base_types(b)
    b.struct("s", 8, [("p", b.ptr(b.ptr(b.ptr(i["int"]))), 0)])
    result = build(b)
    assert any("planning stopped expanding types" in w for w in result.warnings)
    assert defs(result)["s"].members[0].type == P.Ptr(P.Ptr(P.Void()))


def test_alignment_does_not_depend_on_nesting_depth_or_order():
    b = BtfBuilder()
    i = base_types(b)
    first = b.next_id
    for n in range(100):  # level0 holds level1 ... level99 holds a u64: planned outermost first
        b.struct(f"level{n}", 8, [("in", first + n + 1, 0)] if n < 99 else [("v", i["u64"], 0)])
    result = defs(build(b))
    assert all(result[f"level{n}"].align == 8 and not result[f"level{n}"].packed for n in range(100))
    c = BtfBuilder()
    ci = base_types(c)
    a_id = c.next_id
    c.struct("a", 8, [("b", a_id + 1, 0)])  # a and b contain each other by value (corrupt input)
    c.struct("b", 8, [("a", a_id, 0), ("v", ci["u64"], 0)])
    looped = defs(build(c))
    assert {"a", "b"} <= set(looped) and looped["b"].align == 8


def test_describe_spells_out_a_bounded_number_of_nodes():
    func = P.Func(P.Int(4, True), tuple((f"p{n}", P.Int(4, True)) for n in range(8)), False)
    for _level in range(6):
        func = P.Func(func, tuple((f"p{n}", P.Ptr(func)) for n in range(8)), False)  # 8^6 nodes as a tree
    text = P.describe(func)
    assert "..." in text and len(text) < 4000


def test_same_named_types_compare_their_member_types():
    b = BtfBuilder()
    i = base_types(b)
    deep = i["int"]
    for _n in range(70):
        deep = b.const(deep)
    fwd = b.fwd("later")

    def holder(inner):
        anon = b.struct("", 8, [("x", inner, 0)])
        array = b.array(b.const(i["char"]), 4)
        innermost = b.ptr(b.func_proto(i["int"], []))
        nested = b.ptr(b.func_proto(i["int"], [("cb", b.ptr(b.func_proto(i["int"], [("cb", innermost)])))]))
        callback = b.ptr(b.func_proto(0, [("cb", nested)]))
        anon_enum = b.enum("", 4, [("ONE", 1)])
        named = b.typedef("my_t", b.float_("double", 8))
        return b.struct("holder", 48, [("a", anon, 0), ("arr", array, 64), ("fn", callback, 128),
                                       ("e", anon_enum, 192), ("m", 9999, 224), ("v", b.ptr(0), 256),
                                       ("d", deep, 320), ("t", named, 320), ("f", b.ptr(fwd), 320)])

    holder(i["int"])
    same = holder(i["int"])
    other = holder(i["uint"])
    names = [n for n, _d in build(b).types]
    assert names.count("holder") == 1 and f"holder__btf{other}" in names and f"holder__btf{same}" not in names


def test_an_enum_and_an_enum64_with_the_same_values_are_one_type():
    b = BtfBuilder()
    b.enum("mode", 8, [("A", 1), ("B", 2)])
    b.enum64("mode", 8, [("A", 1), ("B", 2)])
    b.enum64("mode", 8, [("A", 1), ("B", 3)])
    names = [n for n, _d in build(b).types]
    assert names == ["mode", "mode__btf3"]


# --------------------------------------------------------------------------- 1.0.0 audit follow-ups


def _shell_base():
    d = BtfBuilder()
    ids = {"u8": d.int_("unsigned char", 1), "u32": d.int_("unsigned int", 4), "long": d.int_("long int", 8, SIGNED),
           "in6_addr": d.struct("in6_addr", 16, [])}
    return d, ids


def test_a_shell_alignment_is_an_upper_bound_that_placement_lowers():
    d, ids = _shell_base()
    m = BtfBuilder(base=d)
    m.struct("sk_entry", 20, [("family", ids["u32"], 0), ("addr", ids["in6_addr"], 32)])
    m.struct("packed_one", 21, [("tag", ids["u8"], 0), ("v", ids["u32"], 8), ("addr", ids["in6_addr"], 40)])
    m.struct("shell_at_one", 17, [("tag", ids["u8"], 0), ("addr", ids["in6_addr"], 8)])
    wrap = m.struct("wrap", 16, [("a", ids["in6_addr"], 0)])
    m.struct("holds_wrap", 20, [("k", ids["u32"], 0), ("w", wrap, 32)])
    m.struct("two_shells", 32, [("a", ids["in6_addr"], 0), ("b", ids["in6_addr"], 128)])
    base = dataclasses.replace(parse(d.build()), distilled=True)
    d_ = defs(P.build_plan(parse(m.build(), base=base), split_only=True))
    layout = {name: (d_[name].align, d_[name].packed) for name in d_}
    assert layout["sk_entry"] == (4, False)  # the u32 at 4 and the size 20 bound in6_addr's alignment to 4
    assert layout["packed_one"] == (1, True)  # a u32 at offset 1 is packed whatever the shell says
    assert layout["shell_at_one"] == (1, False)  # a shell alone never makes a struct packed
    assert layout["wrap"] == (8, False) and layout["holds_wrap"] == (4, False)  # a guess stays a guess one level up
    assert layout["two_shells"] == (8, False)


def test_a_shell_reference_carries_the_alignment_its_placement_allows():
    d, ids = _shell_base()
    m = BtfBuilder(base=d)
    in6 = ids["in6_addr"]
    m.struct("sk_entry", 20, [("family", ids["u32"], 0), ("addr", in6, 32)])
    m.struct("wrap", 16, [("a", in6, 0)])
    m.struct("arrays", 52, [("k", ids["u32"], 0), ("pair", m.array(in6, 2), 32), ("c", m.const(in6), 8 * 36)])
    m.struct("odd", 17, [("tag", ids["u8"], 0), ("addr", in6, 8)])
    m.struct("by_pointer", 12, [("k", ids["u32"], 0), ("p", m.ptr(in6), 32)])
    m.struct("uses_u32", 8, [("k", ids["u32"], 0), ("v", ids["u32"], 32)])
    base = dataclasses.replace(parse(d.build()), distilled=True)
    result = P.build_plan(parse(m.build(), base=base), split_only=True)
    members = {name: [mm.type for mm in definition.members] for name, definition in defs(result).items()}
    shell = P.Named("struct", "in6_addr", 16, 8)  # the guess: its size's natural alignment, at most a pointer's
    assert members["sk_entry"][1] == P.Named("struct", "in6_addr", 16, 4)
    assert members["wrap"] == [shell]  # nothing lowers it at offset 0 of a 16-byte struct
    assert members["arrays"][1:] == [P.Array(P.Named("struct", "in6_addr", 16, 4), 2),
                                     P.Qual(P.Named("struct", "in6_addr", 16, 4), True, False)]
    assert members["odd"][1] == P.Named("struct", "in6_addr", 16, 1)
    assert members["by_pointer"][1] == P.Ptr(shell)  # a pointer does not hold it by value
    assert members["uses_u32"] == [P.Int(4, False)] * 2
    plain = BtfBuilder()
    plain_int = plain.int_("unsigned int", 4)
    plain.struct("p", 8, [("a", plain_int, 32)])
    planner = P._Planner(parse(plain.build()), 8, None)
    planner.name_types()
    leaf = P.Int(4, False)
    assert planner.placed(leaf, 4, 8) is leaf and planner.shell_refs == frozenset()


def test_an_unsigned_plain_char_keeps_its_sign():
    b = BtfBuilder()
    unsigned_char = b.int_("char", 1)  # pahole for arm64, and everywhere since Linux 6.2 (-funsigned-char)
    flagged = b.int_("char", 1, CHAR)
    signed = b.int_("char", 1, SIGNED | CHAR)
    b.struct("comm", 3, [("u", unsigned_char, 0), ("f", flagged, 8), ("s", signed, 16)])
    members = [m.type for m in defs(build(b))["comm"].members]
    assert members == [P.Char(False), P.Char(False), P.Char(True)] and P.Char() == P.Char(True)
    assert P.describe(P.Char(False)) == "unsigned char" and P.describe(P.Ptr(P.Char())) == "char*"
    planner = P._Planner(parse(b.build()), 8, None)
    assert planner.canon(P.Char(False)) != planner.canon(P.Char(True))


def test_only_real_typedef_loops_are_voided():
    b = BtfBuilder()
    i = base_types(b)
    first = b.next_id
    b.typedef("c1", first + 1)
    b.typedef("c2", first + 2)
    b.typedef("c3", first)  # c1 -> c2 -> c3 -> c1
    into = b.typedef("into", first)  # leads into the loop without being part of it
    b.typedef("self_t", b.next_id)  # names itself
    b.typedef("fine", i["int"])
    result = build(b)
    d = defs(result)
    assert all(d[name].target == P.Void() for name in ("c1", "c2", "c3", "self_t"))
    assert d["into"].target == P.Named("typedef", "c1", 0, 1) and d["fine"].target == P.Int(4, True)
    looped = sorted(w.split()[1] for w in result.warnings if "refers to itself" in w)
    assert looped == ["c1", "c2", "c3", "self_t"] and into


def test_a_typedef_loop_through_a_qualifier_is_voided():
    b = BtfBuilder()
    i = base_types(b)
    first = b.next_id
    b.typedef("qa", first + 1)  # qa -> const qb
    b.const(first + 2)
    b.typedef("qb", first)  # qb -> qa: a loop that passes through a const
    b.typedef("cq", b.next_id + 1)  # a const typedef of a real type is not a loop
    b.const(i["int"])
    result = build(b)
    d = defs(result)
    assert d["qa"].target == P.Void() and d["qb"].target == P.Void()
    assert d["cq"].target == P.Qual(P.Int(4, True), True, False)
    assert sorted(w.split()[1] for w in result.warnings if "refers to itself" in w) == ["qa", "qb"]
    defs_ = [("x", P.TypedefDef("x", P.Qual(P.Qual(P.Named("typedef", "y", 4, 4), True, False), False, True))),
             ("y", P.TypedefDef("y", P.Named("typedef", "x", 4, 4)))]
    out = dict(P._break_typedef_loops(defs_, P._Warnings()))
    assert out["x"].target == P.Void() and out["y"].target == P.Void()


def test_planner_warnings_past_the_cap_are_counted_once_each():
    warn = P._Warnings()
    for n in range(P.MAX_WARNINGS):
        warn.add(f"w{n}")
    for _repeat in range(5):
        warn.add("over the cap")
        warn.add("also over the cap")
        warn.add("w0")
    assert len(warn.items) == P.MAX_WARNINGS and warn.dropped == 2
    assert warn.result()[-1] == "2 more warnings are not listed"


def test_a_long_typedef_chain_is_walked_once_and_not_called_a_loop():
    count = 200000
    defs_ = [(f"t{n}", P.TypedefDef(f"t{n}", P.Named("typedef", f"t{n + 1}", 4, 4))) for n in range(count - 1)]
    defs_.append((f"t{count - 1}", P.TypedefDef(f"t{count - 1}", P.Int(4, True))))
    polls = []
    planner = P._Planner(parse(BtfBuilder().build()), 8, lambda: polls.append(1) or False)
    result = P._break_typedef_loops(defs_, planner.warn, planner.tick)
    assert len(polls) >= (count - 1) // P.POLL_EVERY and planner.work == count - 1
    voided = [name for name, d in result if d.target == P.Void()]
    assert len(voided) == count - 1 - P.MAX_DEPTH and voided[-1] == f"t{count - 2 - P.MAX_DEPTH}"
    assert not any("refers to itself" in w for w in planner.warn.items)
    assert "the chain of typedefs is longer than 64" in planner.warn.items[0]
    with pytest.raises(AnalysisCancelled):
        P._break_typedef_loops(defs_, P._Warnings(), P._Planner(parse(BtfBuilder().build()), 8, lambda: True).tick)


def test_a_typedef_chain_past_the_depth_cap_through_the_planner():
    b = BtfBuilder()
    i = base_types(b)
    first = b.next_id
    for n in range(100):
        b.typedef(f"t{n}", first + n + 1 if n < 99 else i["int"])
    result = build(b)
    d = defs(result)
    assert [d[f"t{n}"].target == P.Void() for n in range(100)] == [n < 99 - P.MAX_DEPTH for n in range(100)]
    assert not any("refers to itself" in w for w in result.warnings)
    assert sum("chain of typedefs is longer" in w for w in result.warnings) == 99 - P.MAX_DEPTH
