from __future__ import annotations

import dataclasses
import os
import time

import binaryninja as bn
import pytest

from btf_import import bn_adapter as adapter
from btf_import.core import locate
from btf_import.core.btf import parse
from btf_import.core.errors import AnalysisCancelled, LimitError, ParseError
from btf_import.core.plan import (Array, Bool, Bytes, Char, EnumDef, Float, Func, FuncDecl, Inline, Int, MemberDef,
                                  Named, Ptr, Qual, StructDef, TypedefDef, Void, build_plan)
from btf_import.core.report import STATE_KEY

from bnviews import DATA, TEXT, elf_view, raw_view
from btfgen import SIGNED, BtfBuilder, elf_file, kernel_corpus, memory_image, split_corpus, tar_bytes, xz_bytes

KERNEL = kernel_corpus()
MODULE = split_corpus(KERNEL)
TC = bn.TypeClass


def plan_of(data: bytes = KERNEL.data, **kwargs):
    return build_plan(parse(data), ptr_size_hint=8, **kwargs)


# --------------------------------------------------------------------------- helpers


def test_logging_and_ui_helpers(monkeypatch):
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", "BTF Type Import")
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    monkeypatch.delattr(bn, "core_ui_enabled")
    assert adapter.ui_enabled() is False
    adapter.show_message("T", "x", error=True)
    adapter.show_message("T", "y", warning=True)
    adapter.show_message("T", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                          bn.MessageBoxIcon.InformationIcon]
    view = bn.BinaryView(b"\x00" * 4)
    adapter.show_report(view, "T", "md", "plain")
    adapter.show_report(None, "T2", "md", "plain")
    assert bn.REPORTS[0][0] is view and bn.REPORTS[1][0] is None
    assert adapter.view_pointer_size(view) == 8
    assert adapter.view_pointer_size(bn.BinaryView(b"", arch=bn.Architecture("x", 3))) is None


# --------------------------------------------------------------------------- IR -> types


def test_type_factory_scalars_and_pointers():
    factory = adapter.TypeFactory(4)
    assert factory.make(Void()).type_class == TC.VoidTypeClass
    assert (factory.make(Int(2, True)).width, factory.make(Int(2, True)).signed) == (2, True)
    assert factory.make(Bool(1)).type_class == TC.BoolTypeClass
    assert factory.make(Bool(4)).type_class == TC.IntegerTypeClass and factory.make(Bool(4)).width == 4
    assert str(factory.make(Char())) == "char" and factory.make(Float(8)).width == 8
    pointer = factory.make(Ptr(Int(8, False)))
    assert pointer.type_class == TC.PointerTypeClass and pointer.width == 4 and pointer.target.width == 8
    array = factory.make(Array(Char(), 16))
    assert array.count == 16 and array.width == 16 and factory.make(Array(Int(4, True), 0)).count == 0
    raw = factory.make(Bytes(3))
    assert raw.type_class == TC.ArrayTypeClass and raw.count == 3 and raw.target.width == 1
    ir = Ptr(Void())
    assert factory.make(ir) is factory.make(ir)  # memoized by identity
    with pytest.raises(TypeError):
        factory.make(object())  # type: ignore[arg-type]


def test_type_factory_named_references_and_qualifiers():
    factory = adapter.TypeFactory(8)
    for cls, enum_value in (("struct", bn.NamedTypeReferenceClass.StructNamedTypeClass),
                            ("union", bn.NamedTypeReferenceClass.UnionNamedTypeClass),
                            ("enum", bn.NamedTypeReferenceClass.EnumNamedTypeClass),
                            ("typedef", bn.NamedTypeReferenceClass.TypedefNamedTypeClass)):
        named = factory.make(Named(cls, "thing", 24, 8))
        assert (named.ntr_class, named.type_name, named.width, named.alignment) == (enum_value, "thing", 24, 8)
    assert factory.make(Named("struct", "fwd", 0, 0)).alignment == 1
    const_named = factory.make(Qual(Named("struct", "s", 4, 4), True, True))
    assert const_named.const and const_named.volatile and const_named.type_name == "s"
    const_pointer = factory.make(Qual(Ptr(Char()), True, False))
    assert const_pointer.type_class == TC.PointerTypeClass and const_pointer.const and not const_pointer.target.const
    pointer_to_const = factory.make(Ptr(Qual(Char(), True, False)))
    assert not pointer_to_const.const and pointer_to_const.target.const
    volatile_int = factory.make(Qual(Int(8, True), False, True))
    assert volatile_int.volatile and not volatile_int.const and volatile_int.width == 8
    assert factory.make(Qual(Void(), True, False)).const


def test_type_factory_structs_unions_and_bitfields():
    factory = adapter.TypeFactory(8)
    inner = StructDef(None, True, 8, 8, False, (MemberDef("i", 0, 0, 0, Int(4, True)),
                                                MemberDef("l", 0, 0, 0, Int(8, True))))
    definition = StructDef("flags", False, 16, 4, True, (
        MemberDef("a", 0, 0, 3, Int(4, False)), MemberDef("c", 4, 3, 3, Int(4, False)),
        MemberDef("", 8, 0, 0, Inline(inner))))
    built = factory.definition(definition)
    assert built.type_class == TC.StructureTypeClass and built.width == 16 and built.packed
    assert built.variant == bn.StructureVariant.StructStructureType
    assert [(i["offset"], i["name"], i["bit_position"], i["bit_width"], i["overwrite_existing"]) for i in built.inserts] \
        == [(0, "a", 0, 3, False), (4, "c", 3, 3, False), (8, "", 0, 0, False)]
    union = built.members[2].type
    assert union.variant == bn.StructureVariant.UnionStructureType and len(union.members) == 2
    assert [m.bit_offset for m in built.members[:2]] == [0, 35]


def test_type_factory_enums_functions_and_typedefs():
    factory = adapter.TypeFactory(8)
    enum = factory.definition(EnumDef("e", 8, True, (("NEG", -2), ("BIG", 1 << 40))))
    assert enum.enum_members == [("NEG", (1 << 64) - 2), ("BIG", 1 << 40)] and enum.signed and enum.width == 8
    anonymous = factory.make(Inline(EnumDef(None, 4, False, (("A", 1),))))
    assert anonymous.type_class == TC.EnumerationTypeClass
    func = factory.make(Func(Int(4, True), (("fmt", Ptr(Char())),), True))
    assert func.type_class == TC.FunctionTypeClass and func.varargs and func.parameters[0].name == "fmt"
    assert func.calling_convention is None
    typedef = factory.definition(TypedefDef("u8", Int(1, False)))
    assert typedef.width == 1
    convention = bn.CallingConvention("regparm")
    proto = factory.prototype(FuncDecl("f", Void(), (("a", Int(4, True)),), False, 1, 9), convention)
    assert proto.calling_convention is convention and proto.target.type_class == TC.VoidTypeClass
    with pytest.raises(TypeError):
        factory.definition("not a definition")  # type: ignore[arg-type]


def test_fingerprints():
    factory = adapter.TypeFactory(8)
    struct = factory.definition(StructDef("s", False, 4, 4, False, (MemberDef("a", 0, 0, 0, Int(4, True)),)))
    same = factory.definition(StructDef("s", False, 4, 4, False, (MemberDef("a", 0, 0, 0, Int(4, True)),)))
    other = factory.definition(StructDef("s", False, 4, 4, False, (MemberDef("b", 0, 0, 0, Int(4, True)),)))
    assert adapter.fingerprint(struct) == adapter.fingerprint(same) != adapter.fingerprint(other)
    assert adapter.fingerprint(None) == 0

    class Broken:
        def __str__(self):
            raise RuntimeError("unprintable")

    assert adapter.fingerprint(Broken()) == 0


# --------------------------------------------------------------------------- finding BTF


def test_read_view_btf_from_the_elf_sections():
    view = elf_view(KERNEL.data)
    found, notes = adapter.read_view_btf(view)
    assert found.main == KERNEL.data and found.origin == "ELF section .BTF" and notes == []
    module = elf_view(MODULE.data, base=KERNEL.data, filename="/samples/kvm.ko")
    found, _notes = adapter.read_view_btf(module)
    assert found.base == KERNEL.data and "distilled base" in found.origin


def test_read_view_btf_from_raw_views():
    elf_bytes = elf_file([(".BTF", KERNEL.data)])
    found, _notes = adapter.read_view_btf(raw_view(elf_bytes))
    assert found.main == KERNEL.data
    found, _notes = adapter.read_view_btf(raw_view(KERNEL.data))
    assert found.origin == "the raw BTF file" and found.main == KERNEL.data


def test_read_view_btf_through_start_and_stop_symbols():
    blob = KERNEL.data
    view = raw_view(bytes(0x100) + blob + bytes(0x100), start=0xFFFF0000)
    view.view_type = "Mapped"
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0xFFFF0100, "__start_BTF"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0xFFFF0100 + len(blob), "__stop_BTF"))
    found, _notes = adapter.read_view_btf(view)
    assert found.address == 0xFFFF0100 and found.main == blob and "__start_BTF to __stop_BTF" in found.origin


@pytest.mark.parametrize("stop_offset, note", [(None, "no __stop_BTF after it"), (-8, "no __stop_BTF after it"),
                                               (0x40, "does not start a readable BTF blob")])
def test_bad_symbol_ranges_fall_back_to_the_search(stop_offset, note):
    view = raw_view(bytes(0x100) + KERNEL.data, start=0x1000)
    view.view_type = "Mapped"
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x1010, "__start_BTF"))
    if stop_offset is not None:
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x1010 + stop_offset, "__stop_BTF"))
    found, notes = adapter.read_view_btf(view)
    assert found.address == 0x1100 and any(note in n for n in notes)


def test_huge_symbol_ranges_are_refused(monkeypatch):
    monkeypatch.setattr(adapter, "MAX_BLOB", 0x10)
    view = raw_view(bytes(0x100) + KERNEL.data, start=0x1000)
    view.view_type = "Mapped"
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x1100, "__start_BTF"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x1100 + len(KERNEL.data), "__stop_BTF"))
    found, notes = adapter.read_view_btf(view)
    assert found.address == 0x1100 and "more than the 0x10 allowed" in notes[0]


def test_the_windowed_search_of_a_memory_dump(monkeypatch):
    monkeypatch.setattr(adapter, "WINDOW", 0x400)
    image = memory_image([(0x3FE, KERNEL.data), (0x2000, MODULE.data)], 0x3000)
    view = raw_view(image, start=0x80000000)
    view.view_type = "Mapped"
    progress = []
    found, notes = adapter.read_view_btf(view, progress=progress.append)
    assert found.address == 0x800003FE and found.main == KERNEL.data
    assert [c.split for c in found.candidates] == [True] and progress[0].startswith("Searching the view")
    window_reads = [length for _address, length in view.reads if length == 0x400]
    assert len(window_reads) >= 8  # read window by window, never the whole view at once


def test_the_search_only_reads_file_backed_readable_bytes():
    blob = KERNEL.data
    data = blob + bytes(0x100)
    segments = [bn.Segment(0x1000, len(data), bn.SegmentFlag.SegmentReadable, data_length=0x20),
                bn.Segment(0x9000, 0x100, 0)]
    view = raw_view(data, start=0x1000, segments=segments)
    view.view_type = "Mapped"
    with pytest.raises(ParseError, match="no BTF was found"):
        adapter.read_view_btf(view)
    assert all(address < 0x9000 for address, _length in view.reads)


def test_search_results_and_failures():
    split_only = raw_view(bytes(64) + MODULE.data + bytes(64))
    split_only.view_type = "Mapped"
    with pytest.raises(ParseError, match="only split BTF of kernel modules was found"):
        adapter.read_view_btf(split_only)
    nothing = raw_view(bytes(256))
    nothing.view_type = "Mapped"
    with pytest.raises(ParseError, match="searching the view is turned off"):
        adapter.read_view_btf(nothing, search=False)
    with pytest.raises(AnalysisCancelled):
        adapter.read_view_btf(nothing, cancelled=lambda: True)
    empty = bn.BinaryView(b"", view_type="Mapped", segments=[])
    with pytest.raises(ParseError):
        adapter.read_view_btf(empty)
    broken_elf = elf_view(KERNEL.data)
    broken_elf.parent_view = raw_view(elf_file([(".text", b"\x90")]))
    with pytest.raises(ParseError, match="no BTF was found in this view; ELF sections: the ELF file has no .BTF"):
        adapter.read_view_btf(broken_elf)
    mapped_elf = bn.BinaryView(bytes(0x40) + KERNEL.data + bytes(0x40), start=0x5000, view_type="ELF",
                               parent_view=raw_view(elf_file([(".text", b"\x90")])))  # BTF only in memory
    found, notes = adapter.read_view_btf(mapped_elf)
    assert found.address == 0x5040 and "ELF sections: the ELF file has no .BTF section" in notes[0]


def test_read_file_btf(tmp_path, monkeypatch):
    raw = tmp_path / "vmlinux.btf"
    raw.write_bytes(KERNEL.data)
    assert adapter.read_file_btf(str(raw)).origin == "vmlinux.btf: raw BTF data"
    elf_path = tmp_path / "kvm.ko"
    elf_path.write_bytes(elf_file([(".BTF", MODULE.data), (".BTF.base", KERNEL.data)]))
    found = adapter.read_file_btf(str(elf_path))
    assert found.base == KERNEL.data and found.origin.startswith("kvm.ko section .BTF")
    archive = tmp_path / "5.4.0.btf.tar.xz"
    archive.write_bytes(xz_bytes(tar_bytes([("5.4.0.btf", KERNEL.data)])))
    assert adapter.read_file_btf(str(archive)).main == KERNEL.data
    with pytest.raises(ParseError, match="could not read missing.btf"):
        adapter.read_file_btf(str(tmp_path / "missing.btf"))
    with pytest.raises(LimitError, match="larger than"):
        adapter.read_file_btf(str(raw), limit=16)


# --------------------------------------------------------------------------- applying


def test_apply_defines_types_prototypes_and_variables_in_one_undo_step():
    view = elf_view(KERNEL.data)
    plan = plan_of()
    counts = adapter.apply_plan(view, plan, source="ELF section .BTF")
    view.update_analysis_and_wait()  # a function's type shows a user type once the view's analysis ran
    assert view.undo_groups == 1 and view.bulk_calls == [len(plan.types)]
    assert counts.types_defined == len(plan.types) == 20 and counts.errors == 0
    assert counts.prototypes_applied == 4 and counts.prototypes_missing == 0 and counts.functions_found == 4
    assert counts.variables_typed == 1 and counts.symbols_defined == 1 and len(counts.unmapped) == 2
    task = view.get_type_by_name("task_struct")
    assert task.width == 72 and [m.name for m in task.members][:3] == ["state", "comm", "tasks"]
    flags = view.get_type_by_name("page_flags")
    assert [(m.offset, m.bit_position, m.bit_width) for m in flags.members] == [(0, 0, 3), (0, 3, 5), (4, 3, 3),
                                                                                (5, 0, 0)]
    printk = view.get_functions_by_name("_printk")[0]
    assert printk.has_user_type and printk.type.varargs and str(printk.type) == "int32_t (const char*, ...)"
    assert printk.type.calling_convention is printk.calling_convention
    assert str(view.get_data_var_at(DATA + 0x10).type) == "u64"
    assert view.get_symbol_at(DATA + 0x10).name == "jiffies_64"
    state = view.query_metadata(STATE_KEY)
    assert state["source"] == "ELF section .BTF" and len(state["types"]) == 20 and len(state["functions"]) == 4
    assert state["variables"] == [[DATA + 0x10, adapter.fingerprint(view.get_data_var_at(DATA + 0x10).type)]]


def test_existing_definitions_are_kept_unless_replacing():
    view = elf_view(KERNEL.data)
    mine = bn.Type.int(4, False)
    view.define_user_type("list_head", mine)
    view.auto_types[bn.QualifiedName("u8")] = bn.Type.char()  # from debug information
    user_typed = view.get_functions_by_name("schedule_tail")[0]
    user_typed.set_user_type(bn.Type.function(bn.Type.int(4, True), []))
    view.define_user_data_var(DATA + 0x10, bn.Type.int(8, True))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, DATA + 0x10, "my_jiffies"))
    view.update_analysis_and_wait()
    counts = adapter.apply_plan(view, plan_of())
    view.update_analysis_and_wait()
    assert view.get_type_by_name("list_head") is mine and counts.types_kept == 2
    assert counts.kept_types == ["list_head", "u8"]
    assert str(user_typed.type) == "int32_t ()" and counts.prototypes_kept == 1
    assert str(view.get_data_var_at(DATA + 0x10).type) == "int64_t" and counts.variables_kept == 1
    assert view.get_symbol_at(DATA + 0x10).name == "my_jiffies" and counts.symbols_defined == 0
    replaced = adapter.apply_plan(view, plan_of(), adapter.ApplyOptions(replace_existing=True))
    view.update_analysis_and_wait()
    assert replaced.types_kept == 0 and view.get_type_by_name("list_head").type_class == TC.StructureTypeClass
    assert str(user_typed.type) == "void (struct task_struct*)" and str(view.get_data_var_at(DATA + 0x10).type) == "u64"


def test_auto_data_variables_are_replaced():
    view = elf_view(KERNEL.data)
    view.data_vars[DATA + 0x10] = bn.DataVariable(DATA + 0x10, bn.Type.int(8, True), auto_discovered=True)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.variables_typed == 1 and str(view.get_data_var_at(DATA + 0x10).type) == "u64"


def test_a_second_run_replaces_its_own_work_but_keeps_later_edits():
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    view.update_analysis_and_wait()
    first = view.get_type_by_name("task_struct")
    again = adapter.apply_plan(view, plan_of())
    view.update_analysis_and_wait()
    assert again.types_kept == 0 and again.prototypes_kept == 0 and again.variables_kept == 0
    assert view.get_type_by_name("task_struct") is not first and again.types_defined == 20
    view.define_user_type("pkt", bn.Type.int(2, False))  # the user changed a type the plugin defined
    edited = view.get_functions_by_name("do_static")[0]
    edited.set_user_type(bn.Type.function(bn.Type.void(), []))
    view.define_user_data_var(DATA + 0x10, bn.Type.int(2, False))
    view.update_analysis_and_wait()
    third = adapter.apply_plan(view, plan_of())
    assert third.types_kept == 1 and view.get_type_by_name("pkt").width == 2
    assert third.prototypes_kept == 1 and str(edited.type) == "void ()" and third.variables_kept == 1
    state = view.query_metadata(STATE_KEY)
    assert "pkt" not in dict(state["types"]) and edited.start not in dict(state["functions"])


def test_corrupt_or_foreign_state_means_nothing_is_owned():
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    view.store_metadata(STATE_KEY, {"format": "something-else", "version": 1})
    counts = adapter.apply_plan(view, plan_of())
    assert counts.types_kept == 20 and counts.prototypes_kept == 4 and counts.variables_kept == 1
    assert adapter.stored_state(object()).types == {}

    class Exploding:
        def query_metadata(self, key):
            raise RuntimeError("no metadata")

    assert adapter.stored_state(Exploding()).functions == {}


def test_missing_functions_and_options():
    view = elf_view(KERNEL.data, functions=(("schedule_tail", TEXT),))
    counts = adapter.apply_plan(view, plan_of(), adapter.ApplyOptions(type_variables=False))
    assert counts.prototypes_applied == 1 and counts.prototypes_missing == 3
    assert sorted(counts.missing_functions) == ["_printk", "do_static", "same_fn"] and counts.variables_typed == 0
    quiet = elf_view(KERNEL.data)
    counts = adapter.apply_plan(quiet, plan_of(), adapter.ApplyOptions(apply_prototypes=False))
    assert counts.prototypes_applied == 0 and not any(f.has_user_type for f in quiet.functions)


def test_bulk_definition_failures_fall_back_to_one_by_one():
    view = elf_view(KERNEL.data)

    def refuse_bulk(types):
        raise RuntimeError("bulk refused")

    def refuse_one(name, type_obj):
        if str(name) == "pkt":
            raise RuntimeError("no pkt")

    view.define_types_hook = refuse_bulk
    view.define_type_hook = refuse_one
    counts = adapter.apply_plan(view, plan_of())
    assert counts.types_defined == 19 and counts.types_failed == 1 and counts.errors == 1
    assert any("defining them one by one" in t for _l, t, _g in bn.LOG)


def test_api_failures_are_counted_and_logged_with_a_cap(monkeypatch):
    view = elf_view(KERNEL.data)
    for function in view.functions:
        function.set_type_hook = lambda value: 1 / 0
    view.data_var_hook = lambda address, type_obj: 1 / 0
    monkeypatch.setattr(adapter, "MAX_LOGGED_ERRORS", 2)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.prototypes_failed == 4 and counts.variables_failed == 1 and counts.errors == 5
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert len(warnings) == 3 and "only the first 2 are logged" in warnings[-1]


def test_type_building_failures_are_counted(monkeypatch):
    view = elf_view(KERNEL.data)
    real = adapter.TypeFactory.definition

    def flaky(self, definition):
        if getattr(definition, "name", "") == "foo":
            raise ValueError("cannot build foo")
        return real(self, definition)

    monkeypatch.setattr(adapter.TypeFactory, "definition", flaky)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.types_failed == 1 and view.get_type_by_name("foo") is None and counts.types_defined == 19


def test_cancelling_reverts_the_run_and_keeps_the_old_state():
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    state = view.query_metadata(STATE_KEY)
    before = dict(view.user_types)
    calls = []

    def cancel_later():
        calls.append(1)
        return len(calls) > 3

    counts = adapter.apply_plan(view, plan_of(), cancelled=cancel_later)
    assert counts.cancelled and counts.reverted and view.reverted == 1
    assert dict(view.user_types) == before and view.query_metadata(STATE_KEY) == state
    assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)
    fresh = elf_view(KERNEL.data)
    counts = adapter.apply_plan(fresh, plan_of(), cancelled=lambda: True)
    assert counts.cancelled and fresh.user_types == {} and not any(f.has_user_type for f in fresh.functions)
    with pytest.raises(KeyError):
        fresh.query_metadata(STATE_KEY)


def test_the_progress_callback_of_the_bulk_definition_cancels():
    view = elf_view(KERNEL.data)
    seen = []
    flag = []

    def cancelled():
        return bool(flag)

    def progress(text):
        seen.append(text)
        if text.startswith("Defining"):
            flag.append(1)

    counts = adapter.apply_plan(view, plan_of(), cancelled=cancelled, progress=progress)
    assert counts.cancelled and view.user_types == {} and any(s.startswith("Building types") for s in seen)


def test_undo_actions_without_a_transaction(monkeypatch):
    view = elf_view(KERNEL.data)
    monkeypatch.setattr(type(view), "undoable_transaction", None)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.types_defined == 20 and view.undo_groups == 1
    other = elf_view(KERNEL.data)
    monkeypatch.setattr(type(other), "undoable_transaction", None)
    counts = adapter.apply_plan(other, plan_of(), cancelled=lambda: True)
    assert counts.reverted and other.user_types == {}
    monkeypatch.setattr(type(other), "revert_undo_actions", None)
    third = elf_view(KERNEL.data)
    counts = adapter.apply_plan(third, plan_of(), cancelled=lambda: True)
    assert counts.cancelled and not counts.reverted
    assert any("the changes made so far are kept" in t for _l, t, _g in bn.LOG)


def test_metadata_failures_are_not_fatal(monkeypatch):
    view = elf_view(KERNEL.data)
    monkeypatch.setattr(type(view), "store_metadata", lambda self, key, md, flags=None, isAuto=None: 1 / 0)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.types_defined == 20 and any("could not store" in t for _l, t, _g in bn.LOG)


def test_locate_variables_section_route_symbol_route_and_size_notes():
    view = elf_view(KERNEL.data)
    view._sections[".data"] = bn.Section(".data", DATA, 0x40)
    notes = []
    mapped, unmapped = adapter.locate_variables(view, plan_of(), notes)
    assert [(v.name, hex(a)) for v, a in mapped] == [("jiffies_64", hex(DATA + 0x10))]
    assert {v.name for v in unmapped} == {"cpu_number", "runqueues"}
    assert notes == ["DATASEC .data is 0x20 bytes but the view's section is 0x40 bytes"]
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    counter = b.var("counter", i)
    twice = b.var("twice", i)
    b.datasec(".bss", 0, [(counter, 0, 4), (twice, 4, 4)])
    plan = build_plan(parse(b.build()))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, DATA + 0x80, "counter"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, DATA + 0x84, "twice"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, DATA + 0x88, "twice"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, TEXT + 0x10, "counter"))
    mapped, unmapped = adapter.locate_variables(view, plan)
    assert [(v.name, a) for v, a in mapped] == [("counter", DATA + 0x80)] and [v.name for v in unmapped] == ["twice"]


def test_preview_counts_change_nothing():
    view = elf_view(KERNEL.data, functions=(("schedule_tail", TEXT), ("_printk", TEXT + 0x40)))
    counts = adapter.preview_counts(view, plan_of())
    assert not counts.applied and counts.functions_found == 2 and counts.prototypes_missing == 2
    assert counts.variables_mapped == 1 and len(counts.unmapped) == 2
    assert view.user_types == {} and view.mutations == []

    class Odd:
        sections = {}

        def get_functions_by_name(self, name):
            raise RuntimeError("no functions")

    assert adapter.preview_counts(Odd(), build_plan(parse(BtfBuilder().build()))).functions_found == 0


def test_function_lookup_failures_are_counted():
    view = elf_view(KERNEL.data)

    def broken(name, plat=None, ordered_filter=None):
        raise RuntimeError("lookup failed")

    view.get_functions_by_name = broken
    counts = adapter.apply_plan(view, plan_of())
    assert counts.errors == 4 and counts.prototypes_applied == 0


def test_split_plans_apply_only_module_types():
    view = elf_view(MODULE.data, base=KERNEL.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko")
    inp, _notes = adapter.read_view_btf(view)
    btf = locate.load(inp)
    plan = build_plan(btf, ptr_size_hint=8, split_only=True)
    counts = adapter.apply_plan(view, plan)
    view.update_analysis_and_wait()
    assert sorted(str(n) for n in view.user_types) == ["kvm", "list_head", "vmx_mode"]
    assert counts.prototypes_applied == 1 and str(view.get_function_at(TEXT).type) == "int32_t (struct kvm*)"


def test_full_width_bitfields_read_back_as_plain_members():
    """Binary Ninja keeps ``u32 x:32`` as a plain member; the plan still records the BTF width."""
    factory = adapter.TypeFactory(8)
    definition = StructDef("full", False, 8, 4, False, (MemberDef("x", 0, 0, 32, Int(4, False)),
                                                        MemberDef("y", 4, 0, 3, Int(4, False))))
    built = factory.definition(definition)
    assert [i["bit_width"] for i in built.inserts] == [32, 3]
    assert [(m.name, m.bit_width) for m in built.members] == [("x", 0), ("y", 3)]


# --------------------------------------------------------------------------- review follow-ups


def test_structs_carry_the_btf_size_and_alignment():
    """Binary Ninja keeps alignment 1 unless it is set, and a plain member past the end grows the width."""
    factory = adapter.TypeFactory(8)
    odd_enum = Inline(EnumDef(None, 4, False, (("A", 1),)))  # the plan widens a 3-byte enum to 4 bytes
    tail = factory.definition(StructDef("tail", False, 4, 4, False, (MemberDef("e", 1, 0, 0, odd_enum),
                                                                     MemberDef("b", 3, 0, 8, Int(4, False)))))
    assert tail.width == 4 and tail.alignment == 4 and [i["offset"] for i in tail.inserts] == [1, 3]
    packed = factory.definition(StructDef("p", False, 7, 1, True, (MemberDef("a", 0, 0, 0, Int(8, False)),)))
    assert packed.width == 7 and packed.alignment == 1
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    assert view.get_type_by_name("task_struct").alignment == 8 and view.get_type_by_name("pkt").alignment == 1
    assert view.get_type_by_name("u_val").alignment == 8


def test_fingerprints_stay_small_for_types_that_share_parts():
    factory = adapter.TypeFactory(8)
    func = Func(Int(4, True), (), False)
    for _level in range(40):
        func = Func(Void(), (("a", Ptr(func)), ("b", Ptr(func))), False)  # 2^40 leaves when written out
    holder = factory.definition(StructDef("h", False, 8, 8, False, (MemberDef("cb", 0, 0, 0, Ptr(func)),)))
    started = time.process_time()
    assert adapter.fingerprint(holder) != 0 and adapter.proto_fingerprint(factory.make(func)) != 0
    if os.environ.get("BTF_IMPORT_PERF"):
        assert time.process_time() - started < 5
    assert adapter.proto_fingerprint(None) == 0 and adapter.proto_fingerprint(bn.Type.int(4)) == 0
    assert adapter.fingerprint(factory.make(Qual(Array(Char(), 4), True, False))) != 0


def test_an_edited_enum_value_is_kept_on_the_next_run():
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    assert [(m.name, m.value) for m in view.get_type_by_name("pid_type").members][-1] == ("PIDTYPE_MAX", 4)
    assert [m.value for m in view.get_type_by_name("signed_e").members] == [-1, 1]
    edited = bn.Type.enumeration(None, members=[("PIDTYPE_PID", 0), ("PIDTYPE_TGID", 1), ("PIDTYPE_MAX", 5)],
                                 width=4)
    view.define_user_type("pid_type", edited)
    again = adapter.apply_plan(view, plan_of())
    assert "pid_type" in again.kept_types and view.get_type_by_name("pid_type") is edited


def test_prototype_ownership_records_the_type_as_built():
    """``function.type`` lags ``set_user_type`` until analysis runs; ownership must not depend on it."""
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())
    printk = view.get_functions_by_name("_printk")[0]
    assert printk.has_user_type and printk.type is None  # analysis has not run yet
    recorded = dict(view.query_metadata(STATE_KEY)["functions"])[printk.start]
    view.update_analysis_and_wait()
    assert recorded == adapter.proto_fingerprint(printk.type) != 0
    again = adapter.apply_plan(view, plan_of())
    assert again.prototypes_kept == 0 and again.prototypes_applied == 4


def test_types_from_debug_information_are_kept_unless_replacing():
    view = elf_view(KERNEL.data)
    printk = view.get_functions_by_name("_printk")[0]
    dwarf = bn.Type.function(bn.Type.int(4, True), [bn.FunctionParameter(bn.Type.pointer_of_width(8, bn.Type.char()),
                                                                         "fmt")], variable_arguments=True)
    printk.set_auto_type_for_test(dwarf)
    view.debug_info.add_function(bn.DebugFunctionInfo(printk.start, "_printk", function_type=dwarf))
    view.debug_info.add_function(bn.DebugFunctionInfo(None, "only_a_name"))
    view.data_vars[DATA + 0x10] = bn.DataVariable(DATA + 0x10, bn.Type.int(8, False), auto_discovered=True)
    view.debug_info.add_data_variable(DATA + 0x10, bn.Type.int(8, False), "jiffies_64")
    counts = adapter.apply_plan(view, plan_of())
    view.update_analysis_and_wait()
    assert counts.prototypes_kept == 1 and printk.type is dwarf and counts.variables_kept == 1
    assert counts.prototypes_applied == 3
    replaced = adapter.apply_plan(view, plan_of(), adapter.ApplyOptions(replace_existing=True))
    view.update_analysis_and_wait()
    assert replaced.prototypes_kept == 0 and printk.type is not dwarf
    assert str(view.get_data_var_at(DATA + 0x10).type) == "u64"


def test_unreadable_debug_information_counts_as_none(monkeypatch):
    view = elf_view(KERNEL.data)
    monkeypatch.setattr(type(view), "debug_info", property(lambda self: 1 / 0))
    view.data_vars[DATA + 0x10] = bn.DataVariable(DATA + 0x10, bn.Type.int(8, False), auto_discovered=True)
    counts = adapter.apply_plan(view, plan_of())
    assert counts.prototypes_applied == 4 and counts.variables_typed == 1
    assert any("could not read the debug information" in t for level, t, _g in bn.LOG if level == "debug")
    monkeypatch.undo()
    other = elf_view(KERNEL.data)
    other.debug_info.add_function(bn.DebugFunctionInfo(0x9999, "elsewhere", function_type=bn.Type.void()))
    calls = []
    no_types = dataclasses.replace(plan_of(), types=())  # the second poll is the one reading the debug information
    cancelled = adapter.apply_plan(other, no_types, cancelled=lambda: bool(calls.append(1)) or len(calls) > 1)
    assert cancelled.cancelled and len(calls) == 2


def test_an_empty_definition_never_replaces_one_with_members():
    view = elf_view(KERNEL.data)
    adapter.apply_plan(view, plan_of())  # list_head and pid_type defined in full, and owned
    shells = dataclasses.replace(plan_of(), prototypes=(), variables=(), types=(
        ("list_head", StructDef("list_head", False, 16, 8, False, ())), ("pid_type", EnumDef("pid_type", 4, False, ())),
        ("brand_new", StructDef("brand_new", False, 8, 8, False, ()))))
    counts = adapter.apply_plan(view, shells, adapter.ApplyOptions(replace_existing=True))
    assert counts.kept_types == ["list_head", "pid_type"] and counts.types_defined == 1
    assert len(view.get_type_by_name("list_head").members) == 2 and len(view.get_type_by_name("pid_type").members) == 3


def test_imported_kernel_functions_are_typed_at_their_symbols():
    view = elf_view(MODULE.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko")
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ExternalSymbol, 0x5000, "_printk"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportAddressSymbol, 0x5100, "schedule_tail"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ImportedFunctionSymbol, 0x5200, "do_static"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x5300, "jiffies_64"))
    names = adapter.extern_names(view)
    assert names == {"_printk", "schedule_tail", "do_static"}
    btf = locate.load(locate.BtfInput(MODULE.data, None, "m"), KERNEL.data)
    plan = build_plan(btf, ptr_size_hint=8, split_only=True, extern_names=names)
    assert adapter.preview_counts(view, plan).externs_found == 2  # do_static is static in the BTF
    counts = adapter.apply_plan(view, plan)
    assert (counts.externs_found, counts.externs_typed, counts.externs_kept) == (2, 2, 0)
    printk = view.get_data_var_at(0x5000).type
    assert printk.type_class == TC.FunctionTypeClass and printk.varargs
    slot = view.get_data_var_at(0x5100).type
    assert slot.type_class == TC.PointerTypeClass and slot.target.type_class == TC.FunctionTypeClass
    view.define_user_data_var(0x5000, bn.Type.int(8))  # the user retyped the import
    kept = adapter.apply_plan(view, plan)
    assert kept.externs_kept == 1 and kept.externs_typed == 1 and str(view.get_data_var_at(0x5000).type) == "int64_t"
    view.data_var_hook = lambda address, type_obj: 1 / 0
    failed = adapter.apply_plan(view, plan, adapter.ApplyOptions(replace_existing=True))
    assert failed.externs_failed == 2
    assert adapter.extern_names(object()) == frozenset()


def test_symbol_queries_that_fail_find_nothing(monkeypatch):
    view = elf_view(KERNEL.data)

    def broken(sym_type, start=None, length=None, namespace=None):
        if sym_type == bn.SymbolType.ExternalSymbol:
            raise RuntimeError("no such symbol type")
        return []

    view.get_symbols_of_type = broken
    assert adapter.extern_names(view) == frozenset()

    class NoSymbols:
        sections = {}

        def get_functions_by_name(self, name):
            return []

        def get_symbols_by_name(self, name):
            raise RuntimeError("no symbols")

    plan = dataclasses.replace(plan_of(), variables=(), externs=(FuncDecl("_printk", Void(), (), False, 1, 1),))
    assert adapter.preview_counts(NoSymbols(), plan).externs_found == 0


def test_the_view_architecture_name():
    assert adapter.view_arch_name(elf_view(KERNEL.data, ptr=4)) == "x86"
    assert adapter.view_arch_name(object()) == ""

    class Odd:
        @property
        def arch(self):
            raise RuntimeError("no architecture")

    assert adapter.view_arch_name(Odd()) == ""


def test_reading_a_file_can_be_cancelled(tmp_path):
    archive_path = tmp_path / "5.4.0.btf.tar.xz"
    archive_path.write_bytes(xz_bytes(tar_bytes([("5.4.0.btf", KERNEL.data)])))
    with pytest.raises(AnalysisCancelled):
        adapter.read_file_btf(str(archive_path), cancelled=lambda: True)
    elf_path = tmp_path / "vmlinux"
    elf_path.write_bytes(elf_file([(".BTF", KERNEL.data)]))
    with pytest.raises(AnalysisCancelled):
        adapter.read_file_btf(str(elf_path), cancelled=lambda: True)
