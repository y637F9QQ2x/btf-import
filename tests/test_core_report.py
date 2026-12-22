from __future__ import annotations

import dataclasses

import pytest

from btf_import.core import report as R
from btf_import.core.btf import parse
from btf_import.core.plan import FuncDecl, Int, VarDecl, build_plan

from btfgen import SIGNED, BtfBuilder, kernel_corpus, split_corpus


@pytest.fixture(scope="module")
def corpus_plan():
    btf = parse(kernel_corpus().data)
    return btf, build_plan(btf, ptr_size_hint=8)


def test_plain_and_md_escape_neutralize_input():
    assert R.plain("a\nb\tc\x00d" + chr(0x202E) + "e") == "a b c d e"
    assert R.plain("x" * 300) == "x" * 197 + "..." and R.plain(12) == "12"
    assert R.md_escape("<script>|`*_[x](y)#&") == "&lt;script&gt;\\|\\`\\*\\_\\[x\\](y)\\#&amp;"
    assert "\n" not in R.md_escape("line\nbreak") and len(R.md_escape("y" * 5000, 50)) <= 100


def test_markdown_and_plaintext_sections(corpus_plan):
    btf, plan = corpus_plan
    counts = R.ApplyCounts(applied=True, types_defined=20, prototypes_applied=4, functions_found=4,
                           variables_typed=1, variables_mapped=1, symbols_defined=1, errors=2,
                           kept_types=["kept_t"], missing_functions=["gone"], notes=["Base: none"],
                           unmapped=[v for v in plan.variables if v.section == ".data..percpu"])
    markdown = R.markdown_report("BTF Type Import: vmlinux", "ELF section .BTF", btf, plan, counts)
    for heading in ("# BTF Type Import: vmlinux", "## Source", "## Header", "## Kinds", "## Summary",
                    "## Existing definitions kept", "## Functions missing from the view",
                    "## Names with differing prototypes", "## Renamed", "## Skipped", "## Variables not mapped"):
        assert heading in markdown, heading
    assert "Applied to the view as one undo step." in markdown and "2 API calls failed" in markdown
    assert "| LOCSEC inline sites | 2 | counted only |" in markdown and "| TYPE\\_TAG user | 1 | dropped |" in markdown
    assert "| Bitfield members | 5 |" in markdown and "| \\.data..percpu" not in markdown
    assert "| .data..percpu | 0x40 | runqueues | struct list\\_head |" in markdown
    plaintext = R.plaintext_report("BTF Type Import: vmlinux", "ELF section .BTF", btf, plan, counts)
    for line in ("Kinds:", "Summary:", "  Prototypes applied: 4", "Renamed:", "Skipped:", "Variables not mapped:",
                 "  .data..percpu 0x40 runqueues : struct list_head", "Existing definitions kept:", "  Base: none"):
        assert line in plaintext, line


def test_report_without_changes_and_cancelled_runs(corpus_plan):
    btf, plan = corpus_plan
    text = R.markdown_report("t", "s", btf, plan)
    assert "Report only: nothing in the view was changed." in text and "| Types defined |" not in text
    cancelled = R.ApplyCounts(applied=True, cancelled=True, reverted=True)
    assert "every change of this run was undone" in R.markdown_report("t", "s", btf, plan, cancelled)
    kept = R.ApplyCounts(applied=True, cancelled=True)
    assert "the changes made so far are kept" in R.plaintext_report("t", "s", btf, plan, kept)


def test_split_report_and_caps(corpus_plan):
    btf, _plan = corpus_plan
    split = parse(split_corpus(kernel_corpus()).data, base=btf)
    plan = build_plan(split, split_only=True)
    many = [VarDecl(f"v{n}", ".data..percpu", n * 8, 8, Int(8, False), 1) for n in range(R.MAX_PERCPU_ROWS + 7)]
    many.append(VarDecl("nowhere", ".bss", None, 4, Int(4, True), 1))
    counts = R.ApplyCounts(unmapped=many, missing_functions=[f"f{n}" for n in range(R.MAX_LISTED + 3)])
    markdown = R.markdown_report("t", "s", split, plan, counts)
    assert "Split BTF: only its own types" in markdown and "| Base | 76 types" in markdown
    assert "and 8 more." in markdown and "and 3 more." in markdown and "| .bss | unknown | nowhere |" in markdown
    assert "| v498 |" in markdown and "| v499 |" not in markdown  # sorted by section, then offset; 500 rows
    plain = R.plaintext_report("t", "s", split, plan, counts)
    assert plain.count("\n  .data..percpu ") == R.MAX_PERCPU_ROWS - 1 and "and 3 more" in plain


def test_many_warnings_renames_and_skips_are_cut():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    for n in range(120):
        b.struct("dup", 4 + 4 * n, [("a", i, 0)])
        b.typedef("bool", i)
        b.int_(f"odd{n}", 3)
        b.ptr(b.next_id - 1)
        b.struct(f"user{n}", 3, [("o", b.next_id - 2, 0)])
    btf = parse(b.build())
    plan = build_plan(btf)
    assert len(plan.renamed) > R.MAX_LISTED and len(plan.skipped) > R.MAX_LISTED
    assert len(plan.warnings) > R.MAX_WARNINGS_SHOWN
    markdown = R.markdown_report("t", "s", btf, plan)
    assert f"and {len(plan.renamed) - R.MAX_LISTED} more." in markdown
    assert f"- and {len(plan.warnings) - R.MAX_WARNINGS_SHOWN} more" in markdown
    plain = R.plaintext_report("t", "s", btf, plan)
    assert f"  and {len(plan.warnings) - R.MAX_WARNINGS_SHOWN} more" in plain


def test_plaintext_report_says_how_many_renames_skips_and_unmapped_variables_are_not_listed(corpus_plan):
    btf, plan = corpus_plan
    plan = dataclasses.replace(plan, warnings=(),
                               renamed=tuple(("struct", f"s{n}", f"s{n}__btf") for n in range(R.MAX_LISTED + 7)),
                               skipped=tuple(("type", f"k{n}", "odd size") for n in range(R.MAX_LISTED + 5)))
    many = [VarDecl(f"v{n}", ".data..percpu", n * 8, 8, Int(8, False), 1) for n in range(R.MAX_PERCPU_ROWS + 11)]
    plain = R.plaintext_report("t", "s", btf, plan, R.ApplyCounts(unmapped=many))
    renamed = plain.split("\nRenamed:\n", 1)[1].split("\n\n", 1)[0]
    skipped = plain.split("\nSkipped:\n", 1)[1].split("\n\n", 1)[0]
    unmapped = plain.split("\nVariables not mapped:\n", 1)[1].split("\n\n", 1)[0].rstrip("\n")
    assert renamed.endswith(f"  and {len(plan.renamed) - R.MAX_LISTED} more")
    assert skipped.endswith(f"  and {len(plan.skipped) - R.MAX_LISTED} more")
    assert unmapped.endswith("  and 11 more")
    exact = R.plaintext_report("t", "s", btf, dataclasses.replace(plan, renamed=plan.renamed[:R.MAX_LISTED],
                                                                  skipped=plan.skipped[:R.MAX_LISTED]),
                               R.ApplyCounts(unmapped=many[:R.MAX_PERCPU_ROWS]))
    assert " more\n" not in exact  # a list that is shown in full has no remainder line


def test_hostile_names_cannot_break_the_report():
    b = BtfBuilder()
    i = b.int_("int", 4, SIGNED)
    b.struct("x|<img src=x>`\n# heading", 4, [("a", i, 0)])
    b.struct("x|<img src=x>`\n# heading", 8, [("a", i, 0)])
    btf = parse(b.build())
    markdown = R.markdown_report("t\n# injected", "s<b>", btf, build_plan(btf))
    assert "<img" not in markdown and "<b>" not in markdown and "\n# injected" not in markdown
    assert "\n# heading" not in markdown


def test_state_round_trip_and_tolerance():
    counts = R.ApplyCounts(applied=True, types_defined=3)
    value = R.state_value("vmlinux\n", {"task_struct": 7, "bad": -1}, {0xFFFFFFFF81000000: 9, -4: 1},
                          {0x3000: 1 << 32, 0x3010: 5}, counts)
    assert value["format"] == R.STATE_FORMAT and value["version"] == R.STATE_VERSION and value["source"] == "vmlinux "
    assert value["types"] == [["task_struct", 7]] and value["functions"] == [[0xFFFFFFFF81000000, 9]]
    assert value["variables"] == [[0x3010, 5]] and value["counts"]["types_defined"] == 3
    state = R.read_state(value)
    assert dict(state.types) == {"task_struct": 7} and dict(state.functions) == {0xFFFFFFFF81000000: 9}
    assert dict(state.variables) == {0x3010: 5} and state.source == "vmlinux "
    for corrupt in (None, 5, "text", {}, {"format": "other", "version": 1},
                    {"format": R.STATE_FORMAT, "version": R.STATE_VERSION + 1},
                    {"format": R.STATE_FORMAT, "version": True}, {"format": R.STATE_FORMAT, "version": 0}):
        assert R.read_state(corrupt) == R.OwnedState()
    odd = R.read_state({"format": R.STATE_FORMAT, "version": 1, "types": [["a", 1], [2, 3], ["b"], "c", ["d", True]],
                        "functions": "nope", "variables": [[1, 2, 3], [-5, 1], [7, 1 << 40]], "source": 4})
    assert dict(odd.types) == {"a": 1} and dict(odd.functions) == {} and dict(odd.variables) == {}
    assert odd.source == ""


def test_counts_and_linkage_names():
    assert R.ApplyCounts().as_dict()["errors"] == 0 and len(R.ApplyCounts().as_dict()) == 12
    assert R.linkage_name(0) == "static" and R.linkage_name(2) == "extern" and R.linkage_name(9) == "9"


def test_imported_functions_and_kernel_types_named_only():
    btf = parse(kernel_corpus().data)
    plan = dataclasses.replace(build_plan(btf, ptr_size_hint=8), named_only=("sk_buff", "file"),
                               externs=(FuncDecl("_printk", Int(4, True), (), True, 1, 7),))
    counts = R.ApplyCounts(applied=True, externs_found=2, externs_typed=1, externs_kept=1,
                           unmapped=[v for v in plan.variables if v.section == ".data..percpu"])
    markdown = R.markdown_report("T", "src", btf, plan, counts)
    for row in ("| Imported kernel functions planned | 1 |", "| Imported kernel functions found by name | 2 |",
                "| Imported kernel functions typed | 1 |", "| Existing types of imported functions kept | 1 |",
                "| Imported kernel functions that failed | 0 |", "| Kernel types referenced by name only | 2 |"):
        assert row in markdown, row
    assert "## Kernel types referenced by name only" in markdown and "sk\\_buff, file" in markdown
    assert "many x86-64 kernels link it at 0" in markdown
    plain = R.plaintext_report("T", "src", btf, plan, counts)
    assert "Kernel types referenced by name only:" in plain and "  sk_buff" in plain
    preview = R.markdown_report("T", "src", btf, plan, R.ApplyCounts(externs_found=3))
    assert "| Imported kernel functions found by name | 3 |" in preview and "functions typed" not in preview
    quiet = R.markdown_report("T", "src", btf, build_plan(btf, ptr_size_hint=8))
    assert "Imported kernel functions" not in quiet and "referenced by name only" not in quiet


def test_clone_names_and_lines():
    assert R.clone_base("foo.isra.0") == "foo" and R.clone_base("foo.constprop.12") == "foo"
    assert R.clone_base("foo.part.0.cold") == "foo" and R.clone_base("foo.cold") == "foo"
    assert R.clone_base("foo.constprop.0.isra.0") == "foo"
    for name in ("foo", ".isra.0", "foo.llvm.123", "foo.isra", "foo.isra.x", "foo.isra.0.bar", "x" * 900 + ".cold"):
        assert R.clone_base(name) == ("foo" if name == "foo.isra" else None), name
    assert R.clone_line("f", ["f.isra.0", "f.cold", "f.isra.0"]) == "f (as f.cold, f.isra.0)"
    many = [f"f.part.{n}" for n in range(R.MAX_CLONES_SHOWN + 2)]
    assert R.clone_line("f", many) == "f (as f.part.0, f.part.1, f.part.2, f.part.3 and 2 more)"


def test_clone_rows_appear_only_when_there_are_clones(corpus_plan):
    btf, plan = corpus_plan
    counts = R.ApplyCounts(prototypes_missing=3, missing_functions=["a", "b", "c"])
    markdown = R.markdown_report("t", "s", btf, plan, counts)
    assert "compiler clones" not in markdown and "compiler clones" not in R.plaintext_report("t", "s", btf, plan, counts)
    counts.clones_only = 2
    counts.clone_functions = ["a (as a.isra.0)", "b (as b.cold)"]
    markdown = R.markdown_report("t", "s", btf, plan, counts)
    assert "| Functions missing from the view | 3 |\n| Of these, present only as compiler clones (not typed) | 2 |" \
        in markdown
    assert f"## {R.CLONES_HEADING}\n\na (as a.isra.0), b (as b.cold)" in markdown
    plaintext = R.plaintext_report("t", "s", btf, plan, counts)
    assert "  Of these, present only as compiler clones (not typed): 2" in plaintext
    assert f"{R.CLONES_HEADING}:\n  a (as a.isra.0)\n  b (as b.cold)" in plaintext
    assert "clones_only" not in R.state_value("s", {}, {}, {}, counts)["counts"]  # the stored state is unchanged
