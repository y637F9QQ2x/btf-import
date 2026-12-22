from __future__ import annotations

import binaryninja as bn
import pytest

from btf_import import bn_adapter as adapter
from btf_import import plugin
from btf_import.core.errors import ParseError
from btf_import.core.report import STATE_KEY

from bnviews import DATA, TEXT, elf_view, raw_view
from btfgen import (BtfBuilder, distilled_corpus, elf_file, gzip_bytes, kernel_corpus, split_corpus, tar_bytes,
                    xz_bytes)

KERNEL = kernel_corpus()
MODULE = split_corpus(KERNEL)


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


@pytest.fixture(autouse=True)
def _every_task_finishes():
    """Binary Ninja begins a status-bar task when one is created and only ``finish()`` ends it."""
    yield
    assert all(task.finished for task in bn.TASKS), [task.progress for task in bn.TASKS if not task.finished]


def set_bool(name, value):
    bn.Settings().set_bool(plugin._key(name), value)


def set_string(name, value):
    bn.Settings().set_string(plugin._key(name), value)


def module_view(**kwargs):
    return elf_view(MODULE.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko", **kwargs)


def test_settings_and_defaults(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()
    assert [key for key, _props in plugin.SETTINGS] == ["baseFile", "searchView", "applyPrototypes", "typeVariables",
                                                        "replaceExisting", "showReport"]
    assert bn.Settings._groups == {"btf_import": "BTF Type Import"}
    assert bn.Settings._schema["btf_import.showReport"]["ignore"] == ["SettingsProjectScope", "SettingsResourceScope"]
    set_string("baseFile", "  /kernels/vmlinux  ")
    set_bool("replaceExisting", True)
    set_bool("searchView", False)
    options = plugin.Options.from_settings()
    assert options.base_file == "/kernels/vmlinux" and options.replace_existing and not options.search_view
    assert options.apply_options() == adapter.ApplyOptions(True, True, True)
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    plugin._register_settings()
    monkeypatch.setattr(bn.Settings, "get_bool", lambda self, key, resource=None: 1 / 0)
    monkeypatch.setattr(bn.Settings, "get_string", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_registration_failure_is_logged(monkeypatch):
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_import_from_view_applies_and_reports():
    view = elf_view(KERNEL.data)
    task = plugin.import_from_view(view)
    assert task.completed and task.error is None and task.counts.types_defined == 20
    assert task.counts.prototypes_applied == 4 and task.counts.variables_typed == 1
    _view, title, markdown, plaintext = bn.REPORTS[-1]
    assert title == "BTF Type Import: vmlinux" and "Applied to the view as one undo step." in markdown
    assert "| .data..percpu | 0x40 | runqueues | struct list\\_head |" in markdown and "Summary:" in plaintext
    assert any("20 types defined, 4 prototypes and 1 variables applied" in t for _l, t, _g in bn.LOG)
    assert view.query_metadata(STATE_KEY)["source"] == "ELF section .BTF"
    assert task.progress_history[0] == "BTF Type Import: importing BTF"
    assert "BTF Type Import: Planning the import" in task.progress_history


def test_the_report_setting_and_the_report_command():
    set_bool("showReport", False)
    view = elf_view(KERNEL.data)
    assert plugin.import_from_view(view).completed and not bn.REPORTS
    other = elf_view(KERNEL.data)
    task = plugin.show_report_command(other)
    assert task.completed and len(bn.REPORTS) == 1 and other.user_types == {} and other.mutations == []
    markdown = bn.REPORTS[-1][2]
    assert "Report only: nothing in the view was changed." in markdown and "| Functions found by name | 4 |" in markdown
    assert any("(no changes made)" in t for _l, t, _g in bn.LOG)


def test_a_module_with_its_distilled_base():
    view = module_view(base=KERNEL.data)
    task = plugin.import_from_view(view)
    assert task.completed and sorted(str(n) for n in view.user_types) == ["kvm", "list_head", "vmx_mode"]
    assert "Base: the input's own .BTF.base (distilled base)" in bn.REPORTS[-1][2]
    assert ("info", "Base: the input's own .BTF.base (distilled base)", "BTF Type Import") in bn.LOG
    view.update_analysis_and_wait()  # a function's type shows a user type once the view's analysis ran
    assert str(view.get_function_at(TEXT).type) == "int32_t (struct kvm*)"


def test_a_module_with_the_base_file_setting(tmp_path):
    base = tmp_path / "vmlinux"
    base.write_bytes(elf_file([(".BTF", KERNEL.data)]))
    set_string("baseFile", str(base))
    view = module_view()
    task = plugin.import_from_view(view)
    assert task.completed and "kvm" in {str(n) for n in view.user_types}
    assert "Base: vmlinux section .BTF" in bn.REPORTS[-1][2]


def test_a_module_without_a_base_headless_explains_the_setting():
    view = module_view()
    task = plugin.import_from_view(view)
    assert not task.completed and "btf_import.baseFile" in task.error
    assert any(level == "error" and "btf_import.baseFile" in t for level, t, _g in bn.LOG)
    assert view.user_types == {} and not bn.MESSAGES


def test_a_module_without_a_base_in_the_ui_asks_for_one(tmp_path):
    bn.STATE["ui"] = True
    base = tmp_path / "vmlinux.btf"
    base.write_bytes(KERNEL.data)
    bn.queue_response("get_open_filename_input", str(base))
    view = module_view()
    task = plugin.import_from_view(view)
    assert task.completed and "kvm" in {str(n) for n in view.user_types}
    assert bn.PROMPTS[-1][0] == "get_open_filename_input" and "Base BTF" in bn.PROMPTS[-1][1][0]
    bn.queue_response("get_open_filename_input", None)
    cancelled = plugin.import_from_view(module_view())
    assert not cancelled.completed and any("no base BTF was chosen" in t for _l, t, _g in bn.LOG)


def test_a_wrong_base_is_refused(tmp_path):
    other = BtfBuilder()
    for n in range(KERNEL.builder.next_id - 1):
        other.int_(f"unrelated_name_{n}", 4)
    wrong = tmp_path / "other.btf"
    wrong.write_bytes(other.build())
    set_string("baseFile", str(wrong))
    bn.STATE["ui"] = True
    task = plugin.import_from_view(module_view())
    assert not task.completed and task.error and bn.MESSAGES[-1][3] == bn.MessageBoxIcon.ErrorIcon


@pytest.mark.parametrize("name, data", [
    ("vmlinux.btf", KERNEL.data), ("vmlinux", elf_file([(".BTF", KERNEL.data)])),
    ("5.4.0.btf.tar.xz", xz_bytes(tar_bytes([("5.4.0.btf", KERNEL.data)]))),
    ("vmlinux.btf.gz", gzip_bytes(KERNEL.data)),
])
def test_import_from_file(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    bn.queue_response("get_open_filename_input", str(path))
    view = elf_view(b"\x00not BTF")
    task = plugin.import_from_file(view)
    assert task.completed and task.counts.types_defined == 20 and task.counts.prototypes_applied == 4
    assert bn.REPORTS[-1][2].count(name) >= 1


def test_import_from_file_cancelled_at_the_prompt_or_failing(tmp_path):
    view = elf_view(KERNEL.data)
    bn.queue_response("get_open_filename_input", None)
    assert plugin.import_from_file(view) is None and not bn.REPORTS
    junk = tmp_path / "junk.bin"
    junk.write_bytes(b"not a btf file")
    bn.queue_response("get_open_filename_input", str(junk))
    task = plugin.import_from_file(view)
    assert not task.completed and "not BTF, ELF, xz, gzip or tar data" in task.error


def test_searching_a_raw_memory_dump():
    image = bytes(0x500) + KERNEL.data + bytes(0x300)
    view = raw_view(image, start=0xFFFF800000000000)
    view.view_type = "Mapped"
    task = plugin.import_from_view(view)
    assert task.completed and "BTF found at 0xffff800000000500 by searching the view" in bn.REPORTS[-1][2]
    set_bool("searchView", False)
    other = raw_view(image)
    other.view_type = "Mapped"
    task = plugin.import_from_view(other)
    assert not task.completed and "searching the view is turned off" in task.error


def test_one_task_per_view():
    view = elf_view(KERNEL.data)
    plugin._RUNNING.add(plugin._view_key(view))
    bn.STATE["ui"] = True
    assert plugin.import_from_view(view) is None
    assert "already running on vmlinux" in bn.MESSAGES[-1][1]
    plugin._RUNNING.clear()
    assert plugin.import_from_view(view).completed and not plugin._RUNNING


def test_failures_are_logged_never_raised(monkeypatch):
    view = elf_view(KERNEL.data)

    def explode(*args, **kwargs):
        raise RuntimeError("adapter exploded")

    monkeypatch.setattr(adapter, "apply_plan", explode)
    bn.STATE["ui"] = True
    task = plugin.import_from_view(view)
    assert not task.completed and task.error == "internal error" and not plugin._RUNNING
    assert any("ImportTask failed" in t and "adapter exploded" in t for _l, t, _g in bn.LOG)
    assert bn.MESSAGES[-1][1] == "The command failed; the details are in the log."


def test_a_task_cancelled_before_it_runs():
    view = elf_view(KERNEL.data)
    task = plugin.ImportTask(view)
    task.cancelled = True
    task.guard = None
    task.start()
    assert not task.completed and view.user_types == {} and any("cancelled" in t for _l, t, _g in bn.LOG)


def test_launch_failures_release_the_guard(monkeypatch):
    view = elf_view(KERNEL.data)
    monkeypatch.setattr(plugin.ImportTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, plugin.ImportTask(view))
    assert not plugin._RUNNING


def test_commands_need_a_view_and_the_wrappers_catch_errors():
    for _name, _description, action, check in plugin.COMMANDS:
        assert check(None) is False and check(object()) is True
        assert plugin._safe(action)(None) is None
    assert sum("needs an open view" in t for level, t, _g in bn.LOG if level == "error") == 3
    bn.STATE["ui"] = True
    plugin._safe(plugin.import_from_view)(None)
    assert "needs an open view" in bn.MESSAGES[-1][1]
    assert plugin._safe_check(lambda bv: 1 / 0)(object()) is False
    with pytest.raises(ValueError):
        plugin.ImportTask(elf_view(KERNEL.data), source="network")


def test_names_of_views():
    assert plugin._file_name(elf_view(KERNEL.data, filename="C:\\kernels\\vmlinux-6.8")) == "vmlinux-6.8"
    assert plugin._file_name(object()) == "view"
    assert plugin._view_key(object())[0] == "object"


def test_register_is_idempotent(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    plugin.register()
    plugin.register()
    assert [c["name"] for c in bn.PluginCommand.registered] == [
        "BTF Type Import\\Import BTF from View", "BTF Type Import\\Import BTF from File...",
        "BTF Type Import\\Show BTF Report (No Changes)"]
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    bn.PluginCommand.reset()
    monkeypatch.setattr(plugin, "_register_settings", lambda: 1 / 0)
    plugin.register()
    assert len(bn.PluginCommand.registered) == 3
    assert any("settings could not be registered" in t for _l, t, _g in bn.LOG)


def test_the_view_data_reported_for_variables_and_functions():
    view = elf_view(KERNEL.data)
    task = plugin.import_from_view(view)
    assert view.get_symbol_at(DATA + 0x10).name == "jiffies_64"
    assert {v.name for v in task.counts.unmapped} == {"cpu_number", "runqueues"}
    with pytest.raises(ParseError):
        raise ParseError("ParseError stays importable from the plugin's tests")


def test_input_derived_text_is_made_plain(tmp_path):
    archive = tmp_path / "evil.tar"
    archive.write_bytes(tar_bytes([("bad\nname\x1b[31m.btf", b"\x9f\xeb\x01\x00" + bytes(4))]))
    bn.queue_response("get_open_filename_input", str(archive))
    task = plugin.import_from_file(elf_view(KERNEL.data))
    assert not task.completed and "no usable BTF" in task.error
    logged = [t for level, t, _g in bn.LOG if level == "error"][-1]
    assert "\n" not in logged and "\x1b" not in logged and "bad name" in logged
    good = tmp_path / "multi.tar"
    good.write_bytes(tar_bytes([("line\none.btf", KERNEL.data)]))
    bn.queue_response("get_open_filename_input", str(good))
    assert plugin.import_from_file(elf_view(KERNEL.data)).completed
    assert all("\n" not in t for _level, t, _g in bn.LOG if "applied from" in t)


# --------------------------------------------------------------------------- review follow-ups


def test_a_busy_view_creates_no_task_and_a_task_given_is_finished():
    view = elf_view(KERNEL.data)
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.import_from_view(view) is None and plugin.show_report_command(view) is None
    bn.queue_response("get_open_filename_input", "/kernels/vmlinux")
    assert plugin.import_from_file(view) is None and bn.TASKS == []  # nothing begun in the status bar
    given = plugin.ImportTask(view)
    assert plugin._launch(view, given) is None and given.finished and not given.started


def test_a_task_that_cannot_be_built_releases_the_guard():
    view = elf_view(KERNEL.data)

    def broken():
        raise RuntimeError("cannot build")

    with pytest.raises(RuntimeError, match="cannot build"):
        plugin._launch(view, broken)
    assert not plugin._RUNNING and bn.TASKS == []


def test_a_module_with_a_distilled_base_references_kernel_types_by_name():
    base, module = distilled_corpus(KERNEL)
    view = elf_view(module.data, base=base.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko")
    task = plugin.import_from_view(view)
    assert task.completed and sorted(str(n) for n in view.user_types) == ["kvm"]
    report = bn.REPORTS[-1][2]
    assert "| Kernel types referenced by name only | 2 |" in report and "list\\_head, pid\\_type" in report
    assert "they are referenced by name only" in report
    view.update_analysis_and_wait()
    assert str(view.get_function_at(TEXT).type) == "int32_t (struct kvm*)"


def test_the_base_file_relocates_a_distilled_base(tmp_path):
    base, module = distilled_corpus(KERNEL)
    kernel_file = tmp_path / "vmlinux"
    kernel_file.write_bytes(elf_file([(".BTF", KERNEL.data)]))
    set_string("baseFile", str(kernel_file))
    view = elf_view(module.data, base=base.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko")
    view.define_user_type("list_head", bn.Type.int(16, False))  # an existing definition is still kept
    task = plugin.import_from_view(view)
    assert task.completed and {"kvm", "pid_type"} <= {str(n) for n in view.user_types}
    assert view.get_type_by_name("pid_type").width == 4 and len(view.get_type_by_name("pid_type").members) == 3
    report = bn.REPORTS[-1][2]
    assert "Base file: vmlinux section .BTF" in report and "relocated onto the base file" in report
    set_string("baseFile", str(tmp_path / "missing"))
    other = elf_view(module.data, base=base.data, functions=(("kvm_init", TEXT),), filename="/samples/kvm.ko")
    task = plugin.import_from_view(other)
    assert task.completed and "Base file: could not read missing" in bn.REPORTS[-1][2]
    assert sorted(str(n) for n in other.user_types) == ["kvm"]


def test_a_module_gets_the_prototypes_of_the_kernel_functions_it_imports(tmp_path):
    base = tmp_path / "vmlinux.btf"
    base.write_bytes(KERNEL.data)
    set_string("baseFile", str(base))
    view = module_view()
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.ExternalSymbol, 0x2200, "_printk"))
    task = plugin.import_from_view(view)
    assert task.completed and task.counts.externs_typed == 1 and view.get_data_var_at(0x2200).type.varargs
    assert "| Imported kernel functions typed | 1 |" in bn.REPORTS[-1][2]


def test_the_architecture_reaches_the_planner(monkeypatch):
    seen = []
    real = plugin.build_plan

    def spy(btf, **kwargs):
        seen.append(kwargs)
        return real(btf, **kwargs)

    monkeypatch.setattr(plugin, "build_plan", spy)
    assert plugin.import_from_view(elf_view(kernel_corpus(4).data, ptr=4)).completed
    assert seen[-1]["arch_hint"] == "x86" and seen[-1]["extern_names"] is None and not seen[-1]["split_only"]


def test_a_report_cancelled_while_the_view_is_searched_by_name_is_not_shown():
    view = elf_view(KERNEL.data)
    real = view.get_functions_by_name

    def cancel_while_looking(name, plat=None, ordered_filter=None):
        bn.TASKS[-1].cancel()  # the user presses Cancel while the report's lookups run
        return real(name, plat, ordered_filter)

    view.get_functions_by_name = cancel_while_looking
    task = plugin.show_report_command(view)
    assert not task.completed and not bn.REPORTS and task.counts is None
    assert any(level == "warn" and "cancelled while preparing the report" in t for level, t, _g in bn.LOG)
    assert not any("(no changes made)" in t for _l, t, _g in bn.LOG)
    assert "BTF Type Import: Looking up functions and variables" in task.progress_history


@pytest.mark.parametrize("apply", [True, False])
def test_a_cancel_pressed_after_planning_stops_before_the_view_is_used(monkeypatch, apply):
    real = plugin.build_plan

    def plan_then_cancel(btf, **kwargs):
        result = real(btf, **kwargs)
        bn.TASKS[-1].cancel()
        return result

    monkeypatch.setattr(plugin, "build_plan", plan_then_cancel)
    view = elf_view(KERNEL.data)
    task = plugin.import_from_view(view) if apply else plugin.show_report_command(view)
    assert not task.completed and not bn.REPORTS and view.user_types == {} and view.mutations == []
    assert any("cancelled while planning the import" in t for _l, t, _g in bn.LOG)


def test_what_reading_an_archive_left_out_is_logged_as_a_warning_and_reported(tmp_path):
    no_btf = elf_file([(".text", b"\x90")])
    path = tmp_path / "kernel.tar.xz"
    path.write_bytes(xz_bytes(tar_bytes([("vmlinux.btf", KERNEL.data), ("broken", no_btf)])) + xz_bytes(b"x")[:-12])
    bn.queue_response("get_open_filename_input", str(path))
    task = plugin.import_from_file(elf_view(b"\x00not BTF"))
    assert task.completed
    warned = [t for level, t, _g in bn.LOG if level == "warn"]
    assert any(t.startswith("kernel.tar.xz: xz stream 2 at offset") for t in warned)
    assert "kernel.tar.xz: xz member broken: the ELF file has no .BTF section (not used)" in warned
    _view, _title, markdown, plaintext = bn.REPORTS[-1][:4]
    for text in (markdown, plaintext):
        assert "xz stream 2 at offset" in text and "has no .BTF section (not used)" in text
    set_string("baseFile", str(path))
    module = plugin.import_from_view(module_view())
    assert module.completed
    assert "Base: xz member broken: the ELF file has no .BTF section (not used)" in bn.REPORTS[-1][2]
    distilled = plugin.import_from_view(module_view(base=KERNEL.data))
    assert distilled.completed
    assert "Base file: xz member broken: the ELF file has no .BTF section (not used)" in bn.REPORTS[-1][2]


def test_a_blob_skipped_by_a_limit_while_searching_is_logged_as_a_warning(monkeypatch):
    from btf_import.core import btf as btf_reader
    small = BtfBuilder()
    small.int_("int", 4)
    image = bytes(0x100) + small.build() + bytes(0x100) + KERNEL.data + bytes(0x100)
    view = raw_view(image)
    view.view_type = "Mapped"
    monkeypatch.setattr(btf_reader, "MAX_TYPES", 3)
    task = plugin.import_from_view(view)
    assert task.completed
    assert any(level == "warn" and "skipped: more than 3 BTF types" in t for level, t, _g in bn.LOG)
    assert "skipped: more than 3 BTF types" in bn.REPORTS[-1][2]


def test_import_from_file_searches_a_compressed_raw_image(tmp_path):
    path = tmp_path / "Image.gz"
    path.write_bytes(gzip_bytes(b"MZ" + bytes(0x3FE) + KERNEL.data + bytes(0x100)))
    bn.queue_response("get_open_filename_input", str(path))
    task = plugin.import_from_file(elf_view(b"\x00not BTF"))
    assert task.completed and task.counts.types_defined == 20 and task.counts.prototypes_applied == 4
    assert "Image.gz: BTF found at offset 0x400 of the decompressed gzip data by searching it" in bn.REPORTS[-1][2]
