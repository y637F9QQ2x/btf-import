"""Load the repository's entry point the way Binary Ninja does: as a package with an arbitrary name."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from pathlib import Path

import binaryninja as bn
import pytest

from btfgen import gzip_bytes, kernel_corpus, tar_bytes, xz_bytes

ROOT = Path(__file__).resolve().parent.parent
MENU = "BTF Type Import"
EXPECTED_COMMANDS = {
    f"{MENU}\\Import BTF from View": "view",
    f"{MENU}\\Import BTF from File...": "view",
    f"{MENU}\\Show BTF Report (No Changes)": "view",
}


def load_entry_point(name=None):
    name = name or f"installed_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return name


@pytest.fixture
def unload():
    names = []
    yield names
    for name in names:
        for key in [k for k in sys.modules if k == name or k.startswith(name + ".")]:
            del sys.modules[key]


def test_commands_registered_under_a_random_package_name(unload):
    name = load_entry_point()
    unload.append(name)
    registered = {c["name"]: c["kind"] for c in bn.PluginCommand.registered}
    assert registered == EXPECTED_COMMANDS
    assert all(callable(c["action"]) and callable(c["is_valid"]) and c["description"]
               for c in bn.PluginCommand.registered)
    plugin = sys.modules[f"{name}.btf_import.plugin"]
    assert sys.modules[f"{name}.btf_import.bn_adapter"] is plugin.adapter
    assert f"{name}.btf_import.core.plan" in sys.modules  # relative imports resolved inside the package
    for key in ("baseFile", "searchView", "applyPrototypes", "typeVariables", "replaceExisting", "showReport"):
        assert bn.Settings().contains(f"btf_import.{key}"), key


def test_second_register_call_is_a_no_op(unload):
    name = load_entry_point()
    unload.append(name)
    plugin = sys.modules[f"{name}.btf_import.plugin"]
    assert plugin._REGISTERED is True
    before = list(bn.PluginCommand.registered)
    plugin.register()
    plugin.register()
    assert bn.PluginCommand.registered == before and len(before) == len(EXPECTED_COMMANDS)


def test_entry_point_is_silent_without_binary_ninja(unload, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)  # "import binaryninja" now raises ImportError
    name = load_entry_point()
    unload.append(name)
    assert bn.PluginCommand.registered == []
    assert f"{name}.btf_import.plugin" not in sys.modules


def test_import_errors_inside_the_plugin_are_not_hidden(unload, monkeypatch):
    # Inside Binary Ninja a broken plugin module must show up in the log, not silently drop the commands.
    name = f"installed_{uuid.uuid4().hex}"
    unload.append(name)
    monkeypatch.setitem(sys.modules, f"{name}.btf_import.core.report", None)
    with pytest.raises(ImportError, match="core.report"):
        load_entry_point(name)
    assert bn.PluginCommand.registered == []


def test_entry_point_imported_as_a_plain_module_is_silent():
    # pytest (--import-mode=importlib) may import the repository's __init__.py as a top-level module
    # without a parent package, so the relative import cannot work there.
    spec = importlib.util.spec_from_file_location("__init__", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    assert not module.__package__
    spec.loader.exec_module(module)
    assert bn.PluginCommand.registered == []


def test_registered_actions_work_through_the_wrappers(unload):
    name = load_entry_point()
    unload.append(name)
    commands = {c["name"]: c for c in bn.PluginCommand.registered}
    report = commands[f"{MENU}\\Show BTF Report (No Changes)"]
    view = bn.BinaryView(b"\x00" * 64 + kernel_corpus().data + b"\x00" * 64, start=0x1000, view_type="Raw")
    assert report["is_valid"](view) is True and report["is_valid"](None) is False
    task = report["action"](view)
    assert task.completed and bn.REPORTS and "Report only: nothing in the view was changed." in bn.REPORTS[-1][2]
    assert not view.user_types
    broken = commands[f"{MENU}\\Import BTF from View"]
    assert broken["action"](None) is None  # a failing action is logged, not raised
    assert any("import_from_view failed" in t for lvl, t, _g in bn.LOG if lvl == "error")


def test_a_python_without_lzma_still_loads_the_plugin(unload, monkeypatch):
    """Some Python builds lack _lzma: only xz input is lost, the plugin and every other format still work."""
    monkeypatch.setitem(sys.modules, "lzma", None)  # "import lzma" now raises ImportError
    name = load_entry_point()
    unload.append(name)
    assert {c["name"] for c in bn.PluginCommand.registered} == set(EXPECTED_COMMANDS)
    locate = sys.modules[f"{name}.btf_import.core.locate"]
    errors = sys.modules[f"{name}.btf_import.core.errors"]
    data = kernel_corpus().data
    for wrapped in (data, gzip_bytes(data), tar_bytes([("a.btf", data)])):
        assert locate.from_bytes(wrapped).main == data
    with pytest.raises(errors.ParseError, match="xz support is not available"):
        locate.from_bytes(xz_bytes(data))
