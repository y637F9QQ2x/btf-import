"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "btf_import"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["get_open_filename_input", "show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register", "register_for_address"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "get_string",
                                  "set_bool", "set_string"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "get_symbol_at", "define_user_symbol", "get_symbols_by_name",
                                      "get_data_var_at", "define_user_data_var", "define_user_type",
                                      "define_user_types", "get_type_by_name", "get_functions_by_name",
                                      "is_valid_offset", "store_metadata", "query_metadata", "undoable_transaction",
                                      "begin_undo_actions", "commit_undo_actions", "revert_undo_actions",
                                      "show_markdown_report", "get_symbols_of_type", "update_analysis",
                                      "update_analysis_and_wait"],
    ("debuginfo.py", "DebugInfo"): ["get_data_variables_by_address", "add_function", "add_data_variable"],
    ("function.py", "Function"): ["set_user_type"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["void", "bool", "char", "int", "float", "pointer_of_width", "array", "function",
                           "named_type_reference", "enumeration", "mutable_copy", "immutable_copy"],
    ("types.py", "TypeBuilder"): ["immutable_copy", "mutable_copy"],
    ("types.py", "StructureBuilder"): ["create", "insert"],
    ("types.py", "EnumerationBuilder"): ["append"],
    ("types.py", "FunctionParameter"): ["__init__"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "file", "segments", "sections", "address_size", "parent_view",
                                      "view_type", "debug_info"],
    ("debuginfo.py", "DebugInfo"): ["functions", "data_variables"],
    ("debuginfo.py", "DebugFunctionInfo"): ["address", "function_type"],
    ("types.py", "StructureBuilder"): ["alignment", "width"],
    ("types.py", "EnumerationMember"): ["name", "value"],
    ("binaryview.py", "Segment"): ["start", "end", "data_length", "readable"],
    ("binaryview.py", "Section"): ["name", "start", "end"],
    ("function.py", "Function"): ["start", "has_user_type", "calling_convention", "type"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("types.py", "CoreSymbol"): ["name", "address", "type"],
    ("types.py", "TypeBuilder"): ["const", "volatile"],
    ("types.py", "Type"): ["width"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
}
ENUMS = ["MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag", "SymbolType",
         "SettingsScope", "NamedTypeReferenceClass", "StructureVariant", "MemberAccess", "MemberScope",
         "ReferenceType", "TypeClass", "Endianness"]


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _method(module, cls, name):
    return next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = _method(module, cls, name)
    method = inspect.getattr_static(getattr(fake, cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"
    fake_cls = getattr(fake, cls)
    assert hasattr(fake_cls, name) or name in inspect.signature(fake_cls).parameters or \
        name in getattr(fake_cls, "__annotations__", {}) or _fake_instance_has(fake_cls, name), name


def _fake_instance_has(fake_cls, name):
    source = inspect.getsource(fake_cls)
    return f"self.{name} =" in source or f"self._{name} =" in source


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def _bn_attributes():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    return used


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = _bn_attributes()
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type",
                    "StructureBuilder", "StructureVariant", "NamedTypeReferenceClass", "FunctionParameter",
                    "get_open_filename_input", "log_info"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def _calls_on(source_names, owner_names):
    """``(method name, call node)`` of every ``<owner>.<method>(...)`` call in the plugin sources."""
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            owner = node.func.value
            if isinstance(owner, ast.Name) and owner.id in owner_names:
                yield node.func.attr, node
            elif isinstance(owner, ast.Attribute) and owner.attr in owner_names:
                yield node.func.attr, node


def test_bv_and_function_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` / ``function.<method>(...)`` is a real BinaryView / Function member."""
    view = _class(_tree("binaryview.py"), "BinaryView")
    view_defined = {n.name for n in view.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = {name for name, _node in _calls_on(SOURCES, {"bv", "raw"})}
    assert called and called <= view_defined, called - view_defined
    function = _class(_tree("function.py"), "Function")
    function_defined = {n.name for n in function.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = {name for name, _node in _calls_on(SOURCES, {"function"})}
    assert called == {"set_user_type"} and called <= function_defined


def _fits(node, params, name):
    assert len(node.args) <= len(params), (name, params)
    assert all(k.arg in params for k in node.keywords), (name, params)


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "get_open_filename_input": ("interaction.py", None, "get_open_filename_input"),
        "Symbol": ("types.py", "Symbol", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
        "FunctionParameter": ("types.py", "FunctionParameter", "__init__"),
    }
    seen = set()
    for name, node in _calls_on(SOURCES, {"bn"}):
        if name not in targets:
            continue
        seen.add(name)
        module, cls, function = targets[name]
        body = _class(_tree(module), cls).body if cls else _tree(module).body
        real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
        _fits(node, [p for p in _real_params(real) if p != "handle"], name)
    assert {"show_message_box", "get_open_filename_input", "Symbol", "FunctionParameter", "Settings"} <= seen


def test_type_constructor_call_sites_fit_the_real_signatures():
    """``bn.Type.<constructor>(...)`` and ``bn.StructureBuilder.create(...)`` calls fit the real parameter lists."""
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Attribute) and isinstance(node.func.value.value, ast.Name) and
                    node.func.value.value.id == "bn"):
                continue
            cls, name = node.func.value.attr, node.func.attr
            if cls not in ("Type", "StructureBuilder"):
                continue
            real = _method("types.py", cls, name)
            _fits(node, _real_params(real), f"{cls}.{name}")
            seen.add(f"{cls}.{name}")
    assert {"Type.void", "Type.bool", "Type.char", "Type.int", "Type.float", "Type.pointer_of_width", "Type.array",
            "Type.function", "Type.named_type_reference", "Type.enumeration", "StructureBuilder.create"} <= seen


def test_documented_conventions_the_adapter_relies_on():
    assert _real_params(_method("types.py", "Type", "array")) == ["type", "count"]
    assert _real_params(_method("types.py", "Type", "pointer_of_width"))[:4] == ["width", "type", "const", "volatile"]
    assert _real_params(_method("types.py", "Type", "named_type_reference")) == [
        "type_class", "name", "type_id", "alignment", "width", "const", "volatile"]
    assert _real_params(_method("types.py", "Type", "enumeration")) == ["arch", "members", "width", "sign"]
    assert _real_params(_method("types.py", "Type", "function"))[:4] == [
        "ret", "params", "calling_convention", "variable_arguments"]
    assert _real_params(_method("types.py", "StructureBuilder", "insert"))[-2:] == ["bit_position", "bit_width"]
    assert _real_params(_method("binaryview.py", "BinaryView", "define_user_types")) == ["types", "progress_func"]
    source = (API / "types.py").read_text(encoding="utf-8")
    # StructureMember: offset in bytes, bit_position "must be in range 0 to 7" relative to it (bit_offset // 8, % 8)
    assert "must be in range 0 to 7" in source and "self.offset = value // 8" in source
    assert "self.bit_position = value % 8" in source
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "overwrite_existing=False" in adapter and "value & U64" in adapter


#: Attributes the fingerprints read, per real Type subclass; the fake models them all on its one Type class.
TYPE_ATTRIBUTES = {
    "Type": ["type_class", "width", "const", "volatile"], "PointerType": ["target"],
    "ArrayType": ["element_type", "count"], "FunctionType": ["return_value", "parameters", "has_variable_arguments"],
    "NamedTypeReferenceType": ["name", "named_type_class"], "StructureType": ["members"],
    "EnumerationType": ["members", "mutable_copy"],
}


@pytest.mark.parametrize("cls, name", [(c, n) for c, names in TYPE_ATTRIBUTES.items() for n in names])
def test_type_attributes_the_fingerprints_read(cls, name):
    real = _class(_tree("types.py"), cls)
    assert name in {n.name for n in real.body if isinstance(n, ast.FunctionDef)}, f"{cls}.{name}"
    assert hasattr(fake.Type, name) or _fake_instance_has(fake.Type, name), name


def test_structure_builders_keep_alignment_and_width_setters():
    builder = _class(_tree("types.py"), "StructureBuilder")
    setters = {n.name for n in builder.body if isinstance(n, ast.FunctionDef) and any(
        isinstance(d, ast.Attribute) and d.attr == "setter" for d in n.decorator_list)}
    assert {"alignment", "width"} <= setters
    assert isinstance(inspect.getattr_static(fake.StructureBuilder, "alignment"), property)
    assert fake.StructureBuilder.alignment.fset is not None and fake.StructureBuilder.width.fset is not None


def test_enumeration_refuses_a_missing_or_zero_width_as_the_fake_does():
    source = (API / "types.py").read_text(encoding="utf-8")
    assert "One of the following parameters must not be None: (arch, width)" in source
    assert "enumeration width must not be 0" in source
    with pytest.raises(ValueError):
        fake.Type.enumeration(None, members=[("A", 1)])
    with pytest.raises(ValueError):
        fake.Type.enumeration(None, members=[("A", 1)], width=0)


def test_background_tasks_begin_in_the_core_when_created():
    """Why every task the plugin creates must also be finished (the fake records them in TASKS)."""
    init = _method("plugin.py", "BackgroundTask", "__init__")
    assert "BNBeginBackgroundTask" in ast.unparse(init)


def test_query_metadata_raises_key_error_when_absent():
    method = _method("binaryview.py", "BinaryView", "query_metadata")
    assert any(isinstance(n, ast.Raise) and isinstance(n.exc, ast.Call) and getattr(n.exc.func, "id", "") == "KeyError"
               for n in ast.walk(method))
