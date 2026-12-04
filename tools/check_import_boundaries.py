#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Fail closed when public materials cross private import boundaries."""

from __future__ import annotations

import argparse
import ast
import importlib
import posixpath
import re
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from tools.generate_public_api_manifest import (
    EXPLICIT_PUBLIC_MODULES,
    public_api_record,
)


_API_DIRECTIVE = re.compile(r"^::: (phydrax(?:\.[A-Za-z0-9_]+)*)", re.MULTILINE)
_PRIVATE_IMPORT = re.compile(
    r"^(?:from|import)\s+(phydrax(?:\.[A-Za-z0-9_]+)*\._[A-Za-z0-9_.]*)",
    re.MULTILINE,
)
_JAX_CONFIGURATION_NAMES = (
    "config",
    "enable_x64",
    "default_matmul_precision",
    "numpy_dtype_promotion",
    "numpy_rank_promotion",
    "transfer_guard",
    "transfer_guard_host_to_device",
    "transfer_guard_device_to_device",
    "transfer_guard_device_to_host",
    "disable_jit",
    "default_prng_impl",
    "default_device",
)
# Upstream configuration belongs to the adapter, except the exact isolated
# source-boundary probes declared below (which must not import Phydrax).
_BANNED_ORIGINS: Final = frozenset(
    {f"jax.{name}" for name in _JAX_CONFIGURATION_NAMES} | {"jax._src.config"}
)
# Direct spellings, for material that is not parseable Python.
_CONFIGURATION_BYPASS: Final = re.compile(
    r"\bjax\s*\.\s*(?:" + "|".join(_JAX_CONFIGURATION_NAMES) + r")\b"
    r"|\bjax\s*\.\s*_src\s*\.\s*config\b"
    r"|\bfrom\s+jax\s+import\s+(?:\(\s*)?"
    r"(?:[A-Za-z_]\w*(?:\s+as\s+[A-Za-z_]\w*)?\s*,\s*)*"
    r"(?:" + "|".join(_JAX_CONFIGURATION_NAMES) + r")\b"
    r"|\bfrom\s+jax\s*\.\s*_src\s+import\s+(?:\(\s*)?"
    r"(?:[A-Za-z_]\w*(?:\s+as\s+[A-Za-z_]\w*)?\s*,\s*)*config\b"
)
_PYTHON_FENCE: Final = re.compile(
    r"^[ \t]*```[ \t]*(?:python3?|py)\b[^\n]*\n(.*?)^[ \t]*```",
    re.MULTILINE | re.DOTALL,
)
_SCOPES: Final = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ClassDef,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)

# Each exception pins a file, enclosing test, exact source statement, and maximum
# occurrence count. These standalone compiler probes deliberately load an owner
# by filename before package startup: using the facade would invalidate their
# no-import/no-configuration-mutation proof. No whole file or capability is exempt.
_ISOLATED_COMPILER_PROBES: Final = {
    (
        "tests/unit/test_jax_indexing.py",
        "test_explicit_registration_is_device_inert_and_preserves_jax_surface",
    ): {
        "options = dict({upstream}.config.values)": 1,
        "assert {upstream}.config.values == options": 2,
    },
    (
        "tests/unit/test_jax_indexing_frontend.py",
        "test_installation_is_host_only_locked_idempotent_and_honestly_identified",
    ): {
        "options = dict({upstream}.config.values)": 1,
        "assert {upstream}.config.values == options": 1,
    },
    (
        "tests/unit/test_jax_indexing_frontend.py",
        "test_device_indices_do_not_require_host_synchronization",
    ): {
        'with {upstream}.transfer_guard_device_to_host("disallow"):': 1,
    },
    (
        "tests/integration/test_windows_cuda_import_contract.py",
        "test_installed_runtime_registers_before_callbacks_and_executes",
    ): {
        'with {upstream}.transfer_guard("disallow"):': 1,
    },
}

# One name's binding in a scope: a JAX origin, a non-JAX value (`None`), or an
# alias expression resolved against the scope chain.
type _Binding = str | ast.expr | None


class _Scope:
    """One lexical scope; its bindings are collected on first lookup."""

    __slots__ = ("_bindings", "_node")

    def __init__(self, node: ast.AST, /) -> None:
        self._node = node
        self._bindings: Mapping[str, tuple[_Binding, ...]] | None = None

    def bindings(self) -> Mapping[str, tuple[_Binding, ...]]:
        if self._bindings is None:
            self._bindings = _scope_bindings(self._node)
        return self._bindings


@dataclass(frozen=True, slots=True)
class _Fragment:
    """Python material and the containing-file line of each of its lines."""

    text: str
    lines: tuple[int, ...]

    def line(self, relative: int, /) -> int:
        return self.lines[min(max(relative, 1), len(self.lines)) - 1]


def _jax_origin(module: str, /) -> str | None:
    return module if module == "jax" or module.startswith("jax.") else None


def _banned_prefix(origin: str, /) -> str | None:
    for banned in _BANNED_ORIGINS:
        if origin == banned or origin.startswith(f"{banned}."):
            return banned
    return None


def _import_bindings(
    node: ast.Import | ast.ImportFrom, /
) -> Iterator[tuple[str, str | None]]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.asname is not None:
                yield alias.asname, _jax_origin(alias.name)
            else:
                root = alias.name.partition(".")[0]
                yield root, _jax_origin(root)
        return
    module = _jax_origin(node.module or "") if node.level == 0 else None
    for alias in node.names:
        origin = None if module is None else f"{module}.{alias.name}"
        yield alias.asname or alias.name, origin


def _target_names(target: ast.expr, /) -> Iterator[str]:
    for node in ast.walk(target):
        if isinstance(node, ast.Name):
            yield node.id


def _direct_children(scope: ast.AST, /) -> Iterator[ast.AST]:
    """Nodes evaluated in `scope` itself, excluding the bodies of nested scopes."""
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, _SCOPES):
            pending.extend(ast.iter_child_nodes(node))


def _node_bindings(node: ast.AST, /) -> Iterator[tuple[str, _Binding]]:
    match node:
        case ast.Import() | ast.ImportFrom():
            yield from _import_bindings(node)
        case ast.Assign(targets=targets, value=value):
            simple = len(targets) == 1 and isinstance(targets[0], ast.Name)
            for target in targets:
                for name in _target_names(target):
                    yield name, value if simple else None
        case (
            ast.AnnAssign(target=ast.Name(id=name), value=value)
            | ast.NamedExpr(target=ast.Name(id=name), value=value)
        ):
            yield name, value
        case (
            ast.FunctionDef(name=name)
            | ast.AsyncFunctionDef(name=name)
            | ast.ClassDef(name=name)
        ):
            yield name, None
        case ast.arg(arg=name) | ast.ExceptHandler(name=str() as name):
            yield name, None
        case (
            ast.For(target=target)
            | ast.AsyncFor(target=target)
            | ast.comprehension(target=target)
            | ast.AugAssign(target=target)
        ):
            for name in _target_names(target):
                yield name, None
        case ast.withitem(optional_vars=ast.expr() as target):
            for name in _target_names(target):
                yield name, None
        case ast.Global(names=names) | ast.Nonlocal(names=names):
            for name in names:
                yield name, None


def _scope_bindings(scope: ast.AST, /) -> Mapping[str, tuple[_Binding, ...]]:
    """Every binding made directly in `scope`; any JAX binding of a name wins."""
    bindings: dict[str, list[_Binding]] = {}
    parameters: list[ast.AST] = []
    if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        parameters.extend(ast.walk(scope.args))
    for node in (*parameters, *_direct_children(scope)):
        if isinstance(node, _SCOPES) and node is not scope:
            # A nested scope binds only its own name here.
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bindings.setdefault(node.name, []).append(None)
            continue
        for name, binding in _node_bindings(node):
            bindings.setdefault(name, []).append(binding)
    return {name: tuple(values) for name, values in bindings.items()}


def _lookup(name: str, chain: Sequence[_Scope], active: frozenset[str], /) -> str | None:
    for depth, scope in enumerate(chain):
        bindings = scope.bindings()
        if name not in bindings:
            continue
        for binding in bindings[name]:
            origin = (
                _origin(binding, chain[depth:], active | {name})
                if isinstance(binding, ast.expr) and name not in active
                else binding
                if isinstance(binding, str)
                else None
            )
            if origin is not None:
                return origin
        return None
    # An unbound `jax` in a script or snippet is the upstream package.
    return "jax" if name == "jax" else None


def _origin(
    node: ast.expr, chain: Sequence[_Scope], active: frozenset[str] = frozenset(), /
) -> str | None:
    match node:
        case ast.Name(id=name):
            return _lookup(name, chain, active)
        case ast.Attribute(value=value, attr=attribute):
            base = _origin(value, chain, active)
            return None if base is None else f"{base}.{attribute}"
        case ast.Call(
            func=ast.Name(id="getattr"),
            args=[value, ast.Constant(value=str() as attribute), *_],
        ):
            base = _origin(value, chain, active)
            return None if base is None else f"{base}.{attribute}"
    return None


def _string_parts(node: ast.AST, /) -> list[ast.Constant | ast.JoinedStr] | None:
    """The literal parts of a string literal or a static `+` concatenation."""
    match node:
        case ast.Constant(value=str()) | ast.JoinedStr():
            return [node]
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            first, second = _string_parts(left), _string_parts(right)
            return None if first is None or second is None else [*first, *second]
    return None


def _string_fragment(
    parts: Sequence[ast.Constant | ast.JoinedStr], fragment: _Fragment, /
) -> _Fragment | None:
    """Embedded string material mentioning JAX, with containing-file lines."""
    texts: list[str] = []
    lines: list[int] = []
    for part in parts:
        if isinstance(part, ast.Constant):
            text = str(part.value)
        else:
            # Interpolations are runtime values; static text is analyzed alone.
            text = "".join(
                str(item.value) if isinstance(item, ast.Constant) else "_"
                for item in part.values
            )
        count = text.count("\n")
        # Physical newlines map line by line; escaped ones stay on the literal's line.
        physical = (part.end_lineno or part.lineno) - part.lineno == count
        start = fragment.line(part.lineno)
        part_lines = [start + (index if physical else 0) for index in range(count + 1)]
        # A part's first line continues the previous part's last line.
        lines.extend(part_lines[1:] if lines else part_lines)
        texts.append(text)
    text = "".join(texts)
    return _Fragment(text, tuple(lines)) if "jax" in text else None


def _accesses_capability(node: ast.AST, /) -> bool:
    """Whether `node` names a configuration capability as an attribute."""
    match node:
        case ast.Attribute(attr=attribute):
            return attribute in _JAX_CONFIGURATION_NAMES
        case ast.Call(
            func=ast.Name(id="getattr"),
            args=[_, ast.Constant(value=str() as attribute), *_],
        ):
            return attribute in _JAX_CONFIGURATION_NAMES
    return False


def _import_uses(node: ast.Import | ast.ImportFrom, /) -> Iterator[str]:
    for _, origin in _import_bindings(node):
        banned = None if origin is None else _banned_prefix(origin)
        if banned is not None:
            yield banned
    if isinstance(node, ast.Import):
        for alias in node.names:
            banned = _banned_prefix(alias.name)
            if banned is not None:
                yield banned


def _fragment_uses(tree: ast.Module, fragment: _Fragment, /) -> Iterator[tuple[int, str]]:
    pending: list[tuple[ast.AST, tuple[_Scope, ...]]] = [(tree, (_Scope(tree),))]
    while pending:
        node, chain = pending.pop()
        if isinstance(node, _SCOPES):
            chain = (_Scope(node), *chain)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for capability in _import_uses(node):
                yield fragment.line(node.lineno), capability
        elif isinstance(node, ast.expr) and _accesses_capability(node):
            origin = _origin(node, chain)
            if origin is not None and origin in _BANNED_ORIGINS:
                yield fragment.line(node.lineno), origin
        else:
            parts = _string_parts(node)
            if parts is not None:
                nested = _string_fragment(parts, fragment)
                if nested is not None:
                    yield from _material_uses(nested, embedded=True)
                continue
        pending.extend((child, chain) for child in ast.iter_child_nodes(node))


def _material_uses(
    fragment: _Fragment, /, *, embedded: bool = False
) -> Iterator[tuple[int, str]]:
    """Configuration capabilities used by one piece of Python material."""
    # Every capability access spells its capability name somewhere in the text.
    if not any(name in fragment.text for name in _JAX_CONFIGURATION_NAMES):
        return
    source = textwrap.dedent(fragment.text)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Partial snippets and prose are scanned for direct spellings instead.
        for match in _CONFIGURATION_BYPASS.finditer(fragment.text):
            line = fragment.text.count("\n", 0, match.start()) + 1
            yield fragment.line(line), " ".join(match.group().split())
        return
    if embedded and all(
        isinstance(statement, ast.Expr)
        and isinstance(statement.value, (ast.Name, ast.Attribute, ast.Constant))
        for statement in tree.body
    ):
        # A string that only names a capability is data, not a script.
        return
    yield from _fragment_uses(tree, fragment)


def _markdown_uses(text: str, /) -> Iterator[tuple[int, str]]:
    """Python fences are analyzed as code; every other line by direct spelling."""
    prose = list(text)
    for match in _PYTHON_FENCE.finditer(text):
        start = text.count("\n", 0, match.start(1)) + 1
        body = match.group(1)
        lines = tuple(range(start, start + body.count("\n") + 1))
        yield from _material_uses(_Fragment(body, lines))
        prose[match.start(1) : match.end(1)] = [
            character if character == "\n" else " " for character in body
        ]
    remainder = "".join(prose)
    for match in _CONFIGURATION_BYPASS.finditer(remainder):
        line = remainder.count("\n", 0, match.start()) + 1
        yield line, " ".join(match.group().split())


def _is_private_path(path: str, /) -> bool:
    return any(part.startswith("_") for part in path.split(".")[1:])


def _resolves_public_symbol(symbol: str, public_paths: frozenset[str], /) -> bool:
    if symbol in public_paths:
        return True
    if not any(symbol.startswith(public + ".") for public in public_paths):
        return False
    parts = symbol.split(".")
    for index in range(len(parts), 0, -1):
        module_name = ".".join(parts[:index])
        try:
            value: object = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            # ty: ignore[unsupported-operator]
            if error.name != module_name and not module_name.startswith(error.name + "."):
                raise
            continue
        except ImportError:
            return False
        for name in parts[index:]:
            try:
                value = getattr(value, name)
            except AttributeError:
                return False
        return True
    return False


def _example_private_imports(path: Path, /) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(), filename=str(path))
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = tuple(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules = (node.module,)
        else:
            continue
        for module in modules:
            if module.startswith("phydrax.") and _is_private_path(module):
                errors.append(
                    f"private-example-import:{path.as_posix()}:{node.lineno}:{module}"
                )
    return tuple(errors)


def _isolated_probe_lines(relative: str, text: str, /) -> frozenset[int]:
    """Allow only the reviewed statements inside their named standalone probes."""
    policies = {
        name: statements
        for (path, name), statements in _ISOLATED_COMPILER_PROBES.items()
        if path == relative
    }
    if not policies:
        return frozenset()
    lines = text.splitlines()
    allowed: set[int] = set()
    tree = ast.parse(text)
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef) or node.name not in policies:
            continue
        for template, maximum in policies[node.name].items():
            statement = template.format(upstream="jax")
            matches = [
                line
                for line in range(node.lineno, (node.end_lineno or node.lineno) + 1)
                if lines[line - 1].strip() == statement
            ]
            if len(matches) <= maximum:
                allowed.update(matches)
    return frozenset(allowed)


def configuration_bypass_errors(root: Path, /) -> tuple[str, ...]:
    """Audit Python sources, embedded scripts, and documentation fences.

    Imports, aliases, and lexical scopes are analyzed statically; analyzed
    material is parsed, never executed or imported. Only exact, named standalone
    compiler probes may observe upstream state before package initialization.
    """
    paths = [
        path
        for directory in ("phydrax", "tests", "tools", "benchmarks", "examples")
        for path in (root / directory).rglob("*.py")
        if path.relative_to(root).as_posix() != "phydrax/_jax_config.py"
    ]
    readme = root / "README.md"
    if readme.is_file():
        paths.append(readme)
    paths.extend(
        path
        for path in (root / "docs").rglob("*.md")
        if path.relative_to(root).parts[:2] != ("docs", "plans")
    )
    errors: set[str] = set()
    for path in sorted(paths):
        text = path.read_text()
        if "jax" not in text:
            continue
        if path.suffix == ".md":
            uses = _markdown_uses(text)
        else:
            lines = tuple(range(1, text.count("\n") + 2))
            uses = _material_uses(_Fragment(text, lines))
        relative = path.relative_to(root).as_posix()
        allowed = (
            _isolated_probe_lines(relative, text) if path.suffix == ".py" else frozenset()
        )
        errors.update(
            f"configuration-bypass:{relative}:{line}:{capability}"
            for line, capability in uses
            if line not in allowed
        )
    return tuple(sorted(errors))


_CAD_MESHING_BRIDGE_PATH: Final = "phydrax/geometry/brep/_tessellation_bridge.py"
_CAD_MESHING_BRIDGE_TARGET: Final = "phydrax.meshing._brep_tessellation"
_INTERCHANGE_LAYER1_GLOBS: Final = (
    "_cad*.py",
    "_step*.py",
    "_iges*.py",
    "_brep_text*.py",
)
_INTERCHANGE_LAYER1_FILES: Final = (
    "_dxf.py",
    "_composition_archive.py",
    "_mesh_table.py",
    "_mesh_vtk.py",
    "_mesh_surface_formats.py",
    "_mesh_arrays.py",
)
_CPP_LAYER_LIST_NAMES: Final = (
    "PHX_GEOM_BASE_SOURCES",
    "PHX_GEOM_BASE_HEADERS",
    "PHX_CADCORE_SOURCES",
    "PHX_CADCORE_HEADERS",
    "PHX_MESHCORE_SOURCES",
    "PHX_MESHCORE_HEADERS",
)
_CPP_PUBLIC_HEADER_LAYERS: Final = (
    ("include/phx_geom_base.h", "PHX_GEOM_BASE_HEADERS"),
    ("include/phx_cadcore.h", "PHX_CADCORE_HEADERS"),
    ("include/phx_meshcore.h", "PHX_MESHCORE_HEADERS"),
    ("include/phydrax_meshcore.h", "PHX_MESHCORE_HEADERS"),
)
_CPP_PUBLIC_HEADER_REQUIREMENTS: Final = (
    ("include/phx_cadcore.h", "phx_geom_base.h"),
    ("include/phx_meshcore.h", "phx_cadcore.h"),
    ("include/phydrax_meshcore.h", "phx_meshcore.h"),
)
_CMAKE_LAYER_COMMAND: Final = re.compile(
    r"^[ \t]*(?:set\s*\(\s*(?P<set>\w+)\b"
    r"|list\s*\(\s*APPEND\s+(?P<append>\w+)\b|(?P<include>include)\s*\()"
    r"(?P<body>[^)]*)\)",
    re.IGNORECASE | re.MULTILINE,
)
_CMAKE_LOCAL_FRAGMENT: Final = re.compile(
    r'\s*"\$\{CMAKE_CURRENT_SOURCE_DIR\}/([^"$]+\.cmake)"\s*'
)
_CPP_COMMENT: Final = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
_CPP_INCLUDE: Final = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)')


def _cad_layer1_python_paths(root: Path, /) -> tuple[Path, ...]:
    paths: set[Path] = set()
    geometry_root = root / "phydrax" / "geometry"
    if geometry_root.is_dir():
        paths.update(geometry_root.rglob("*.py"))
    interchange_root = root / "phydrax" / "interchange"
    if interchange_root.is_dir():
        for pattern in _INTERCHANGE_LAYER1_GLOBS:
            paths.update(
                path for path in interchange_root.glob(pattern) if path.is_file()
            )
        for filename in _INTERCHANGE_LAYER1_FILES:
            candidate = interchange_root / filename
            if candidate.is_file():
                paths.add(candidate)
        healing_root = interchange_root / "_healing"
        if healing_root.is_dir():
            paths.update(healing_root.rglob("*.py"))
    return tuple(sorted(paths))


def _is_meshing_module(target: str, /) -> bool:
    return target == "phydrax.meshing" or target.startswith("phydrax.meshing.")


def _resolve_relative_module(
    package_parts: tuple[str, ...], level: int, module: str | None, /
) -> str | None:
    if level <= 0:
        return module
    drop = level - 1
    if drop > len(package_parts):
        return None
    base = package_parts[: len(package_parts) - drop]
    parts = (*base, *module.split(".")) if module else base
    return ".".join(parts) if parts else None


def _static_string(node: ast.AST, /) -> str | None:
    match node:
        case ast.Constant(value=str() as value):
            return value
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            first, second = _static_string(left), _static_string(right)
            return None if first is None or second is None else first + second
    return None


def _collect_importlib_aliases(
    tree: ast.Module, /
) -> tuple[frozenset[str], frozenset[str]]:
    importlib_names: set[str] = {"importlib"}
    import_module_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib":
                    importlib_names.add(alias.asname or "importlib")
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module == "importlib"
        ):
            for alias in node.names:
                if alias.name == "import_module":
                    import_module_names.add(alias.asname or "import_module")
    return frozenset(importlib_names), frozenset(import_module_names)


def _dynamic_import_kind(
    call: ast.Call,
    importlib_names: frozenset[str],
    import_module_names: frozenset[str],
    /,
) -> Literal["importlib", "import_module", "dunder"] | None:
    match call.func:
        case ast.Attribute(value=ast.Name(id=name), attr="import_module") if (
            name in importlib_names
        ):
            return "importlib"
        case ast.Name(id=name) if name in import_module_names:
            return "import_module"
        case ast.Name(id="__import__"):
            return "dunder"
    return None


def _call_target_argument(
    call: ast.Call, package_parts: tuple[str, ...], /
) -> str | None:
    name_node: ast.expr | None = call.args[0] if call.args else None
    package_node: ast.expr | None = call.args[1] if len(call.args) > 1 else None
    for keyword in call.keywords:
        if keyword.arg == "name":
            name_node = keyword.value
        elif keyword.arg == "package":
            package_node = keyword.value
    if name_node is None:
        return None
    raw_name = _static_string(name_node)
    if raw_name is None:
        return None
    if not raw_name.startswith("."):
        return raw_name
    if package_node is None:
        return None
    if isinstance(package_node, ast.Name) and package_node.id == "__package__":
        pkg_parts = package_parts
    else:
        package_text = _static_string(package_node)
        pkg_parts = tuple(package_text.split(".")) if package_text else ()
    if not pkg_parts:
        return None
    level = len(raw_name) - len(raw_name.lstrip("."))
    remainder = raw_name[level:] or None
    return _resolve_relative_module(pkg_parts, level, remainder)


def _walk_with_function_context(
    node: ast.AST, /, *, inside_function: bool = False
) -> Iterator[tuple[ast.AST, bool]]:
    yield node, inside_function
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        body_ids = {id(statement) for statement in node.body}
        for child in ast.iter_child_nodes(node):
            yield from _walk_with_function_context(
                child, inside_function=inside_function or id(child) in body_ids
            )
        return
    if isinstance(node, ast.Lambda):
        for child in ast.iter_child_nodes(node):
            yield from _walk_with_function_context(
                child, inside_function=inside_function or child is node.body
            )
        return
    for child in ast.iter_child_nodes(node):
        yield from _walk_with_function_context(child, inside_function=inside_function)


def _static_meshing_targets(
    node: ast.Import | ast.ImportFrom, package_parts: tuple[str, ...], /
) -> Iterator[str]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _is_meshing_module(alias.name):
                yield alias.name
        return
    resolved = _resolve_relative_module(package_parts, node.level, node.module)
    if resolved is None:
        return
    if _is_meshing_module(resolved):
        yield resolved
    elif resolved == "phydrax":
        for alias in node.names:
            if alias.name == "meshing":
                yield "phydrax.meshing"


def _file_cad_meshing_python_errors(path: Path, relative: str, /) -> tuple[str, ...]:
    tree = ast.parse(path.read_text(), filename=str(path))
    package_parts = Path(relative).parent.parts
    importlib_names, import_module_names = _collect_importlib_aliases(tree)
    errors: list[str] = []
    bridge_hits = 0
    for node, inside_function in _walk_with_function_context(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for target in _static_meshing_targets(node, package_parts):
                errors.append(
                    f"cad-meshing-python-boundary:{relative}:{node.lineno}:{target}"
                )
        elif isinstance(node, ast.Call):
            kind = _dynamic_import_kind(node, importlib_names, import_module_names)
            if kind is None:
                continue
            target = _call_target_argument(node, package_parts)
            if target is None or not _is_meshing_module(target):
                continue
            if (
                relative == _CAD_MESHING_BRIDGE_PATH
                and inside_function
                and kind == "importlib"
                and target == _CAD_MESHING_BRIDGE_TARGET
                and bridge_hits == 0
            ):
                bridge_hits += 1
                continue
            errors.append(
                f"cad-meshing-python-boundary:{relative}:{node.lineno}:{target}"
            )
    return tuple(errors)


def cad_meshing_python_boundary_errors(root: Path, /) -> tuple[str, ...]:
    """Fail closed when Layer 1 CAD/geometry/interchange Python imports meshing."""
    errors: set[str] = set()
    for path in _cad_layer1_python_paths(root):
        relative = path.relative_to(root).as_posix()
        errors.update(_file_cad_meshing_python_errors(path, relative))
    return tuple(sorted(errors))


def _strip_cmake_comments(text: str, /) -> str:
    return "\n".join(line.split("#", 1)[0] for line in text.splitlines())


def _collect_cmake_layer_lists(
    meshcore_root: Path,
    relative: str,
    declared: dict[str, list[str]],
    errors: list[str],
    active: frozenset[str],
    /,
) -> None:
    location = f"cad-meshing-cpp-boundary:native/meshcore/{relative}"
    if relative in active:
        errors.append(f"{location}:1:cyclic-cmake-include")
        return
    path = meshcore_root / relative
    if not path.is_file():
        errors.append(f"{location}:1:missing-cmake-fragment")
        return

    stripped = _strip_cmake_comments(path.read_text())
    for match in _CMAKE_LAYER_COMMAND.finditer(stripped):
        line = stripped.count("\n", 0, match.start()) + 1
        body = match.group("body")
        if match.group("include"):
            fragment = _CMAKE_LOCAL_FRAGMENT.fullmatch(body)
            if fragment is None:
                errors.append(f"{location}:{line}:unsupported-cmake-include")
                continue
            included = posixpath.normpath(fragment.group(1))
            if included == ".." or included.startswith(("/", "../")):
                errors.append(f"{location}:{line}:external-cmake-include")
                continue
            _collect_cmake_layer_lists(
                meshcore_root, included, declared, errors, active | {relative}
            )
            continue

        name = match.group("set") or match.group("append")
        if name not in _CPP_LAYER_LIST_NAMES:
            continue
        if match.group("set") and name in declared:
            errors.append(f"{location}:{line}:duplicate-list:{name}")
            continue
        declared.setdefault(name, []).extend(
            posixpath.normpath(token.strip('"'))
            for token in body.split()
            if token.strip('"')
        )


def _parse_cmake_layer_lists(
    meshcore_root: Path, /
) -> tuple[dict[str, list[str]], list[str]]:
    declared: dict[str, list[str]] = {}
    errors: list[str] = []
    _collect_cmake_layer_lists(
        meshcore_root, "CMakeLists.txt", declared, errors, frozenset()
    )

    for name in _CPP_LAYER_LIST_NAMES:
        if not declared.get(name):
            errors.append(
                f"cad-meshing-cpp-boundary:native/meshcore/CMakeLists.txt:1:missing-or-empty-list:{name}"
            )

    seen: set[str] = set()
    for name in _CPP_LAYER_LIST_NAMES:
        for item in declared.get(name, ()):
            if item in seen:
                errors.append(
                    f"cad-meshing-cpp-boundary:native/meshcore/CMakeLists.txt:1:overlapping-layer-entry:{item}"
                )
            else:
                seen.add(item)
    return declared, errors


def _cpp_includes(path: Path, /) -> tuple[tuple[int, bool, str], ...]:
    text = _CPP_COMMENT.sub(
        lambda match: "\n" * match.group().count("\n"), path.read_text()
    )
    includes: list[tuple[int, bool, str]] = []
    for lineno, line in enumerate(text.splitlines(), 1):
        match = _CPP_INCLUDE.match(line)
        if match is None:
            continue
        quoted, angled = match.group(1), match.group(2)
        if quoted is not None:
            includes.append((lineno, True, quoted))
        elif angled is not None:
            includes.append((lineno, False, angled))
    return tuple(includes)


def _resolve_cpp_header(
    source_rel: str, included: str, declared_headers: frozenset[str], /
) -> str | None:
    source_dir = posixpath.dirname(source_rel)
    candidates = (
        posixpath.normpath(posixpath.join(source_dir, included)),
        posixpath.normpath(posixpath.join("include", included)),
        posixpath.normpath(posixpath.join("src", included)),
    )
    for candidate in candidates:
        if candidate in declared_headers:
            return candidate
    return None


def _check_cpp_layer_includes(
    meshcore_root: Path,
    files: Sequence[str],
    allowed_headers: frozenset[str],
    all_declared_headers: frozenset[str],
    /,
) -> list[str]:
    errors: list[str] = []
    for rel in sorted(set(files)):
        path = meshcore_root / rel
        repo_rel = f"native/meshcore/{rel}"
        if not path.is_file():
            errors.append(f"cad-meshing-cpp-boundary:{repo_rel}:1:missing-file")
            continue
        for lineno, is_quoted, included in _cpp_includes(path):
            resolved = _resolve_cpp_header(rel, included, all_declared_headers)
            if is_quoted:
                if resolved is None or resolved not in allowed_headers:
                    errors.append(
                        f"cad-meshing-cpp-boundary:{repo_rel}:{lineno}:{included}"
                    )
            elif resolved is not None and resolved not in allowed_headers:
                errors.append(f"cad-meshing-cpp-boundary:{repo_rel}:{lineno}:{included}")
    return errors


def _check_cpp_public_headers(
    meshcore_root: Path,
    declared: Mapping[str, Sequence[str]],
    all_declared_headers: frozenset[str],
    /,
) -> list[str]:
    errors: list[str] = []
    for header_rel, list_name in _CPP_PUBLIC_HEADER_LAYERS:
        if header_rel not in declared.get(list_name, ()):
            errors.append(
                f"cad-meshing-cpp-boundary:native/meshcore/CMakeLists.txt:1:missing-public-header:{header_rel}"
            )
        if not (meshcore_root / header_rel).is_file():
            errors.append(
                f"cad-meshing-cpp-boundary:native/meshcore/{header_rel}:1:missing-file"
            )

    for header_rel, required in _CPP_PUBLIC_HEADER_REQUIREMENTS:
        path = meshcore_root / header_rel
        if not path.is_file():
            continue
        repo_rel = f"native/meshcore/{header_rel}"
        resolved_quoted = {
            _resolve_cpp_header(header_rel, included, all_declared_headers)
            for _, is_quoted, included in _cpp_includes(path)
            if is_quoted
        }
        expected_target = f"include/{required}"
        if expected_target not in resolved_quoted:
            errors.append(
                f"cad-meshing-cpp-boundary:{repo_rel}:1:missing-include:{required}"
            )

    meshcore_header = meshcore_root / "include/phx_meshcore.h"
    if meshcore_header.is_file():
        for lineno, _, included in _cpp_includes(meshcore_header):
            resolved = _resolve_cpp_header(
                "include/phx_meshcore.h", included, all_declared_headers
            )
            if resolved == "include/phydrax_meshcore.h":
                errors.append(
                    f"cad-meshing-cpp-boundary:native/meshcore/include/phx_meshcore.h:{lineno}:{included}"
                )
    return errors


def cad_meshing_cpp_boundary_errors(root: Path, /) -> tuple[str, ...]:
    """Verify the native C++20 Layer 0 -> Layer 1 -> Layer 2 include DAG."""
    meshcore_root = root / "native" / "meshcore"
    cmake_path = meshcore_root / "CMakeLists.txt"
    if not cmake_path.is_file():
        return (
            "cad-meshing-cpp-boundary:native/meshcore/CMakeLists.txt:1:missing-cmake-lists",
        )
    declared, errors = _parse_cmake_layer_lists(meshcore_root)
    l0_headers = frozenset(declared.get("PHX_GEOM_BASE_HEADERS", ()))
    l1_headers = frozenset(declared.get("PHX_CADCORE_HEADERS", ()))
    l2_headers = frozenset(declared.get("PHX_MESHCORE_HEADERS", ()))
    all_headers = l0_headers | l1_headers | l2_headers

    l0_files = (
        *declared.get("PHX_GEOM_BASE_SOURCES", ()),
        *declared.get("PHX_GEOM_BASE_HEADERS", ()),
    )
    l1_files = (
        *declared.get("PHX_CADCORE_SOURCES", ()),
        *declared.get("PHX_CADCORE_HEADERS", ()),
    )
    errors.extend(
        _check_cpp_layer_includes(meshcore_root, l0_files, l0_headers, all_headers)
    )
    errors.extend(
        _check_cpp_layer_includes(
            meshcore_root, l1_files, l0_headers | l1_headers, all_headers
        )
    )
    errors.extend(_check_cpp_public_headers(meshcore_root, declared, all_headers))
    return tuple(sorted(set(errors)))


def import_boundary_errors(root: Path, /) -> tuple[str, ...]:
    record = public_api_record()
    modules = record["modules"]
    if not isinstance(modules, dict):
        raise TypeError("Public API record modules must be a dictionary.")
    public_modules = frozenset(modules)
    public_paths = public_modules | frozenset(
        symbol
        for values in modules.values()
        for symbol in values
        if isinstance(symbol, str)
    )

    errors = list(configuration_bypass_errors(root))
    errors.extend(cad_meshing_python_boundary_errors(root))
    errors.extend(cad_meshing_cpp_boundary_errors(root))
    for module in EXPLICIT_PUBLIC_MODULES:
        if module not in public_modules:
            errors.append(f"missing-explicit-public-module:{module}")

    for path in (root / "examples").rglob("*.py"):
        errors.extend(_example_private_imports(path))

    documentation_paths = (root / "README.md", *(root / "docs").rglob("*.md"))
    for path in documentation_paths:
        text = path.read_text()
        for match in _API_DIRECTIVE.finditer(text):
            symbol = match.group(1)
            line = text.count("\n", 0, match.start()) + 1
            if _is_private_path(symbol):
                errors.append(
                    f"private-api-directive:{path.relative_to(root)}:{line}:{symbol}"
                )
            elif not _resolves_public_symbol(symbol, public_paths):
                errors.append(
                    f"unknown-api-directive:{path.relative_to(root)}:{line}:{symbol}"
                )
        for match in _PRIVATE_IMPORT.finditer(text):
            module = match.group(1)
            line = text.count("\n", 0, match.start()) + 1
            errors.append(
                f"private-documentation-import:{path.relative_to(root)}:{line}:{module}"
            )

    return tuple(sorted(set(errors)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    arguments = parser.parse_args()
    errors = import_boundary_errors(arguments.root)
    if errors:
        raise SystemExit("\n".join(errors))


if __name__ == "__main__":
    main()
