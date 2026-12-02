#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Report host conversions that may synchronize JAX values.

The report is read-only and never rewrites code. It lists every call of `bool`,
`int`, `float`, `numpy.asarray`/`numpy.array`, and `jax.device_get` in package
code and classifies each hit by its syntactic context:

- `static-shape`: the argument reads static metadata (`.shape`, `.ndim`, `.size`,
  `len(...)`, `.itemsize`, dtype information);
- `host-preparation`: the call runs in a constructor, a preparation or
  validation function, or at module level;
- `explicit-safe-point`: an explicit `jax.device_get`;
- `traced-body`: the call runs inside a function passed to a JAX transformation
  or loop (`jit`, `vmap`, `grad`, `scan`, `fori_loop`, `while_loop`, `cond`,
  `switch`, `filter_jit`, `filter_vmap`, `checkpointed_scan`); these are
  candidates for accidental tracer synchronization;
- `external-provider`: the call is in an interchange, backend, export, or
  provider-worker module;
- `output-observation`: the call is in a reporting, record, representation, or
  summary method;
- `unclassified`: none of the above; requires review.

A classification is evidence for review, not a verdict: a `traced-body` hit on a
static Python value is harmless, and an `unclassified` hit may be a deliberate
host boundary.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "phydrax"
_CONVERSIONS = frozenset(
    {"bool", "int", "float", "np.asarray", "np.array", "numpy.asarray", "numpy.array"}
)
_SAFE_POINTS = frozenset({"jax.device_get"})
_STATIC_ATTRIBUTES = frozenset(
    {"shape", "ndim", "size", "itemsize", "dtype", "nbytes", "kind"}
)
_TRANSFORMS = frozenset(
    {
        "jit",
        "vmap",
        "grad",
        "value_and_grad",
        "jacfwd",
        "jacrev",
        "scan",
        "fori_loop",
        "while_loop",
        "cond",
        "switch",
        "filter_jit",
        "filter_vmap",
        "filter_grad",
        "checkpointed_scan",
        "custom_jvp",
        "custom_vjp",
    }
)
_PREPARATION_PREFIXES = (
    "__init__",
    "__post_init__",
    "__check_init__",
    "prepare",
    "_prepare",
    "validate",
    "_validate",
    "_require",
    "_check",
    "from_",
    "_canonical",
    "_coerce",
    "_as_",
)
_OBSERVATION_PREFIXES = (
    "report",
    "summary",
    "to_record",
    "to_dict",
    "record",
    "__repr__",
    "__str__",
    "describe",
    "_record",
    "_summary",
)
_PROVIDER_PARTS = frozenset({"interchange", "backends", "export", "io"})


@dataclass(frozen=True, order=True, slots=True)
class Hit:
    file: str
    line: int
    call: str
    category: str
    function: str


type _Function = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda
type _Scope = tuple[str, ...]
type _Binding = str | ast.expr | _Function | None


def _static_metadata(node: ast.expr, context: _Context, /) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Attribute):
        return node.attr in _STATIC_ATTRIBUTES and isinstance(
            node.value, (ast.Name, ast.Attribute)
        )
    if isinstance(node, ast.Subscript):
        return _static_metadata(node.value, context) and _static_metadata(
            node.slice, context
        )
    if isinstance(node, ast.UnaryOp):
        return _static_metadata(node.operand, context)
    if isinstance(node, ast.BinOp):
        return _static_metadata(node.left, context) and _static_metadata(
            node.right, context
        )
    if isinstance(node, (ast.List, ast.Tuple)):
        return all(_static_metadata(item, context) for item in node.elts)
    if isinstance(node, ast.Call) and context.resolve(node.func) in ("len", "math.prod"):
        return (
            len(node.args) == 1
            and not node.keywords
            and _static_metadata(node.args[0], context)
        )
    return False


# Positional and named callback slots in the actual public transform signatures.
_CONTROL = {
    "scan": ((0, "f"),),
    "map": ((0, "f"),),
    "fori_loop": ((2, "body_fun"),),
    "while_loop": ((0, "cond_fun"), (1, "body_fun")),
    "cond": ((1, "true_fun"), (2, "false_fun")),
    "switch": ((1, "branches"),),
}


class _Context:
    def __init__(self, tree: ast.Module, /) -> None:
        self.bindings: dict[_Scope, dict[str, _Binding]] = {(): {}}
        self.parents: dict[_Scope, _Scope] = {}
        self.scopes: dict[ast.AST, _Scope] = {}
        self.classes: set[_Scope] = set()
        self.functions: dict[_Function, _Scope] = {}
        self._collect(tree, ())

    def _bind(self, scope: _Scope, name: str, value: _Binding) -> None:
        previous = self.bindings[scope]
        previous[name] = None if name in previous and previous[name] != value else value

    def _collect(self, node: ast.AST, scope: _Scope) -> None:
        self.scopes[node] = scope
        if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
        ):
            if not isinstance(node, ast.Lambda):
                self._bind(
                    scope, node.name, node if not isinstance(node, ast.ClassDef) else None
                )
                for decorator in node.decorator_list:
                    self._collect(decorator, scope)
            name = (
                f"<lambda:{node.lineno}:{node.col_offset}>"
                if isinstance(node, ast.Lambda)
                else node.name
            )
            child = (*scope, name)
            self.bindings[child] = {}
            self.parents[child] = self.parents[scope] if scope in self.classes else scope
            if isinstance(node, ast.ClassDef):
                self.classes.add(child)
                for outer in (*node.bases, *node.keywords):
                    self._collect(outer, scope)
            else:
                self.functions[node] = child
                args = node.args
                for argument in (
                    *args.posonlyargs,
                    *args.args,
                    *args.kwonlyargs,
                    args.vararg,
                    args.kwarg,
                ):
                    if argument is not None:
                        self._bind(child, argument.arg, None)
                for default in (*args.defaults, *args.kw_defaults):
                    if default is not None:
                        self._collect(default, scope)
            body = [node.body] if isinstance(node, ast.Lambda) else node.body
            for statement in body:
                self._collect(statement, child)
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                self._bind(
                    scope,
                    alias.asname or alias.name.split(".")[0],
                    alias.name if alias.asname else alias.name.split(".")[0],
                )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                self._bind(
                    scope, alias.asname or alias.name, f"{node.module}.{alias.name}"
                )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (
                node.targets if isinstance(node, ast.Assign) else (node.target,)
            ):
                if isinstance(target, ast.Name):
                    self._bind(scope, target.id, node.value)
        for child_node in ast.iter_child_nodes(node):
            self._collect(child_node, scope)

    def resolve(
        self, node: ast.expr, seen: frozenset[ast.expr] = frozenset()
    ) -> _Binding:
        if node in seen:
            return None
        if isinstance(node, ast.Name):
            scope = self.scopes[node]
            while node.id not in self.bindings[scope]:
                if not scope:
                    return node.id
                scope = self.parents[scope]
            bound = self.bindings[scope][node.id]
            return (
                self.resolve(bound, seen | {node})
                if isinstance(bound, (ast.Name, ast.Attribute))
                else bound
            )
        if isinstance(node, ast.Attribute):
            base = self.resolve(node.value, seen | {node})
            return f"{base}.{node.attr}" if isinstance(base, str) else None
        return node

    def callbacks(self, value: ast.expr) -> Iterator[_Scope]:
        resolved = self.resolve(value)
        if isinstance(resolved, (ast.Tuple, ast.List)):
            for item in resolved.elts:
                target = self.resolve(item)
                if isinstance(
                    target, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
                ):
                    yield self.functions[target]
        elif isinstance(resolved, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            yield self.functions[resolved]

    def transform(self, node: ast.expr) -> str | None:
        target = self.resolve(node)
        if not isinstance(target, str):
            return None
        owner, _, name = target.rpartition(".")
        if owner in ("jax", "jax.lax", "equinox") and (
            name in _TRANSFORMS or target == "jax.lax.map"
        ):
            return name
        if target.startswith("phydrax.") and name == "checkpointed_scan":
            return name
        return None

    def traced_scopes(self) -> set[_Scope]:
        traced: set[_Scope] = set()
        for function, inner in self.functions.items():
            if isinstance(function, ast.Lambda):
                continue
            for dec in function.decorator_list:
                target = dec.func if isinstance(dec, ast.Call) else dec
                if self.transform(target):
                    traced.add(inner)
        for node in self.scopes:
            if not isinstance(node, ast.Call):
                continue
            transform = self.transform(node.func)
            if transform is None:
                continue
            for position, keyword in _CONTROL.get(transform, ((0, "fun"),)):
                if position < len(node.args):
                    traced.update(self.callbacks(node.args[position]))
                for item in node.keywords:
                    if item.arg == keyword:
                        traced.update(self.callbacks(item.value))
        return traced


def _hits(path: Path, /, *, root: Path, package: Path) -> Iterator[Hit]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    context = _Context(tree)
    traced = context.traced_scopes()
    relative = path.relative_to(root).as_posix()
    provider = bool(_PROVIDER_PARTS & set(path.relative_to(package).parts[:-1])) or (
        "worker" in path.stem or "provider" in path.stem
    )
    for node, scope in context.scopes.items():
        if not isinstance(node, ast.Call):
            continue
        name = context.resolve(node.func)
        if not isinstance(name, str) or name not in _CONVERSIONS | _SAFE_POINTS:
            continue
        if (
            name not in _SAFE_POINTS
            and node.args
            and _static_metadata(node.args[0], context)
        ):
            category = "static-shape"
        elif any(scope[:i] in traced for i in range(1, len(scope) + 1)):
            category = "traced-body"
        elif name in _SAFE_POINTS:
            category = "explicit-safe-point"
        elif provider:
            category = "external-provider"
        elif not scope or any(part.startswith(_PREPARATION_PREFIXES) for part in scope):
            category = "host-preparation"
        elif any(part.startswith(_OBSERVATION_PREFIXES) for part in scope):
            category = "output-observation"
        else:
            category = "unclassified"
        yield Hit(
            relative,
            node.lineno,
            ast.unparse(node.func),
            category,
            ".".join(scope) or "<module>",
        )


def audit(root: Path, /) -> list[Hit]:
    hits: list[Hit] = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" not in path.parts:
            hits.extend(_hits(path, root=root.parent, package=root))
    return sorted(hits)


def main() -> None:
    parser = argparse.ArgumentParser(description="Report possible host synchronization.")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--category", default=None)
    arguments = parser.parse_args()
    hits = audit(PACKAGE)
    if arguments.json is not None:
        arguments.json.write_text(
            json.dumps([asdict(hit) for hit in hits], indent=2) + "\n", encoding="utf-8"
        )
    for hit in hits:
        if arguments.category in (None, hit.category):
            print(f"{hit.file}:{hit.line}: {hit.category} {hit.call} in {hit.function}")
    counts = Counter(hit.category for hit in hits)
    print(f"total: {len(hits)} {dict(sorted(counts.items()))}")


if __name__ == "__main__":
    main()
