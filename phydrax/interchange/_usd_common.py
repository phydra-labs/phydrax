#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Shared bounded OpenUSD `.usda` lexer, parser, writer, and `pxr.Usd` probe.

Provides the single canonical implementation of:

* **Tier 1 (zero-dependency `.usda`)**: bounded ASCII lexer, recursive-descent
  stage/prim/property parser, AST layer composition helpers, and deterministic
  canonical `.usda` serializer primitives.
* **Tier 2 (optional binary `.usdc` / `.usd` via `pxr`)**: capability-gated
  backend probe, external-arc scanning/stripping prior to `Stage.Open`, and
  binary export without importing `pxr` at module load time.
"""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Never, Protocol, runtime_checkable

from .._external_resource import ResourceLimits
from ..backends._availability import import_backend_module, probe_backend
from ..backends._types import (
    BackendAvailability,
    BackendCapabilities,
    BackendUnavailableError,
)
from ..typing import parse
from ._report import _AdapterLossCategory, AdapterError, AdapterStatus


type UsdFormatKind = Literal["usda", "usdc", "usd"]
type UsdAssetRefKind = Literal["subLayers", "references", "payload"]
type UsdErrorCallback = Callable[[AdapterStatus, str], Never]
type UsdLossCallback = Callable[[str, str, _AdapterLossCategory, bool, str], None]

USD_USDC_MAGIC: bytes = b"PXR-USDC"

USD_PXR_BACKEND_CAPABILITIES: BackendCapabilities = BackendCapabilities(
    backend="pxr-usd",
    problem_kinds=("usd-binary-read", "usd-binary-write"),
    execution="host",
    host_only=True,
    supports_matrix_free=False,
    supports_assembled=True,
    coordinate_dtypes=("float32", "float64"),
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=False,
)


def _default_fail(status: AdapterStatus, message: str, /) -> Never:
    raise AdapterError(status, message)


def usd_pxr_availability() -> BackendAvailability:
    """Probe optional ``pxr.Usd`` availability without importing at module load."""
    return probe_backend(
        USD_PXR_BACKEND_CAPABILITIES,
        module="pxr.Usd",
        requirement="usd-core (pxr.Usd)",
        distributions=("usd-core",),
    )


def require_pxr_modules(
    capability: str,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> tuple[Any, Any]:
    """Import ``(pxr.Usd, pxr.Sdf)`` through the capability-gated backend loader."""
    avail = usd_pxr_availability()
    if not avail.available:
        fail(
            AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE,
            f"Binary OpenUSD (.usdc/.usd) support requires optional 'usd-core' "
            f"(pxr.Usd): {avail.reason}",
        )
    try:
        usd_mod = import_backend_module(avail, capability, "pxr.Usd")
        sdf_mod = import_backend_module(avail, capability, "pxr.Sdf")
    except BackendUnavailableError as error:
        fail(AdapterStatus.OPTIONAL_DEPENDENCY_UNAVAILABLE, str(error))
    return usd_mod, sdf_mod


# ---------------------------------------------------------------------------
# Format detection and path helpers.
# ---------------------------------------------------------------------------


def detect_usd_format_kind(
    data: bytes,
    source_path: str | None,
    explicit: UsdFormatKind | None,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> UsdFormatKind:
    """Detect whether raw USD bytes represent ASCII ``.usda`` or binary ``.usdc``/``.usd``."""
    if explicit is not None:
        return parse(explicit, UsdFormatKind, "format_kind")
    if data.startswith(USD_USDC_MAGIC):
        return "usdc"
    stripped = data.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped.startswith(b"#usda"):
        return "usda"
    if source_path is not None:
        suffix = Path(source_path).suffix.lower()
        if suffix == ".usda":
            return "usda"
        if suffix == ".usdc":
            return "usdc"
        if suffix == ".usd":
            return "usd"
    fail(
        AdapterStatus.MALFORMED_SOURCE,
        "Input does not begin with a recognized '#usda' or 'PXR-USDC' header.",
    )


def relative_target_for_root(path: Path, trusted_root: Path, /) -> Path:
    """Return a path suitable for ``read_bounded_resource`` without following symlinks."""
    if ".." in path.parts or path.is_absolute():
        return path
    if not trusted_root.is_absolute() and path.is_relative_to(trusted_root):
        return path.relative_to(trusted_root)
    return path


# ---------------------------------------------------------------------------
# Tier 1: Zero-dependency bounded .usda Lexer & Recursive-Descent Parser.
# ---------------------------------------------------------------------------


class UsdTokKind:
    IDENT: int = 0
    STRING: int = 1
    NUMBER: int = 2
    ASSET: int = 3
    PATH: int = 4
    PUNCT: int = 5
    EOF: int = 6


@dataclass(frozen=True, slots=True)
class UsdToken:
    kind: int
    value: str
    line: int


@dataclass(frozen=True, slots=True)
class UsdAssetRef:
    kind: UsdAssetRefKind
    asset_path: str
    prim_path: str


@dataclass(slots=True)
class UsdPrimAst:
    specifier: str
    type_name: str
    name: str
    path: str
    api_schemas: list[str]
    metadata: dict[str, Any]
    attributes: dict[str, tuple[str, Any]]
    relationships: dict[str, list[str]]
    children: list[UsdPrimAst]
    asset_refs: list[UsdAssetRef]


@dataclass(slots=True)
class UsdStageAst:
    metadata: dict[str, Any]
    root_prims: list[UsdPrimAst]
    asset_refs: list[UsdAssetRef]
    max_depth: int
    prim_count: int
    attribute_count: int


@dataclass(frozen=True, slots=True)
class UsdAssetLiteral:
    path: str


@dataclass(frozen=True, slots=True)
class UsdPathLiteral:
    path: str


_LIST_OP_PREFIXES: frozenset[str] = frozenset(
    ("prepend", "append", "add", "delete", "explicit")
)
_PRIM_SPECIFIERS: frozenset[str] = frozenset(("def", "over", "class"))
_PROPERTY_QUALIFIERS: frozenset[str] = frozenset(
    ("custom", "uniform", "varying", "prepend", "append", "add", "delete", "explicit")
)
_PUNCT_CHARS: frozenset[str] = frozenset("{}()[],;=:.+-")
_STRING_ESCAPE_MAP: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "\\": "\\",
    '"': '"',
    "'": "'",
}


def _skip_ws_and_comments(
    text: str, pos: int, line: int, fail: UsdErrorCallback, /
) -> tuple[int, int]:
    length = len(text)
    while pos < length:
        ch = text[pos]
        if ch in " \t\r":
            pos += 1
        elif ch == "\n":
            pos += 1
            line += 1
        elif ch == "#":
            end = text.find("\n", pos)
            if end < 0:
                return length, line
            pos = end + 1
            line += 1
        elif ch == "/" and pos + 1 < length and text[pos + 1] == "*":
            end = text.find("*/", pos + 2)
            if end < 0:
                fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated block comment at line {line}.",
                )
            line += text.count("\n", pos, end + 2)
            pos = end + 2
        else:
            break
    return pos, line


def _scan_triple_quoted_string(
    text: str, pos: int, line: int, quote: str, fail: UsdErrorCallback, /
) -> tuple[UsdToken, int, int]:
    start_line = line
    pos += 3
    chars: list[str] = []
    length = len(text)
    delim = quote * 3
    while pos < length:
        if text[pos : pos + 3] == delim:
            return UsdToken(UsdTokKind.STRING, "".join(chars), start_line), pos + 3, line
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= length:
                fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Truncated escape in triple-quoted string at line {start_line}.",
                )
            nxt = text[pos + 1]
            if nxt == "\n":
                line += 1
            else:
                chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
            pos += 2
        else:
            if ch == "\n":
                line += 1
            chars.append(ch)
            pos += 1
    fail(
        AdapterStatus.MALFORMED_SOURCE,
        f"Unterminated triple-quoted string at line {start_line}.",
    )


def _scan_quoted_string(
    text: str, pos: int, line: int, fail: UsdErrorCallback, /
) -> tuple[UsdToken, int, int]:
    quote = text[pos]
    if text[pos : pos + 3] == quote * 3:
        return _scan_triple_quoted_string(text, pos, line, quote, fail)
    start_line = line
    pos += 1
    chars: list[str] = []
    length = len(text)
    while pos < length:
        ch = text[pos]
        if ch == "\\":
            if pos + 1 >= length:
                fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Truncated escape at line {start_line}.",
                )
            nxt = text[pos + 1]
            chars.append(_STRING_ESCAPE_MAP.get(nxt, nxt))
            pos += 2
        elif ch == quote:
            return UsdToken(UsdTokKind.STRING, "".join(chars), start_line), pos + 1, line
        elif ch == "\n":
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unterminated string literal at line {start_line}.",
            )
        else:
            chars.append(ch)
            pos += 1
    fail(
        AdapterStatus.MALFORMED_SOURCE,
        f"Unterminated string literal at line {start_line}.",
    )


def _scan_delimited(
    text: str,
    pos: int,
    line: int,
    open_ch: str,
    close_ch: str,
    kind: int,
    fail: UsdErrorCallback,
    /,
) -> tuple[UsdToken, int, int]:
    start_line = line
    if open_ch == "@" and text[pos : pos + 3] == "@@@":
        end = text.find("@@@", pos + 3)
        if end < 0:
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unterminated asset path at line {start_line}.",
            )
        content = text[pos + 3 : end]
        return UsdToken(kind, content, start_line), end + 3, line + content.count("\n")
    end = text.find(close_ch, pos + 1)
    if end < 0:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unterminated token '{open_ch}' at line {start_line}.",
        )
    content = text[pos + 1 : end]
    if "\n" in content:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Newline inside '{open_ch}...{close_ch}' at line {start_line}.",
        )
    return UsdToken(kind, content, start_line), end + 1, line


def _scan_number(
    text: str, pos: int, line: int, fail: UsdErrorCallback, /
) -> tuple[UsdToken, int]:
    length = len(text)
    start = pos
    if text[pos] in "+-":
        pos += 1
    while pos < length and text[pos].isdigit():
        pos += 1
    if pos < length and text[pos] == ".":
        pos += 1
        while pos < length and text[pos].isdigit():
            pos += 1
    if pos < length and text[pos] in "eE":
        pos += 1
        if pos < length and text[pos] in "+-":
            pos += 1
        exp_start = pos
        while pos < length and text[pos].isdigit():
            pos += 1
        if pos == exp_start:
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Malformed numeric exponent at line {line}.",
            )
    return UsdToken(UsdTokKind.NUMBER, text[start:pos], line), pos


def _scan_ident(text: str, pos: int, line: int, /) -> tuple[UsdToken, int]:
    length = len(text)
    start = pos
    while pos < length and (text[pos].isalnum() or text[pos] in "_:"):
        pos += 1
    return UsdToken(UsdTokKind.IDENT, text[start:pos], line), pos


def _is_number_start(text: str, pos: int, /) -> bool:
    ch = text[pos]
    length = len(text)
    if ch.isdigit():
        return True
    if ch == "." and pos + 1 < length and text[pos + 1].isdigit():
        return True
    if ch in "+-" and pos + 1 < length:
        nxt = text[pos + 1]
        if nxt.isdigit():
            return True
        if nxt == "." and pos + 2 < length and text[pos + 2].isdigit():
            return True
    return False


def tokenize_usda(
    text: str,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> list[UsdToken]:
    """Lex bounded ASCII ``.usda`` text into a token stream."""
    lines = text.splitlines()
    if not lines or not lines[0].lstrip("\ufeff").startswith("#usda "):
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            "ASCII USD layer must start with '#usda <version>'.",
        )
    tokens: list[UsdToken] = []
    pos = len(lines[0])
    line = 1
    length = len(text)
    while pos < length:
        pos, line = _skip_ws_and_comments(text, pos, line, fail)
        if pos >= length:
            break
        ch = text[pos]
        if ch in "\"'":
            tok, pos, line = _scan_quoted_string(text, pos, line, fail)
            tokens.append(tok)
        elif ch == "@":
            tok, pos, line = _scan_delimited(
                text, pos, line, "@", "@", UsdTokKind.ASSET, fail
            )
            tokens.append(tok)
        elif ch == "<":
            tok, pos, line = _scan_delimited(
                text, pos, line, "<", ">", UsdTokKind.PATH, fail
            )
            tokens.append(tok)
        elif _is_number_start(text, pos):
            tok, pos = _scan_number(text, pos, line, fail)
            tokens.append(tok)
        elif ch.isalpha() or ch == "_":
            tok, pos = _scan_ident(text, pos, line)
            tokens.append(tok)
        elif ch in _PUNCT_CHARS:
            tokens.append(UsdToken(UsdTokKind.PUNCT, ch, line))
            pos += 1
        else:
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unexpected character {ch!r} in USDA source at line {line}.",
            )
    tokens.append(UsdToken(UsdTokKind.EOF, "", line))
    return tokens


def parse_number_literal(text: str, /) -> int | float:
    if "." not in text and "e" not in text and "E" not in text:
        return int(text)
    return float(text)


def extract_path_targets(val: Any, /) -> list[str]:
    if isinstance(val, UsdPathLiteral):
        return [val.path]
    if isinstance(val, list):
        return [item.path for item in val if isinstance(item, UsdPathLiteral)]
    if isinstance(val, str) and val.startswith("/"):
        return [val]
    return []


def collect_asset_refs(
    val: Any,
    kind: UsdAssetRefKind,
    owner_path: str,
    out: list[UsdAssetRef],
    /,
) -> None:
    if isinstance(val, UsdAssetLiteral):
        out.append(UsdAssetRef(kind, val.path, owner_path))
    elif isinstance(val, (list, tuple)):
        for item in val:
            collect_asset_refs(item, kind, owner_path, out)


@dataclass(slots=True)
class UsdaParser:
    """Bounded recursive-descent parser for ASCII ``.usda`` stages."""

    tokens: list[UsdToken]
    limits: ResourceLimits
    on_loss: UsdLossCallback | None = None
    fail: UsdErrorCallback = _default_fail
    pos: int = 0
    max_depth: int = 0
    prim_count: int = 0
    attribute_count: int = 0

    def peek(self, offset: int = 0, /) -> UsdToken:
        idx = self.pos + offset
        if idx >= len(self.tokens):
            return self.tokens[-1]
        return self.tokens[idx]

    def advance(self, /) -> UsdToken:
        tok = self.peek()
        if self.pos < len(self.tokens) - 1:
            self.pos += 1
        return tok

    def expect_punct(self, char: str, /) -> None:
        tok = self.advance()
        if tok.kind != UsdTokKind.PUNCT or tok.value != char:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected {char!r} at line {tok.line}, got {tok.value!r}.",
            )

    def match_punct(self, char: str, /) -> bool:
        tok = self.peek()
        if tok.kind == UsdTokKind.PUNCT and tok.value == char:
            self.pos += 1
            return True
        return False

    def count_attribute(self, /) -> None:
        self.attribute_count += 1
        if self.attribute_count > self.limits.max_attributes:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD attribute count exceeds configured limit "
                f"{self.limits.max_attributes}.",
            )

    def count_prim(self, depth: int, /) -> None:
        if depth > self.max_depth:
            self.max_depth = depth
        if depth > self.limits.max_depth:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD prim nesting depth exceeds configured limit "
                f"{self.limits.max_depth}.",
            )
        self.prim_count += 1
        if self.prim_count > self.limits.max_nodes:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD prim count exceeds configured limit {self.limits.max_nodes}.",
            )

    def parse_stage(self, /) -> UsdStageAst:
        metadata: dict[str, Any] = {}
        asset_refs: list[UsdAssetRef] = []
        if self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "(":
            metadata, asset_refs = self._parse_metadata_block("/")
        prims: list[UsdPrimAst] = []
        while self.peek().kind != UsdTokKind.EOF:
            if self.match_punct(";"):
                continue
            prims.append(self._parse_prim("", 1))
        return UsdStageAst(
            metadata=metadata,
            root_prims=prims,
            asset_refs=asset_refs,
            max_depth=self.max_depth,
            prim_count=self.prim_count,
            attribute_count=self.attribute_count,
        )

    def _parse_metadata_block(
        self, owner_path: str, /
    ) -> tuple[dict[str, Any], list[UsdAssetRef]]:
        self.expect_punct("(")
        meta: dict[str, Any] = {}
        refs: list[UsdAssetRef] = []
        while not self.match_punct(")"):
            if self.match_punct(";") or self.match_punct(","):
                continue
            if self.peek().kind == UsdTokKind.EOF:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE, "Unterminated metadata block '('."
                )
            self._parse_metadata_entry(owner_path, meta, refs)
        return meta, refs

    def _parse_metadata_entry(
        self, owner_path: str, meta: dict[str, Any], refs: list[UsdAssetRef], /
    ) -> None:
        tok = self.advance()
        if tok.kind == UsdTokKind.STRING:
            meta["doc"] = tok.value
            return
        if tok.kind != UsdTokKind.IDENT:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected metadata key at line {tok.line}, got {tok.value!r}.",
            )
        key = tok.value
        if key in _LIST_OP_PREFIXES:
            nxt = self.advance()
            if nxt.kind != UsdTokKind.IDENT:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Expected metadata key after {key!r} at line {nxt.line}.",
                )
            key = nxt.value
        if self.match_punct("="):
            val = self._parse_value(depth=1)
        elif self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "{":
            val = self._parse_dict(depth=1)
        else:
            val = True
        self._merge_metadata_value(owner_path, key, val, meta, refs)

    def _merge_metadata_value(
        self,
        owner_path: str,
        key: str,
        val: Any,
        meta: dict[str, Any],
        refs: list[UsdAssetRef],
        /,
    ) -> None:
        if key == "apiSchemas":
            existing = list(meta.get("apiSchemas", []))
            if isinstance(val, list):
                existing.extend(str(item) for item in val)
            elif isinstance(val, str):
                existing.append(val)
            meta["apiSchemas"] = existing
        else:
            meta[key] = val
        match key:
            case "subLayers":
                collect_asset_refs(val, "subLayers", owner_path, refs)
            case "references":
                collect_asset_refs(val, "references", owner_path, refs)
            case "payload":
                collect_asset_refs(val, "payload", owner_path, refs)
            case _:
                pass

    def _parse_prim(self, parent_path: str, depth: int, /) -> UsdPrimAst:
        self.count_prim(depth)
        spec_tok = self.advance()
        if spec_tok.kind != UsdTokKind.IDENT or spec_tok.value not in _PRIM_SPECIFIERS:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected prim specifier (def/over/class) at line {spec_tok.line}, "
                f"got {spec_tok.value!r}.",
            )
        type_name = ""
        if self.peek().kind == UsdTokKind.IDENT:
            type_name = self.advance().value
        name_tok = self.advance()
        if name_tok.kind != UsdTokKind.STRING or not name_tok.value:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected prim name string at line {name_tok.line}.",
            )
        prim_name = name_tok.value
        prim_path = f"{parent_path}/{prim_name}"
        meta: dict[str, Any] = {}
        refs: list[UsdAssetRef] = []
        if self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "(":
            meta, refs = self._parse_metadata_block(prim_path)
        api_schemas = list(meta.get("apiSchemas", []))
        prim = UsdPrimAst(
            specifier=spec_tok.value,
            type_name=type_name,
            name=prim_name,
            path=prim_path,
            api_schemas=api_schemas,
            metadata=meta,
            attributes={},
            relationships={},
            children=[],
            asset_refs=refs,
        )
        self.expect_punct("{")
        self._parse_prim_body(prim, depth)
        return prim

    def _parse_prim_body(self, prim: UsdPrimAst, depth: int, /) -> None:
        while not self.match_punct("}"):
            tok = self.peek()
            if tok.kind == UsdTokKind.EOF:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated prim block {prim.path!r}.",
                )
            if self.match_punct(";"):
                continue
            if tok.kind == UsdTokKind.IDENT and tok.value in _PRIM_SPECIFIERS:
                prim.children.append(self._parse_prim(prim.path, depth + 1))
            elif tok.kind == UsdTokKind.IDENT and tok.value == "variantSet":
                self._skip_variant_set(prim.path)
            elif tok.kind == UsdTokKind.IDENT and tok.value == "reorder":
                self._skip_reorder()
            else:
                self._parse_property(prim)
        for name in tuple(prim.attributes):
            if name.endswith(".timeSamples"):
                sample_entry = prim.attributes.pop(name)
                actual_name = name.removesuffix(".timeSamples")
                if (
                    actual_name not in prim.attributes
                    or prim.attributes[actual_name][1] is None
                ):
                    prim.attributes[actual_name] = sample_entry

    def _skip_variant_set(self, prim_path: str, /) -> None:
        self.advance()
        vname = self.advance()
        self.expect_punct("=")
        self._skip_balanced_braces()
        if self.on_loss is not None:
            self.on_loss(
                f"{prim_path}/variantSet/{vname.value}",
                "USD variantSet declarations are not evaluated by the static importer.",
                "unsupported",
                True,
                "variant-set",
            )

    def _skip_reorder(self, /) -> None:
        self.advance()
        self.advance()
        if self.match_punct("="):
            self._parse_value(depth=1)

    def _skip_balanced_braces(self, /) -> None:
        self.expect_punct("{")
        nest = 1
        while nest > 0:
            tok = self.advance()
            if tok.kind == UsdTokKind.EOF:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE, "Unterminated '{' block in USDA."
                )
            if tok.kind == UsdTokKind.PUNCT and tok.value == "{":
                nest += 1
                if nest > self.limits.max_depth:
                    self.fail(
                        AdapterStatus.MALFORMED_SOURCE,
                        f"USD variant nesting exceeds configured depth limit {self.limits.max_depth}.",
                    )
            elif tok.kind == UsdTokKind.PUNCT and tok.value == "}":
                nest -= 1

    def _parse_property(self, prim: UsdPrimAst, /) -> None:
        self.count_attribute()
        while (
            self.peek().kind == UsdTokKind.IDENT
            and self.peek().value in _PROPERTY_QUALIFIERS
        ):
            self.advance()
        head = self.advance()
        if head.kind != UsdTokKind.IDENT:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected property type or 'rel' at line {head.line}, "
                f"got {head.value!r}.",
            )
        if head.value == "rel":
            self._parse_relationship(prim)
            return
        self._parse_attribute(prim, head.value)

    def _parse_relationship(self, prim: UsdPrimAst, /) -> None:
        name_tok = self.advance()
        if name_tok.kind != UsdTokKind.IDENT:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected relationship name at line {name_tok.line}.",
            )
        targets: list[str] = []
        if name_tok.value in prim.relationships or name_tok.value in prim.attributes:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Duplicate USD property {prim.path}.{name_tok.value}.",
            )
        if self.match_punct("="):
            val = self._parse_value(depth=1)
            targets = extract_path_targets(val)
        if self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "(":
            _, extra_refs = self._parse_metadata_block(f"{prim.path}.{name_tok.value}")
            prim.asset_refs.extend(extra_refs)
        prim.relationships[name_tok.value] = targets

    def _parse_attribute(self, prim: UsdPrimAst, type_name: str, /) -> None:
        if self.match_punct("["):
            self.expect_punct("]")
            type_name = f"{type_name}[]"
        name_tok = self.advance()
        if name_tok.kind != UsdTokKind.IDENT:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Expected attribute name at line {name_tok.line}, "
                f"got {name_tok.value!r}.",
            )
        attr_name = name_tok.value
        is_time_samples = False
        if self.match_punct("."):
            suffix_tok = self.advance()
            if suffix_tok.value == "timeSamples":
                is_time_samples = True
            else:
                attr_name = f"{attr_name}.{suffix_tok.value}"
        val: Any = None
        if self.match_punct("="):
            if is_time_samples:
                val = self._parse_time_samples(prim.path, attr_name)
            else:
                val = self._parse_value(depth=1)
        if self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "(":
            _, extra_refs = self._parse_metadata_block(f"{prim.path}.{attr_name}")
            prim.asset_refs.extend(extra_refs)
        if is_time_samples:
            attr_name = f"{attr_name}.timeSamples"
        if attr_name in prim.attributes or attr_name in prim.relationships:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Duplicate USD property {prim.path}.{attr_name}.",
            )
        prim.attributes[attr_name] = (type_name, val)

    def _parse_time_samples(self, prim_path: str, attr_name: str, /) -> Any:
        self.expect_punct("{")
        samples: dict[float, Any] = {}
        while not self.match_punct("}"):
            if self.match_punct(","):
                continue
            if self.peek().kind == UsdTokKind.EOF:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Unterminated timeSamples block on {prim_path}.{attr_name}.",
                )
            time_val = self._parse_value(depth=1)
            if isinstance(time_val, bool) or not isinstance(time_val, (int, float)):
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Invalid non-numeric timeSamples key {time_val!r} on "
                    f"{prim_path}.{attr_name}.",
                )
            t_float = float(time_val)
            if not math.isfinite(t_float):
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Non-finite timeSamples key {time_val!r} on "
                    f"{prim_path}.{attr_name}.",
                )
            self.expect_punct(":")
            sample_val = self._parse_value(depth=1)
            if t_float in samples:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Duplicate USD time sample {t_float} on {prim_path}.{attr_name}.",
                )
            samples[t_float] = sample_val
        if samples and self.on_loss is not None:
            self.on_loss(
                f"{prim_path}.{attr_name}.timeSamples",
                "USD time samples were reduced to a static value.",
                "transformed",
                True,
                "time-samples",
            )
        return samples[min(samples)] if samples else None

    def _parse_value(self, *, depth: int) -> Any:
        if depth > self.limits.max_depth:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD value nesting exceeds configured depth limit "
                f"{self.limits.max_depth}.",
            )
        tok = self.peek()
        if tok.kind == UsdTokKind.NUMBER:
            return parse_number_literal(self.advance().value)
        if tok.kind == UsdTokKind.STRING:
            return self.advance().value
        if tok.kind == UsdTokKind.ASSET:
            return UsdAssetLiteral(self.advance().value)
        if tok.kind == UsdTokKind.PATH:
            return UsdPathLiteral(self.advance().value)
        if tok.kind == UsdTokKind.IDENT:
            return self._parse_ident_value()
        if tok.kind == UsdTokKind.PUNCT:
            return self._parse_punct_value(depth=depth)
        self.fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unexpected token {tok.value!r} while parsing value at line {tok.line}.",
        )

    def _parse_ident_value(self, /) -> Any:
        val = self.advance().value
        if val == "true":
            return True
        if val == "false":
            return False
        if val == "None":
            return None
        if val == "inf":
            return math.inf
        if val == "nan":
            return math.nan
        return val

    def _parse_punct_value(self, *, depth: int) -> Any:
        tok = self.peek()
        if tok.value == "(":
            return self._parse_tuple(depth=depth)
        if tok.value == "[":
            return self._parse_list(depth=depth)
        if tok.value == "{":
            return self._parse_dict(depth=depth)
        if tok.value in "+-":
            sign = -1.0 if self.advance().value == "-" else 1.0
            nxt = self.advance()
            if nxt.kind == UsdTokKind.IDENT and nxt.value == "inf":
                return sign * math.inf
            if nxt.kind == UsdTokKind.NUMBER:
                return sign * float(nxt.value)
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"Unexpected token {nxt.value!r} after unary sign at line {nxt.line}.",
            )
        self.fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Unexpected punctuation {tok.value!r} in value at line {tok.line}.",
        )

    def _parse_tuple(self, *, depth: int) -> tuple[Any, ...]:
        self.expect_punct("(")
        items: list[Any] = []
        while not self.match_punct(")"):
            if self.peek().kind == UsdTokKind.EOF:
                self.fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated tuple '('.")
            items.append(self._parse_value(depth=depth + 1))
            self.match_punct(",")
        return tuple(items)

    def _parse_list(self, *, depth: int) -> list[Any]:
        self.expect_punct("[")
        items: list[Any] = []
        while not self.match_punct("]"):
            if self.peek().kind == UsdTokKind.EOF:
                self.fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated array '['.")
            items.append(self._parse_value(depth=depth + 1))
            self.match_punct(",")
        return items

    def _parse_dict_key(self, first: UsdToken, /) -> str:
        if first.kind == UsdTokKind.IDENT and self.match_punct("["):
            self.expect_punct("]")
            key_tok = self.advance()
            if key_tok.kind not in (UsdTokKind.IDENT, UsdTokKind.STRING):
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Expected dictionary key after '{first.value}[]' at line "
                    f"{key_tok.line}.",
                )
            return key_tok.value
        if first.kind == UsdTokKind.IDENT and self.peek().kind in (
            UsdTokKind.IDENT,
            UsdTokKind.STRING,
        ):
            return self.advance().value
        if first.kind in (UsdTokKind.IDENT, UsdTokKind.STRING):
            return first.value
        self.fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Expected dictionary key at line {first.line}, got {first.value!r}.",
        )

    def _parse_dict(self, *, depth: int) -> dict[str, Any]:
        if depth > self.limits.max_depth:
            self.fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD dictionary nesting exceeds configured depth limit {self.limits.max_depth}.",
            )
        self.expect_punct("{")
        out: dict[str, Any] = {}
        while not self.match_punct("}"):
            if self.match_punct(",") or self.match_punct(";"):
                continue
            if self.peek().kind == UsdTokKind.EOF:
                self.fail(AdapterStatus.MALFORMED_SOURCE, "Unterminated dictionary '{'.")
            key = self._parse_dict_key(self.advance())
            if key in out:
                self.fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"Duplicate USD dictionary key {key!r}.",
                )
            if self.match_punct("=") or self.match_punct(":"):
                out[key] = self._parse_value(depth=depth + 1)
            elif self.peek().kind == UsdTokKind.PUNCT and self.peek().value == "{":
                out[key] = self._parse_dict(depth=depth + 1)
            else:
                out[key] = None
        return out


def parse_usda_text(
    text: str,
    limits: ResourceLimits,
    /,
    *,
    on_loss: UsdLossCallback | None = None,
    fail: UsdErrorCallback = _default_fail,
) -> UsdStageAst:
    """Tokenize and parse ASCII ``.usda`` text under explicit resource limits."""
    tokens = tokenize_usda(text, fail=fail)
    parser = UsdaParser(tokens=tokens, limits=limits, on_loss=on_loss, fail=fail)
    return parser.parse_stage()


# ---------------------------------------------------------------------------
# Shared AST layer composition utilities.
# ---------------------------------------------------------------------------


def all_stage_asset_refs(stage: UsdStageAst, /) -> list[UsdAssetRef]:
    refs = list(stage.asset_refs)
    stack = list(stage.root_prims)
    while stack:
        prim = stack.pop()
        refs.extend(prim.asset_refs)
        stack.extend(prim.children)
    return refs


def rebase_prim_path(target: str, old_prefix: str, new_prefix: str, /) -> str:
    if not old_prefix or old_prefix == new_prefix:
        return target
    if target == old_prefix:
        return new_prefix
    if target.startswith(f"{old_prefix}/"):
        return f"{new_prefix}{target[len(old_prefix) :]}"
    return target


def clone_prim_ast(
    prim: UsdPrimAst,
    /,
    *,
    old_prefix: str = "",
    new_prefix: str = "",
) -> UsdPrimAst:
    rebased_path = rebase_prim_path(prim.path, old_prefix, new_prefix)
    rebased_rels = {
        k: [rebase_prim_path(t, old_prefix, new_prefix) for t in targets]
        for k, targets in prim.relationships.items()
    }
    cloned_children = [
        clone_prim_ast(child, old_prefix=old_prefix, new_prefix=new_prefix)
        for child in prim.children
    ]
    return UsdPrimAst(
        specifier=prim.specifier,
        type_name=prim.type_name,
        name=prim.name,
        path=rebased_path,
        api_schemas=list(prim.api_schemas),
        metadata=dict(prim.metadata),
        attributes=dict(prim.attributes),
        relationships=rebased_rels,
        children=cloned_children,
        asset_refs=[],
    )


def merge_prim_into(existing: UsdPrimAst, src: UsdPrimAst, /) -> None:
    if not existing.type_name and src.type_name:
        existing.type_name = src.type_name
    for schema in src.api_schemas:
        if schema not in existing.api_schemas:
            existing.api_schemas.append(schema)
    for k, v in src.attributes.items():
        existing.attributes.setdefault(k, v)
    for k, v in src.relationships.items():
        existing.relationships.setdefault(k, v)
    merge_prim_lists(existing.children, src.children)


def merge_prim_lists(target: list[UsdPrimAst], incoming: Sequence[UsdPrimAst], /) -> None:
    by_name = {prim.name: prim for prim in target}
    for src in incoming:
        existing = by_name.get(src.name)
        if existing is None:
            target.append(src)
            by_name[src.name] = src
        else:
            merge_prim_into(existing, src)


def find_prim_by_path(
    prims: Sequence[UsdPrimAst], target_path: str, /
) -> UsdPrimAst | None:
    parts = [part for part in PurePosixPath(target_path).parts if part != "/"]
    if not parts:
        return None
    current_list: Sequence[UsdPrimAst] = prims
    found: UsdPrimAst | None = None
    for part in parts:
        found = next((p for p in current_list if p.name == part), None)
        if found is None:
            return None
        current_list = found.children
    return found


def ensure_prim_ast(
    roots: list[UsdPrimAst],
    target_path: str,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> UsdPrimAst:
    parts = [part for part in PurePosixPath(target_path).parts if part != "/"]
    if not parts:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Invalid USD prim target path {target_path!r}.",
        )
    current_list = roots
    cur_path = ""
    node: UsdPrimAst | None = None
    for part in parts:
        cur_path = f"{cur_path}/{part}"
        node = next((p for p in current_list if p.name == part), None)
        if node is None:
            node = UsdPrimAst(
                specifier="over",
                type_name="",
                name=part,
                path=cur_path,
                api_schemas=[],
                metadata={},
                attributes={},
                relationships={},
                children=[],
                asset_refs=[],
            )
            current_list.append(node)
        current_list = node.children
    if node is None:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"Invalid USD prim target path {target_path!r}.",
        )
    return node


def select_referenced_root_prim(sub_stage: UsdStageAst, /) -> UsdPrimAst | None:
    default_name = sub_stage.metadata.get("defaultPrim")
    if isinstance(default_name, str) and default_name:
        for prim in sub_stage.root_prims:
            if prim.name == default_name:
                return prim
    if len(sub_stage.root_prims) == 1:
        return sub_stage.root_prims[0]
    return None


def compose_external_stage(
    stage: UsdStageAst,
    sub_stage: UsdStageAst,
    ref: UsdAssetRef,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> None:
    if ref.kind == "subLayers" or ref.prim_path == "/" or "." in ref.prim_path:
        cloned_roots = [clone_prim_ast(prim) for prim in sub_stage.root_prims]
        merge_prim_lists(stage.root_prims, cloned_roots)
        return
    host_prim = find_prim_by_path(stage.root_prims, ref.prim_path)
    if host_prim is None:
        host_prim = ensure_prim_ast(stage.root_prims, ref.prim_path, fail=fail)
    selected = select_referenced_root_prim(sub_stage)
    if selected is not None:
        cloned = clone_prim_ast(
            selected, old_prefix=selected.path, new_prefix=host_prim.path
        )
        merge_prim_into(host_prim, cloned)
        return
    rebased_children = [
        clone_prim_ast(
            prim, old_prefix=prim.path, new_prefix=f"{host_prim.path}/{prim.name}"
        )
        for prim in sub_stage.root_prims
    ]
    merge_prim_lists(host_prim.children, rebased_children)


def compute_max_prim_depth(prims: Sequence[UsdPrimAst], /) -> int:
    max_depth = 0
    stack: list[tuple[UsdPrimAst, int]] = [(prim, 1) for prim in prims]
    while stack:
        prim, depth = stack.pop()
        if depth > max_depth:
            max_depth = depth
        for child in prim.children:
            stack.append((child, depth + 1))
    return max_depth


# ---------------------------------------------------------------------------
# Tier 2: Shared optional pxr.Usd binary read/write helpers.
# ---------------------------------------------------------------------------


@runtime_checkable
class PxrQuaternion(Protocol):
    def GetReal(self) -> float: ...
    def GetImaginary(self) -> Sequence[float]: ...


@runtime_checkable
class _PxrIndexedValue(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, index: int, /) -> Any: ...


def iter_pxr_prim_specs(container: Any, /) -> Iterable[Any]:
    if isinstance(container, Mapping):
        return container.values()
    if isinstance(container, Iterable):
        return container
    return ()


def collect_pxr_list_op_refs(
    list_op: Any,
    kind: Literal["references", "payload"],
    prim_path: str,
    out: list[UsdAssetRef],
    /,
) -> None:
    if list_op is None:
        return
    for bucket in (
        list_op.explicitItems,
        list_op.prependedItems,
        list_op.appendedItems,
        list_op.addedItems,
    ):
        for item in bucket:
            asset_path = str(item.assetPath)
            if asset_path:
                out.append(UsdAssetRef(kind, asset_path, prim_path))


def strip_pxr_list_op_externals(list_op: Any, /) -> None:
    if list_op is None:
        return
    explicit = list(list_op.explicitItems)
    prepended = list(list_op.prependedItems)
    appended = list(list_op.appendedItems)
    added = list(list_op.addedItems)
    has_ext = any(
        str(item.assetPath)
        for bucket in (explicit, prepended, appended, added)
        for item in bucket
    )
    if not has_ext:
        return
    list_op.ClearEdits()
    kept_explicit = [item for item in explicit if not str(item.assetPath)]
    kept_prepended = [item for item in prepended if not str(item.assetPath)]
    kept_appended = [item for item in appended if not str(item.assetPath)]
    kept_added = [item for item in added if not str(item.assetPath)]
    if kept_explicit:
        list_op.explicitItems = kept_explicit
    if kept_prepended:
        list_op.prependedItems = kept_prepended
    if kept_appended:
        list_op.appendedItems = kept_appended
    if kept_added:
        list_op.addedItems = kept_added


def scan_pxr_external_arcs(
    layer: Any,
    limits: ResourceLimits | None = None,
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> list[UsdAssetRef]:
    """Scan a ``pxr.Sdf.Layer`` for external subLayers, references, and payloads."""
    refs: list[UsdAssetRef] = [
        UsdAssetRef("subLayers", str(path), "/")
        for path in layer.subLayerPaths
        if str(path)
    ]
    stack: list[tuple[Any, int]] = [
        (spec, 1) for spec in iter_pxr_prim_specs(layer.rootPrims)
    ]
    visited_specs = 0
    while stack:
        spec, depth = stack.pop()
        visited_specs += 1
        if limits is not None:
            if depth > limits.max_depth:
                fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"USD prim depth exceeds limit {limits.max_depth}.",
                )
            if visited_specs > limits.max_nodes:
                fail(
                    AdapterStatus.MALFORMED_SOURCE,
                    f"USD prim count exceeds limit {limits.max_nodes}.",
                )
        prim_path = str(spec.path)
        if spec.variantSets or spec.HasInfo("clips"):
            fail(
                AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC,
                f"Binary USD variants and value clips are outside the admitted composition profile ({prim_path!r}).",
            )
        collect_pxr_list_op_refs(spec.referenceList, "references", prim_path, refs)
        collect_pxr_list_op_refs(spec.payloadList, "payload", prim_path, refs)
        for child in iter_pxr_prim_specs(spec.nameChildren):
            stack.append((child, depth + 1))
    return refs


def strip_pxr_external_arcs(layer: Any, /) -> None:
    """Remove all external subLayer, reference, and payload arcs from an in-memory layer."""
    if layer.subLayerPaths:
        layer.subLayerPaths.clear()
    stack: list[Any] = list(iter_pxr_prim_specs(layer.rootPrims))
    while stack:
        spec = stack.pop()
        strip_pxr_list_op_externals(spec.referenceList)
        strip_pxr_list_op_externals(spec.payloadList)
        stack.extend(iter_pxr_prim_specs(spec.nameChildren))


def pxr_convert_value(value: Any, sdf_mod: Any, /) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, PxrQuaternion):
        imag = value.GetImaginary()
        return (float(value.GetReal()), float(imag[0]), float(imag[1]), float(imag[2]))
    if isinstance(value, sdf_mod.AssetPath):
        return UsdAssetLiteral(str(value.path))
    if isinstance(value, Sequence):
        return [pxr_convert_value(item, sdf_mod) for item in value]
    if isinstance(value, Iterable):
        return tuple(pxr_convert_value(item, sdf_mod) for item in value)
    if isinstance(value, _PxrIndexedValue):
        return tuple(
            pxr_convert_value(value[index], sdf_mod) for index in range(len(value))
        )
    return str(value)


def extract_pxr_prim(
    prim: Any,
    depth: int,
    limits: ResourceLimits,
    counters: list[int],
    usd_mod: Any,
    sdf_mod: Any,
    prim_refs_by_path: dict[str, list[UsdAssetRef]],
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> UsdPrimAst:
    counters[0] = max(counters[0], depth)
    counters[1] += 1
    if depth > limits.max_depth:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"USD prim depth exceeds limit {limits.max_depth}.",
        )
    if counters[1] > limits.max_nodes:
        fail(
            AdapterStatus.MALFORMED_SOURCE,
            f"USD prim count exceeds limit {limits.max_nodes}.",
        )
    prim_path = str(prim.GetPath())
    api_schemas = [str(s) for s in prim.GetAppliedSchemas()]
    attrs: dict[str, tuple[str, Any]] = {}
    rels: dict[str, list[str]] = {}
    for prop in prim.GetProperties():
        counters[2] += 1
        if counters[2] > limits.max_attributes:
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                f"USD attribute count exceeds limit {limits.max_attributes}.",
            )
        pname = str(prop.GetName())
        if isinstance(prop, usd_mod.Relationship):
            rels[pname] = [str(t) for t in prop.GetTargets()]
        elif isinstance(prop, usd_mod.Attribute) and prop.HasAuthoredValueOpinion():
            attrs[pname] = (
                str(prop.GetTypeName()),
                pxr_convert_value(prop.Get(), sdf_mod),
            )
    children = [
        extract_pxr_prim(
            child,
            depth + 1,
            limits,
            counters,
            usd_mod,
            sdf_mod,
            prim_refs_by_path,
            fail=fail,
        )
        for child in prim.GetChildren()
    ]
    return UsdPrimAst(
        specifier="def",
        type_name=str(prim.GetTypeName()),
        name=str(prim.GetName()),
        path=prim_path,
        api_schemas=api_schemas,
        metadata={},
        attributes=attrs,
        relationships=rels,
        children=children,
        asset_refs=prim_refs_by_path.pop(prim_path, []),
    )


def parse_pxr_binary_stage(
    data: bytes,
    format_kind: UsdFormatKind,
    limits: ResourceLimits,
    validate_ref: Callable[[UsdAssetRef], Any],
    load_pxr: Callable[[str], tuple[Any, Any]],
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> UsdStageAst:
    """Parse binary ``.usdc``/``.usd`` bytes via ``pxr`` with external arcs stripped."""
    usd_mod, sdf_mod = load_pxr("usd-binary-read")
    suffix = ".usdc" if format_kind == "usdc" else ".usd"
    with tempfile.TemporaryDirectory(prefix="phydrax-usd-") as tmpdir:
        staged = Path(tmpdir) / f"stage{suffix}"
        staged.write_bytes(data)
        layer = sdf_mod.Layer.FindOrOpen(str(staged))
        if layer is None:
            fail(AdapterStatus.MALFORMED_SOURCE, "pxr failed to open binary USD layer.")
        all_refs = scan_pxr_external_arcs(layer, limits, fail=fail)
        for ref in all_refs:
            validate_ref(ref)
        strip_pxr_external_arcs(layer)
        stage_refs: list[UsdAssetRef] = []
        prim_refs_by_path: dict[str, list[UsdAssetRef]] = {}
        for ref in all_refs:
            if ref.kind == "subLayers" or ref.prim_path == "/":
                stage_refs.append(ref)
            else:
                prim_refs_by_path.setdefault(ref.prim_path, []).append(ref)
        stage = usd_mod.Stage.Open(layer, usd_mod.Stage.LoadNone)
        try:
            meta: dict[str, Any] = {}
            if stage.HasDefaultPrim():
                meta["defaultPrim"] = str(stage.GetDefaultPrim().GetName())
            for key in ("metersPerUnit", "upAxis", "customLayerData"):
                if stage.HasAuthoredMetadata(key):
                    meta[key] = stage.GetMetadata(key)
            counters = [0, 0, 0]
            roots = [
                extract_pxr_prim(
                    child,
                    1,
                    limits,
                    counters,
                    usd_mod,
                    sdf_mod,
                    prim_refs_by_path,
                    fail=fail,
                )
                for child in stage.GetPseudoRoot().GetChildren()
            ]
        finally:
            del stage
            del layer
    for leftover in prim_refs_by_path.values():
        stage_refs.extend(leftover)
    return UsdStageAst(
        metadata=meta,
        root_prims=roots,
        asset_refs=stage_refs,
        max_depth=counters[0],
        prim_count=counters[1],
        attribute_count=counters[2],
    )


def export_pxr_binary_stage(
    usda_text: str,
    format_kind: UsdFormatKind,
    load_pxr: Callable[[str], tuple[Any, Any]],
    /,
    *,
    fail: UsdErrorCallback = _default_fail,
) -> bytes:
    """Convert canonical ``.usda`` text to binary ``.usdc``/``.usd`` bytes via ``pxr``."""
    _, sdf_mod = load_pxr("usd-binary-write")
    suffix = ".usdc" if format_kind == "usdc" else ".usd"
    with tempfile.TemporaryDirectory(prefix="phydrax-usd-out-") as tmpdir:
        src = Path(tmpdir) / "canonical.usda"
        dst = Path(tmpdir) / f"output{suffix}"
        src.write_text(usda_text, encoding="utf-8")
        layer = sdf_mod.Layer.FindOrOpen(str(src))
        if layer is None:
            fail(
                AdapterStatus.MALFORMED_SOURCE,
                "pxr failed to open canonical USDA stage.",
            )
        try:
            layer.Export(str(dst), args={"format": "usdc"})
            return dst.read_bytes()
        finally:
            del layer


# ---------------------------------------------------------------------------
# Shared deterministic .usda formatting & scene-tree emitter helpers.
# ---------------------------------------------------------------------------


def fmt_usda_float(value: float, /) -> str:
    if math.isinf(value) and value < 0.0:
        return "-inf"
    if math.isinf(value) and value > 0.0:
        return "inf"
    clean = 0.0 if value == 0.0 else float(value)
    return repr(clean)


def fmt_usda_tuple(values: Sequence[float], /) -> str:
    return "(" + ", ".join(fmt_usda_float(v) for v in values) + ")"


def fmt_usda_int_list(values: Sequence[int], /) -> str:
    return "[" + ", ".join(str(int(v)) for v in values) + "]"


def fmt_usda_vec_list(rows: Sequence[Sequence[float]], /) -> str:
    return "[" + ", ".join(fmt_usda_tuple(row) for row in rows) + "]"


def fmt_usda_tet_list(rows: Sequence[tuple[int, int, int, int]], /) -> str:
    return "[" + ", ".join(f"({a}, {b}, {c}, {d})" for a, b, c, d in rows) + "]"


_USDA_STRING_ESCAPES = str.maketrans(
    {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\r": "\\r", "\t": "\\t"}
)


def fmt_usda_string(value: str, /) -> str:
    return '"' + value.translate(_USDA_STRING_ESCAPES) + '"'


def fmt_usda_str_list(values: Sequence[str], /) -> str:
    return "[" + ", ".join(fmt_usda_string(v) for v in values) + "]"


@dataclass(slots=True)
class UsdEmitNode:
    name: str
    path: str
    type_name: str
    api_schemas: list[str]
    lines: list[str]
    children: dict[str, UsdEmitNode]
    metadata_lines: list[str] = field(default_factory=list)


def ensure_emit_node(
    roots: dict[str, UsdEmitNode],
    prim_path: str,
    default_type: str = "Xform",
    /,
) -> UsdEmitNode:
    parts = [p for p in PurePosixPath(prim_path).parts if p != "/"]
    if not parts:
        raise ValueError(f"Invalid USD prim path {prim_path!r}.")
    top = parts[0]
    top_type = default_type if len(parts) == 1 else "Xform"
    if top not in roots:
        roots[top] = UsdEmitNode(top, f"/{top}", top_type, [], [], {})
    node = roots[top]
    cur_path = f"/{top}"
    last_idx = len(parts) - 1
    for idx in range(1, len(parts)):
        part = parts[idx]
        cur_path = f"{cur_path}/{part}"
        node_type = default_type if idx == last_idx else "Xform"
        if part not in node.children:
            node.children[part] = UsdEmitNode(part, cur_path, node_type, [], [], {})
        node = node.children[part]
    return node


def add_emit_schema(node: UsdEmitNode, schema: str, /) -> None:
    if schema not in node.api_schemas:
        node.api_schemas.append(schema)


def render_emit_node(node: UsdEmitNode, indent: int, out: list[str], /) -> None:
    pad = "    " * indent
    header = (
        f'{pad}def {node.type_name} "{node.name}"'
        if node.type_name
        else f'{pad}def "{node.name}"'
    )
    meta_entries: list[str] = []
    if node.api_schemas:
        schemas = sorted(node.api_schemas)
        meta_entries.append(f"prepend apiSchemas = {fmt_usda_str_list(schemas)}")
    meta_entries.extend(node.metadata_lines)
    if meta_entries:
        out.append(f"{header} (")
        for entry in meta_entries:
            out.append(f"{pad}    {entry}")
        out.append(f"{pad})")
    else:
        out.append(header)
    out.append(f"{pad}{{")
    for line in node.lines:
        out.append(f"{pad}    {line}")
    for child_name in sorted(node.children):
        render_emit_node(node.children[child_name], indent + 1, out)
    out.append(f"{pad}}}")


def render_usda_stage(
    roots: Mapping[str, UsdEmitNode],
    /,
    *,
    default_prim: str,
    meters_per_unit: float,
    up_axis: str,
    extra_stage_metadata: Sequence[str] = (),
) -> str:
    """Render a deterministic canonical ``#usda 1.0`` document."""
    lines = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{default_prim}"',
        f"    metersPerUnit = {fmt_usda_float(meters_per_unit)}",
        f'    upAxis = "{up_axis}"',
        *(f"    {entry}" for entry in extra_stage_metadata),
        ")",
        "",
    ]
    for top_name in sorted(roots):
        render_emit_node(roots[top_name], 0, lines)
    return "\n".join(lines) + "\n"


__all__ = [
    "USD_PXR_BACKEND_CAPABILITIES",
    "USD_USDC_MAGIC",
    "PxrQuaternion",
    "UsdAssetLiteral",
    "UsdAssetRef",
    "UsdAssetRefKind",
    "UsdEmitNode",
    "UsdErrorCallback",
    "UsdFormatKind",
    "UsdLossCallback",
    "UsdPathLiteral",
    "UsdPrimAst",
    "UsdStageAst",
    "UsdTokKind",
    "UsdToken",
    "UsdaParser",
    "add_emit_schema",
    "all_stage_asset_refs",
    "clone_prim_ast",
    "collect_asset_refs",
    "collect_pxr_list_op_refs",
    "compose_external_stage",
    "compute_max_prim_depth",
    "detect_usd_format_kind",
    "ensure_emit_node",
    "ensure_prim_ast",
    "export_pxr_binary_stage",
    "extract_path_targets",
    "extract_pxr_prim",
    "find_prim_by_path",
    "fmt_usda_float",
    "fmt_usda_int_list",
    "fmt_usda_str_list",
    "fmt_usda_string",
    "fmt_usda_tet_list",
    "fmt_usda_tuple",
    "fmt_usda_vec_list",
    "iter_pxr_prim_specs",
    "merge_prim_into",
    "merge_prim_lists",
    "parse_number_literal",
    "parse_pxr_binary_stage",
    "parse_usda_text",
    "pxr_convert_value",
    "rebase_prim_path",
    "relative_target_for_root",
    "render_emit_node",
    "render_usda_stage",
    "require_pxr_modules",
    "scan_pxr_external_arcs",
    "select_referenced_root_prim",
    "strip_pxr_external_arcs",
    "strip_pxr_list_op_externals",
    "tokenize_usda",
    "usd_pxr_availability",
]
