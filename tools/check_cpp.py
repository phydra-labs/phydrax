#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Pinned C/C++/CUDA formatting and linting gate for first-party Phydrax sources.

Mirrors ``tools/check_typing.py`` for the native codebase:

* ``format`` runs the pinned ``clang-format`` (in place, or read-only with ``--check``).
* ``lint`` runs the pinned ``clang-tidy`` against CMake ``compile_commands.json`` and
  standalone host translation units.
* ``check`` enforces formatting, named ``NOLINT(<rule>)`` comments, and ``clang-tidy``
  with zero diagnostics.
* ``report`` summarizes current format drift, suppression violations, and ``clang-tidy``
  diagnostics without failing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import assert_never, get_args, Literal


ROOT = Path(__file__).resolve().parents[1]
FIRST_PARTY_ROOTS = (
    "native/meshcore/include",
    "native/meshcore/src",
    "native/meshcore/tests",
    "native/compute/include",
    "native/compute/src",
    "native/compute/tests",
    "native/libcint_ffi/include",
    "native/libcint_ffi/src",
    "native/libcint_ffi/tests",
    "native/cuda/include",
    "native/cuda/src",
    "tools/metal_ioreport_probe.cpp",
    "tests/_support/collective_lease_native.cpp",
    "tests/interchange/data",
)
CPP_EXTENSIONS = frozenset(
    {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh"}
)
EXCLUDED_PREFIXES = ("packaging/rocm/licenses/",)
DEFAULT_MESHCORE_BUILD_DIR = Path("build/cpp-qa/meshcore")
DEFAULT_COMPUTE_BUILD_DIR = Path("build/cpp-qa/compute")
DEFAULT_LIBCINT_BUILD_DIR = Path("build/cpp-qa/libcint_ffi")

type LintTarget = Literal["all", "meshcore", "compute", "libcint", "standalone"]
type ToolName = Literal["clang-format", "clang-tidy"]

_TOOL_MODULES: Mapping[ToolName, str] = {
    "clang-format": "clang_format",
    "clang-tidy": "clang_tidy",
}
_VERSION_PATTERNS: Mapping[ToolName, re.Pattern[str]] = {
    "clang-format": re.compile(r"\bclang-format version ([0-9]+(?:\.[0-9]+)*)"),
    "clang-tidy": re.compile(r"\bLLVM version ([0-9]+(?:\.[0-9]+)*)"),
}
_DIAG_PATTERN = re.compile(r"^(.+?):(\d+):(\d+): (warning|error): (.+?) \[([^\]]+)\]$")
_FORMAT_FILE_PATTERN = re.compile(r"^(.+?):\d+:\d+: error: ")
_NOLINT_PATTERN = re.compile(r"\b(NOLINT(?:NEXTLINE|BEGIN)?)\b(\s*\(([^)]*)\))?")


@dataclass(frozen=True, order=True, slots=True)
class CppDiagnostic:
    """Canonical identity of one C/C++ static-analysis diagnostic."""

    file: str
    line: int
    column: int
    rule: str
    message: str

    def describe(self) -> str:
        return f"{self.file}:{self.line}:{self.column}: [{self.rule}] {self.message}"


def pinned_version(root: Path, tool: ToolName, /) -> str:
    """Return the exact version of ``tool`` pinned by the ``qa`` extra."""
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    for requirement in project["project"]["optional-dependencies"]["qa"]:
        name, separator, version = requirement.partition("==")
        if name.strip() == tool and separator:
            return version.strip()
    raise SystemExit(f"pyproject.toml must pin {tool} exactly in the qa extra.")


def resolve_tool_executable(tool: ToolName, /) -> Path:
    """Locate the pinned native binary inside the active Python environment."""
    exe_suffix = str(sysconfig.get_config_var("EXE") or "")
    module_name = _TOOL_MODULES[tool]
    spec = importlib.util.find_spec(module_name)
    candidates: list[Path] = []
    if spec is not None and spec.origin is not None:
        bin_dir = Path(spec.origin).resolve().parent / "data" / "bin"
        candidates.append(bin_dir / f"{tool}{exe_suffix}")
        if exe_suffix:
            candidates.append(bin_dir / tool)
    scripts_dir = Path(sys.executable).resolve().parent
    candidates.append(scripts_dir / f"{tool}{exe_suffix}")
    if exe_suffix:
        candidates.append(scripts_dir / tool)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f"{tool} is not installed in the active Python environment ({sys.prefix}). "
        "Install the qa extra (`uv sync --extra qa`)."
    )


def verify_pinned(root: Path, tool: ToolName, /) -> Path:
    """Refuse to run any version of ``tool`` other than the exact ``qa`` pin."""
    executable = resolve_tool_executable(tool)
    result = subprocess.run(
        [str(executable), "--version"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"{tool} failed --version:\n{result.stdout}{result.stderr}")
    output = f"{result.stdout}\n{result.stderr}"
    match = _VERSION_PATTERNS[tool].search(output)
    found = match.group(1) if match is not None else ""
    pinned = pinned_version(root, tool)
    if found != pinned:
        raise SystemExit(f"{tool} {pinned} is pinned; found {result.stdout.strip()!r}.")
    return executable


def _is_first_party_cpp(rel_posix: str, /) -> bool:
    if any(rel_posix.startswith(prefix) for prefix in EXCLUDED_PREFIXES):
        return False
    if Path(rel_posix).suffix.lower() not in CPP_EXTENSIONS:
        return False
    return any(
        rel_posix == root or rel_posix.startswith(f"{root}/")
        for root in FIRST_PARTY_ROOTS
    )


def _git_files(root: Path, /) -> tuple[str, ...] | None:
    if not (root / ".git").exists():
        return None
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=root, capture_output=True, text=True, check=False
    )
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if tracked.returncode != 0 or untracked.returncode != 0:
        return None
    combined = {
        line
        for line in (*tracked.stdout.splitlines(), *untracked.stdout.splitlines())
        if line
    }
    return tuple(sorted(combined))


def _collect_cpp_under(resolved_root: Path, directory: Path, /) -> set[str]:
    found: set[str] = set()
    for child in directory.rglob("*"):
        if not child.is_file():
            continue
        rel = child.relative_to(resolved_root).as_posix()
        if _is_first_party_cpp(rel):
            found.add(rel)
    return found


def _selected_cpp_files(resolved_root: Path, paths: Sequence[Path], /) -> tuple[str, ...]:
    selected: set[str] = set()
    for raw in paths:
        candidate = (raw if raw.is_absolute() else resolved_root / raw).resolve()
        if candidate.is_file():
            rel = candidate.relative_to(resolved_root).as_posix()
            if Path(rel).suffix.lower() in CPP_EXTENSIONS:
                selected.add(rel)
        elif candidate.is_dir():
            selected.update(_collect_cpp_under(resolved_root, candidate))
        else:
            raise SystemExit(f"path does not exist: {raw}")
    return tuple(sorted(selected))


def first_party_cpp_files(root: Path, paths: Sequence[Path] = (), /) -> tuple[str, ...]:
    """Return sorted relative POSIX paths for first-party C/C++/CUDA files."""
    resolved_root = root.resolve()
    if paths:
        return _selected_cpp_files(resolved_root, paths)

    git_entries = _git_files(resolved_root)
    if git_entries is not None:
        return tuple(
            entry
            for entry in git_entries
            if _is_first_party_cpp(entry) and (resolved_root / entry).is_file()
        )

    discovered: set[str] = set()
    for entry in FIRST_PARTY_ROOTS:
        target = resolved_root / entry
        if target.is_file() and _is_first_party_cpp(entry):
            discovered.add(entry)
        elif target.is_dir():
            discovered.update(_collect_cpp_under(resolved_root, target))
    return tuple(sorted(discovered))


def _iter_comments(source: str, /) -> Iterable[tuple[int, str]]:
    """Yield ``(1-based line, comment_text)`` for C/C++ comments outside literals."""
    index = 0
    length = len(source)
    line = 1
    while index < length:
        char = source[index]
        if char == "\n":
            line += 1
            index += 1
        elif char == "/" and index + 1 < length and source[index + 1] == "/":
            end = source.find("\n", index + 2)
            if end == -1:
                end = length
            yield line, source[index:end]
            index = end
        elif char == "/" and index + 1 < length and source[index + 1] == "*":
            end = source.find("*/", index + 2)
            stop = length if end == -1 else end + 2
            comment = source[index:stop]
            yield line, comment
            line += comment.count("\n")
            index = stop
        elif char == "R" and index + 1 < length and source[index + 1] == '"':
            open_paren = source.find("(", index + 2)
            if open_paren != -1 and "\n" not in source[index + 2 : open_paren]:
                delimiter = source[index + 2 : open_paren]
                terminator = f'){delimiter}"'
                end = source.find(terminator, open_paren + 1)
                stop = length if end == -1 else end + len(terminator)
                line += source[index:stop].count("\n")
                index = stop
            else:
                index += 1
        elif char in ('"', "'"):
            quote = char
            index += 1
            while index < length:
                current = source[index]
                if current == "\\":
                    if index + 1 < length and source[index + 1] == "\n":
                        line += 1
                    index += 2
                elif current == quote:
                    index += 1
                    break
                else:
                    if current == "\n":
                        line += 1
                    index += 1
        else:
            index += 1


def nolint_errors(root: Path, files: Sequence[str], /) -> tuple[str, ...]:
    """Reject bare or wildcard ``NOLINT`` comments that omit an explicit check name."""
    errors: list[str] = []
    for rel in files:
        path = root / rel
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8", errors="replace")
        if "NOLINT" not in source:
            continue
        for comment_line, comment in _iter_comments(source):
            for offset, text in enumerate(comment.splitlines()):
                for match in _NOLINT_PATTERN.finditer(text):
                    directive = match.group(1)
                    body = match.group(3)
                    if body is None or not body.strip() or "*" in body:
                        line_number = comment_line + offset
                        errors.append(
                            f"unqualified NOLINT suppression: {rel}:{line_number}: "
                            f"{directive} must name explicit check(s)"
                        )
    return tuple(sorted(errors))


def _chunks(items: Sequence[str], size: int, /) -> list[tuple[str, ...]]:
    return [tuple(items[i : i + size]) for i in range(0, len(items), size)]


def format_files(
    root: Path,
    files: Sequence[str],
    /,
    *,
    check_only: bool,
    jobs: int,
) -> tuple[str, ...]:
    """Format ``files`` with pinned ``clang-format``, returning changed/unformatted paths."""
    if not files:
        return ()
    executable = verify_pinned(root, "clang-format")
    resolved_root = root.resolve()

    if not check_only:
        before = {rel: (resolved_root / rel).read_bytes() for rel in files}

        def apply_batch(batch: tuple[str, ...]) -> None:
            result = subprocess.run(
                [str(executable), "-style=file", "-i", *batch],
                cwd=resolved_root,
                capture_output=True,
                text=True,
                check=False,
            )
            if result.returncode != 0:
                raise SystemExit(
                    f"clang-format failed ({result.returncode}):\n{result.stderr}"
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            list(pool.map(apply_batch, _chunks(files, 24)))
        return tuple(
            rel for rel in files if (resolved_root / rel).read_bytes() != before[rel]
        )

    def check_batch(batch: tuple[str, ...]) -> list[str]:
        result = subprocess.run(
            [
                str(executable),
                "-style=file",
                "--dry-run",
                "--Werror",
                "--ferror-limit=0",
                *batch,
            ],
            cwd=resolved_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0:
            return []
        flagged: set[str] = set()
        for line in result.stderr.splitlines():
            match = _FORMAT_FILE_PATTERN.match(line)
            if match is not None:
                candidate = Path(match.group(1))
                absolute = (
                    candidate if candidate.is_absolute() else resolved_root / candidate
                )
                flagged.add(absolute.resolve().relative_to(resolved_root).as_posix())
        if not flagged:
            raise SystemExit(
                f"clang-format failed ({result.returncode}):\n{result.stderr}"
            )
        return sorted(flagged)

    unformatted: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for batch_flagged in pool.map(check_batch, _chunks(files, 16)):
            unformatted.update(batch_flagged)
    return tuple(sorted(unformatted))


def _macos_sdk_args() -> tuple[str, ...]:
    if sys.platform != "darwin":
        return ()
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        return ()
    result = subprocess.run(
        [xcrun, "--show-sdk-path"],
        capture_output=True,
        text=True,
        check=False,
    )
    sdk = result.stdout.strip()
    if result.returncode != 0 or not sdk:
        return ()
    return ("--extra-arg=-isysroot", f"--extra-arg={sdk}")


def _ensure_cmake_compile_commands(
    root: Path,
    source_rel: str,
    build_dir: Path,
    cmake_defines: Sequence[str],
    /,
    *,
    reconfigure: bool = False,
) -> Path:
    """Configure a CMake native component to produce ``compile_commands.json``."""
    resolved_root = root.resolve()
    source_dir = resolved_root / source_rel
    resolved_build = (
        build_dir if build_dir.is_absolute() else resolved_root / build_dir
    ).resolve()
    database = resolved_build / "compile_commands.json"
    cmake_dir = source_dir / "cmake"
    cmake_fragments = (
        tuple(sorted(cmake_dir.glob("*.cmake"))) if cmake_dir.is_dir() else ()
    )
    inputs = (
        source_dir / "CMakeLists.txt",
        source_dir / "pyproject.toml",
        *cmake_fragments,
    )
    stale = reconfigure or not database.is_file()
    if not stale:
        db_mtime = database.stat().st_mtime
        stale = any(item.stat().st_mtime > db_mtime for item in inputs if item.is_file())
    if not stale:
        return resolved_build

    cmake = shutil.which("cmake")
    if cmake is None:
        raise SystemExit(
            f"cmake is required to generate compile_commands.json for {source_rel}."
        )
    command = [
        cmake,
        "-S",
        str(source_dir),
        "-B",
        str(resolved_build),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        *cmake_defines,
    ]
    if (
        shutil.which("ninja") is not None
        and not (resolved_build / "CMakeCache.txt").is_file()
    ):
        command.extend(("-G", "Ninja"))
    result = subprocess.run(
        command, cwd=resolved_root, capture_output=True, text=True, check=False
    )
    if result.returncode != 0 or not database.is_file():
        raise SystemExit(
            f"cmake configure failed for {source_rel}:\n{result.stdout}{result.stderr}"
        )
    return resolved_build


def ensure_meshcore_compile_commands(
    root: Path, build_dir: Path, /, *, reconfigure: bool = False
) -> Path:
    """Configure ``native/meshcore`` to produce ``compile_commands.json`` when needed."""
    return _ensure_cmake_compile_commands(
        root,
        "native/meshcore",
        build_dir,
        ("-DPHX_MC_BUILD_TESTS=ON",),
        reconfigure=reconfigure,
    )


def ensure_compute_compile_commands(
    root: Path, build_dir: Path, /, *, reconfigure: bool = False
) -> Path:
    """Configure ``native/compute`` to produce ``compile_commands.json`` when needed."""
    return _ensure_cmake_compile_commands(
        root,
        "native/compute",
        build_dir,
        (
            "-DPHX_COMPUTE_BUILD_TESTS=ON",
            "-DPHX_COMPUTE_ENABLE_XLA_FFI=ON",
            f"-DPython_EXECUTABLE={sys.executable}",
        ),
        reconfigure=reconfigure,
    )


def ensure_libcint_compile_commands(
    root: Path, build_dir: Path, /, *, reconfigure: bool = False
) -> Path:
    """Configure ``native/libcint_ffi`` to produce ``compile_commands.json``."""
    return _ensure_cmake_compile_commands(
        root,
        "native/libcint_ffi",
        build_dir,
        (
            "-DPHX_LIBCINT_BUILD_TESTS=ON",
            "-DPHX_LIBCINT_ENABLE_XLA_FFI=ON",
            f"-DPython_EXECUTABLE={sys.executable}",
        ),
        reconfigure=reconfigure,
    )


def _parse_tidy_output(
    root: Path, output: str, /
) -> tuple[list[CppDiagnostic], list[str]]:
    resolved_root = root.resolve()
    diagnostics: list[CppDiagnostic] = []
    fatal: list[str] = []
    for line in output.splitlines():
        match = _DIAG_PATTERN.match(line)
        if match is None:
            continue
        raw_path, line_s, col_s, severity, message, raw_rule = match.groups()
        rule = raw_rule.removesuffix(",-warnings-as-errors")
        candidate = Path(raw_path)
        absolute = candidate if candidate.is_absolute() else resolved_root / candidate
        resolved = absolute.resolve()
        try:
            rel = resolved.relative_to(resolved_root).as_posix()
        except ValueError:
            rel = raw_path
        diagnostic = CppDiagnostic(
            file=rel,
            line=int(line_s),
            column=int(col_s),
            rule=rule,
            message=message.strip(),
        )
        if severity == "error" and rule == "clang-diagnostic-error":
            fatal.append(diagnostic.describe())
        diagnostics.append(diagnostic)
    return diagnostics, fatal


def _compile_database_files(
    root: Path, build_dir: Path, selected_files: set[str] | None, /
) -> tuple[str, ...]:
    resolved_root = root.resolve()
    database = json.loads((build_dir / "compile_commands.json").read_text("utf-8"))
    translation_units: set[str] = set()
    for entry in database:
        raw_file = Path(entry["file"])
        absolute = (
            raw_file if raw_file.is_absolute() else Path(entry["directory"]) / raw_file
        ).resolve()
        if not absolute.is_file():
            continue
        try:
            rel = absolute.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        if selected_files is not None and rel not in selected_files:
            continue
        translation_units.add(rel)
    return tuple(sorted(translation_units))


def _run_clang_tidy_database(
    root: Path,
    executable: Path,
    build_dir: Path,
    translation_units: Sequence[str],
    extra_args: Sequence[str],
    jobs: int,
    /,
) -> tuple[CppDiagnostic, ...]:
    if not translation_units:
        return ()
    resolved_root = root.resolve()

    def run_one(rel: str) -> tuple[list[CppDiagnostic], list[str], int, str]:
        command = [
            str(executable),
            "-p",
            str(build_dir),
            "--quiet",
            *extra_args,
            str(resolved_root / rel),
        ]
        result = subprocess.run(
            command, cwd=resolved_root, capture_output=True, text=True, check=False
        )
        parsed, fatal = _parse_tidy_output(resolved_root, result.stdout)
        return parsed, fatal, result.returncode, result.stderr

    found: set[CppDiagnostic] = set()
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for parsed, fatal, returncode, stderr in pool.map(run_one, translation_units):
            found.update(parsed)
            failures.extend(fatal)
            if returncode != 0 and not parsed:
                failures.append(f"clang-tidy exited {returncode}:\n{stderr.strip()}")
    if failures and not found:
        raise SystemExit("\n".join(sorted(set(failures))))
    return tuple(sorted(found))


def _standalone_units(
    root: Path, selected_files: set[str] | None, /
) -> list[tuple[str, tuple[str, ...]]]:
    resolved_root = root.resolve()
    units: list[tuple[str, tuple[str, ...]]] = []
    sdk_args = _macos_sdk_args()
    sdk_compile_flags: tuple[str, ...] = ()
    if len(sdk_args) == 2:
        sdk_compile_flags = ("-isysroot", sdk_args[1].removeprefix("--extra-arg="))

    if sys.platform == "darwin":
        probe = "tools/metal_ioreport_probe.cpp"
        if (resolved_root / probe).is_file() and (
            selected_files is None or probe in selected_files
        ):
            units.append((probe, ("-std=c++17", *sdk_compile_flags)))

    for fixture in (
        "tests/interchange/data/energy_accumulator.c",
        "tests/interchange/data/thermal_zone.c",
    ):
        if (resolved_root / fixture).is_file() and (
            selected_files is None or fixture in selected_files
        ):
            units.append((fixture, ("-std=c11", *sdk_compile_flags)))
    return units


def _run_clang_tidy_standalone(
    root: Path,
    executable: Path,
    units: Sequence[tuple[str, tuple[str, ...]]],
    jobs: int,
    /,
) -> tuple[CppDiagnostic, ...]:
    if not units:
        return ()
    resolved_root = root.resolve()

    def run_one(
        item: tuple[str, tuple[str, ...]],
    ) -> tuple[list[CppDiagnostic], int, str]:
        rel, flags = item
        command = [
            str(executable),
            "--quiet",
            str(resolved_root / rel),
            "--",
            *flags,
        ]
        result = subprocess.run(
            command, cwd=resolved_root, capture_output=True, text=True, check=False
        )
        parsed, _ = _parse_tidy_output(resolved_root, result.stdout)
        return parsed, result.returncode, result.stderr

    found: set[CppDiagnostic] = set()
    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for parsed, returncode, stderr in pool.map(run_one, units):
            found.update(parsed)
            if returncode != 0 and not parsed:
                failures.append(f"clang-tidy exited {returncode}:\n{stderr.strip()}")
    if failures and not found:
        raise SystemExit("\n".join(sorted(set(failures))))
    return tuple(sorted(found))


def lint_diagnostics(
    root: Path,
    /,
    *,
    target: LintTarget,
    build_dir: Path,
    compute_build_dir: Path = DEFAULT_COMPUTE_BUILD_DIR,
    libcint_build_dir: Path = DEFAULT_LIBCINT_BUILD_DIR,
    cuda_build_dir: Path | None,
    paths: Sequence[Path],
    jobs: int,
    reconfigure: bool,
) -> tuple[CppDiagnostic, ...]:
    """Run pinned ``clang-tidy`` over the selected native targets."""
    executable = verify_pinned(root, "clang-tidy")
    selected_files = set(first_party_cpp_files(root, paths)) if paths else None
    extra_args = _macos_sdk_args()
    found: set[CppDiagnostic] = set()

    match target:
        case "meshcore":
            run_meshcore, run_compute, run_libcint, run_standalone = (
                True,
                False,
                False,
                False,
            )
        case "compute":
            run_meshcore, run_compute, run_libcint, run_standalone = (
                False,
                True,
                False,
                False,
            )
        case "libcint":
            run_meshcore, run_compute, run_libcint, run_standalone = (
                False,
                False,
                True,
                False,
            )
        case "standalone":
            run_meshcore, run_compute, run_libcint, run_standalone = (
                False,
                False,
                False,
                True,
            )
        case "all":
            run_meshcore, run_compute, run_libcint, run_standalone = (
                True,
                True,
                True,
                True,
            )
        case _:
            assert_never(target)

    if run_meshcore:
        meshcore_selected = (
            None
            if selected_files is None
            else {path for path in selected_files if path.startswith("native/meshcore/")}
        )
        if meshcore_selected is None or meshcore_selected:
            resolved_build = ensure_meshcore_compile_commands(
                root, build_dir, reconfigure=reconfigure
            )
            units = _compile_database_files(root, resolved_build, meshcore_selected)
            found.update(
                _run_clang_tidy_database(
                    root, executable, resolved_build, units, extra_args, jobs
                )
            )

    if run_compute:
        compute_cmake = root / "native/compute/CMakeLists.txt"
        compute_selected = (
            None
            if selected_files is None
            else {path for path in selected_files if path.startswith("native/compute/")}
        )
        if not compute_cmake.is_file():
            if target == "compute" or compute_selected:
                raise SystemExit(
                    f"Target 'compute' requires {compute_cmake}, which does not exist."
                )
        elif compute_selected is None or compute_selected:
            resolved_compute = ensure_compute_compile_commands(
                root, compute_build_dir, reconfigure=reconfigure
            )
            units = _compile_database_files(root, resolved_compute, compute_selected)
            found.update(
                _run_clang_tidy_database(
                    root, executable, resolved_compute, units, extra_args, jobs
                )
            )

    if run_libcint:
        libcint_cmake = root / "native/libcint_ffi/CMakeLists.txt"
        libcint_selected = (
            None
            if selected_files is None
            else {
                path for path in selected_files if path.startswith("native/libcint_ffi/")
            }
        )
        if not libcint_cmake.is_file():
            if target == "libcint" or libcint_selected:
                raise SystemExit(
                    f"Target 'libcint' requires {libcint_cmake}, which does not exist."
                )
        elif libcint_selected is None or libcint_selected:
            resolved_libcint = ensure_libcint_compile_commands(
                root, libcint_build_dir, reconfigure=reconfigure
            )
            units = _compile_database_files(root, resolved_libcint, libcint_selected)
            found.update(
                _run_clang_tidy_database(
                    root, executable, resolved_libcint, units, extra_args, jobs
                )
            )

    if cuda_build_dir is not None:
        resolved_cuda = (
            cuda_build_dir if cuda_build_dir.is_absolute() else root / cuda_build_dir
        ).resolve()
        if not (resolved_cuda / "compile_commands.json").is_file():
            raise SystemExit(
                f"--cuda-build-dir does not contain compile_commands.json: {resolved_cuda}"
            )
        cuda_units = _compile_database_files(root, resolved_cuda, selected_files)
        found.update(
            _run_clang_tidy_database(
                root, executable, resolved_cuda, cuda_units, extra_args, jobs
            )
        )

    if run_standalone:
        standalone = _standalone_units(root, selected_files)
        found.update(_run_clang_tidy_standalone(root, executable, standalone, jobs))

    return tuple(sorted(found))


def _canonical_report(
    unformatted: Sequence[str],
    nolint: Sequence[str],
    diagnostics: Sequence[CppDiagnostic],
    /,
) -> dict[str, object]:
    by_rule = Counter(item.rule for item in diagnostics)
    by_file = Counter(item.file for item in diagnostics)
    return {
        "diagnostics": [
            {
                "column": item.column,
                "file": item.file,
                "line": item.line,
                "message": item.message,
                "rule": item.rule,
            }
            for item in diagnostics
        ],
        "files": dict(sorted(by_file.items())),
        "nolint_errors": list(nolint),
        "rules": dict(sorted(by_rule.items())),
        "total_diagnostics": len(diagnostics),
        "unformatted": list(unformatted),
    }


def _default_jobs() -> int:
    return max(1, min(8, os.cpu_count() or 4))


def _parse_lint_target(value: str, /) -> LintTarget:
    match value:
        case "all":
            return "all"
        case "meshcore":
            return "meshcore"
        case "compute":
            return "compute"
        case "libcint":
            return "libcint"
        case "standalone":
            return "standalone"
        case _:
            raise SystemExit(f"invalid lint target {value!r}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pinned C/C++/CUDA formatting and linting gate for Phydrax."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    fmt_parser = commands.add_parser("format", help="Run pinned clang-format.")
    fmt_parser.add_argument(
        "--check", action="store_true", help="Report unformatted files without modifying."
    )
    fmt_parser.add_argument("--jobs", type=int, default=_default_jobs())
    fmt_parser.add_argument("paths", nargs="*", type=Path)

    for subcommand, help_text in (
        ("lint", "Run pinned clang-tidy."),
        ("check", "Run clang-format --check, NOLINT audit, and clang-tidy."),
        ("report", "Summarize current C/C++ format and lint status."),
    ):
        sub = commands.add_parser(subcommand, help=help_text)
        sub.add_argument(
            "--target",
            choices=get_args(LintTarget.__value__),
            default="all",
        )
        sub.add_argument("--build-dir", type=Path, default=DEFAULT_MESHCORE_BUILD_DIR)
        sub.add_argument(
            "--compute-build-dir", type=Path, default=DEFAULT_COMPUTE_BUILD_DIR
        )
        sub.add_argument(
            "--libcint-build-dir", type=Path, default=DEFAULT_LIBCINT_BUILD_DIR
        )
        sub.add_argument("--cuda-build-dir", type=Path, default=None)
        sub.add_argument("--reconfigure", action="store_true")
        sub.add_argument("--jobs", type=int, default=_default_jobs())
        sub.add_argument("--json", type=Path, default=None)
        sub.add_argument("paths", nargs="*", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _build_parser().parse_args(argv)
    jobs = max(1, int(arguments.jobs))
    paths: tuple[Path, ...] = tuple(arguments.paths)

    match arguments.command:
        case "format":
            files = first_party_cpp_files(ROOT, paths)
            changed = format_files(
                ROOT, files, check_only=bool(arguments.check), jobs=jobs
            )
            if arguments.check:
                if changed:
                    print("\n".join(f"unformatted: {item}" for item in changed))
                    return 1
                return 0
            if changed:
                print("\n".join(f"formatted: {item}" for item in changed))
            return 0
        case "lint":
            target = _parse_lint_target(arguments.target)
            diagnostics = lint_diagnostics(
                ROOT,
                target=target,
                build_dir=arguments.build_dir,
                compute_build_dir=arguments.compute_build_dir,
                libcint_build_dir=arguments.libcint_build_dir,
                cuda_build_dir=arguments.cuda_build_dir,
                paths=paths,
                jobs=jobs,
                reconfigure=bool(arguments.reconfigure),
            )
            if arguments.json is not None:
                payload = _canonical_report((), (), diagnostics)
                arguments.json.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            if diagnostics:
                print("\n".join(item.describe() for item in diagnostics))
                return 1
            return 0
        case "check":
            target = _parse_lint_target(arguments.target)
            files = first_party_cpp_files(ROOT, paths)
            unformatted = format_files(ROOT, files, check_only=True, jobs=jobs)
            nolint = nolint_errors(ROOT, files)
            diagnostics = lint_diagnostics(
                ROOT,
                target=target,
                build_dir=arguments.build_dir,
                compute_build_dir=arguments.compute_build_dir,
                libcint_build_dir=arguments.libcint_build_dir,
                cuda_build_dir=arguments.cuda_build_dir,
                paths=paths,
                jobs=jobs,
                reconfigure=bool(arguments.reconfigure),
            )
            if arguments.json is not None:
                payload = _canonical_report(unformatted, nolint, diagnostics)
                arguments.json.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            errors = [
                *(f"unformatted: {item}" for item in unformatted),
                *nolint,
                *(item.describe() for item in diagnostics),
            ]
            if errors:
                print("\n".join(errors))
                return 1
            return 0
        case "report":
            target = _parse_lint_target(arguments.target)
            files = first_party_cpp_files(ROOT, paths)
            unformatted = format_files(ROOT, files, check_only=True, jobs=jobs)
            nolint = nolint_errors(ROOT, files)
            diagnostics = lint_diagnostics(
                ROOT,
                target=target,
                build_dir=arguments.build_dir,
                compute_build_dir=arguments.compute_build_dir,
                libcint_build_dir=arguments.libcint_build_dir,
                cuda_build_dir=arguments.cuda_build_dir,
                paths=paths,
                jobs=jobs,
                reconfigure=bool(arguments.reconfigure),
            )
            payload = _canonical_report(unformatted, nolint, diagnostics)
            if arguments.json is not None:
                arguments.json.write_text(
                    json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
            print(
                f"files: {len(files)} | unformatted: {len(unformatted)} | "
                f"nolint_errors: {len(nolint)} | diagnostics: {len(diagnostics)}"
            )
            rules = payload["rules"]
            if isinstance(rules, dict):
                for rule, count in sorted(
                    rules.items(), key=lambda pair: (-int(pair[1]), str(pair[0]))
                ):
                    print(f"rule {rule}: {count}")
            return 0
        case command:
            raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
