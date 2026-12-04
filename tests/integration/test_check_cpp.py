#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Contracts for the pinned C/C++/CUDA formatting and linting gate."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from tools import check_cpp


ROOT = Path(__file__).resolve().parents[2]


def _require_cpp_tool(module_name: str, tool: str, /) -> None:
    if importlib.util.find_spec(module_name) is None:
        pytest.skip(f"C++ QA checks require the qa extra ({tool})")


def _seed_cpp_repo(tmp_path: Path, /) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    shutil.copyfile(ROOT / "pyproject.toml", root / "pyproject.toml")
    shutil.copyfile(ROOT / ".clang-format", root / ".clang-format")
    shutil.copyfile(ROOT / ".clang-tidy", root / ".clang-tidy")
    return root


def test_pinned_cpp_tools_match_pyproject_qa_pins() -> None:
    _require_cpp_tool("clang_format", "clang-format")
    _require_cpp_tool("clang_tidy", "clang-tidy")
    format_exe = check_cpp.verify_pinned(ROOT, "clang-format")
    tidy_exe = check_cpp.verify_pinned(ROOT, "clang-tidy")

    assert format_exe.is_file()
    assert tidy_exe.is_file()


def test_first_party_cpp_discovery_covers_native_and_excludes_third_party() -> None:
    files = set(check_cpp.first_party_cpp_files(ROOT))

    assert "native/meshcore/src/predicates.cpp" in files
    assert "native/meshcore/include/phydrax_meshcore.h" in files
    assert "native/meshcore/tests/test_predicates.cpp" in files
    assert "native/compute/include/phx_compute_base.h" in files
    assert "native/compute/src/base/base_capi.cpp" in files
    assert "native/compute/tests/test_compute_base.cpp" in files
    assert "native/libcint_ffi/include/phx_libcint.h" in files
    assert "native/libcint_ffi/src/libcint_ffi.cpp" in files
    assert "native/libcint_ffi/tests/test_libcint_ffi.cpp" in files
    assert "native/cuda/src/common/capi.cpp" in files
    assert "native/cuda/src/cusparse_precond/solver.cpp" in files
    assert "native/cuda/include/phydrax_cuda.h" in files
    assert "tools/metal_ioreport_probe.cpp" in files
    assert "tests/_support/collective_lease_native.cpp" in files
    assert "tests/interchange/data/energy_accumulator.c" in files

    assert not any(path.startswith("packaging/rocm/licenses/") for path in files)
    assert not any(path.endswith((".inc", ".patch")) for path in files)


def test_format_files_detects_drift_and_formats_idempotently(tmp_path: Path) -> None:
    _require_cpp_tool("clang_format", "clang-format")
    root = _seed_cpp_repo(tmp_path)
    source = root / "native/meshcore/src/sample.cpp"
    source.parent.mkdir(parents=True)
    source.write_text("int add(int a,int b){return a+b;}\n", encoding="utf-8")

    rel = ("native/meshcore/src/sample.cpp",)
    assert check_cpp.format_files(root, rel, check_only=True, jobs=1) == rel

    formatted = check_cpp.format_files(root, rel, check_only=False, jobs=1)
    assert formatted == rel
    assert check_cpp.format_files(root, rel, check_only=True, jobs=1) == ()
    assert (
        source.read_text(encoding="utf-8") == "int add(int a, int b) { return a + b; }\n"
    )


def test_nolint_audit_rejects_unqualified_and_wildcard_suppressions(
    tmp_path: Path,
) -> None:
    root = tmp_path / "repo"
    target = root / "native/meshcore/src/suppressions.cpp"
    target.parent.mkdir(parents=True)
    target.write_text(
        "\n".join(
            [
                'const char* literal = "// NOLINT";',
                'const char* raw = R"raw(/* NOLINT(*) */)raw";',
                "int ok = 1;  // NOLINT(misc-explicit-constructor)",
                "// NOLINTBEGIN(bugprone-empty-catch)",
                "// NOLINTEND",
                "int bad_bare = 2;  // NOLINT",
                "// NOLINTNEXTLINE",
                "int bad_star = 3;  // NOLINT(*)",
                "/* NOLINTBEGIN() */",
                "",
            ]
        ),
        encoding="utf-8",
    )

    errors = check_cpp.nolint_errors(root, ("native/meshcore/src/suppressions.cpp",))

    assert len(errors) == 4
    assert any(":6:" in error and "NOLINT" in error for error in errors)
    assert any(":7:" in error and "NOLINTNEXTLINE" in error for error in errors)
    assert any(":8:" in error and "NOLINT" in error for error in errors)
    assert any(":9:" in error and "NOLINTBEGIN" in error for error in errors)


def test_clang_tidy_flags_real_defect_and_passes_after_fix(tmp_path: Path) -> None:
    _require_cpp_tool("clang_tidy", "clang-tidy")
    root = _seed_cpp_repo(tmp_path)
    source = root / "native/meshcore/src/defect.cpp"
    source.parent.mkdir(parents=True)
    source.write_text(
        "int check(int x) {\n  int y = 0;\n  if ((y = x) > 0) return y;\n  return 0;\n}\n",
        encoding="utf-8",
    )
    build_dir = root / "build"
    build_dir.mkdir()
    database = [
        {
            "directory": str(build_dir),
            "command": f"c++ -std=c++20 -c {source}",
            "file": str(source),
        }
    ]
    (build_dir / "compile_commands.json").write_text(
        json.dumps(database), encoding="utf-8"
    )

    executable = check_cpp.verify_pinned(root, "clang-tidy")
    extra_args = check_cpp._macos_sdk_args()
    diagnostics = check_cpp._run_clang_tidy_database(
        root,
        executable,
        build_dir,
        ("native/meshcore/src/defect.cpp",),
        extra_args,
        1,
    )
    assert any(
        item.rule == "bugprone-assignment-in-if-condition"
        and item.file == "native/meshcore/src/defect.cpp"
        for item in diagnostics
    ), diagnostics

    source.write_text(
        "int check(int x) {\n  int y = x;\n  if (y > 0) return y;\n  return 0;\n}\n",
        encoding="utf-8",
    )
    clean = check_cpp._run_clang_tidy_database(
        root,
        executable,
        build_dir,
        ("native/meshcore/src/defect.cpp",),
        extra_args,
        1,
    )
    assert clean == ()


def test_parse_lint_target_refuses_unknown_selector() -> None:
    assert check_cpp._parse_lint_target("meshcore") == "meshcore"
    assert check_cpp._parse_lint_target("compute") == "compute"
    assert check_cpp._parse_lint_target("libcint") == "libcint"
    assert check_cpp._parse_lint_target("standalone") == "standalone"
    assert check_cpp._parse_lint_target("all") == "all"
    with pytest.raises(SystemExit):
        check_cpp._parse_lint_target("invalid")


def test_lint_diagnostics_fails_closed_for_missing_explicit_targets(
    tmp_path: Path,
) -> None:
    _require_cpp_tool("clang_tidy", "clang-tidy")
    root = _seed_cpp_repo(tmp_path)
    with pytest.raises(SystemExit, match="native/compute/CMakeLists.txt"):
        check_cpp.lint_diagnostics(
            root,
            target="compute",
            build_dir=tmp_path / "build-meshcore",
            compute_build_dir=tmp_path / "build-compute",
            libcint_build_dir=tmp_path / "build-libcint",
            cuda_build_dir=None,
            paths=(),
            jobs=1,
            reconfigure=False,
        )
    with pytest.raises(SystemExit, match="native/libcint_ffi/CMakeLists.txt"):
        check_cpp.lint_diagnostics(
            root,
            target="libcint",
            build_dir=tmp_path / "build-meshcore",
            compute_build_dir=tmp_path / "build-compute",
            libcint_build_dir=tmp_path / "build-libcint",
            cuda_build_dir=None,
            paths=(),
            jobs=1,
            reconfigure=False,
        )


def test_first_party_cpp_tree_is_formatted_and_has_only_named_nolints() -> None:
    files = check_cpp.first_party_cpp_files(ROOT)
    assert files
    nolint = check_cpp.nolint_errors(ROOT, files)
    assert nolint == ()

    _require_cpp_tool("clang_format", "clang-format")
    unformatted = check_cpp.format_files(ROOT, files, check_only=True, jobs=4)
    assert unformatted == ()
