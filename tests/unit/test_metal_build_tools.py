from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from email.parser import BytesParser
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tools import build_metal_wheels as build


@pytest.fixture
def native_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    lock = build.read_lock()
    identity, files = build.source_identity(lock)
    original = build.ROOT
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original / relative, target)
    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build, "NATIVE", tmp_path / "native/metal")
    monkeypatch.setattr(build, "LOCK", tmp_path / "native/metal/sources.lock.json")
    monkeypatch.setattr(build, "__file__", str(tmp_path / "tools/build_metal_wheels.py"))
    return tmp_path, identity


def test_native_source_identity_is_independent_of_checkout_location(
    native_tree: tuple[Path, str],
) -> None:
    _, expected = native_tree
    observed, _ = build.source_identity(build.read_lock())
    assert observed == expected


@pytest.mark.parametrize(
    "relative",
    [
        "native/metal/python/phydrax_metal/plugin.py",
        "native/metal/_build_backend.py",
        "native/metal/CMakeLists.txt",
        "tools/build_metal_wheels.py",
        "phydrax/_jax_indexing.py",
    ],
    ids=[
        "runtime-loader",
        "wheel-backend",
        "native-build",
        "build-driver",
        "canonical-indexing",
    ],
)
def test_material_build_inputs_change_native_source_identity(
    native_tree: tuple[Path, str], relative: str
) -> None:
    root, previous = native_tree
    source = root / relative
    source.write_bytes(source.read_bytes() + b"\n# changed source input\n")
    observed, _ = build.source_identity(build.read_lock())
    assert observed != previous


def test_source_lock_changes_after_preparation_refuse(
    native_tree: tuple[Path, str],
) -> None:
    root, _ = native_tree
    lock = build.read_lock()
    path = root / "native/metal/sources.lock.json"
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(build.BuildFailure):
        build.source_identity(lock)


def test_changed_native_patch_cannot_reuse_locked_identity(
    native_tree: tuple[Path, str],
) -> None:
    root, _ = native_tree
    lock = build.read_lock()
    patch = next(item for item in lock.patches if item.origin == "native/metal")
    path = root / "native/metal" / patch.path
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(build.BuildFailure):
        build.source_identity(lock)


def _tiny_cmake_project(
    root: Path, *, link_target: str = "first.dat"
) -> tuple[build.Configuration, Path]:
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    if cmake is None or ninja is None:
        pytest.skip("Metal dependency cache coverage requires CMake and Ninja")
    config = build.Configuration(
        python=Path(sys.executable),
        cmake=Path(cmake).absolute(),
        ninja=Path(ninja).absolute(),
        build_dir=root / "build",
        wheelhouse=root / "wheelhouse",
        output=root / "evidence.json",
        download_dir=root / "downloads",
        jobs=1,
        dependencies_only=True,
    )
    config.build_dir.mkdir()
    source = root / "source"
    source.mkdir()
    for file in ("first.dat", "second.dat"):
        (source / file).write_bytes(b"payload\n")
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(metal_cache LANGUAGES NONE)\n"
        "install(FILES first.dat DESTINATION share/tiny)\n"
        "install(CODE [[\n"
        '  if("$ENV{PHYDRAX_TEST_INTERRUPT_INSTALL}" STREQUAL "1")\n'
        '    message(FATAL_ERROR "fixture install interrupted")\n'
        "  endif()\n"
        "]])\n"
        "install(FILES second.dat DESTINATION share/tiny)\n"
        "install(CODE [[\n"
        f'  file(CREATE_LINK "{link_target}" '
        '"${CMAKE_INSTALL_PREFIX}/share/tiny/current.dat" SYMBOLIC)\n'
        "]])\n",
        encoding="utf-8",
    )
    return config, source


def _install_tiny_dependency(
    config: build.Configuration,
    source: Path,
    *,
    name: str = "tiny",
    key: str = "tiny-source",
    interrupt: bool = False,
) -> tuple[Path, build.Evidence]:
    environment = {"PATH": build.SYSTEM_PATH}
    if interrupt:
        environment["PHYDRAX_TEST_INTERRUPT_INSTALL"] = "1"
    evidence = build.Evidence(config)
    prefix = build.dependency(
        config,
        evidence,
        environment,
        name,
        source,
        ("-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={config.ninja}"),
        key,
    )
    return prefix, evidence


@pytest.fixture
def tiny_cmake_project(tmp_path: Path) -> tuple[build.Configuration, Path]:
    return _tiny_cmake_project(tmp_path)


def test_dependency_install_refuses_escaping_links(tmp_path: Path) -> None:
    external = tmp_path / "external.dat"
    external.write_bytes(b"outside\n")
    config, source = _tiny_cmake_project(tmp_path, link_target=str(external))
    with pytest.raises(build.BuildFailure, match="Install link leaves its owned prefix"):
        _install_tiny_dependency(config, source)
    prefix = config.build_dir / "prefix/tiny"
    assert not (prefix / ".phydrax-metal-install.json").exists()
    assert external.read_bytes() == b"outside\n"


def test_intact_dependency_cache_reuses_install(
    tiny_cmake_project: tuple[build.Configuration, Path],
) -> None:
    prefix, _ = _install_tiny_dependency(*tiny_cmake_project)
    assert (prefix / "share/tiny/current.dat").read_bytes() == b"payload\n"
    observed, warm = _install_tiny_dependency(*tiny_cmake_project)
    assert observed == prefix
    assert warm.record["commands"] == []
    assert (prefix / "share/tiny/current.dat").read_bytes() == b"payload\n"


@pytest.mark.parametrize(
    "damage",
    (
        "missing-file",
        "same-size-content-change",
        "mode-change",
        "retargeted-link",
        "dangling-link",
        "escaping-link",
        "unrecorded-file",
        "corrupt-stamp",
    ),
)
def test_damaged_dependency_cache_rebuilds_install(
    tiny_cmake_project: tuple[build.Configuration, Path], damage: str
) -> None:
    prefix, _ = _install_tiny_dependency(*tiny_cmake_project)
    assets = prefix / "share/tiny"
    first = assets / "first.dat"
    link = assets / "current.dat"
    extra = assets / "stale.dat"
    stamp = prefix / ".phydrax-metal-install.json"
    original = stamp.read_bytes()
    match damage:
        case "missing-file":
            (assets / "second.dat").unlink()
        case "same-size-content-change":
            first.write_bytes(b"mutated\n")
        case "mode-change":
            first.chmod(0o700)
        case "retargeted-link":
            link.unlink()
            link.symlink_to("second.dat")
        case "dangling-link":
            link.unlink()
            link.symlink_to("missing.dat")
        case "escaping-link":
            link.unlink()
            link.symlink_to(tiny_cmake_project[1] / "first.dat")
        case "unrecorded-file":
            extra.write_bytes(b"stale\n")
        case "corrupt-stamp":
            stamp.write_bytes(b"\xff")
        case _:
            pytest.fail(f"Unknown cache damage: {damage}")
    repaired_prefix, repair = _install_tiny_dependency(*tiny_cmake_project)
    assert repaired_prefix == prefix
    assert repair.record["commands"] != []
    assert first.read_bytes() == b"payload\n"
    assert (assets / "second.dat").read_bytes() == b"payload\n"
    assert link.readlink() == Path("first.dat")
    assert not extra.exists()
    assert stamp.read_bytes() == original


def test_interrupted_dependency_install_is_not_published(
    tiny_cmake_project: tuple[build.Configuration, Path],
) -> None:
    prefix, _ = _install_tiny_dependency(*tiny_cmake_project)
    sibling, _ = _install_tiny_dependency(*tiny_cmake_project, name="sibling")
    stamp = prefix / ".phydrax-metal-install.json"
    assert stamp.is_file()

    with pytest.raises(build.BuildFailure, match="tiny-install failed"):
        _install_tiny_dependency(*tiny_cmake_project, key="stale-input", interrupt=True)
    assert (prefix / "share/tiny/first.dat").is_file()
    assert not (prefix / "share/tiny/second.dat").exists()
    assert not stamp.exists()

    observed_sibling, warm = _install_tiny_dependency(*tiny_cmake_project, name="sibling")
    assert observed_sibling == sibling
    assert warm.record["commands"] == []

    repaired_prefix, repair = _install_tiny_dependency(
        *tiny_cmake_project, key="stale-input"
    )
    assert repaired_prefix == prefix
    assert repair.record["commands"] != []
    assert (prefix / "share/tiny/second.dat").is_file()
    assert stamp.is_file()


@pytest.fixture
def staged_wheel(
    native_tree: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Path]:
    """Exercise packaging with inert fixture assets, never native qualification."""
    root, source_id = native_tree
    spec = importlib.util.spec_from_file_location(
        "_metal_backend_under_test", root / "native/metal/_build_backend.py"
    )
    assert spec is not None and spec.loader is not None
    backend = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(backend)
    monkeypatch.setattr(backend, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(backend.platform, "machine", lambda: "arm64")
    repo = Path(__file__).resolve().parents[2]
    for relative in ("LICENSE", "NOTICE", "native/metal/MODIFICATIONS"):
        shutil.copyfile(repo / relative, root / relative)
    stage = root / "stage"
    package = stage / "phydrax_metal"
    (package / "lib").mkdir(parents=True)
    (package / "lib/libpjrt_plugin_mps.dylib").write_bytes(b"inert packaging fixture")
    (package / "lib/mlx.metallib").write_bytes(b"inert packaging fixture")
    for source in build.read_lock().sources.values():
        for relative in source.license_files:
            target = stage / "licenses" / source.name / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("Unit-test packaging license fixture.\n")
    trees = {"xla": root / "xla", "stablehlo": root / "stablehlo"}
    headers = {
        trees["xla"] / "xla/pjrt/c/pjrt_c_api.h": (
            "#define PJRT_API_MAJOR 0\n#define PJRT_API_MINOR 75\n"
        ),
        trees["stablehlo"] / "stablehlo/dialect/Version.h": (
            "getCurrentVersion() { return Version(1, 13, 0); }\n"
        ),
    }
    for path, content in headers.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    executable = Path(sys.executable)
    configuration = build.Configuration(
        python=executable,
        cmake=executable,
        ninja=executable,
        build_dir=root,
        wheelhouse=root / "wheelhouse",
        output=root / "packaging.json",
        download_dir=root / "downloads",
        jobs=1,
        dependencies_only=False,
    )
    tools = build.Toolchain(
        cc=executable,
        cxx=executable,
        sysroot=root,
        identity={"purpose": "inert unit-test packaging fixture"},
    )
    build.manifest(
        configuration,
        build.read_lock(),
        tools,
        trees,
        stage,
        {"minos": "14.0"},
        backend._project()[1],
        source_id,
    )
    return backend, stage


def test_companion_wheel_delivers_declared_notices(
    staged_wheel: tuple[Any, Path], tmp_path: Path
) -> None:
    backend, stage = staged_wheel
    metadata_dir = tmp_path / "metadata"
    info = backend.prepare_metadata_for_build_wheel(str(metadata_dir))
    prepared = metadata_dir / info
    wheel = tmp_path / backend.build_wheel(
        str(tmp_path), {"staging": str(stage)}, str(prepared)
    )
    repo = Path(__file__).resolve().parents[2]
    expected = {
        "NOTICE": (repo / "packaging/cuda-major/13/NOTICE").read_bytes(),
        "Phydrax-LICENSE": (repo / "LICENSE").read_bytes(),
        "MODIFICATIONS": (repo / "native/metal/MODIFICATIONS").read_bytes(),
    }
    for source in build.read_lock().sources.values():
        for relative in source.license_files:
            name = f"{source.name}/{relative}"
            expected[name] = (stage / "licenses" / name).read_bytes()
    with zipfile.ZipFile(wheel) as archive:
        metadata = archive.read(f"{info}/METADATA")
        assert metadata == (prepared / "METADATA").read_bytes()
        assert BytesParser().parsebytes(metadata).get_all("License-File") == sorted(
            expected
        )
        records = archive.read(f"{info}/RECORD").splitlines()
        for name, data in expected.items():
            member = f"{info}/licenses/{name}"
            assert archive.read(member) == data
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
            record = member.encode() + b",sha256=" + digest + f",{len(data)}".encode()
            assert record in records


@pytest.mark.parametrize("name", ["NOTICE", "Phydrax-LICENSE", "MODIFICATIONS"])
def test_companion_refuses_staged_first_party_override(
    staged_wheel: tuple[Any, Path], tmp_path: Path, name: str
) -> None:
    backend, stage = staged_wheel
    (stage / "licenses" / name).write_bytes(b"untrusted override\n")
    with pytest.raises(backend.StagingError, match="may not override"):
        backend.build_wheel(str(tmp_path), {"staging": str(stage)})


def test_companion_refuses_missing_notice(
    staged_wheel: tuple[Any, Path], tmp_path: Path
) -> None:
    backend, stage = staged_wheel
    (build.ROOT / "NOTICE").unlink()
    with pytest.raises(FileNotFoundError, match="NOTICE"):
        backend.build_wheel(str(tmp_path), {"staging": str(stage)})


def test_companion_wheel_binds_and_imports_private_standalone_indexing(
    staged_wheel: tuple[Any, Path], tmp_path: Path
) -> None:
    backend, stage = staged_wheel
    wheel = tmp_path / backend.build_wheel(
        str(tmp_path), config_settings={"staging": str(stage)}
    )
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert all(not name.startswith("phydrax/") for name in names)
        helper = archive.read("phydrax_metal/_jax_indexing.py")
        assert helper == (build.ROOT / "phydrax/_jax_indexing.py").read_bytes()
        manifest = json.loads(archive.read("phydrax_metal/build.json"))
        assert manifest["assets"]["_jax_indexing.py"] == build.digest(helper)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "from phydrax_metal import _jax_indexing, plugin; "
            "assert 'phydrax' not in sys.modules; "
            "assert 'jax' not in sys.modules; "
            "_jax_indexing.register_gather_lowering('cpu'); "
            "from jax._src import xla_bridge; "
            "assert not xla_bridge.backends_are_initialized(); "
            "assert 'phydrax' not in sys.modules",
            str(wheel),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_companion_packaging_refuses_changed_canonical_indexing(
    staged_wheel: tuple[Any, Path], tmp_path: Path
) -> None:
    backend, stage = staged_wheel
    source = build.ROOT / "phydrax/_jax_indexing.py"
    source.write_bytes(source.read_bytes() + b"\n# canonical input changed\n")
    with pytest.raises(backend.StagingError, match="canonical source"):
        backend.build_wheel(str(tmp_path), config_settings={"staging": str(stage)})


def test_companion_packaging_refuses_changed_staged_indexing(
    staged_wheel: tuple[Any, Path], tmp_path: Path
) -> None:
    backend, stage = staged_wheel
    source = stage / "phydrax_metal/_jax_indexing.py"
    source.write_bytes(source.read_bytes() + b"\n# staged input changed\n")
    with pytest.raises(backend.StagingError, match="does not match build.json"):
        backend.build_wheel(str(tmp_path), config_settings={"staging": str(stage)})
