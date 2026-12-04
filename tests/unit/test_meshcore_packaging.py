"""Real archive checks for the standalone Meshcore distribution."""

from __future__ import annotations

import base64
import csv
import hashlib
import importlib.util
import os
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Literal

import pytest


ROOT = Path(__file__).resolve().parents[2]
LICENSE_FILES = ("LICENSE", "NOTICE")
NATIVE_SMOKE = os.environ.get("PHYDRAX_MESHCORE_PACKAGING_SMOKE") == "1"


def build_meshcore(
    source: Path, output: Path, hook: Literal["build_sdist", "build_wheel"]
) -> Path:
    output.mkdir()
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"import sys; from scikit_build_core.build import {hook}; {hook}(sys.argv[1])",
            str(output),
        ],
        cwd=source,
        env={
            **os.environ,
            "PATH": os.pathsep.join(
                (str(Path(sys.executable).parent), os.environ.get("PATH", os.defpath))
            ),
        },
        capture_output=True,
        text=True,
        check=False,
        timeout=600 if hook == "build_wheel" else 30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    [artifact] = output.glob("*.whl" if hook == "build_wheel" else "*.tar.gz")
    return artifact


@pytest.fixture(scope="module")
def meshcore_sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if importlib.util.find_spec("scikit_build_core") is None:
        if NATIVE_SMOKE:
            pytest.fail("The requested Meshcore native smoke requires scikit-build-core")
        pytest.skip("Meshcore packaging checks require scikit-build-core")
    work = tmp_path_factory.mktemp("meshcore-packaging")
    return build_meshcore(ROOT / "native/meshcore", work / "dist", "build_sdist")


def assert_license_metadata(metadata: bytes) -> None:
    filenames = [
        line.removeprefix("License-File: ")
        for line in metadata.decode().splitlines()
        if line.startswith("License-File: ")
    ]
    assert sorted(filenames) == list(LICENSE_FILES)


def test_meshcore_sdist_contains_standalone_build_inputs_and_licenses(
    meshcore_sdist: Path,
) -> None:
    prefix = meshcore_sdist.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(meshcore_sdist) as archive:
        for name in (
            "pyproject.toml",
            "CMakeLists.txt",
            "cmake/phx_mc_wave2_geom.cmake",
            "cmake/phx_mc_wave2_io.cmake",
            "cmake/phx_mc_wave2_mesh.cmake",
            "include/phydrax_meshcore.h",
            "include/phx_algebraic_cert.h",
            "include/phx_tspline.h",
            "include/phx_mesh_wave2.h",
            "include/phx_mesh_io.h",
            "src/predicates.cpp",
            "src/algebraic_cert.cpp",
            "src/exact_integer_snf.cpp",
            "src/tspline_core.cpp",
            "src/cut_clip.cpp",
            "src/mesh_io_gmsh.cpp",
            "tests/test_predicates.cpp",
            "python/phydrax_meshcore/__init__.py",
            "python/phydrax_meshcore/py.typed",
        ):
            assert archive.getmember(prefix + name).isfile()

        metadata = archive.extractfile(prefix + "PKG-INFO")
        assert metadata is not None
        with metadata:
            assert_license_metadata(metadata.read())
        for name in LICENSE_FILES:
            member = archive.getmember(prefix + name)
            assert member.isfile()
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                assert stream.read() == (ROOT / name).read_bytes()


@pytest.mark.skipif(
    not NATIVE_SMOKE,
    reason="set PHYDRAX_MESHCORE_PACKAGING_SMOKE=1 to compile the standalone wheel",
)
def test_meshcore_wheel_from_extracted_sdist(
    meshcore_sdist: Path, tmp_path: Path
) -> None:
    assert not tmp_path.resolve().is_relative_to(ROOT)
    extracted = tmp_path / "source"
    extracted.mkdir()
    with tarfile.open(meshcore_sdist) as archive:
        archive.extractall(extracted, filter="data")
    source = extracted / meshcore_sdist.name.removesuffix(".tar.gz")
    wheel = build_meshcore(source, tmp_path / "wheelhouse", "build_wheel")

    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        assert any(
            name.startswith("phydrax_meshcore/")
            and name.endswith((".so", ".dylib", ".dll"))
            for name in members
        )
        assert "phydrax_meshcore/__init__.py" in members
        assert "phydrax_meshcore/py.typed" in members
        [metadata] = [name for name in members if name.endswith(".dist-info/METADATA")]
        prefix = metadata.removesuffix("METADATA")
        assert_license_metadata(archive.read(metadata))
        record = dict(
            (name, (digest, size))
            for name, digest, size in csv.reader(
                archive.read(prefix + "RECORD").decode().splitlines()
            )
        )
        assert "phydrax_meshcore/py.typed" in record
        for name in LICENSE_FILES:
            member = prefix + "licenses/" + name
            data = archive.read(member)
            assert data == (ROOT / name).read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
            assert record[member] == ("sha256=" + digest.rstrip("="), str(len(data)))
