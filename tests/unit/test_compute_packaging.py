"""Real archive checks for the standalone phydrax-compute distribution."""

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
NATIVE_SMOKE = os.environ.get("PHYDRAX_COMPUTE_PACKAGING_SMOKE") == "1"


def build_compute(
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
def compute_sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if importlib.util.find_spec("scikit_build_core") is None:
        if NATIVE_SMOKE:
            pytest.fail("The requested Compute native smoke requires scikit-build-core")
        pytest.skip("Compute packaging checks require scikit-build-core")
    work = tmp_path_factory.mktemp("compute-packaging")
    return build_compute(ROOT / "native/compute", work / "dist", "build_sdist")


def assert_license_metadata(metadata: bytes) -> None:
    filenames = [
        line.removeprefix("License-File: ")
        for line in metadata.decode().splitlines()
        if line.startswith("License-File: ")
    ]
    assert sorted(filenames) == list(LICENSE_FILES)


def test_compute_sdist_contains_standalone_build_inputs_and_licenses(
    compute_sdist: Path,
) -> None:
    prefix = compute_sdist.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(compute_sdist) as archive:
        for name in (
            "pyproject.toml",
            "CMakeLists.txt",
            "exports.map",
            "cmake/phx_graph_tda.cmake",
            "cmake/phx_graph_tda_csr.cmake",
            "cmake/phx_sparse_cpu.cmake",
            "cmake/phx_domain_cpu.cmake",
            "cmake/phx_domain_cpu_bem.cmake",
            "include/phx_compute_base.h",
            "include/phx_graph_tda.h",
            "include/phx_graph_tda_csr.h",
            "include/phx_sparse_cpu.h",
            "include/phx_domain_cpu.h",
            "include/phx_domain_bem.h",
            "src/base/base_capi.cpp",
            "src/ffi/compute_ffi_table.cpp",
            "src/graph_tda/tda_reduction.cpp",
            "src/graph_tda/coloring.cpp",
            "src/ffi/graph_cpu_ffi.cpp",
            "src/sparse/supernodal.cpp",
            "src/sparse/sparse_capi.cpp",
            "src/ffi/sparse_cpu_ffi.cpp",
            "src/domain/ml_trees.cpp",
            "src/domain/bem_galerkin3d.cpp",
            "tests/test_compute_base.cpp",
            "python/phydrax_compute/__init__.py",
            "python/phydrax_compute/py.typed",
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
    reason="set PHYDRAX_COMPUTE_PACKAGING_SMOKE=1 to compile the standalone wheel",
)
def test_compute_wheel_from_extracted_sdist(compute_sdist: Path, tmp_path: Path) -> None:
    assert not tmp_path.resolve().is_relative_to(ROOT)
    extracted = tmp_path / "source"
    extracted.mkdir()
    with tarfile.open(compute_sdist) as archive:
        archive.extractall(extracted, filter="data")
    source = extracted / compute_sdist.name.removesuffix(".tar.gz")
    wheel = build_compute(source, tmp_path / "wheelhouse", "build_wheel")

    with zipfile.ZipFile(wheel) as archive:
        members = archive.namelist()
        assert any(
            name.startswith("phydrax_compute/")
            and name.endswith((".so", ".dylib", ".dll"))
            for name in members
        )
        assert "phydrax_compute/__init__.py" in members
        assert "phydrax_compute/py.typed" in members
        [metadata] = [name for name in members if name.endswith(".dist-info/METADATA")]
        prefix = metadata.removesuffix("METADATA")
        assert_license_metadata(archive.read(metadata))
        record = dict(
            (name, (digest, size))
            for name, digest, size in csv.reader(
                archive.read(prefix + "RECORD").decode().splitlines()
            )
        )
        assert "phydrax_compute/py.typed" in record
        for name in LICENSE_FILES:
            member = prefix + "licenses/" + name
            data = archive.read(member)
            assert data == (ROOT / name).read_bytes()
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode()
            assert record[member] == ("sha256=" + digest.rstrip("="), str(len(data)))
