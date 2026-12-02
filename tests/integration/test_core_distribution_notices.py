from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _build(target: str, project: Path, output: Path) -> None:
    # Use the installed build backend. Qualification must not fetch runtime
    # dependencies, GPU toolchains or upstream assets to inspect legal bytes.
    subprocess.run(
        [sys.executable, "-m", "hatchling", "build", "-t", target, "-d", str(output)],
        cwd=project,
        check=True,
    )


@pytest.fixture(scope="module")
def extracted_sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("hatchling.build", reason="Core distribution build backend")
    output = tmp_path_factory.mktemp("core-sdist")
    _build("sdist", ROOT, output)
    (archive,) = output.glob("*.tar.gz")
    unpacked = output / "unpacked"
    with tarfile.open(archive) as source:
        source.extractall(unpacked, filter="data")
    (project,) = unpacked.iterdir()
    return project


def test_core_wheel_rebuilt_from_sdist_delivers_applicable_notices(
    extracted_sdist: Path, tmp_path: Path
) -> None:
    _build("wheel", extracted_sdist, tmp_path)
    (wheel,) = tmp_path.glob("*.whl")
    declared = set(
        tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license-files"]
    )
    with zipfile.ZipFile(wheel) as archive:
        members = set(archive.namelist())
        (metadata_name,) = (
            name for name in members if name.endswith(".dist-info/METADATA")
        )
        info = metadata_name.rsplit("/", 1)[0]
        metadata = BytesParser().parsebytes(archive.read(metadata_name))
        legal_prefix = f"{info}/licenses/"
        legal = {
            name.removeprefix(legal_prefix)
            for name in members
            if name.startswith(legal_prefix)
        }
        assert legal == declared == set(metadata.get_all("License-File", []))
        assert {
            "LICENSE",
            "NOTICE",
            "LICENSES/BLACKJAX-APACHE-2.0.txt",
            "LICENSES/OPT-EINSUM-MIT.txt",
            "LICENSES/OPTAX-APACHE-2.0.txt",
            "LICENSES/S2FFT-MIT.txt",
            "LICENSES/JAXWAVELETS-MIT.txt",
            "LICENSES/PYTHON-SGP4-MIT.txt",
        } <= legal
        assert "LICENSES/QUDA-MIT.txt" not in legal
        assert "LICENSES/METAL-MLX-MIT.txt" not in legal
        assert (
            archive.read(legal_prefix + "NOTICE")
            == (ROOT / "packaging/cuda-major/13/NOTICE").read_bytes()
        )
        records = {
            path: (digest, size)
            for path, digest, size in csv.reader(
                io.StringIO(archive.read(f"{info}/RECORD").decode())
            )
        }
        for name in sorted(legal):
            data = archive.read(legal_prefix + name)
            assert data == (ROOT / name).read_bytes(), name
            digest = (
                base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                .rstrip(b"=")
                .decode()
            )
            assert records[legal_prefix + name] == ("sha256=" + digest, str(len(data))), (
                name
            )
        extras = set(metadata.get_all("Provides-Extra", []))
        assert "meshcore" in extras
        assert not extras.intersection(
            {
                "cad-occt",
                "geometry-pyvista",
                "meshing-gmsh",
                "meshing-ftetwild",
                "meshing-manifold",
                "meshing-poisson",
            }
        )
        assert not any(name.startswith("phydrax/native/providers/") for name in members)
        assert not any(
            name.startswith(("tests/data/", "tests/fixtures/")) for name in members
        )


def test_sdist_preserves_legal_evidence_for_redistributed_sources(
    extracted_sdist: Path,
) -> None:
    rocm = extracted_sdist / "packaging/rocm"
    inventory = json.loads((ROOT / "packaging/rocm/license_sources.json").read_bytes())
    for entry in inventory["files"]:
        member = rocm / entry["path"]
        assert hashlib.sha256(member.read_bytes()).hexdigest() == entry["sha256"], member
    for path in (
        "packaging/rocm/NOTICE.txt",
        "LICENSES/AMGX-NOTICES.txt",
        "LICENSES/EIGEN-MPL-2.0.txt",
        "LICENSES/CUEST-NOTICE.txt",
        "LICENSES/EIGEN-SOURCE.txt",
        "LICENSES/QUDA-MIT.txt",
        "LICENSES/QUDA-TROVE-BSD-3-CLAUSE.txt",
        "LICENSES/METAL-LLVM-APACHE-LLVM-EXCEPTION.txt",
        "native/metal/MODIFICATIONS",
        "native/cuda13_pjrt/EIGEN-SOURCE",
        "native/meshcore/LICENSE",
        "native/meshcore/NOTICE",
        "tests/fixtures/flexodeal_0698e3d/LICENSE",
        "tests/fixtures/flexodeal_0698e3d/ATTRIBUTION.md",
        "tests/fixtures/geomechanics/norsand4ai.ATTRIBUTION.md",
        "tests/fixtures/heidlauf_roehrle_2014/continuum_manifest.json",
        "tests/data/skeletal_muscle/thermal/ATTRIBUTION.md",
        "tests/data/skeletal_muscle/thermal/gagnon_2025.xlsx",
    ):
        assert (extracted_sdist / path).read_bytes() == (ROOT / path).read_bytes(), path
