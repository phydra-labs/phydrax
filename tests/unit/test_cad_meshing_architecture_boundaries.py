#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Architectural boundary gates between standalone CAD (Layer 1) and meshing (Layer 2)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from tools.check_import_boundaries import (
    cad_meshing_cpp_boundary_errors,
    cad_meshing_python_boundary_errors,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _write(root: Path, relative: str, text: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _seed_valid_cpp_fixture(root: Path) -> None:
    _write(
        root,
        "native/meshcore/CMakeLists.txt",
        """\
set(PHX_GEOM_BASE_SOURCES
  src/base.cpp
)
set(PHX_GEOM_BASE_HEADERS
  include/phx_geom_base.h
  src/base.hpp
)
set(PHX_CADCORE_SOURCES)
set(PHX_CADCORE_HEADERS
  include/phx_cadcore.h
)
set(PHX_MESHCORE_SOURCES
  src/mesh.cpp
)
set(PHX_MESHCORE_HEADERS
  include/phx_meshcore.h
  include/phydrax_meshcore.h
  src/mesh.hpp
)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/cad.cmake")
""",
    )
    _write(
        root,
        "native/meshcore/cmake/cad.cmake",
        """\
list(APPEND PHX_CADCORE_SOURCES src/cad.cpp)
list(APPEND PHX_CADCORE_HEADERS
  src/cad.hpp
)
""",
    )
    _write(
        root,
        "native/meshcore/include/phx_geom_base.h",
        "#ifndef PHX_GEOM_BASE_H\n#define PHX_GEOM_BASE_H\n#include <stdint.h>\n#endif\n",
    )
    _write(
        root,
        "native/meshcore/src/base.hpp",
        '#include "phx_geom_base.h"\n// #include "phx_cadcore.h"\n',
    )
    _write(
        root,
        "native/meshcore/src/base.cpp",
        '#include "base.hpp"\n/* #include "phx_meshcore.h" */\n',
    )
    _write(
        root,
        "native/meshcore/include/phx_cadcore.h",
        '#include "phx_geom_base.h"\n',
    )
    _write(
        root,
        "native/meshcore/src/cad.hpp",
        '#include "base.hpp"\n#include "phx_cadcore.h"\n',
    )
    _write(
        root,
        "native/meshcore/src/cad.cpp",
        '#include "cad.hpp"\n',
    )
    _write(
        root,
        "native/meshcore/include/phx_meshcore.h",
        '#include "phx_cadcore.h"\n',
    )
    _write(
        root,
        "native/meshcore/include/phydrax_meshcore.h",
        '#include "phx_meshcore.h"\n',
    )
    _write(
        root,
        "native/meshcore/src/mesh.hpp",
        '#include "cad.hpp"\n#include "phx_meshcore.h"\n',
    )
    _write(
        root,
        "native/meshcore/src/mesh.cpp",
        '#include "mesh.hpp"\n',
    )


def _run_isolated_python(script: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{REPO_ROOT}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(REPO_ROOT)
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cpp_layer_include_dag_is_strictly_acyclic() -> None:
    assert cad_meshing_cpp_boundary_errors(REPO_ROOT) == ()


def test_cpp_layer_boundary_rejects_upward_include(tmp_path: Path) -> None:
    _seed_valid_cpp_fixture(tmp_path)
    assert cad_meshing_cpp_boundary_errors(tmp_path) == ()

    _write(
        tmp_path,
        "native/meshcore/src/base.cpp",
        '#include "base.hpp"\n#include "phx_cadcore.h"\n',
    )
    _write(
        tmp_path,
        "native/meshcore/src/cad.cpp",
        '#include "cad.hpp"\n#include "phx_meshcore.h"\n#include "mesh.hpp"\n',
    )
    _write(
        tmp_path,
        "native/meshcore/src/cad.hpp",
        '#include "base.hpp"\n#include "phydrax_meshcore.h"\n',
    )

    assert cad_meshing_cpp_boundary_errors(tmp_path) == (
        "cad-meshing-cpp-boundary:native/meshcore/src/base.cpp:2:phx_cadcore.h",
        "cad-meshing-cpp-boundary:native/meshcore/src/cad.cpp:2:phx_meshcore.h",
        "cad-meshing-cpp-boundary:native/meshcore/src/cad.cpp:3:mesh.hpp",
        "cad-meshing-cpp-boundary:native/meshcore/src/cad.hpp:2:phydrax_meshcore.h",
    )

    # Public header layering omission and overlapping layer declarations must fail closed.
    _seed_valid_cpp_fixture(tmp_path)
    _write(tmp_path, "native/meshcore/include/phx_cadcore.h", "#include <stdint.h>\n")
    assert cad_meshing_cpp_boundary_errors(tmp_path) == (
        "cad-meshing-cpp-boundary:native/meshcore/include/phx_cadcore.h:1:missing-include:phx_geom_base.h",
    )


def test_cpp_layer_boundary_rejects_missing_cmake_fragment(tmp_path: Path) -> None:
    _seed_valid_cpp_fixture(tmp_path)
    (tmp_path / "native/meshcore/cmake/cad.cmake").unlink()
    assert (
        "cad-meshing-cpp-boundary:native/meshcore/cmake/cad.cmake:1:missing-cmake-fragment"
        in cad_meshing_cpp_boundary_errors(tmp_path)
    )


def test_python_cad_meshing_boundary_rejects_reverse_import(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "phydrax/geometry/brep/_tessellation_bridge.py",
        (
            "import importlib\n\n\n"
            "def invoke_brep_tessellator() -> object:\n"
            '    return importlib.import_module("phydrax.meshing._brep_tessellation")\n'
        ),
    )
    _write(
        tmp_path,
        "phydrax/geometry/_ok.py",
        "from ._meshing_domain import MeshingDomain\n",
    )
    assert cad_meshing_python_boundary_errors(tmp_path) == ()

    _write(
        tmp_path,
        "phydrax/geometry/brep/_bad.py",
        (
            "from ...meshing._brep_tessellation import tessellate_brep_model\n"
            "import importlib\n\n\n"
            "def load() -> object:\n"
            '    return importlib.import_module("phydrax.meshing._surface_envelope")\n'
        ),
    )
    _write(
        tmp_path,
        "phydrax/interchange/_cad_bad.py",
        (
            "import importlib\n"
            "from ..meshing import _contracts\n\n\n"
            "def load() -> object:\n"
            '    return importlib.import_module("phydrax.meshing")\n'
        ),
    )
    _write(
        tmp_path,
        "phydrax/interchange/_healing/_bad_heal.py",
        "import phydrax.meshing._scope\n",
    )

    assert cad_meshing_python_boundary_errors(tmp_path) == (
        "cad-meshing-python-boundary:phydrax/geometry/brep/_bad.py:1:phydrax.meshing._brep_tessellation",
        "cad-meshing-python-boundary:phydrax/geometry/brep/_bad.py:6:phydrax.meshing._surface_envelope",
        "cad-meshing-python-boundary:phydrax/interchange/_cad_bad.py:2:phydrax.meshing",
        "cad-meshing-python-boundary:phydrax/interchange/_cad_bad.py:6:phydrax.meshing",
        "cad-meshing-python-boundary:phydrax/interchange/_healing/_bad_heal.py:1:phydrax.meshing._scope",
    )

    # Any non-allowlisted import inside _tessellation_bridge.py itself must also fail closed.
    _write(
        tmp_path,
        "phydrax/geometry/brep/_tessellation_bridge.py",
        (
            "import importlib\n\n\n"
            "def invoke_brep_tessellator() -> object:\n"
            '    importlib.import_module("phydrax.meshing._brep_tessellation")\n'
            '    return importlib.import_module("phydrax.meshing._other")\n'
        ),
    )
    assert (
        "cad-meshing-python-boundary:phydrax/geometry/brep/_tessellation_bridge.py:6:phydrax.meshing._other"
        in cad_meshing_python_boundary_errors(tmp_path)
    )


def test_python_cad_meshing_boundary_passes_on_repository() -> None:
    assert cad_meshing_python_boundary_errors(REPO_ROOT) == ()


def test_standalone_cad_workflow_never_imports_meshing(tmp_path: Path) -> None:
    script = f"""
import sys
from pathlib import Path
from phydrax import SpatialCoordinateContract
from phydrax.geometry.brep import boolean_brep, brep_box
from phydrax.interchange import (
    BRepHealingPolicy,
    CadImportPolicy,
    heal_brep_model,
    load_brep_archive,
    read_step,
    save_brep_archive,
    write_step,
)

work_dir = Path({str(tmp_path)!r})
contract = SpatialCoordinateContract.si()

box_a = brep_box(
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    coordinate_contract=contract,
    tessellation=None,
    source_id="standalone-box-a",
)
box_b = brep_box(
    (0.5, 0.0, 0.0),
    (1.5, 1.0, 1.0),
    coordinate_contract=contract,
    tessellation=None,
    source_id="standalone-box-b",
)

boolean_result = boolean_brep(box_a, box_b, "union")
union_model = boolean_result.model
assert union_model.tessellation is None
assert union_model.geometry is not None

step_path = work_dir / "union.step"
export_result = write_step(union_model, step_path)
assert export_result.path == step_path
import_result = read_step(
    step_path,
    CadImportPolicy(contract, tessellation=None),
    trusted_root=work_dir,
)
assert import_result.model.tessellation is None
assert import_result.model.geometry is not None

archive_path = work_dir / "union.phxbrep.zip"
save_brep_archive(union_model, archive_path)
restored = load_brep_archive(archive_path)
assert restored.tessellation is None
assert restored.model_id == union_model.model_id

healed, healing_evidence = heal_brep_model(
    union_model,
    BRepHealingPolicy(orient_face_senses=True, reverse_inverted_shells=True),
)
assert healed.tessellation is None
assert healing_evidence.healed_revision == healed.source_revision

meshing_modules = sorted(
    name
    for name in sys.modules
    if name == "phydrax.meshing" or name.startswith("phydrax.meshing.")
)
assert meshing_modules == [], f"Unexpected phydrax.meshing imports: {{meshing_modules}}"
"""
    completed = _run_isolated_python(script)
    assert completed.returncode == 0, (
        f"Standalone CAD subprocess failed (rc={completed.returncode}):\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )


def test_explicit_tessellation_bridge_loads_meshing_lazily() -> None:
    script = """
import sys
from phydrax import SpatialCoordinateContract
from phydrax.geometry.brep import BRepTessellationPolicy, brep_box

contract = SpatialCoordinateContract.si()

bare_box = brep_box(
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    coordinate_contract=contract,
    tessellation=None,
    source_id="bridge-bare-box",
)
assert bare_box.tessellation is None
loaded_before = sorted(
    name
    for name in sys.modules
    if name == "phydrax.meshing" or name.startswith("phydrax.meshing.")
)
assert loaded_before == [], f"Meshing loaded before tessellation request: {loaded_before}"

tessellated_box = brep_box(
    (0.0, 0.0, 0.0),
    (1.0, 1.0, 1.0),
    coordinate_contract=contract,
    tessellation=BRepTessellationPolicy(),
    source_id="bridge-tessellated-box",
)
assert tessellated_box.tessellation is not None
assert tessellated_box.tessellation.triangles.shape[0] > 0
assert "phydrax.meshing._brep_tessellation" in sys.modules
"""
    completed = _run_isolated_python(script)
    assert completed.returncode == 0, (
        f"Tessellation bridge subprocess failed (rc={completed.returncode}):\n"
        f"STDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
