#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import ctypes
import hashlib
import stat
import zipfile
from typing import Any

import pytest

from phydrax._external_runtime import ExternalRuntimeError
from phydrax.interchange import ResourceReadError
from phydrax.interchange.fmi import FMICoSimulationSession, inspect_fmu
from phydrax.interchange.fmi._ctypes_loader import (
    fmi2Boolean,
    fmi_host_platform,
    fmi_platform_candidates,
)
from tests._support.fmi import compile_specimen, package_fmu, SPECIMENS


@pytest.fixture(scope="module")
def compiled_fmu(tmp_path_factory: Any) -> Any:
    root = tmp_path_factory.mktemp("real-energy-fmu").resolve()
    library = compile_specimen(root, "energy_accumulator")
    return package_fmu(
        root,
        library,
        (SPECIMENS / "energy_accumulator.xml").read_text(encoding="utf-8"),
        "energy.fmu",
    )


def test_real_fmu_integration_event_and_actual_state_restore(compiled_fmu: Any) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={"u": 3.0, "gain": 2.0, "label": "qualification"},
    ) as session:
        assert session.get_values(("label",)) == {"label": "qualification"}
        first = session.advance(0.25)
        assert first.reached_time == 0.25 and not first.early_return
        assert session.get_values(("x",))["x"] == pytest.approx(1.5)
        state = session.save_state()
        event = session.advance(1)
        assert event.status == "discard" and event.early_return and not event.terminated
        assert event.reached_time == 0.5
        assert session.get_values(("x", "event_done")) == {"x": -3.0, "event_done": True}
        session.restore_state(state)
        assert session.time == 0.25
        assert session.get_values(("x", "event_done")) == {"x": 1.5, "event_done": False}
        session.advance(0.4)
        assert session.get_values(("x",))["x"] == pytest.approx(2.4)
        session.free_state(state)
        session.set_values({"u": 1.0})
        session.advance(0.5)
        session.advance(0.75)
        assert session.get_values(("x",))["x"] == pytest.approx(-2.1)
    assert session.closed
    assert session.artifact.status == "complete"
    with pytest.raises(RuntimeError, match="closed"):
        session.get_values(("x",))


def test_real_fmu_termination_and_parameter_lifecycle(compiled_fmu: Any) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={"u": 1.0, "stop_at_event": True},
    ) as session:
        with pytest.raises(ValueError, match="not settable at this lifecycle phase"):
            session.set_values({"gain": 2.0})
        with pytest.raises(ValueError, match="requires a finite number"):
            session.set_values({"u": "2"})
        result = session.advance(1)
        assert result.terminated and result.reached_time == 0.5
        with pytest.raises(ValueError, match="active session and a finite later time"):
            session.advance(2)


def test_archive_pin_and_path_extraction_policy(tmp_path: Any) -> None:
    root = tmp_path.resolve()
    path = root / "bad.fmu"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "modelDescription.xml", (SPECIMENS / "energy_accumulator.xml").read_bytes()
        )
        archive.writestr("../outside", b"untrusted")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(
        ResourceReadError, match="Archive member path is not confined"
    ) as traversal:
        inspect_fmu(path.name, sha256=digest, trusted_root=root)
    assert traversal.value.reason == "policy"
    with pytest.raises(
        ResourceReadError, match="Archive member path is not confined"
    ) as session_traversal:
        FMICoSimulationSession(
            path.name,
            sha256=digest,
            trusted_root=root,
            license_id="LicenseRef-Test-Only",
        )
    assert session_traversal.value.reason == "policy"
    assert not (root.parent / "outside").exists()
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "modelDescription.xml", (SPECIMENS / "energy_accumulator.xml").read_bytes()
        )
        link = zipfile.ZipInfo("resources/link")
        link.create_system = 3
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(link, b"/etc/hosts")
    with pytest.raises(
        ResourceReadError, match="Archive symbolic links are disabled"
    ) as symbolic_link:
        inspect_fmu(
            path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            trusted_root=root,
        )
    assert symbolic_link.value.reason == "policy"
    with pytest.raises(ValueError, match="SHA-256 does not match its required pin"):
        inspect_fmu(path.name, sha256="0" * 64, trusted_root=root)


def test_xml_entities_and_archive_expansion_fail_before_runtime_import(
    tmp_path: Any,
) -> None:
    path = tmp_path.resolve() / "bad.fmu"
    valid_xml = (SPECIMENS / "energy_accumulator.xml").read_bytes()
    declaration_end = valid_xml.index(b"\n") + 1
    xml = (
        valid_xml[:declaration_end]
        + (
            b"<!DOCTYPE fmiModelDescription [<!ENTITY external "
            b'SYSTEM "file:///etc/hosts">]>\n'
        )
        + valid_xml[declaration_end:].replace(
            b'modelName="PhydraxEnergyAccumulator"',
            b'modelName="&external;"',
            1,
        )
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("modelDescription.xml", xml)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(
        ValueError, match="document types and entity declarations are forbidden"
    ):
        inspect_fmu(path.name, sha256=digest, trusted_root=path.parent)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            "modelDescription.xml", (SPECIMENS / "energy_accumulator.xml").read_bytes()
        )
        archive.writestr("resources/large", b"0" * 65536)
    with pytest.raises(ResourceReadError, match="byte limit") as expansion:
        inspect_fmu(
            path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            trusted_root=path.parent,
            max_unpacked_bytes=4096,
        )
    assert expansion.value.reason == "limit"


@pytest.mark.parametrize(
    ("system", "machine", "expected"),
    [
        ("darwin", "arm64", ("aarch64-darwin", "darwin64")),
        ("darwin", "x86_64", ("x86_64-darwin", "darwin64")),
        ("linux", "x86_64", ("x86_64-linux", "linux64")),
        ("linux", "aarch64", ("aarch64-linux", "linux64")),
        ("linux", "i686", ("x86-linux", "linux32")),
        ("win32", "AMD64", ("x86_64-windows", "win64")),
        ("win32", "ARM64", ("aarch64-windows", "win64")),
        ("win32", "x86", ("x86-windows", "win32")),
    ],
)
def test_fmi_platform_candidates_search_fmi202_before_legacy(
    system: str, machine: str, expected: tuple[str, ...]
) -> None:
    assert fmi_platform_candidates(system=system, machine=machine) == expected
    assert fmi_host_platform(system=system, machine=machine) == expected[0]
    assert ctypes.sizeof(fmi2Boolean) == ctypes.sizeof(ctypes.c_int32)


def test_real_fmu_legacy_platform_fallback_and_deterministic_build_evidence(
    tmp_path: Any,
) -> None:
    root = tmp_path.resolve()
    library = compile_specimen(root, "energy_accumulator")
    description = (SPECIMENS / "energy_accumulator.xml").read_text(encoding="utf-8")
    candidates = fmi_platform_candidates()
    assert len(candidates) == 2
    canonical_platform, legacy_platform = candidates
    canonical_path, canonical_digest = package_fmu(
        root, library, description, "canonical.fmu", platform=canonical_platform
    )
    legacy_path, legacy_digest = package_fmu(
        root, library, description, "legacy.fmu", platform=legacy_platform
    )

    with FMICoSimulationSession(
        legacy_path.name,
        sha256=legacy_digest,
        trusted_root=root,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={"u": 2.0, "gain": 3.0, "label": "legacy-utf8-λ"},
    ) as legacy_session:
        assert legacy_session.get_values(("label",)) == {"label": "legacy-utf8-λ"}
        step = legacy_session.advance(0.25)
        assert step.status == "ok" and step.reached_time == 0.25
        assert legacy_session.get_values(("x", "steps")) == {"x": 1.5, "steps": 1}
        legacy_artifact = legacy_session.artifact
        assert legacy_artifact.producer == "phydrax-fmi2"
        assert legacy_artifact.producer_version == "2.0"

    build_ids = []
    for _ in range(2):
        with FMICoSimulationSession(
            canonical_path.name,
            sha256=canonical_digest,
            trusted_root=root,
            license_id="LicenseRef-PHYDRA-Proprietary",
        ) as session:
            build_ids.append(session.artifact.build_id)
    assert build_ids[0] == build_ids[1]
    assert build_ids[0] != legacy_artifact.build_id


def test_real_fmu_strings_discard_status_and_multiple_states(compiled_fmu: Any) -> None:
    path, digest = compiled_fmu
    with pytest.raises(TypeError, match="NUL-free"):
        FMICoSimulationSession(
            path.name,
            sha256=digest,
            trusted_root=path.parent,
            license_id="LicenseRef-PHYDRA-Proprietary",
            start_values={"label": "bad\x00value"},
        )

    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={
            "u": 2.0,
            "gain": 1.5,
            "event_time": 0.4,
            "stop_at_event": False,
            "label": "",
        },
    ) as session:
        assert session.get_values(("label", "stop_at_event", "event_done")) == {
            "label": "",
            "stop_at_event": False,
            "event_done": False,
        }
        state_t0 = session.save_state()
        r1 = session.advance(0.2)
        assert r1.status == "ok" and not r1.early_return and not r1.terminated
        state_t1 = session.save_state()
        discard = session.advance(0.8)
        assert discard.status == "discard"
        assert discard.early_return
        assert not discard.terminated
        assert discard.reached_time == pytest.approx(0.4)
        assert session.get_values(("x", "event_done", "steps")) == {
            "x": pytest.approx(-1.2),
            "event_done": True,
            "steps": 2,
        }
        with pytest.raises(ExternalRuntimeError, match="Restore a saved FMU state"):
            session.advance(1.0)

        session.restore_state(state_t1)
        assert session.time == pytest.approx(0.2)
        assert session.get_values(("x", "event_done", "steps")) == {
            "x": pytest.approx(0.6),
            "event_done": False,
            "steps": 1,
        }
        session.restore_state(state_t0)
        assert session.time == pytest.approx(0.0)
        assert session.get_values(("x", "event_done", "steps")) == {
            "x": pytest.approx(0.0),
            "event_done": False,
            "steps": 0,
        }
        session.free_state(state_t1)
        session.free_state(state_t0)


@pytest.mark.parametrize(
    ("behavior", "message"),
    [
        (2, r"fmi2DoStep failed with FMI2 status 3"),
        (4, r"fmi2DoStep failed with FMI2 status 5"),
        (6, "invalid lastSuccessfulTime"),
        (7, "invalid Boolean status value"),
        (8, r"fmi2GetRealStatus failed with FMI2 status 2"),
    ],
)
def test_native_step_failure_can_restore_a_checkpoint(
    compiled_fmu: Any, behavior: int, message: str
) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={"u": 2.0},
    ) as session:
        session.advance(0.125)
        state = session.save_state()
        session.set_values({"step_behavior": behavior})
        with pytest.raises(ExternalRuntimeError, match=message):
            session.advance(0.25)
        with pytest.raises(ExternalRuntimeError, match="Restore a saved FMU state"):
            session.advance(0.25)

        session.restore_state(state)
        session.free_state(state)
        assert session.time == 0.125
        assert session.get_values(("x", "steps")) == {"x": 0.25, "steps": 1}
        session.set_values({"step_behavior": 1})
        step = session.advance(0.25)
        assert step.status == "warning" and not step.early_return
        assert session.get_values(("x", "steps")) == {"x": 0.5, "steps": 2}


@pytest.mark.parametrize(
    ("behavior", "status", "has_checkpoint", "cleanup"),
    [
        (2, 3, False, ""),
        (3, 4, True, ""),
        (5, 5, True, "Canceling the pending step also failed: fmi2CancelStep"),
    ],
)
def test_unrecoverable_native_step_closes_the_session(
    compiled_fmu: Any, behavior: int, status: int, has_checkpoint: bool, cleanup: str
) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
    ) as session:
        state = session.save_state() if has_checkpoint else None
        session.set_values({"step_behavior": behavior})
        with pytest.raises(
            ExternalRuntimeError, match=rf"fmi2DoStep failed with FMI2 status {status}"
        ) as failure:
            session.advance(0.25)
        if cleanup:
            assert cleanup in str(failure.value)
        assert "Native cleanup also failed" not in str(failure.value)
        assert session.closed and session.time == 0.0
        if state is not None:
            with pytest.raises(RuntimeError, match="closed"):
                session.restore_state(state)


def test_close_after_canceled_step_does_not_terminate_it(compiled_fmu: Any) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
    ) as session:
        session.save_state()
        session.set_values({"step_behavior": 4})
        with pytest.raises(
            ExternalRuntimeError, match="asynchronous steps are not supported"
        ):
            session.advance(0.25)
        assert not session.closed
    assert session.closed


def test_fmu_input_and_state_refusals_leave_the_session_usable(compiled_fmu: Any) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
    ) as session:
        state = session.save_state()
        session.free_state(state)
        with pytest.raises(ExternalRuntimeError, match="state token is no longer live"):
            session.restore_state(state)
        session.set_values({"u": 4.0})
        with pytest.raises(
            ExternalRuntimeError, match="step between setting and getting"
        ):
            session.get_values(("x",))
        session.advance(0.25)
        assert session.get_values(("x",)) == {"x": 1.0}


def test_fixed_step_refusal_can_be_followed_by_the_declared_size(tmp_path: Any) -> None:
    library = compile_specimen(tmp_path, "energy_accumulator")
    description = (SPECIMENS / "energy_accumulator.xml").read_text(encoding="utf-8")
    description = description.replace(
        'canHandleVariableCommunicationStepSize="true"',
        'canHandleVariableCommunicationStepSize="false"',
    )
    path, digest = package_fmu(tmp_path, library, description, "fixed.fmu")
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_values={"u": 2.0},
    ) as session:
        session.advance(0.125)
        with pytest.raises(
            ExternalRuntimeError, match="variable communication step sizes"
        ):
            session.advance(0.1875)
        assert session.time == 0.125
        session.advance(0.25)
        assert session.get_values(("x", "steps")) == {"x": 0.5, "steps": 2}


def test_fmi_reports_the_actual_double_precision_communication_time(
    compiled_fmu: Any,
) -> None:
    path, digest = compiled_fmu
    with FMICoSimulationSession(
        path.name,
        sha256=digest,
        trusted_root=path.parent,
        license_id="LicenseRef-PHYDRA-Proprietary",
        start_time=-1e20,
    ) as session:
        step = session.advance(1.0)
        assert step.status == "ok" and step.early_return and step.reached_time == 0.0
        # Another step uses the FMU's actual communication point, not 1.0.
        assert session.advance(0.25).reached_time == 0.25
