#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import hashlib
import os
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax.applications.robotics._native_model import (
    RobotContactMaterialTable,
)
from phydrax.applications.robotics._urdf import (
    _triangulate_native_mesh,
    parse_urdf_file,
    parse_urdf_text,
    URDFCollisionPolicy,
    URDFImportError,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.spatial._sdf_subgrid import QuantizedSubgridSDFPlan
from phydrax.geometry import TriangleMesh
from phydrax.interchange._mesh_table import NativeCellBlock, NativeMeshData
from phydrax.interchange._report import AdapterStatus


_TWO_LINK = """
<robot name="arm">
  <link name="tool">
    <inertial>
      <origin xyz="0.1 0 0" rpy="0 0 0"/>
      <mass value="2"/>
      <inertia ixx="0.2" ixy="0" ixz="0" iyy="0.3" iyz="0" izz="0.4"/>
    </inertial>
  </link>
  <link name="base">
    <inertial>
      <mass value="5"/>
      <inertia ixx="1" ixy="0" ixz="0" iyy="1.1" iyz="0" izz="1.2"/>
    </inertial>
  </link>
  <joint name="shoulder" type="revolute">
    <parent link="base"/>
    <child link="tool"/>
    <origin xyz="0 0 1" rpy="0 0 0"/>
    <axis xyz="0 2 0"/>
    <limit lower="-1" upper="1.5" effort="20" velocity="3"/>
    <dynamics damping="0.25"/>
  </joint>
</robot>
"""


def _prepare(adaptation: Any) -> Any:
    prepared = adaptation.model.prepare()
    return prepared.bodies, prepared.graph, prepared.articulation, prepared.reference


def _link(name: str, *, body_mass: float = 1.0, inertia: str = "1 1 1") -> str:
    ixx, iyy, izz = inertia.split()
    return f"""
    <link name="{name}">
      <inertial>
        <mass value="{body_mass}"/>
        <inertia ixx="{ixx}" ixy="0" ixz="0" iyy="{iyy}" iyz="0" izz="{izz}"/>
      </inertial>
    </link>
    """


def test_urdf_lossless_adapter_preserves_model_and_neutral_kinematics() -> None:
    adaptation = parse_urdf_text(_TWO_LINK, root_policy="fixed_world")
    model = adaptation.model

    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.valid
    assert adaptation.report.negotiation.valid
    assert adaptation.report.target_id == model.model_id
    assert adaptation.evidence.target_id == model.model_id
    assert model.dimensions.length_unit.symbol == "m"
    assert model.dimensions.mass_unit.symbol == "kg"
    assert model.dimensions.time_unit.symbol == "s"
    assert model.body_names.names == ("base", "tool")
    assert model.joint_names.names == ("shoulder",)
    assert np.asarray(model.body_names.ids).dtype == np.dtype(np.int64)
    assert np.asarray(model.joint_names.ids).dtype == np.dtype(np.int64)
    assert np.allclose(np.asarray(model.particles.masses), [5.0, 2.0])
    assert np.allclose(
        np.asarray(model.bodies.inertia_body),
        np.asarray((np.diag([1.0, 1.1, 1.2]), np.diag([0.2, 0.3, 0.4]))),
    )
    assert model.joints.hinge is not None
    assert np.allclose(np.asarray(model.joints.hinge.reference_axes), [[0.0, 1.0, 0.0]])
    assert np.allclose(
        np.asarray(model.joints.hinge.reference_anchors), [[0.0, 0.0, 1.0]]
    )
    assert np.allclose(
        np.asarray(model.reference.position), [[0.0, 0.0, 0.0], [0.1, 0.0, 1.0]]
    )
    joint_evidence = adaptation.evidence.joints[0]
    assert joint_evidence.lower_limit == -1.0
    assert joint_evidence.upper_limit == 1.5
    assert joint_evidence.effort_limit == 20.0
    assert joint_evidence.velocity_limit == 3.0
    assert joint_evidence.damping == 0.25
    assert model.damping is not None
    assert np.allclose(np.asarray(model.damping.damping), [0.25])
    assert model.stops is None
    assert model.motors is None
    assert model.collision is None

    _, _, articulation, reference = _prepare(adaptation)
    assert articulation.nq == articulation.nv == 1
    zero = articulation.forward_kinematics(articulation.zero_configuration())
    assert zero.finite
    assert jnp.allclose(zero.bodies.position, reference.position)
    assert jnp.allclose(zero.bodies.orientation, reference.orientation)


def test_urdf_fixed_joint_lowering_preserves_reference_position() -> None:
    text = f"""
    <robot name="frames">
      {_link("base")}
      <link name="child">
        <inertial>
          <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/>
          <mass value="2"/>
          <inertia ixx="1" ixy="0" ixz="0" iyy="2" iyz="0" izz="2.5"/>
        </inertial>
      </link>
      <joint name="mount" type="fixed">
        <parent link="base"/>
        <child link="child"/>
        <origin xyz="2 0 0" rpy="0 0 1.5707963267948966"/>
      </joint>
    </robot>
    """
    adaptation = parse_urdf_text(text, root_policy="fixed_world")
    child_id = int(adaptation.model.body_names.id_for_name("child"))

    assert np.allclose(
        np.asarray(adaptation.model.reference.position)[child_id],
        [2.0, 1.0, 0.0],
        atol=1.0e-14,
    )
    assert np.allclose(
        np.asarray(adaptation.model.reference.orientation)[child_id],
        [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)],
        atol=1.0e-14,
    )
    assert np.allclose(
        np.asarray(adaptation.model.bodies.inertia_body)[child_id],
        np.diag([2.0, 1.0, 2.5]),
        atol=1.0e-14,
    )
    child = next(item for item in adaptation.evidence.links if item.name == "child")
    assert child.com_in_link_frame_m == (1.0, 0.0, 0.0)
    assert child.link_frame_in_body_m == (-1.0, -0.0, -0.0)
    frames = adaptation.model.frames
    child_frame = int(frames.names.id_for_name("child"))
    assert int(np.asarray(frames.body_ids)[child_frame]) == child_id
    assert np.allclose(np.asarray(frames.translation)[child_frame], [-1.0, 0.0, 0.0])


def test_urdf_input_order_does_not_change_canonical_ids() -> None:
    first = parse_urdf_text(_TWO_LINK, root_policy="fixed_world")
    second = parse_urdf_text(_TWO_LINK, root_policy="fixed_world")

    assert first.model.body_names.name_to_id == second.model.body_names.name_to_id
    assert first.model.joint_names.name_to_id == second.model.joint_names.name_to_id
    assert first.model.model_id == second.model.model_id
    assert first.evidence.evidence_id == second.evidence.evidence_id
    assert first.report.report_id == second.report.report_id
    assert (
        first.report.negotiation.negotiation_id
        == second.report.negotiation.negotiation_id
    )


def test_robot_urdf_scenario_2() -> None:
    visual = _TWO_LINK.replace(
        '<inertial>\n      <mass value="5"/>',
        '<visual><geometry><box size="1 1 1"/></geometry></visual>\n    <inertial>\n      <mass value="5"/>',
    )
    optional = parse_urdf_text(visual, root_policy="fixed_world")
    assert optional.report.status == AdapterStatus.DECLARED_LOSS
    assert optional.report.valid
    assert len(optional.report.losses) == 1
    assert optional.report.losses[0].path == "/robot/links/base/visual/0"
    assert not optional.report.losses[0].changes_interpretation

    collision = visual.replace("visual", "collision")
    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(collision, root_policy="fixed_world")
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert caught.value.report is not None
    assert not caught.value.report.valid
    assert caught.value.evidence is not None

    waived = parse_urdf_text(
        collision,
        root_policy="fixed_world",
        waived_loss_paths=("/robot/links/base/collision/0",),
    )
    assert waived.report.status == AdapterStatus.DECLARED_LOSS
    assert waived.report.valid
    assert len(waived.report.negotiation.waived_losses) == 1
    assert waived.report.negotiation.waived_losses[0].path == (
        "/robot/links/base/collision/0"
    )
    assert len(waived.report.waivers) == 1
    for unsafe in (
        '<!DOCTYPE robot [<!ENTITY secret SYSTEM "file:///etc/passwd">]><robot name="x">&secret;</robot>',
        '<?xml-stylesheet href="http://example.test/a.xsl"?><robot name="x"/>',
        '<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="x">'
        + _link("base")
        + '<xacro:include filename="other.xacro"/></robot>',
        '<robot name="x">'
        + _link("base")
        + '<gazebo><plugin filename="controller.so"/></gazebo></robot>',
        '<robot name="x">'
        + _link("base")
        + '<visual><mesh filename="https://example.test/mesh.stl"/></visual></robot>',
    ):
        with pytest.raises(URDFImportError) as caught:
            parse_urdf_text(unsafe, root_policy="fixed_world")
        assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    for joint_type in ("screw", "unknown"):
        text = f"""
    <robot name="unsupported">
      {_link("base")}
      {_link("child")}
      <joint name="j" type="{joint_type}">
        <parent link="base"/><child link="child"/>
      </joint>
    </robot>
    """
        with pytest.raises(URDFImportError) as caught:
            parse_urdf_text(text, root_policy="fixed_world")
        assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_file_resolver_normalizes_within_root_and_rejects_traversal(
    tmp_path: Path,
) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    source = allowed / "arm.urdf"
    source.write_text(_TWO_LINK, encoding="utf-8")
    outside = tmp_path / "outside.urdf"
    outside.write_text(_TWO_LINK, encoding="utf-8")

    loaded = parse_urdf_file(
        "./arm.urdf", allowed_root=allowed, root_policy="fixed_world"
    )
    assert loaded.evidence.source_path == str(source.resolve())
    assert loaded.evidence.source_bytes == _TWO_LINK.encode("utf-8")
    assert (
        loaded.evidence.source_content_sha256
        == hashlib.sha256(loaded.evidence.source_bytes).hexdigest()
    )
    assert loaded.evidence.resource_manifest.relative_components == ("arm.urdf",)
    assert loaded.evidence.resource_manifest.observed_nodes > 0

    with pytest.raises(URDFImportError) as caught:
        parse_urdf_file(
            "../outside.urdf", allowed_root=allowed, root_policy="fixed_world"
        )
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    with pytest.raises(URDFImportError) as network:
        parse_urdf_file(
            "https://example.test/arm.urdf",
            allowed_root=allowed,
            root_policy="fixed_world",
        )
    assert network.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_size_limit_is_enforced_for_text_and_files(tmp_path: Path) -> None:
    with pytest.raises(URDFImportError) as text_error:
        parse_urdf_text(_TWO_LINK, root_policy="fixed_world", max_bytes=16)
    assert text_error.value.status == AdapterStatus.MALFORMED_SOURCE

    source = tmp_path / "arm.urdf"
    source.write_text(_TWO_LINK, encoding="utf-8")
    with pytest.raises(URDFImportError) as file_error:
        parse_urdf_file(
            source,
            allowed_root=tmp_path,
            root_policy="fixed_world",
            max_bytes=16,
        )
    assert file_error.value.status == AdapterStatus.MALFORMED_SOURCE


def test_urdf_calibration_frame_and_sensor_mapping_preserves_provider_identity() -> None:
    for body in (
        (
            '<link name="base"><inertial><mass value="1"/>'
            '<inertia ixx="-1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>'
            "</inertial></link>"
        ),
        (
            '<link name="base"><inertial><mass value="1"/>'
            '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="3"/>'
            "</inertial></link>"
        ),
        (
            '<link name="base"><inertial><mass value="0"/>'
            '<inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>'
            "</inertial></link>"
        ),
    ):
        with pytest.raises(URDFImportError) as caught:
            parse_urdf_text(
                f'<robot name="bad">{body}</robot>', root_policy="fixed_world"
            )
        assert caught.value.status == AdapterStatus.MALFORMED_SOURCE
    for topology in (
        """
        <joint name="ab" type="fixed"><parent link="a"/><child link="b"/></joint>
        <joint name="ba" type="fixed"><parent link="b"/><child link="a"/></joint>
        """,
        """
        <joint name="ab" type="fixed"><parent link="a"/><child link="b"/></joint>
        """,
    ):
        links = _link("a") + _link("b") + _link("c")
        with pytest.raises(URDFImportError) as caught:
            parse_urdf_text(
                f'<robot name="bad-tree">{links}{topology}</robot>',
                root_policy="fixed_world",
            )
        assert caught.value.status == AdapterStatus.INCONSISTENT_SOURCE


def test_urdf_refuses_incompatible_joint_and_link_structure() -> None:
    duplicate = f'<robot name="duplicate">{_link("same")}{_link("same")}</robot>'
    with pytest.raises(URDFImportError) as duplicate_error:
        parse_urdf_text(duplicate, root_policy="fixed_world")
    assert duplicate_error.value.status == AdapterStatus.INCONSISTENT_SOURCE

    malformed_limit = _TWO_LINK.replace('lower="-1"', 'lower="2"')
    with pytest.raises(URDFImportError) as limit_error:
        parse_urdf_text(malformed_limit, root_policy="fixed_world")
    assert limit_error.value.status == AdapterStatus.MALFORMED_SOURCE


def test_root_policy_is_required_and_never_implicitly_fixes_the_root() -> None:
    with pytest.raises(TypeError, match="root_policy"):
        # ty: ignore[missing-argument]
        parse_urdf_text(_TWO_LINK)

    fixed = parse_urdf_text(_TWO_LINK, root_policy="fixed_world")
    root_id = int(fixed.model.body_names.id_for_name(fixed.evidence.root_link))
    assert bool(np.asarray(fixed.model.bodies.fixed_mask)[root_id])
    assert fixed.evidence.root_policy == "fixed_world"
    assert "fixed_world" in fixed.evidence.execution_policy[-1]

    with pytest.raises(URDFImportError) as rejected:
        parse_urdf_text(_TWO_LINK, root_policy="reject_unpinned")
    assert rejected.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert "does not encode a world attachment" in str(rejected.value)


def test_xml_depth_node_attribute_and_loss_limits_fail_closed() -> None:
    deeply_nested = '<robot name="deep"><extension><a><b><c/></b></a></extension></robot>'
    cases = (
        (deeply_nested, {"max_depth": 4}),
        (_TWO_LINK, {"max_nodes": 2}),
        (_TWO_LINK, {"max_attributes": 0}),
        (
            _TWO_LINK.replace(
                '<inertial>\n      <mass value="5"/>',
                '<visual/>\n    <inertial>\n      <mass value="5"/>',
            ),
            {"max_losses": 0},
        ),
    )

    for text, limits in cases:
        with pytest.raises(URDFImportError) as caught:
            # ty: ignore[invalid-argument-type]
            parse_urdf_text(text, root_policy="fixed_world", **limits)
        assert caught.value.status == AdapterStatus.MALFORMED_SOURCE


def test_required_joint_limit_loss_cannot_be_waived() -> None:
    continuous = _TWO_LINK.replace('type="revolute"', 'type="continuous"')
    paths = (
        "/robot/joints/shoulder/limit/@lower",
        "/robot/joints/shoulder/limit/@upper",
    )

    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(
            continuous,
            root_policy="fixed_world",
            waived_loss_paths=paths,
        )

    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert caught.value.report is not None
    assert caught.value.report.negotiation.waived_losses == ()
    assert {loss.path for loss in caught.value.report.negotiation.unwaived_losses} == set(
        paths
    )


def test_urdf_file_symlinks_and_special_files_fail_closed(tmp_path: Path) -> None:
    if os.name != "posix":
        pytest.skip("FIFO source rejection requires POSIX named pipes.")
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    source = outside / "arm.urdf"
    source.write_text(_TWO_LINK, encoding="utf-8")
    (root / "file-link.urdf").symlink_to(source)
    (root / "directory-link").symlink_to(outside, target_is_directory=True)
    fifo = root / "stream.urdf"
    os.mkfifo(fifo)

    for path in ("file-link.urdf", "directory-link/arm.urdf", "stream.urdf"):
        with pytest.raises(URDFImportError) as caught:
            parse_urdf_file(
                path,
                allowed_root=root,
                root_policy="fixed_world",
            )
        assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_stale_urdf_loss_path_waiver_rejects() -> None:
    with pytest.raises(URDFImportError) as caught:
        parse_urdf_text(
            _TWO_LINK,
            root_policy="fixed_world",
            waived_loss_paths=("/robot/links/base/missing",),
        )
    assert caught.value.status == AdapterStatus.INCONSISTENT_SOURCE


def test_urdf_floating_root_policy_lowers_free_base() -> None:
    adaptation = parse_urdf_text(_TWO_LINK, root_policy="floating")
    model = adaptation.model

    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.valid
    assert adaptation.evidence.root_policy == "floating"
    assert not bool(np.any(np.asarray(model.bodies.fixed_mask)))
    assert "floating-base-reduced-tree" in model.manifest.capabilities
    semantics = {cap.semantic_id for cap in adaptation.report.capabilities}
    assert "robot.floating-root" in semantics
    assert "robot.velocity-limits" in semantics
    assert model.velocity_limits is not None
    np.testing.assert_allclose(np.asarray(model.velocity_limits.lower_velocity), [-3.0])
    np.testing.assert_allclose(np.asarray(model.velocity_limits.upper_velocity), [3.0])

    prepared = model.prepare()
    assert prepared.articulation.nq == 8
    assert prepared.articulation.nv == 7
    zero = prepared.articulation.zero_configuration()
    fk_zero = prepared.articulation.forward_kinematics(zero)
    assert fk_zero.finite
    assert jnp.allclose(fk_zero.bodies.position, prepared.reference.position)
    assert jnp.allclose(fk_zero.bodies.orientation, prepared.reference.orientation)

    q_moved = prepared.articulation.integrate_configuration(
        zero,
        jnp.asarray([0.5, -0.25, 0.75, 0.0, 0.0, 0.0, 0.2], dtype=jnp.float64),
        1.0,
    )
    fk_moved = prepared.articulation.forward_kinematics(q_moved)
    assert fk_moved.finite
    base_id = int(model.body_names.id_for_name("base"))
    np.testing.assert_allclose(
        np.asarray(fk_moved.bodies.position[base_id]),
        [0.5, -0.25, 0.75],
        atol=1.0e-12,
    )


def test_urdf_planar_and_floating_joints_lower_to_d6() -> None:
    planar_urdf = f"""
    <robot name="planar_bot">
      {_link("base", body_mass=4.0)}
      {_link("carriage", body_mass=1.5)}
      <joint name="plane_slide" type="planar">
        <parent link="base"/>
        <child link="carriage"/>
        <origin xyz="0 0 0.5" rpy="0 0 0"/>
        <axis xyz="0 2 0"/>
      </joint>
    </robot>
    """
    planar = parse_urdf_text(planar_urdf, root_policy="fixed_world")
    assert planar.report.status == AdapterStatus.LOSSLESS
    assert planar.report.valid
    assert planar.model.joints.d6 is not None
    assert planar.model.joints.d6.translation_mask == (True, True, False)
    assert planar.model.joints.d6.rotation_mode == "axial-1"
    np.testing.assert_allclose(
        np.asarray(planar.model.joints.d6.reference_frames[0, :, 2]),
        [0.0, 1.0, 0.0],
        atol=1.0e-14,
    )
    assert "d6-joint" in planar.model.manifest.capabilities
    assert "robot.d6-kinematics" in {
        cap.semantic_id for cap in planar.report.capabilities
    }

    prepared_planar = planar.model.prepare()
    assert prepared_planar.articulation.nq == 3
    assert prepared_planar.articulation.nv == 3
    q_planar = jnp.asarray([0.2, -0.3, 0.4], dtype=jnp.float64)
    fk_planar = prepared_planar.articulation.forward_kinematics(q_planar)
    assert fk_planar.finite
    carriage_id = int(planar.model.body_names.id_for_name("carriage"))
    # Local z aligns with world +y, so in-plane translations keep world y == 0.
    assert abs(float(fk_planar.bodies.position[carriage_id, 1])) < 1.0e-13
    np.testing.assert_allclose(
        np.linalg.norm(
            np.asarray(fk_planar.bodies.position[carriage_id]) - [0.0, 0.0, 0.5]
        ),
        np.hypot(0.2, -0.3),
        atol=1.0e-13,
    )

    floating_urdf = f"""
    <robot name="floating_joint_bot">
      {_link("base", body_mass=4.0)}
      {_link("payload", body_mass=1.2)}
      <joint name="free_link" type="floating">
        <parent link="base"/>
        <child link="payload"/>
        <origin xyz="0.3 0.2 0.1" rpy="0 0 0"/>
      </joint>
    </robot>
    """
    floating = parse_urdf_text(floating_urdf, root_policy="fixed_world")
    assert floating.report.status == AdapterStatus.LOSSLESS
    assert floating.model.joints.d6 is not None
    assert floating.model.joints.d6.translation_mask == (True, True, True)
    assert floating.model.joints.d6.rotation_mode == "spherical"
    prepared_floating = floating.model.prepare()
    assert prepared_floating.articulation.nq == 7
    assert prepared_floating.articulation.nv == 6
    fk_floating = prepared_floating.articulation.forward_kinematics(
        prepared_floating.articulation.zero_configuration()
    )
    assert fk_floating.finite
    assert jnp.allclose(fk_floating.bodies.position, prepared_floating.reference.position)


def test_urdf_mimic_friction_velocity_limits_and_honest_losses() -> None:
    xml = f"""
    <robot name="coupled_gripper">
      {_link("base", body_mass=4.0)}
      {_link("finger_left", body_mass=0.8)}
      {_link("finger_right", body_mass=0.8)}
      <joint name="j_lead" type="revolute">
        <parent link="base"/>
        <child link="finger_left"/>
        <origin xyz="0 0.1 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1.5" upper="1.5" effort="12" velocity="2.5"/>
        <dynamics damping="0.2" friction="0.4"/>
      </joint>
      <joint name="j_follow" type="revolute">
        <parent link="base"/>
        <child link="finger_right"/>
        <origin xyz="0 -0.1 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-3.0" upper="3.0" effort="12" velocity="5.0"/>
        <dynamics damping="0.1" friction="0.3"/>
        <mimic joint="j_lead" multiplier="-2.0" offset="0.15"/>
      </joint>
    </robot>
    """
    adaptation = parse_urdf_text(xml, root_policy="fixed_world")
    model = adaptation.model
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.losses == ()

    lead_id = int(model.joint_names.id_for_name("j_lead"))
    follow_id = int(model.joint_names.id_for_name("j_follow"))
    assert model.mimics is not None
    np.testing.assert_array_equal(
        np.asarray(model.mimics.follower_joint_ids), [follow_id]
    )
    np.testing.assert_array_equal(np.asarray(model.mimics.leader_joint_ids), [lead_id])
    np.testing.assert_allclose(np.asarray(model.mimics.multiplier), [-2.0])
    np.testing.assert_allclose(np.asarray(model.mimics.offset), [0.15])

    assert model.joint_friction is not None
    np.testing.assert_array_equal(
        np.asarray(model.joint_friction.joint_ids), [follow_id, lead_id]
    )
    np.testing.assert_allclose(np.asarray(model.joint_friction.dry_friction), [0.3, 0.4])

    assert model.velocity_limits is not None
    np.testing.assert_array_equal(
        np.asarray(model.velocity_limits.joint_ids), [follow_id, lead_id]
    )
    np.testing.assert_allclose(
        np.asarray(model.velocity_limits.lower_velocity), [-5.0, -2.5]
    )
    np.testing.assert_allclose(
        np.asarray(model.velocity_limits.upper_velocity), [5.0, 2.5]
    )

    evidence_by_name = {item.name: item for item in adaptation.evidence.joints}
    assert evidence_by_name["j_lead"].friction == pytest.approx(0.4)
    assert evidence_by_name["j_lead"].mimic_joint is None
    assert evidence_by_name["j_follow"].friction == pytest.approx(0.3)
    assert evidence_by_name["j_follow"].mimic_joint == "j_lead"
    assert evidence_by_name["j_follow"].mimic_multiplier == pytest.approx(-2.0)
    assert evidence_by_name["j_follow"].mimic_offset == pytest.approx(0.15)

    assert "mimic-coupling" in model.manifest.capabilities
    assert "joint-friction" in model.manifest.capabilities
    assert "velocity-limits" in model.manifest.capabilities
    semantics = {cap.semantic_id for cap in adaptation.report.capabilities}
    assert {
        "robot.mimic-coupling",
        "robot.joint-friction",
        "robot.velocity-limits",
    } <= semantics

    prepared = model.prepare()
    assert prepared.mimics is not None
    assert prepared.prepared_joint_friction is not None
    assert prepared.prepared_velocity_limits is not None

    # Unsupported elements still produce honest required losses.
    with_safety = xml.replace(
        '<dynamics damping="0.2" friction="0.4"/>',
        '<dynamics damping="0.2" friction="0.4"/>'
        '<safety_controller soft_lower_limit="-1" soft_upper_limit="1" k_position="1" k_velocity="1"/>',
    )
    with pytest.raises(URDFImportError) as safety_error:
        parse_urdf_text(with_safety, root_policy="fixed_world")
    assert safety_error.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert safety_error.value.report is not None
    assert any(
        "safety_controller" in loss.path for loss in safety_error.value.report.losses
    )

    with_mesh = xml.replace(
        '<link name="base">',
        '<link name="base"><collision><geometry><mesh filename="base.stl"/></geometry></collision>',
    )
    with pytest.raises(URDFImportError) as mesh_error:
        parse_urdf_text(with_mesh, root_policy="fixed_world")
    assert mesh_error.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_urdf_link_and_joint_xml_permutation_determinism() -> None:
    link_base = _link("base", body_mass=4.0)
    link_left = _link("left", body_mass=0.9)
    link_right = _link("right", body_mass=0.7)
    joint_a = """
      <joint name="alpha" type="revolute">
        <parent link="base"/>
        <child link="left"/>
        <origin xyz="0 0.2 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="10" velocity="3.5"/>
        <dynamics damping="0.15" friction="0.25"/>
      </joint>
    """
    joint_b = """
      <joint name="beta" type="revolute">
        <parent link="base"/>
        <child link="right"/>
        <origin xyz="0 -0.2 0" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
        <limit lower="-2" upper="2" effort="10" velocity="4.5"/>
        <dynamics damping="0.05" friction="0.35"/>
        <mimic joint="alpha" multiplier="1.5" offset="-0.1"/>
      </joint>
    """
    xml_first = (
        f'<robot name="perm">{link_base}{link_left}{link_right}{joint_a}{joint_b}</robot>'
    )
    xml_second = (
        f'<robot name="perm">{joint_b}{link_right}{link_base}{joint_a}{link_left}</robot>'
    )

    first = parse_urdf_text(xml_first, root_policy="floating")
    second = parse_urdf_text(xml_second, root_policy="floating")

    assert first.model.model_id == second.model.model_id
    assert first.model.body_names.name_to_id == second.model.body_names.name_to_id
    assert first.model.joint_names.name_to_id == second.model.joint_names.name_to_id
    assert first.model.mimics is not None and second.model.mimics is not None
    assert first.model.mimics.plan_id == second.model.mimics.plan_id
    assert (
        first.model.joint_friction is not None and second.model.joint_friction is not None
    )
    assert first.model.joint_friction.plan_id == second.model.joint_friction.plan_id
    assert (
        first.model.velocity_limits is not None
        and second.model.velocity_limits is not None
    )
    assert first.model.velocity_limits.plan_id == second.model.velocity_limits.plan_id


def test_urdf_mixed_floating_and_planar_joints_raises_structured_import_error() -> None:
    mixed_urdf = f"""
    <robot name="mixed_d6">
      {_link("base", body_mass=4.0)}
      {_link("carriage", body_mass=1.5)}
      {_link("payload", body_mass=1.0)}
      <joint name="plane_slide" type="planar">
        <parent link="base"/>
        <child link="carriage"/>
        <origin xyz="0 0 0.5" rpy="0 0 0"/>
        <axis xyz="0 0 1"/>
      </joint>
      <joint name="free_payload" type="floating">
        <parent link="base"/>
        <child link="payload"/>
        <origin xyz="0.5 0 0.5" rpy="0 0 0"/>
      </joint>
    </robot>
    """
    with pytest.raises(URDFImportError, match="D6-lowered joint kinds") as caught:
        parse_urdf_text(mixed_urdf, root_policy="fixed_world")
    assert caught.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # Two planar joints share one D6 signature and still lower cleanly.
    dual_planar_urdf = mixed_urdf.replace('type="floating"', 'type="planar"')
    dual = parse_urdf_text(dual_planar_urdf, root_policy="fixed_world")
    assert dual.report.status == AdapterStatus.LOSSLESS
    prepared = dual.model.prepare()
    assert prepared.articulation.nq == 6
    assert prepared.articulation.nv == 6


def _cube_mesh(half_extent: float = 0.2) -> TriangleMesh:
    h = half_extent
    verts = np.asarray(
        [
            [-h, -h, -h],
            [h, -h, -h],
            [h, h, -h],
            [-h, h, -h],
            [-h, -h, h],
            [h, -h, h],
            [h, h, h],
            [-h, h, h],
        ],
        dtype=np.float64,
    )
    faces = np.asarray(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [1, 2, 6],
            [1, 6, 5],
            [2, 3, 7],
            [2, 7, 6],
            [3, 0, 4],
            [3, 4, 7],
        ],
        dtype=np.int32,
    )
    return TriangleMesh(verts, faces)


def _l_prism_mesh() -> TriangleMesh:
    poly = np.asarray(
        [[0.0, 0.0], [0.4, 0.0], [0.4, 0.2], [0.2, 0.2], [0.2, 0.4], [0.0, 0.4]],
        dtype=np.float64,
    )
    bottom = np.column_stack((poly, np.full((6,), -0.1, dtype=np.float64)))
    top = np.column_stack((poly, np.full((6,), 0.1, dtype=np.float64)))
    verts = np.vstack((bottom, top))
    tris: list[tuple[int, int, int]] = [
        (0, 2, 1),
        (0, 3, 2),
        (0, 4, 3),
        (0, 5, 4),
        (6, 7, 8),
        (6, 8, 9),
        (6, 9, 10),
        (6, 10, 11),
    ]
    for idx in range(6):
        nxt = (idx + 1) % 6
        tris.append((idx, nxt, nxt + 6))
        tris.append((idx, nxt + 6, idx + 6))
    return TriangleMesh(verts, np.asarray(tris, dtype=np.int32))


def _write_ascii_stl(path: Path, mesh: TriangleMesh) -> None:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    lines = ["solid box"]
    for i0, i1, i2 in faces.tolist():
        v0, v1, v2 = verts[i0], verts[i1], verts[i2]
        n = np.cross(v1 - v0, v2 - v0)
        n = n / max(float(np.linalg.norm(n)), 1.0e-12)
        lines.append(f"  facet normal {n[0]:.12g} {n[1]:.12g} {n[2]:.12g}")
        lines.append("    outer loop")
        for v in (v0, v1, v2):
            lines.append(f"      vertex {v[0]:.12g} {v[1]:.12g} {v[2]:.12g}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid box")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _single_material_table() -> RobotContactMaterialTable:
    return RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8], dtype=np.float64),
        np.asarray([0.6], dtype=np.float64),
    )


def test_urdf_box_cylinder_and_se3_origin_collision_lowering() -> None:
    half_pi = 0.5 * float(np.pi)
    xml = f"""
    <robot name="shapes_arm">
      <link name="base">
        <inertial>
          <mass value="5.0"/>
          <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
        </inertial>
        <collision name="pedestal_cyl">
          <origin xyz="0 0 0.2" rpy="{half_pi} 0 0"/>
          <geometry><cylinder radius="0.06" length="0.3"/></geometry>
        </collision>
      </link>
      <link name="tool">
        <inertial>
          <origin xyz="0.1 0 0" rpy="0 0 {half_pi}"/>
          <mass value="2.0"/>
          <inertia ixx="0.2" ixy="0" ixz="0" iyy="0.3" iyz="0" izz="0.4"/>
        </inertial>
        <collision name="paddle_box">
          <origin xyz="0.3 0.1 -0.05" rpy="0 0 {half_pi}"/>
          <geometry><box size="0.4 0.2 0.1"/></geometry>
        </collision>
      </link>
      <joint name="shoulder" type="revolute">
        <parent link="base"/><child link="tool"/>
        <origin xyz="0 0 1" rpy="0 0 0"/>
        <axis xyz="0 1 0"/>
        <limit lower="-1" upper="1" effort="20" velocity="3"/>
      </joint>
    </robot>
    """
    policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0, "tool": 0},
        exclude_jointed_links=True,
    )
    adaptation = parse_urdf_text(xml, root_policy="fixed_world", collision=policy)
    model = adaptation.model
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.valid
    assert model.collision is not None
    assert "body-attached-convex-core-collision" in model.manifest.capabilities

    coll = model.collision
    assert coll.names.names == ("base/collision/0", "tool/collision/0")
    assert coll.kinds == (
        ArticulatedPrimitiveKind.CYLINDER,
        ArticulatedPrimitiveKind.BOX,
    )
    assert coll.convex_cores is not None
    assert coll.local_orientations is not None

    # Index 0: pedestal_cyl on base has rpy (+90 deg, 0, 0) -> q_x(+90 deg) = (sqrt(0.5), sqrt(0.5), 0, 0).
    np.testing.assert_allclose(
        np.asarray(coll.local_first[0]), [0.0, 0.0, 0.2], atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(coll.local_orientations[0]),
        [np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0],
        atol=1.0e-12,
    )
    # Index 1: Phydrax URDF body frame stays aligned with the link frame and translates
    # to COM (0.1, 0, 0), so paddle_box at (0.3, 0.1, -0.05) with rpy (0, 0, +90 deg)
    # sits at (0.2, 0.1, -0.05) with local orientation q_z(+90 deg).
    np.testing.assert_allclose(
        np.asarray(coll.local_first[1]), [0.2, 0.1, -0.05], atol=1.0e-12
    )
    np.testing.assert_allclose(
        np.asarray(coll.local_orientations[1]),
        [np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)],
        atol=1.0e-12,
    )

    # Cylinder core (index 0) packs (r, r, hh) = (0.06, 0.06, 0.15) along local Z;
    # Box core (index 1) packs half-extents (0.2, 0.1, 0.05).
    np.testing.assert_allclose(
        np.asarray(coll.convex_cores.half_extents[0]), [0.06, 0.06, 0.15], atol=1.0e-14
    )
    np.testing.assert_allclose(
        np.asarray(coll.convex_cores.half_extents[1]), [0.2, 0.1, 0.05], atol=1.0e-14
    )

    ev_by_name = {ev.source_name: ev for ev in adaptation.evidence.collisions}
    assert ev_by_name["paddle_box"].shape_kind == ArticulatedPrimitiveKind.BOX
    assert ev_by_name["paddle_box"].box_size_m == (0.4, 0.2, 0.1)
    assert ev_by_name["pedestal_cyl"].shape_kind == ArticulatedPrimitiveKind.CYLINDER
    assert ev_by_name["pedestal_cyl"].cylinder_length_m == pytest.approx(0.3)

    prepared = model.prepare()
    assert prepared.collision is not None
    assert prepared.collision.convex_cores is not None
    assert prepared.collision.local_orientations is not None


def test_urdf_mesh_collision_reject_convex_hull_and_subgrid_sdf(
    tmp_path: Path,
) -> None:
    cube = _cube_mesh(0.2)
    l_prism = _l_prism_mesh()
    mesh_xml = """
    <robot name="mesh_bot">
      <link name="base">
        <inertial>
          <mass value="4.0"/>
          <inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/>
        </inertial>
        <collision name="mesh_geom">
          <origin xyz="0.1 -0.2 0.3" rpy="0 0 0"/>
          <geometry><mesh filename="part.stl" scale="1.0 0.5 1.0"/></geometry>
        </collision>
      </link>
    </robot>
    """
    # 1) Default mesh_collision="reject" refuses unwaivably.
    reject_policy = URDFCollisionPolicy(_single_material_table(), {"base": 0})
    with pytest.raises(URDFImportError) as rejected:
        parse_urdf_text(
            mesh_xml,
            root_policy="fixed_world",
            collision=reject_policy,
            waived_loss_paths=("/robot/links/base/collision/0/geometry/mesh",),
        )
    assert rejected.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC

    # 2) Convex mesh with mesh_collision="convex-hull" lowers losslessly with scaling.
    hull_cube_policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="convex-hull",
        mesh_sources={"part.stl": cube},
    )
    adapted_cube = parse_urdf_text(
        mesh_xml, root_policy="fixed_world", collision=hull_cube_policy
    )
    assert adapted_cube.report.status == AdapterStatus.LOSSLESS
    assert adapted_cube.report.losses == ()
    assert adapted_cube.model.collision is not None
    assert adapted_cube.model.collision.kinds == (
        ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
    )
    # Scaled cube half-extents (0.2, 0.1, 0.2) -> bounding radius sqrt(0.04+0.01+0.04) = 0.3.
    assert float(adapted_cube.model.collision.radii[0]) == pytest.approx(0.3, rel=1e-12)
    assert (
        adapted_cube.evidence.collisions[0].shape_kind
        == ArticulatedPrimitiveKind.CONVEX_POLYTOPE
    )
    assert adapted_cube.evidence.collisions[0].mesh_filename == "part.stl"
    assert adapted_cube.model.prepare().collision is not None

    # 3) Non-convex L-prism with mesh_collision="convex-hull" records explicit AdapterLoss.
    hull_concave_policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="convex-hull",
        mesh_sources={"part.stl": l_prism},
    )
    adapted_concave = parse_urdf_text(
        mesh_xml, root_policy="fixed_world", collision=hull_concave_policy
    )
    assert adapted_concave.report.status == AdapterStatus.DECLARED_LOSS
    assert adapted_concave.report.valid
    assert any(
        loss.path == "/robot/links/base/collision/0/geometry/mesh"
        and loss.category == "transformed"
        and loss.changes_interpretation
        for loss in adapted_concave.report.losses
    )

    # 4) Non-convex L-prism with mesh_collision="subgrid-sdf" lowers losslessly to SUBGRID_SDF.
    sdf_policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="subgrid-sdf",
        mesh_sources={"part.stl": l_prism},
        subgrid_sdf_plan=QuantizedSubgridSDFPlan(coarse_dims=(6, 6, 6), subgrid_size=2),
    )
    adapted_sdf = parse_urdf_text(
        mesh_xml, root_policy="fixed_world", collision=sdf_policy
    )
    assert adapted_sdf.report.status == AdapterStatus.LOSSLESS
    assert adapted_sdf.model.collision is not None
    assert adapted_sdf.model.collision.kinds == (ArticulatedPrimitiveKind.SUBGRID_SDF,)
    assert len(adapted_sdf.model.collision.subgrid_sdfs) == 1
    assert adapted_sdf.model.collision.primitive_sdf_indices == (0,)
    assert (
        "body-attached-subgrid-sdf-collision" in adapted_sdf.model.manifest.capabilities
    )
    prep_sdf = adapted_sdf.model.prepare()
    assert prep_sdf.collision is not None
    assert len(prep_sdf.collision.subgrid_sdfs) == 1

    # 5) Bounded STL loading from disk via parse_urdf_file + path-traversal refusal.
    root = tmp_path / "assets"
    root.mkdir()
    _write_ascii_stl(root / "part.stl", cube)
    urdf_file = root / "mesh_bot.urdf"
    urdf_file.write_text(mesh_xml, encoding="utf-8")
    disk_policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="convex-hull",
        mesh_root=root,
    )
    from_disk = parse_urdf_file(
        urdf_file, allowed_root=root, root_policy="fixed_world", collision=disk_policy
    )
    assert from_disk.report.status == AdapterStatus.LOSSLESS
    assert from_disk.model.collision is not None
    assert from_disk.model.collision.kinds == (ArticulatedPrimitiveKind.CONVEX_POLYTOPE,)

    escape_xml = mesh_xml.replace("part.stl", "../outside.stl")
    with pytest.raises(URDFImportError) as escape_err:
        parse_urdf_text(escape_xml, root_policy="fixed_world", collision=disk_policy)
    assert escape_err.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC


def test_urdf_mesh_trusted_root_checked_before_exists_probe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M8: out-of-root mesh paths must be rejected before probing Path.exists()."""
    root = tmp_path / "trusted"
    sub = root / "robots"
    sub.mkdir(parents=True)
    outside = tmp_path / "secret.stl"
    outside.write_text("solid s\nendsolid s\n", encoding="utf-8")

    abs_root = Path(os.path.abspath(root))
    probed_outside: list[Path] = []
    real_exists = Path.exists

    def guarded_exists(self_path: Path) -> bool:
        normalized = Path(os.path.abspath(self_path))
        if not normalized.is_relative_to(abs_root):
            probed_outside.append(normalized)
        return real_exists(self_path)

    monkeypatch.setattr(Path, "exists", guarded_exists)
    policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="convex-hull",
        mesh_root=root,
    )
    for bad_mesh in ("../../secret.stl", str(outside)):
        xml = f"""
        <robot name="escape_bot">
          <link name="base">
            <inertial>
              <mass value="1"/>
              <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
            </inertial>
            <collision>
              <geometry>
                <mesh filename="{bad_mesh}"/>
              </geometry>
            </collision>
          </link>
        </robot>
        """
        urdf_file = sub / "bot.urdf"
        urdf_file.write_text(xml, encoding="utf-8")
        with pytest.raises(URDFImportError) as err:
            parse_urdf_file(
                urdf_file, allowed_root=root, root_policy="fixed_world", collision=policy
            )
        assert err.value.status == AdapterStatus.UNSUPPORTED_REQUIRED_SEMANTIC
    assert probed_outside == []


def test_urdf_mesh_out_of_bounds_face_vertex_index_raises_malformed_source(
    tmp_path: Path,
) -> None:
    """M8: out-of-bounds face vertex indices raise URDFImportError(MALFORMED_SOURCE)."""
    verts = np.asarray(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    # Dense block with index >= vertex_count.
    bad_dense = NativeMeshData(
        verts,
        (NativeCellBlock("triangle", np.asarray([[0, 1, 9]], dtype=np.int32)),),
    )
    with pytest.raises(URDFImportError) as dense_err:
        _triangulate_native_mesh(bad_dense, "/mesh")
    assert dense_err.value.status == AdapterStatus.MALFORMED_SOURCE

    # Ragged polygon block with negative vertex index.
    bad_ragged = NativeMeshData(
        verts,
        (
            NativeCellBlock(
                "polygon",
                np.asarray([0, 1, -1], dtype=np.int32),
                offsets=np.asarray([3], dtype=np.int32),
            ),
        ),
    )
    with pytest.raises(URDFImportError) as ragged_err:
        _triangulate_native_mesh(bad_ragged, "/mesh")
    assert ragged_err.value.status == AdapterStatus.MALFORMED_SOURCE

    # End-to-end malformed OFF mesh loaded through parse_urdf_file.
    root = tmp_path / "mesh_assets"
    root.mkdir()
    bad_off = root / "bad.off"
    bad_off.write_text(
        "OFF\n4 1 0\n0 0 0\n1 0 0\n0 1 0\n0 0 1\n3 0 1 12\n",
        encoding="utf-8",
    )
    xml = """
    <robot name="bad_mesh_bot">
      <link name="base">
        <inertial>
          <mass value="1"/>
          <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
        </inertial>
        <collision>
          <geometry>
            <mesh filename="bad.off"/>
          </geometry>
        </collision>
      </link>
    </robot>
    """
    urdf_file = root / "bad.urdf"
    urdf_file.write_text(xml, encoding="utf-8")
    policy = URDFCollisionPolicy(
        _single_material_table(),
        {"base": 0},
        mesh_collision="convex-hull",
        mesh_root=root,
    )
    with pytest.raises(URDFImportError) as off_err:
        parse_urdf_file(
            urdf_file, allowed_root=root, root_policy="fixed_world", collision=policy
        )
    assert off_err.value.status == AdapterStatus.MALFORMED_SOURCE
