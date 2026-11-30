#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Compiled-MuJoCo adaptation: admitted mappings and fail-closed refusals.

Expected values are written from the MJCF fixture numbers with independent
axis-angle rotations, not from the adapter's own helpers.
"""

from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import jax
import numpy as np
import pytest

from phydrax import config as pxconfig
from phydrax.applications.robotics._mujoco_model import (
    _BodyFrames,
    _DEFAULT_EQ_SOLIMP,
    _DEFAULT_EQ_SOLREF,
    _DriveEntry,
    _equalities,
    _excluded_body_pairs,
    _GeomPairAdmission,
    _lower_armature_plan,
    _lower_drive_plan,
    _lower_friction_plan,
    _lower_geoms,
    _lower_mimic_equality_plan,
    _SourceNames,
    _SourceOptions,
    _WORLD_PLANE_OWNER,
    adapt_mujoco_model,
    mujoco_host_availability,
    MujocoActuatorMap,
    MujocoBodyMap,
    MujocoContactExclusion,
    MujocoGeomMap,
    MujocoGeomRole,
    MujocoJointMap,
    MujocoJointStopTransformation,
    MujocoModelAdaptationError,
    MujocoModelEvidence,
    MujocoNativeContactTransformation,
    MujocoSensorMap,
)
from phydrax.applications.robotics._native_model import (
    RobotContactMaterialTable,
    RobotNameIDMap,
)
from phydrax.interchange._report import AdapterStatus


_MUJOCO_AVAILABILITY = mujoco_host_availability()
_requires_mujoco = pytest.mark.skipif(
    not _MUJOCO_AVAILABILITY.available,
    reason=_MUJOCO_AVAILABILITY.reason or "optional mujoco provider is not installed",
)

_FIXTURES = (
    Path(__file__).resolve().parents[1] / "fixtures" / "robotics" / "native_mujoco"
)


@pytest.fixture(autouse=True)
def _float64() -> Iterator[None]:
    with pxconfig.context(pxconfig.NumericsConfig(enable_x64=True)):
        yield


def _mujoco() -> Any:
    return pytest.importorskip("mujoco")


def _compile(name: str, /) -> Any:
    return _mujoco().MjModel.from_xml_path(str(_FIXTURES / name))


def _axis_angle(axis: tuple[float, float, float], angle: float, /) -> np.ndarray:
    unit = np.asarray(axis, dtype=np.float64) / np.linalg.norm(axis)
    skew = np.asarray(
        [[0.0, -unit[2], unit[1]], [unit[2], 0.0, -unit[0]], [-unit[1], unit[0], 0.0]]
    )
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * skew @ skew


def _matrix(quaternion: Any, /) -> np.ndarray:
    w, x, y, z = np.asarray(quaternion, dtype=np.float64)
    return np.asarray(
        [
            [w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z],
        ]
    )


def _materials() -> RobotContactMaterialTable:
    return RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64), np.asarray([0.8]), np.asarray([0.6])
    )


def _body_index(adaptation: Any, name: str, /) -> int:
    return int(adaptation.model.body_names.id_for_name(name))


@_requires_mujoco
def test_smooth_fixture_maps_compiled_inertials_frames_and_offsets() -> None:
    adaptation = adapt_mujoco_model(_compile("arm_smooth.xml"))
    model = adaptation.model
    evidence = adaptation.evidence
    assert isinstance(evidence, MujocoModelEvidence)
    assert adaptation.report.valid
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert adaptation.report.target_id == model.model_id == evidence.target_id
    assert evidence.source_id.startswith("mujoco-mjb-sha256:")
    assert model.body_names.names == ("base", "fore", "tool", "upper")
    assert model.joint_names.names == ("shoulder", "slider", "weld/tool")

    rz = _axis_angle((0.0, 0.0, 1.0), np.pi / 4.0)
    rx = _axis_angle((1.0, 0.0, 0.0), np.pi / 6.0)
    ry = _axis_angle((0.0, 1.0, 0.0), np.pi / 2.0)
    upper_origin = np.asarray([0.0, 0.0, 0.6])
    fore_origin = upper_origin + rz @ np.asarray([0.3, 0.0, 0.0])
    tool_origin = fore_origin + rz @ np.asarray([0.2, 0.0, 0.0])
    expected = {
        "base": (4.0, (0.05, 0.05, 0.05), np.asarray([0.0, 0.0, 0.5]), np.eye(3)),
        "upper": (
            1.5,
            (0.002, 0.012, 0.011),
            upper_origin + rz @ np.asarray([0.15, 0.0, 0.0]),
            rz @ rx,
        ),
        "fore": (
            0.8,
            (0.001, 0.004, 0.0045),
            fore_origin + rz @ np.asarray([0.1, 0.01, 0.0]),
            rz,
        ),
        "tool": (
            0.2,
            (0.0001, 0.0001, 0.00005),
            tool_origin + rz @ ry @ np.asarray([0.0, 0.0, 0.02]),
            rz @ ry,
        ),
    }
    masses = np.asarray(model.particles.masses)
    inertia = np.asarray(model.bodies.inertia_com)
    position = np.asarray(model.reference.position)
    orientation = np.asarray(model.reference.orientation)
    for name, (mass, principal, com, rotation) in expected.items():
        index = _body_index(adaptation, name)
        assert masses[index] == pytest.approx(mass, abs=1e-15)
        np.testing.assert_allclose(inertia[index], np.diag(principal), atol=1e-15)
        np.testing.assert_allclose(position[index], com, atol=1e-12)
        np.testing.assert_allclose(_matrix(orientation[index]), rotation, atol=1e-12)
    assert bool(np.asarray(model.bodies.fixed_mask)[_body_index(adaptation, "base")])

    joints = {joint.name: joint for joint in evidence.joints}
    assert joints["shoulder"].qpos0 == pytest.approx(0.3)
    assert joints["shoulder"].kind == "hinge"
    np.testing.assert_allclose(joints["shoulder"].anchor, upper_origin, atol=1e-12)
    np.testing.assert_allclose(
        joints["shoulder"].axis, rz @ np.asarray([0.0, 1.0, 0.0]), atol=1e-12
    )
    assert joints["slider"].kind == "prismatic"
    np.testing.assert_allclose(joints["slider"].anchor, fore_origin, atol=1e-12)
    np.testing.assert_allclose(
        joints["slider"].axis, rz @ np.asarray([1.0, 0.0, 0.0]), atol=1e-12
    )
    assert joints["weld/tool"].kind == "fixed"
    assert joints["weld/tool"].mujoco_joint_id == -1

    prepared = model.prepare()
    qpos_address, dof_address, qpos0 = evidence.coordinate_map(prepared.articulation)
    by_qpos = dict(zip(qpos_address.tolist(), qpos0.tolist(), strict=True))
    assert by_qpos[joints["shoulder"].qpos_address] == pytest.approx(0.3)
    assert by_qpos[joints["slider"].qpos_address] == 0.0
    assert sorted(dof_address.tolist()) == [0, 1]

    frames = model.frames
    tip = frames.names.names.index("site:tip")
    assert int(np.asarray(frames.body_ids)[tip]) == _body_index(adaptation, "tool")
    np.testing.assert_allclose(
        np.asarray(frames.translation)[tip], [0.0, 0.0, 0.03], atol=1e-15
    )
    upper_frame = frames.names.names.index("body:upper")
    local = np.asarray(frames.local_transforms())[upper_frame]
    np.testing.assert_allclose(local[:3, :3], rx.T, atol=1e-12)
    np.testing.assert_allclose(
        local[:3, 3], rx.T @ np.asarray([-0.15, 0.0, 0.0]), atol=1e-12
    )


@_requires_mujoco
def test_smooth_fixture_maps_motor_order_clamps_damping_and_sensors() -> None:
    adaptation = adapt_mujoco_model(_compile("arm_smooth.xml"))
    model = adaptation.model
    evidence = adaptation.evidence
    assert isinstance(evidence, MujocoModelEvidence)
    assert model.actuator_names.names == ("shoulder_motor", "slider_motor")
    motors = model.motors
    assert motors is not None
    shoulder = int(model.joint_names.id_for_name("shoulder"))
    slider = int(model.joint_names.id_for_name("slider"))
    np.testing.assert_array_equal(np.asarray(motors.joint_ids), [shoulder, slider])
    np.testing.assert_allclose(np.asarray(motors.gear), [2.5, -1.5])
    np.testing.assert_allclose(np.asarray(motors.effort_limit), [2.0, np.inf])
    np.testing.assert_allclose(np.asarray(motors.command_lower), [-1.0, -2.0])
    np.testing.assert_allclose(np.asarray(motors.command_upper), [1.0, 3.0])
    damping = model.damping
    assert damping is not None
    coefficients = dict(
        zip(
            np.asarray(damping.joint_ids).tolist(),
            np.asarray(damping.damping).tolist(),
            strict=True,
        )
    )
    assert coefficients == {shoulder: pytest.approx(0.2), slider: pytest.approx(0.5)}
    assert model.stops is None
    assert model.collision is None
    assert evidence.integrator == "euler"
    assert evidence.timestep == pytest.approx(0.002)
    assert "eulerdamp" in evidence.disabled_flags
    assert evidence.contact_mode == "no-compiled-contact"
    sensors = {sensor.name: sensor for sensor in evidence.sensors}
    assert sensors["shoulder_q"].quantity == "joint-position"
    assert sensors["shoulder_q"].units == "rad"
    assert sensors["slider_v"].units == "m/s"
    assert sensors["slider_v"].stage == "velocity"
    assert sensors["tip_pos"].target == "site:tip"
    assert sensors["clock"].stage == "clock"


@_requires_mujoco
def test_compiled_identity_is_deterministic_and_model_is_provider_free() -> None:
    first = adapt_mujoco_model(_compile("arm_smooth.xml"))
    second = adapt_mujoco_model(_compile("arm_smooth.xml"))
    assert first.evidence.source_id == second.evidence.source_id
    assert first.model.model_id == second.model.model_id
    assert first.evidence.evidence_id == second.evidence.evidence_id
    for leaf in jax.tree_util.tree_leaves(first.model):
        assert not type(leaf).__module__.startswith("mujoco")


@_requires_mujoco
def test_contact_requires_explicit_declared_policy() -> None:
    with pytest.raises(MujocoModelAdaptationError, match="executes MuJoCo contact"):
        adapt_mujoco_model(_compile("arm_contact.xml"))
    excluded = adapt_mujoco_model(
        _compile("arm_contact.xml"),
        contact=MujocoContactExclusion("qualification without contact"),
    )
    assert excluded.model.collision is None
    losses = {loss.path: loss for loss in excluded.report.losses}
    assert losses["/contact"].category == "dropped"
    assert losses["/contact"].changes_interpretation
    assert excluded.report.valid


@_requires_mujoco
def test_native_contact_transformation_keeps_geometry_and_pair_filters() -> None:
    adaptation = adapt_mujoco_model(
        _compile("arm_contact.xml"),
        contact=MujocoNativeContactTransformation(
            _materials(), "declared native hard contact", default_material_id=0
        ),
    )
    collision = adaptation.model.collision
    assert collision is not None
    assert collision.names.names == ("foot_ball", "link_capsule")
    capsule = collision.names.names.index("link_capsule")
    ball = collision.names.names.index("foot_ball")
    assert int(collision.kinds[capsule]) == 1
    assert int(collision.kinds[ball]) == 0
    endpoints = {
        tuple(np.round(np.asarray(collision.local_first)[capsule], 12)),
        tuple(np.round(np.asarray(collision.local_second)[capsule], 12)),
    }
    assert endpoints == {(0.0, 0.0, 0.2), (0.0, 0.0, -0.2)}
    np.testing.assert_allclose(
        np.asarray(collision.local_first)[ball], [0.0, 0.0, -0.05], atol=1e-15
    )
    np.testing.assert_allclose(np.asarray(collision.radii), [0.04, 0.03])
    assert collision.plane_names.names == ("floor",)
    np.testing.assert_allclose(np.asarray(collision.plane_normals), [[0.0, 0.0, 1.0]])
    np.testing.assert_allclose(np.asarray(collision.plane_offsets), [0.0], atol=1e-15)
    link = _body_index(adaptation, "link")
    foot = _body_index(adaptation, "foot")
    np.testing.assert_array_equal(
        np.asarray(collision.excluded_body_pairs), [sorted((link, foot))]
    )
    loss = {item.path: item for item in adaptation.report.losses}["/contact"]
    assert loss.category == "transformed"
    assert loss.changes_interpretation
    assert adaptation.report.valid
    assert adaptation.evidence.contact_mode == "native-inelastic-coulomb-hard-contact"


@_requires_mujoco
def test_limits_require_declared_stop_transformation_with_lifted_bounds() -> None:
    with pytest.raises(MujocoModelAdaptationError, match="joint limits"):
        adapt_mujoco_model(_compile("arm_limited.xml"))
    adaptation = adapt_mujoco_model(
        _compile("arm_limited.xml"),
        joint_stops=MujocoJointStopTransformation("declared hard stops"),
    )
    stops = adaptation.model.stops
    assert stops is not None
    bounds = {
        adaptation.model.joint_names.name_for_id(int(identifier)): (low, high)
        for identifier, low, high in zip(
            np.asarray(stops.joint_ids),
            np.asarray(stops.lower),
            np.asarray(stops.upper),
            strict=True,
        )
    }
    assert bounds["pivot"] == (pytest.approx(-0.75), pytest.approx(0.75))
    assert bounds["rail"] == (pytest.approx(-0.05), pytest.approx(0.1))
    loss = {item.path: item for item in adaptation.report.losses}["/joints/limits"]
    assert loss.category == "transformed"
    assert loss.changes_interpretation


_BASE = """
<mujoco>
  <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
  {option}
  <worldbody>
    <body name="base" pos="0 0 1">
      <inertial pos="0 0 0" mass="{base_mass}" diaginertia="0.1 0.1 0.1"/>
      <body name="link" pos="0 0 0">
        {joint}
        <inertial pos="0.1 0 0" mass="1" diaginertia="0.01 0.01 0.01"/>
        {geom}
      </body>
    </body>
    {world}
  </worldbody>
  {extra}
</mujoco>
"""


def _refusal_source(**overrides: str) -> str:
    fields = {
        "option": "",
        "base_mass": "2",
        "joint": '<joint name="hinge" type="hinge" axis="0 1 0"/>',
        "geom": "",
        "world": "",
        "extra": "",
    }
    fields.update(overrides)
    return _BASE.format(**fields)


@_requires_mujoco
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "joint": '<joint name="a" type="hinge" axis="0 1 0"/>'
                '<joint name="b" type="hinge" axis="1 0 0"/>'
            },
            "multiple joints",
        ),
        (
            {"joint": '<joint name="hinge" type="hinge" axis="0 1 0" stiffness="3"/>'},
            "passive joint springs",
        ),
        ({"base_mass": "0"}, "positive compiled mass"),
        (
            {
                "world": '<body name="other" pos="1 0 0"><inertial pos="0 0 0" '
                'mass="1" diaginertia="1 1 1"/></body>'
            },
            "Exactly one compiled body",
        ),
        ({"option": '<option density="1.2"/>'}, "Fluid"),
        (
            {"extra": '<actuator><motor joint="hinge" forcerange="-1 2"/></actuator>'},
            "asymmetric force range",
        ),
        (
            {"extra": '<equality><joint joint1="hinge"/></equality>'},
            "two mapped hinge or slide",
        ),
        (
            {
                "extra": '<tendon><fixed name="t">'
                '<joint joint="hinge" coef="1"/></fixed></tendon>'
            },
            "tendons",
        ),
        (
            {"extra": '<sensor><jointpos joint="hinge" noise="0.1"/></sensor>'},
            "noise",
        ),
        (
            {
                "extra": '<sensor><accelerometer site="s"/></sensor>',
                "geom": '<site name="s"/>',
            },
            "no native observation",
        ),
    ],
)
def test_unsupported_compiled_features_are_refused(
    overrides: dict[str, str], message: str
) -> None:
    model = _mujoco().MjModel.from_xml_string(_refusal_source(**overrides))
    with pytest.raises(MujocoModelAdaptationError, match=message):
        adapt_mujoco_model(model)


@_requires_mujoco
def test_colliding_box_is_refused_under_native_contact() -> None:
    model = _mujoco().MjModel.from_xml_string(
        _refusal_source(
            geom='<geom name="block" type="box" size="0.05 0.05 0.05"/>',
            world='<geom name="floor" type="plane" size="0 0 1"/>',
        )
    )
    with pytest.raises(MujocoModelAdaptationError, match="no native primitive"):
        adapt_mujoco_model(
            model,
            contact=MujocoNativeContactTransformation(
                _materials(), "declared", default_material_id=0
            ),
        )


@_requires_mujoco
def test_damper_disabled_in_source_is_not_executed_natively() -> None:
    model = _mujoco().MjModel.from_xml_string(
        _refusal_source(
            option='<option><flag damper="disable"/></option>',
            joint='<joint name="hinge" type="hinge" axis="0 1 0" damping="0.4"/>',
        )
    )
    adaptation = adapt_mujoco_model(model)
    assert adaptation.model.damping is None
    assert not adaptation.evidence.damping_executed


@_requires_mujoco
def test_floating_base_ball_armature_friction_and_drives_lower() -> None:
    model = _mujoco().MjModel.from_xml_string(
        """
        <mujoco>
          <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
          <worldbody>
            <body name="torso" pos="0 0 1">
              <freejoint name="root_free"/>
              <inertial pos="0 0 0" mass="3" diaginertia="0.2 0.2 0.2"/>
              <body name="wrist_link" pos="0.2 0 0">
                <joint name="wrist" type="ball" armature="0.05"/>
                <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
                <body name="finger_link" pos="0.2 0 0">
                  <joint name="finger" type="hinge" axis="0 1 0"
                         armature="0.02" frictionloss="0.15"/>
                  <inertial pos="0.05 0 0" mass="0.4" diaginertia="0.01 0.01 0.01"/>
                </body>
              </body>
            </body>
          </worldbody>
          <actuator>
            <position name="finger_pd" joint="finger" kp="25" kv="2" forcerange="-5 5"/>
          </actuator>
        </mujoco>
        """
    )
    adaptation = adapt_mujoco_model(model)
    native = adaptation.model
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert not bool(np.any(np.asarray(native.bodies.fixed_mask)))
    assert native.joints.ball is not None
    assert native.armature is not None
    assert native.joint_friction is not None
    assert native.drives is not None
    assert native.drives.mode == "box-constrained"
    assert {
        "floating-base-reduced-tree",
        "ball-joint",
        "joint-armature",
        "joint-friction",
        "implicit-drives",
    } <= set(native.manifest.capabilities)
    prepared = native.prepare()
    assert prepared.articulation.nq == 12
    assert prepared.articulation.nv == 10
    assert prepared.prepared_armature is not None
    assert prepared.prepared_joint_friction is not None
    assert prepared.prepared_drives is not None


@_requires_mujoco
def test_connect_weld_and_linear_mimic_equalities_lower() -> None:
    model = _mujoco().MjModel.from_xml_string(
        """
        <mujoco>
          <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
          <worldbody>
            <body name="base" pos="0 0 1">
              <inertial pos="0 0 0" mass="4" diaginertia="0.2 0.2 0.2"/>
              <body name="left" pos="0 0.2 0">
                <joint name="j_lead" type="hinge" axis="0 0 1"/>
                <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
              </body>
              <body name="right" pos="0 -0.2 0">
                <joint name="j_follow" type="hinge" axis="0 0 1"/>
                <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
              </body>
            </body>
          </worldbody>
          <equality>
            <connect name="tie" body1="left" body2="right" anchor="0.1 0 0"/>
            <joint name="couple" joint1="j_follow" joint2="j_lead"
                   polycoef="0.1 2 0 0 0"/>
          </equality>
        </mujoco>
        """
    )
    adaptation = adapt_mujoco_model(model)
    native = adaptation.model
    assert adaptation.report.status == AdapterStatus.LOSSLESS
    assert native.loop_joints is not None
    assert native.mimics is not None
    assert {"closed-loop-bilateral", "mimic-coupling"} <= set(
        native.manifest.capabilities
    )
    prepared = native.prepare()
    assert prepared.prepared_loop_joints is not None
    assert prepared.mimics is not None

    nonlinear = _mujoco().MjModel.from_xml_string(
        """
        <mujoco>
          <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
          <worldbody>
            <body name="base" pos="0 0 1">
              <inertial pos="0 0 0" mass="4" diaginertia="0.2 0.2 0.2"/>
              <body name="left" pos="0 0.2 0">
                <joint name="j_lead" type="hinge" axis="0 0 1"/>
                <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
              </body>
              <body name="right" pos="0 -0.2 0">
                <joint name="j_follow" type="hinge" axis="0 0 1"/>
                <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
              </body>
            </body>
          </worldbody>
          <equality>
            <joint name="quad" joint1="j_follow" joint2="j_lead"
                   polycoef="0 1 0.5 0 0"/>
          </equality>
        </mujoco>
        """
    )
    with pytest.raises(MujocoModelAdaptationError, match="polycoef"):
        adapt_mujoco_model(nonlinear)


@_requires_mujoco
def test_pair_inventory_budget_is_checked_before_scanning() -> None:
    model = _compile("arm_contact.xml")
    policy = MujocoNativeContactTransformation(
        _materials(), "declared", default_material_id=0
    )
    with pytest.raises(MujocoModelAdaptationError, match="maximum_geom_pair_checks"):
        adapt_mujoco_model(model, contact=policy, maximum_geom_pair_checks=2)
    adaptation = adapt_mujoco_model(model, contact=policy, maximum_geom_pair_checks=3)
    assert adaptation.model.collision is not None


def test_mujoco_joint_map_admits_ball_and_free_kinds() -> None:
    ball = MujocoJointMap(
        "wrist",
        0,
        1,
        "ball",
        "torso",
        "arm",
        7,
        6,
        0.0,
        0.0,
        False,
        (0.0, 0.0),
        (0.0, 0.0, 0.5),
        (0.0, 0.0, 1.0),
    )
    free = MujocoJointMap(
        "root_free",
        0,
        0,
        "free",
        "world",
        "torso",
        0,
        0,
        0.0,
        0.0,
        False,
        (0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
    )
    assert ball.kind == "ball"
    assert free.kind == "free"
    with pytest.raises(ValueError, match="kind"):
        MujocoJointMap(
            "bad",
            0,
            0,
            "planar",  # ty: ignore[invalid-argument-type]
            "a",
            "b",
            0,
            0,
            0.0,
            0.0,
            False,
            (0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 1.0),
        )


def test_mujoco_armature_and_friction_lowering_helpers() -> None:
    assert _lower_armature_plan([]) is None
    assert _lower_armature_plan([(0, 0.0), (1, 0.0)]) is None
    arm = _lower_armature_plan([(3, 0.04), (1, 0.0), (0, 0.02)])
    assert arm is not None
    assert arm.joint_ids is not None
    np.testing.assert_array_equal(np.asarray(arm.joint_ids), [0, 3])
    np.testing.assert_allclose(np.asarray(arm.armature), [0.02, 0.04])
    with pytest.raises(MujocoModelAdaptationError, match="armature"):
        _lower_armature_plan([(0, -0.01)])

    assert _lower_friction_plan([]) is None
    assert _lower_friction_plan([(0, 0.0)]) is None
    fric = _lower_friction_plan([(2, 0.3), (0, 0.1)])
    assert fric is not None
    np.testing.assert_array_equal(np.asarray(fric.joint_ids), [0, 2])
    np.testing.assert_allclose(np.asarray(fric.dry_friction), [0.1, 0.3])
    with pytest.raises(MujocoModelAdaptationError, match="friction"):
        _lower_friction_plan([(0, -0.2)])


def test_mujoco_mimic_equality_lowering_helper() -> None:
    assert _lower_mimic_equality_plan([]) is None
    plan = _lower_mimic_equality_plan(
        [
            (3, 1, np.asarray([0.2, -1.5, 0.0, 0.0, 0.0], dtype=np.float64)),
            (2, 0, np.asarray([-0.1, 2.0, 0.0, 0.0, 0.0], dtype=np.float64)),
        ]
    )
    assert plan is not None
    np.testing.assert_array_equal(np.asarray(plan.follower_joint_ids), [2, 3])
    np.testing.assert_array_equal(np.asarray(plan.leader_joint_ids), [0, 1])
    np.testing.assert_allclose(np.asarray(plan.multiplier), [2.0, -1.5])
    np.testing.assert_allclose(np.asarray(plan.offset), [-0.1, 0.2])

    with pytest.raises(MujocoModelAdaptationError, match="polycoef"):
        _lower_mimic_equality_plan(
            [(1, 0, np.asarray([0.0, 1.0, 0.25, 0.0, 0.0], dtype=np.float64))]
        )
    with pytest.raises(MujocoModelAdaptationError, match="two distinct scalar"):
        _lower_mimic_equality_plan(
            [(1, -1, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64))]
        )
    with pytest.raises(MujocoModelAdaptationError, match="two distinct scalar"):
        _lower_mimic_equality_plan(
            [(1, 1, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64))]
        )
    with pytest.raises(MujocoModelAdaptationError, match="multiple mimic"):
        _lower_mimic_equality_plan(
            [
                (2, 0, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
                (2, 1, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
            ]
        )
    with pytest.raises(MujocoModelAdaptationError):
        _lower_mimic_equality_plan(
            [
                (0, 1, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
                (1, 0, np.asarray([0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)),
            ]
        )


def test_mujoco_drive_lowering_helper() -> None:
    assert _lower_drive_plan([]) is None
    unbounded = _lower_drive_plan(
        [
            _DriveEntry(
                "vel_j2",
                2,
                3.0,
                2.0,
                np.asarray([0.0, 0.0, -3.0, 0.0, 0.0], dtype=np.float64),
                False,
                np.asarray([0.0, 0.0], dtype=np.float64),
            ),
            _DriveEntry(
                "pos_j0",
                0,
                20.0,
                1.5,
                np.asarray([0.0, -20.0, -4.0, 0.0, 0.0], dtype=np.float64),
                False,
                np.asarray([0.0, 0.0], dtype=np.float64),
            ),
        ]
    )
    assert unbounded is not None
    assert unbounded.mode == "implicit-diagonal"
    np.testing.assert_array_equal(np.asarray(unbounded.joint_ids), [0, 2])
    np.testing.assert_allclose(np.asarray(unbounded.stiffness), [45.0, 0.0])
    np.testing.assert_allclose(np.asarray(unbounded.damping), [9.0, 12.0])
    assert np.all(np.isneginf(np.asarray(unbounded.effort_lower)))
    assert np.all(np.isposinf(np.asarray(unbounded.effort_upper)))

    bounded = _lower_drive_plan(
        [
            _DriveEntry(
                "neg_gear_pd",
                1,
                10.0,
                -2.0,
                np.asarray([0.0, -10.0, -1.0], dtype=np.float64),
                True,
                np.asarray([-3.0, 5.0], dtype=np.float64),
            )
        ]
    )
    assert bounded is not None
    assert bounded.mode == "box-constrained"
    np.testing.assert_allclose(np.asarray(bounded.stiffness), [40.0])
    np.testing.assert_allclose(np.asarray(bounded.damping), [4.0])
    np.testing.assert_allclose(np.asarray(bounded.effort_lower), [-10.0])
    np.testing.assert_allclose(np.asarray(bounded.effort_upper), [6.0])

    # Refusals: nonzero b0, positive bias, mismatched gain, duplicate joint.
    with pytest.raises(MujocoModelAdaptationError, match="unsupported affine bias"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "bad_b0",
                    0,
                    10.0,
                    1.0,
                    np.asarray([1.0, -10.0, 0.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                )
            ]
        )
    with pytest.raises(MujocoModelAdaptationError, match="nonpositive PD bias"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "pos_bias",
                    0,
                    10.0,
                    1.0,
                    np.asarray([0.0, 10.0, 0.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                )
            ]
        )
    with pytest.raises(MujocoModelAdaptationError, match="gain does not match"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "bad_gain",
                    0,
                    9.0,
                    1.0,
                    np.asarray([0.0, -10.0, 0.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                )
            ]
        )
    with pytest.raises(MujocoModelAdaptationError, match="Multiple implicit drive"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "d1",
                    0,
                    10.0,
                    1.0,
                    np.asarray([0.0, -10.0, 0.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                ),
                _DriveEntry(
                    "d2",
                    0,
                    5.0,
                    1.0,
                    np.asarray([0.0, -5.0, 0.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                ),
            ]
        )
    with pytest.raises(MujocoModelAdaptationError, match="control-range clamping"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "clamped_pd",
                    0,
                    10.0,
                    1.0,
                    np.asarray([0.0, -10.0, -1.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                    ctrl_clamped=True,
                )
            ]
        )
    with pytest.raises(MujocoModelAdaptationError, match="nonzero qpos0"):
        _lower_drive_plan(
            [
                _DriveEntry(
                    "offset_pos_pd",
                    0,
                    10.0,
                    1.0,
                    np.asarray([0.0, -10.0, -1.0], dtype=np.float64),
                    False,
                    np.asarray([0.0, 0.0], dtype=np.float64),
                    qpos0=0.3,
                )
            ]
        )
    # Pure velocity drives (b1 == 0) are unaffected by nonzero qpos0.
    vel_with_offset = _lower_drive_plan(
        [
            _DriveEntry(
                "offset_vel",
                0,
                4.0,
                1.0,
                np.asarray([0.0, 0.0, -4.0], dtype=np.float64),
                False,
                np.asarray([0.0, 0.0], dtype=np.float64),
                qpos0=0.3,
            )
        ]
    )
    assert vel_with_offset is not None
    np.testing.assert_allclose(np.asarray(vel_with_offset.damping), [4.0])


def _synthetic_frames(
    body_names: tuple[str, ...],
    positions: np.ndarray,
    orientations: np.ndarray,
    *,
    root_motion: str = "free",
) -> _BodyFrames:
    count = len(body_names)
    native_names = RobotNameIDMap(tuple(sorted(body_names[1:])))
    native_id = {
        index: int(native_names.id_for_name(body_names[index]))
        for index in range(1, count)
    }
    return _BodyFrames(
        root=1,
        root_motion="free" if root_motion == "free" else "fixed",
        parent=np.asarray([0, 0, 1][:count], dtype=np.int64),
        joint_count=np.zeros((count,), dtype=np.int64),
        position=positions,
        orientation=orientations,
        inertial_quaternion=np.tile(
            np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (count, 1)
        ),
        com_in_body=np.zeros((count, 3), dtype=np.float64),
        names=native_names,
        native_id=native_id,
        masses=np.ones((native_names.count,), dtype=np.float64),
        inertia=np.broadcast_to(np.eye(3), (native_names.count, 3, 3)).copy(),
        reference_position=positions[1:],
        reference_orientation=orientations[1:],
        maps=(),
    )


def test_mujoco_floating_base_world_plane_and_pair_filtering_helpers() -> None:
    # World plane (geom 0, body 0) + floating torso (geom 1, body 1) + child
    # leg (geom 2, body 2) with filterparent=True.
    frames = _synthetic_frames(
        ("world", "torso", "leg"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.5]]),
        np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (3, 1)),
        root_motion="free",
    )
    fake_model = SimpleNamespace(
        body_weldid=np.asarray([0, 1, 2], dtype=np.int64),
        geom_bodyid=np.asarray([0, 1, 2], dtype=np.int64),
        geom_pos=np.zeros((3, 3), dtype=np.float64),
        geom_quat=np.tile(np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64), (3, 1)),
        geom_size=np.asarray([[0.0, 0.0, 1.0], [0.1, 0.0, 0.0], [0.05, 0.0, 0.0]]),
    )
    names = _SourceNames(
        bodies=("world", "torso", "leg"),
        joints=(),
        actuators=(),
        geoms=("floor", "torso_ball", "leg_ball"),
        sites=(),
        sensors=(),
        losses=(),
    )
    policy = MujocoNativeContactTransformation(
        _materials(), "declared hard contact", default_material_id=0
    )
    roles: dict[int, tuple[MujocoGeomRole, str]] = {
        0: ("non-colliding", ""),
        1: ("non-colliding", ""),
        2: ("non-colliding", ""),
    }
    primitives, planes, owner = _lower_geoms(
        fake_model,
        policy,
        (0, 1, 2),
        names,
        ("plane", "sphere", "sphere"),
        frames,
        roles,
    )
    assert len(primitives) == 2
    assert len(planes) == 1
    assert owner[0] == _WORLD_PLANE_OWNER
    assert owner[1] == frames.native_id[1]
    assert owner[2] == frames.native_id[2]

    admission = _GeomPairAdmission(
        enabled=True,
        filterparent=True,
        geom_body=np.asarray([0, 1, 2], dtype=np.int64),
        geom_weld=np.asarray([0, 1, 2], dtype=np.int64),
        geom_parent_weld=np.asarray([0, 0, 1], dtype=np.int64),
        geom_plane=np.asarray([True, False, False], dtype=np.bool_),
        contype=np.asarray([1, 1, 1], dtype=np.int64),
        conaffinity=np.asarray([1, 1, 1], dtype=np.int64),
        excluded_signatures=frozenset(),
        explicit_pairs=frozenset(),
    )
    excluded = _excluded_body_pairs(admission, owner, fixed_root_id=None)
    assert excluded == [tuple(sorted((frames.native_id[1], frames.native_id[2])))]

    # Mixed geom-level plane filtering on one mobile body must refuse.
    mixed_admission = _GeomPairAdmission(
        enabled=True,
        filterparent=True,
        geom_body=np.asarray([0, 1, 1], dtype=np.int64),
        geom_weld=np.asarray([0, 1, 1], dtype=np.int64),
        geom_parent_weld=np.asarray([0, 0, 0], dtype=np.int64),
        geom_plane=np.asarray([True, False, False], dtype=np.bool_),
        contype=np.asarray([1, 1, 0], dtype=np.int64),
        conaffinity=np.asarray([1, 1, 0], dtype=np.int64),
        excluded_signatures=frozenset(),
        explicit_pairs=frozenset(),
    )
    with pytest.raises(MujocoModelAdaptationError, match="world planes"):
        _excluded_body_pairs(
            mixed_admission, {0: _WORLD_PLANE_OWNER, 1: 0, 2: 0}, fixed_root_id=None
        )

    # Mobile body completely excluded from world planes must refuse.
    plane_excluded_admission = _GeomPairAdmission(
        enabled=True,
        filterparent=True,
        geom_body=np.asarray([0, 1], dtype=np.int64),
        geom_weld=np.asarray([0, 1], dtype=np.int64),
        geom_parent_weld=np.asarray([0, 0], dtype=np.int64),
        geom_plane=np.asarray([True, False], dtype=np.bool_),
        contype=np.asarray([1, 2], dtype=np.int64),
        conaffinity=np.asarray([1, 2], dtype=np.int64),
        excluded_signatures=frozenset(),
        explicit_pairs=frozenset(),
    )
    with pytest.raises(MujocoModelAdaptationError, match="excludes mobile body"):
        _excluded_body_pairs(
            plane_excluded_admission, {0: _WORLD_PLANE_OWNER, 1: 0}, fixed_root_id=None
        )

    # Fixed root excluded from world planes matches native static-static rules.
    assert (
        _excluded_body_pairs(
            plane_excluded_admission, {0: _WORLD_PLANE_OWNER, 1: 0}, fixed_root_id=0
        )
        == []
    )


def test_mujoco_equality_validation_helpers() -> None:
    fake_mujoco: Any = ModuleType("fake_mujoco")
    fake_mujoco.mjtObj = SimpleNamespace(mjOBJ_EQUALITY=17, mjOBJ_BODY=1)
    fake_mujoco.mjtEq = SimpleNamespace(mjEQ_CONNECT=0, mjEQ_WELD=1, mjEQ_JOINT=2)
    fake_mujoco.mj_id2name = lambda model, obj_type, idx: model._eq_names[idx]
    q_z90 = np.asarray([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float64)
    frames = _synthetic_frames(
        ("world", "a", "b"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.2, 1.0], [0.0, -0.2, 1.0]]),
        np.asarray([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], q_z90]),
        root_motion="fixed",
    )
    names = _SourceNames(
        bodies=("world", "a", "b"),
        joints=(),
        actuators=(),
        geoms=(),
        sites=(),
        sensors=(),
        losses=(),
    )
    options = _SourceOptions(
        disabled=(),
        enabled=(),
        limits_executed=True,
        contact_enabled=True,
        damping_executed=True,
        frictionloss_executed=True,
        equality_executed=True,
        clamp_control=True,
        filterparent=True,
        gravity=np.asarray([0.0, 0.0, -9.81]),
        timestep=0.002,
        integrator="euler",
    )

    def _eq_model(
        eq_type: int,
        eq_data: np.ndarray,
        *,
        solref: np.ndarray = _DEFAULT_EQ_SOLREF,
        solimp: np.ndarray = _DEFAULT_EQ_SOLIMP,
        active_field: str = "eq_active0",
        active_value: bool = True,
    ) -> Any:
        fields: dict[str, Any] = {
            "neq": 1,
            "_eq_names": ("eq0",),
            "eq_objtype": np.asarray([1], dtype=np.int64),
            "eq_obj1id": np.asarray([1], dtype=np.int64),
            "eq_obj2id": np.asarray([2], dtype=np.int64),
            "eq_type": np.asarray([eq_type], dtype=np.int64),
            "eq_data": np.asarray([eq_data], dtype=np.float64),
            "eq_solref": np.asarray([solref], dtype=np.float64),
            "eq_solimp": np.asarray([solimp], dtype=np.float64),
        }
        if active_field:
            fields[active_field] = np.asarray([active_value], dtype=np.bool_)
        return SimpleNamespace(**fields)

    # Legacy eq_active=False must drop the equality rather than activating it.
    disabled_legacy = _eq_model(
        0,
        np.zeros((11,), dtype=np.float64),
        active_field="eq_active",
        active_value=False,
    )
    lowered_disabled = _equalities(fake_mujoco, disabled_legacy, names, frames, options)
    assert lowered_disabled.loop_edges == ()
    assert len(lowered_disabled.losses) == 1

    # Missing both eq_active0 and eq_active must refuse fail-closed.
    missing_active = _eq_model(0, np.zeros((11,), dtype=np.float64), active_field="")
    with pytest.raises(MujocoModelAdaptationError, match="eq_active0 nor eq_active"):
        _equalities(fake_mujoco, missing_active, names, frames, options)

    # Coincident connect equality succeeds; non-coincident anchors refuse.
    # World point (0.1, 0.2, 1.0): in a it is (0.1, 0, 0); in b (rotated +90 deg
    # about z from [0, -0.2, 1.0]), R_b^T @ [0.1, 0.4, 0] = [0.4, -0.1, 0].
    good_connect = np.zeros((11,), dtype=np.float64)
    good_connect[:3] = [0.1, 0.0, 0.0]
    good_connect[3:6] = [0.4, -0.1, 0.0]
    res_connect = _equalities(
        fake_mujoco, _eq_model(0, good_connect), names, frames, options
    )
    assert len(res_connect.loop_edges) == 1
    assert res_connect.loop_edges[0].kind == "ball"

    bad_connect = good_connect.copy()
    bad_connect[3:6] = [0.0, 0.0, 0.0]
    with pytest.raises(MujocoModelAdaptationError, match="do not coincide"):
        _equalities(fake_mujoco, _eq_model(0, bad_connect), names, frames, options)

    # Custom soft solref or solimp must refuse rather than silently hardening.
    with pytest.raises(MujocoModelAdaptationError, match="soft regularization"):
        _equalities(
            fake_mujoco,
            _eq_model(
                0,
                good_connect,
                solref=np.asarray([-100.0, -10.0], dtype=np.float64),
            ),
            names,
            frames,
            options,
        )
    with pytest.raises(MujocoModelAdaptationError, match="soft regularization"):
        _equalities(
            fake_mujoco,
            _eq_model(
                0,
                good_connect,
                solimp=np.asarray([0.2, 0.5, 0.01, 0.5, 2.0], dtype=np.float64),
            ),
            names,
            frames,
            options,
        )

    # Valid weld matching qpos0 (including negated double-cover quaternion).
    # anchor2 in body2 = (0, 0, 0) -> world (0, -0.2, 1.0); anchor1 in body1 =
    # (0, -0.4, 0.0); relquat = conj(q_a) * q_b = q_z90.
    good_weld = np.zeros((11,), dtype=np.float64)
    good_weld[3:6] = [0.0, -0.4, 0.0]
    good_weld[6:10] = -q_z90
    good_weld[10] = 1.0
    res_weld = _equalities(fake_mujoco, _eq_model(1, good_weld), names, frames, options)
    assert len(res_weld.loop_edges) == 1
    assert res_weld.loop_edges[0].kind == "fixed"

    # Weld refusals: torquescale != 1, offset mismatch, relpose quat mismatch.
    bad_scale = good_weld.copy()
    bad_scale[10] = 0.25
    with pytest.raises(MujocoModelAdaptationError, match="torquescale"):
        _equalities(fake_mujoco, _eq_model(1, bad_scale), names, frames, options)

    bad_offset = good_weld.copy()
    bad_offset[3] = 0.25
    with pytest.raises(MujocoModelAdaptationError, match="anchor offset"):
        _equalities(fake_mujoco, _eq_model(1, bad_offset), names, frames, options)

    bad_quat = good_weld.copy()
    bad_quat[6:10] = [1.0, 0.0, 0.0, 0.0]
    with pytest.raises(MujocoModelAdaptationError, match="relpose orientation"):
        _equalities(fake_mujoco, _eq_model(1, bad_quat), names, frames, options)


def test_mujoco_evidence_record_payload_is_explicit_and_deterministic() -> None:
    body = MujocoBodyMap(
        "base",
        1,
        0,
        2.0,
        (0.1, 0.1, 0.1),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0, 0.0),
        (0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0, 0.0),
    )
    joint = MujocoJointMap(
        "hinge",
        0,
        0,
        "hinge",
        "base",
        "link",
        0,
        0,
        0.0,
        0.1,
        False,
        (0.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
    )
    actuator = MujocoActuatorMap(
        "m0",
        0,
        0,
        "hinge",
        1.0,
        2.0,
        2.0,
        (-np.inf, np.inf),
        (-np.inf, np.inf),
        np.inf,
    )
    geom = MujocoGeomMap("g0", 0, "sphere", "link", "primitive", "g0")
    sensor = MujocoSensorMap(
        "s0", 0, "joint-position", "joint:hinge", "rad", "position", 0, 1
    )
    first = MujocoModelEvidence(
        "3.2.0",
        "0" * 64,
        "base",
        0.002,
        "euler",
        (0.0, 0.0, -9.81),
        (),
        (),
        "no-compiled-contact",
        "none",
        True,
        True,
        (body,),
        (joint,),
        (actuator,),
        (geom,),
        (sensor,),
        (("body:base", "body", 0),),
        (),
        "src",
        "dst",
    )
    second = MujocoModelEvidence(
        "3.2.0",
        "0" * 64,
        "base",
        0.002,
        "euler",
        (0.0, 0.0, -9.81),
        (),
        (),
        "no-compiled-contact",
        "none",
        True,
        True,
        (body,),
        (joint,),
        (actuator,),
        (geom,),
        (sensor,),
        (("body:base", "body", 0),),
        (),
        "src",
        "dst",
    )
    assert first.evidence_id == second.evidence_id
