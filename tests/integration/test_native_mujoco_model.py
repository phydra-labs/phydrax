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
    _joint_laws,
    _lower_armature_plan,
    _lower_drive_plan,
    _lower_friction_plan,
    _lower_geoms,
    _lower_mimic_equality_plan,
    _lower_tendons,
    _materials_with_condim_friction,
    _native_collision_plan,
    _resolve_mimics,
    _RootTopology,
    _SourceNames,
    _SourceOptions,
    _TreeJoints,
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
    NativeTreeJoint,
    RobotContactMaterialTable,
    RobotNameIDMap,
)
from phydrax.discretization.contact._articulated_geometry import (
    ArticulatedPrimitiveKind,
)
from phydrax.discretization.particle._articulated_bilateral import BilateralSchurPolicy
from phydrax.discretization.particle._articulated_multidof_laws import (
    MultiDOFJointDampingPlan,
    MultiDOFJointFrictionPlan,
    SwingConeLimitPlan,
)
from phydrax.discretization.particle._articulated_tendons import (
    FixedTendonPlan,
    SpatialTendonPlan,
)
from phydrax.discretization.spatial._sdf_subgrid import QuantizedSubgridSDFPlan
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
                "extra": '<tendon><fixed name="t" frictionloss="0.5">'
                '<joint joint="hinge" coef="1"/></fixed></tendon>'
            },
            "frictionloss",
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
def test_colliding_box_cylinder_ellipsoid_lower_and_world_box_refuses() -> None:
    model = _mujoco().MjModel.from_xml_string(
        _refusal_source(
            geom='<geom name="block" type="box" size="0.05 0.04 0.03"/>'
            '<geom name="tube" type="cylinder" size="0.02 0.08"/>'
            '<geom name="oval" type="ellipsoid" size="0.06 0.04 0.02"/>',
            world='<geom name="floor" type="plane" size="0 0 1"/>',
        )
    )
    adapted = adapt_mujoco_model(
        model,
        contact=MujocoNativeContactTransformation(
            _materials(), "declared", default_material_id=0
        ),
    )
    assert adapted.model.collision is not None
    assert set(adapted.model.collision.kinds) == {
        ArticulatedPrimitiveKind.BOX,
        ArticulatedPrimitiveKind.CYLINDER,
        ArticulatedPrimitiveKind.ELLIPSOID,
    }
    world_box = _mujoco().MjModel.from_xml_string(
        _refusal_source(
            geom='<geom name="ball" type="sphere" size="0.05"/>',
            world='<geom name="wall" type="box" size="0.5 0.5 0.1"/>',
        )
    )
    with pytest.raises(MujocoModelAdaptationError, match="has no native body"):
        adapt_mujoco_model(
            world_box,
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
    lowered = _lower_geoms(
        fake_model,
        policy,
        (0, 1, 2),
        names,
        ("plane", "sphere", "sphere"),
        frames,
        roles,
    )
    assert len(lowered.primitives) == 2
    assert len(lowered.planes) == 1
    assert lowered.height_fields == []
    assert lowered.losses == []
    owner = lowered.owner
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

    # Custom solref/solimp lowers to an exact BilateralSchurPolicy (+ solimp loss when dmin != dmax).
    compliant_direct = _equalities(
        fake_mujoco,
        _eq_model(
            0,
            good_connect,
            solref=np.asarray([-100.0, -10.0], dtype=np.float64),
            solimp=np.asarray([0.9, 0.9, 0.001, 0.5, 2.0], dtype=np.float64),
        ),
        names,
        frames,
        options,
    )
    assert isinstance(compliant_direct.bilateral_policy, BilateralSchurPolicy)
    # omega_n = sqrt(100) = 10, zeta = 10 / 20 = 0.5, h = 0.002:
    # denom = 0.002 * 100 + 2 * 10 * 0.5 = 10.2 -> rel_reg = 1 / (0.002 * 10.2), erp = 0.2 / 10.2.
    assert compliant_direct.bilateral_policy.relative_regularization == pytest.approx(
        1.0 / (0.002 * 10.2), rel=1e-12
    )
    assert compliant_direct.bilateral_policy.baumgarte_stiffness == pytest.approx(
        0.2 / 10.2, rel=1e-12
    )
    assert compliant_direct.losses == ()

    compliant_solimp = _equalities(
        fake_mujoco,
        _eq_model(
            0,
            good_connect,
            solref=np.asarray([0.04, 1.0], dtype=np.float64),
            solimp=np.asarray([0.2, 0.5, 0.01, 0.5, 2.0], dtype=np.float64),
        ),
        names,
        frames,
        options,
    )
    assert isinstance(compliant_solimp.bilateral_policy, BilateralSchurPolicy)
    # H7: solref=(0.04, 1.0) -> omega_n = 1/(0.04*1.0) = 25, zeta = 1.0 (independent of dmax=0.5).
    # h = 0.002 -> denom = 0.002 * 625 + 2 * 25 * 1.0 = 51.25.
    assert compliant_solimp.bilateral_policy.relative_regularization == pytest.approx(
        1.0 / (0.002 * 51.25), rel=1e-12
    )
    assert compliant_solimp.bilateral_policy.baumgarte_stiffness == pytest.approx(
        (0.002 * 625.0) / 51.25, rel=1e-12
    )
    assert any(loss.path == "/equalities/0/solimp" for loss in compliant_solimp.losses)

    # Invalid solref or solimp still fails closed.
    with pytest.raises(MujocoModelAdaptationError, match="unsupported solref"):
        _equalities(
            fake_mujoco,
            _eq_model(
                0,
                good_connect,
                solref=np.asarray([-100.0, 10.0], dtype=np.float64),
            ),
            names,
            frames,
            options,
        )
    with pytest.raises(MujocoModelAdaptationError, match="solimp"):
        _equalities(
            fake_mujoco,
            _eq_model(
                0,
                good_connect,
                solimp=np.asarray([0.0, 0.5, 0.01, 0.5, 2.0], dtype=np.float64),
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


def _mj_cube_mesh(half_extent: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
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
    return verts, faces


def _mj_l_prism_mesh() -> tuple[np.ndarray, np.ndarray]:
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
    return verts, np.asarray(tris, dtype=np.int32)


type _MujocoCollisionInput = tuple[
    SimpleNamespace,
    _BodyFrames,
    _SourceNames,
    _GeomPairAdmission,
    tuple[str, ...],
    MujocoNativeContactTransformation,
]


@pytest.fixture(scope="module")
def synthetic_mujoco_collision_input() -> _MujocoCollisionInput:
    q_z90 = np.asarray([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float64)
    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    base_frames = _synthetic_frames(
        ("world", "torso", "leg"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.5]]),
        np.asarray([q_id, q_id, q_id]),
        root_motion="free",
    )
    # Give body 1 ("torso") a nonzero COM offset and +90 deg z inertial frame rotation.
    frames = _BodyFrames(
        root=base_frames.root,
        root_motion=base_frames.root_motion,
        parent=base_frames.parent,
        joint_count=base_frames.joint_count,
        position=base_frames.position,
        orientation=base_frames.orientation,
        inertial_quaternion=np.asarray([q_id, q_z90, q_id], dtype=np.float64),
        com_in_body=np.asarray(
            [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64
        ),
        names=base_frames.names,
        native_id=base_frames.native_id,
        masses=base_frames.masses,
        inertia=base_frames.inertia,
        reference_position=base_frames.reference_position,
        reference_orientation=base_frames.reference_orientation,
        maps=base_frames.maps,
    )
    cube_v, cube_f = _mj_cube_mesh(0.1)
    l_v, l_f = _mj_l_prism_mesh()
    mesh_vert = np.vstack((cube_v, l_v))
    mesh_face = np.vstack((cube_f, l_f))
    # Geoms: 0=hfield(world), 1=box(torso), 2=cylinder(torso), 3=ellipsoid(leg),
    # 4=cube_mesh(leg), 5=concave_mesh(leg)
    fake_model = SimpleNamespace(
        body_weldid=np.asarray([0, 1, 2], dtype=np.int64),
        geom_bodyid=np.asarray([0, 1, 1, 2, 2, 2], dtype=np.int64),
        geom_pos=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.2, 0.3, 0.0],
                [0.1, 0.0, 0.2],
                [0.0, 0.0, 0.0],
                [0.0, 0.1, 0.0],
                [0.0, -0.1, 0.0],
            ],
            dtype=np.float64,
        ),
        geom_quat=np.asarray([q_id, q_z90, q_id, q_id, q_id, q_id], dtype=np.float64),
        geom_size=np.asarray(
            [
                [0.0, 0.0, 0.0],
                [0.05, 0.04, 0.03],
                [0.03, 0.09, 0.0],
                [0.08, 0.05, 0.04],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        geom_dataid=np.asarray([0, -1, -1, -1, 0, 1], dtype=np.int64),
        geom_condim=np.asarray([6, 4, 3, 6, 3, 3], dtype=np.int64),
        geom_friction=np.asarray(
            [
                [0.8, 0.04, 0.01],
                [0.8, 0.06, 0.02],
                [0.8, 0.005, 0.0001],
                [0.8, 0.03, 0.015],
                [0.8, 0.005, 0.0001],
                [0.8, 0.005, 0.0001],
            ],
            dtype=np.float64,
        ),
        mesh_vertadr=np.asarray([0, cube_v.shape[0]], dtype=np.int64),
        mesh_vertnum=np.asarray([cube_v.shape[0], l_v.shape[0]], dtype=np.int64),
        mesh_faceadr=np.asarray([0, cube_f.shape[0]], dtype=np.int64),
        mesh_facenum=np.asarray([cube_f.shape[0], l_f.shape[0]], dtype=np.int64),
        mesh_vert=mesh_vert,
        mesh_face=mesh_face,
        hfield_nrow=np.asarray([3], dtype=np.int64),
        hfield_ncol=np.asarray([4], dtype=np.int64),
        hfield_adr=np.asarray([0], dtype=np.int64),
        hfield_size=np.asarray([[1.5, 1.0, 0.5, 0.1]], dtype=np.float64),
        hfield_data=np.linspace(0.0, 1.0, 12, dtype=np.float64),
    )
    names = _SourceNames(
        bodies=("world", "torso", "leg"),
        joints=(),
        actuators=(),
        geoms=("terrain", "b_box", "c_cyl", "d_ell", "e_cube", "f_concave"),
        sites=(),
        sensors=(),
        losses=(),
    )
    geom_types = ("hfield", "box", "cylinder", "ellipsoid", "mesh", "mesh")
    admission = _GeomPairAdmission(
        enabled=True,
        filterparent=True,
        geom_body=fake_model.geom_bodyid,
        geom_weld=fake_model.geom_bodyid,
        geom_parent_weld=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64),
        geom_plane=np.asarray([True, False, False, False, False, False], dtype=np.bool_),
        contype=np.ones((6,), dtype=np.int64),
        conaffinity=np.ones((6,), dtype=np.int64),
        excluded_signatures=frozenset(),
        explicit_pairs=frozenset(),
    )
    sdf_plan = QuantizedSubgridSDFPlan(coarse_dims=(6, 6, 6), subgrid_size=2)
    auto_policy = MujocoNativeContactTransformation(
        _materials(),
        "declared native shapes",
        default_material_id=0,
        mesh_collision="auto",
        subgrid_sdf_plan=sdf_plan,
    )
    return fake_model, frames, names, admission, geom_types, auto_policy


def test_mujoco_auto_collision_lowering_preserves_geometry_frames_and_condim(
    synthetic_mujoco_collision_input: _MujocoCollisionInput,
) -> None:
    fake_model, frames, names, admission, geom_types, auto_policy = (
        synthetic_mujoco_collision_input
    )
    roles: dict[int, tuple[MujocoGeomRole, str]] = {
        idx: ("non-colliding", "") for idx in range(6)
    }
    plan, losses = _native_collision_plan(
        fake_model,
        auto_policy,
        admission,
        (0, 1, 2, 3, 4, 5),
        names,
        geom_types,
        frames,
        roles,
    )
    assert losses == ()
    assert roles[0] == ("heightfield", "terrain")
    assert len(plan.height_fields) == 1
    hf = plan.height_fields[0]
    assert hf.heights.shape == (4, 3)
    assert hf.row_scale == pytest.approx(2.0 * 1.5 / 3.0)
    assert hf.column_scale == pytest.approx(2.0 * 1.0 / 2.0)
    assert hf.height_scale == pytest.approx(0.5)
    assert hf.thickness == pytest.approx(0.1)
    np.testing.assert_allclose(
        np.asarray(plan.height_field_positions), [[-1.5, -1.0, 0.0]], atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(plan.height_field_orientations), [[1.0, 0.0, 0.0, 0.0]], atol=1e-12
    )
    np.testing.assert_array_equal(np.asarray(plan.height_field_material_ids), [0])

    assert plan.names.names == ("b_box", "c_cyl", "d_ell", "e_cube", "f_concave")
    assert plan.kinds == (
        ArticulatedPrimitiveKind.BOX,
        ArticulatedPrimitiveKind.CYLINDER,
        ArticulatedPrimitiveKind.ELLIPSOID,
        ArticulatedPrimitiveKind.CONVEX_POLYTOPE,
        ArticulatedPrimitiveKind.SUBGRID_SDF,
    )
    assert plan.convex_cores is not None
    assert plan.local_orientations is not None
    assert len(plan.subgrid_sdfs) == 1
    # b_box on torso: pos (0.2, 0.3, 0) - com (0.1, 0, 0) = (0.1, 0.3, 0);
    # rotated by R_z(-90 deg) -> (0.3, -0.1, 0). Orientation: conj(q_z90) * q_z90 = identity!
    np.testing.assert_allclose(
        np.asarray(plan.local_first[0]), [0.3, -0.1, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(plan.local_orientations[0]), [1.0, 0.0, 0.0, 0.0], atol=1e-12
    )
    # Condim 4/6 friction extracted automatically: max torsional = 0.06, max rolling = 0.015 (only condim 6!).
    assert plan.materials.has_torsional_friction and plan.materials.has_rolling_friction
    np.testing.assert_allclose(np.asarray(plan.materials.torsional_friction), [0.06])
    np.testing.assert_allclose(np.asarray(plan.materials.rolling_friction), [0.015])


def test_mujoco_convex_hull_lowering_declares_loss_for_concave_mesh(
    synthetic_mujoco_collision_input: _MujocoCollisionInput,
) -> None:
    fake_model, frames, names, admission, geom_types, _ = synthetic_mujoco_collision_input
    hull_policy = MujocoNativeContactTransformation(
        _materials(),
        "hull approximation",
        default_material_id=0,
        mesh_collision="convex-hull",
    )
    hull_roles: dict[int, tuple[MujocoGeomRole, str]] = {
        idx: ("non-colliding", "") for idx in range(6)
    }
    hull_plan, hull_losses = _native_collision_plan(
        fake_model,
        hull_policy,
        admission,
        (0, 1, 2, 3, 4, 5),
        names,
        geom_types,
        frames,
        hull_roles,
    )
    assert hull_plan.kinds[4] == ArticulatedPrimitiveKind.CONVEX_POLYTOPE
    assert any(loss.path == "/geoms/5/mesh" for loss in hull_losses)


def test_mujoco_condim_preserves_explicit_friction_and_rejects_invalid_dimension(
    synthetic_mujoco_collision_input: _MujocoCollisionInput,
) -> None:
    fake_model, _, names, _, _, auto_policy = synthetic_mujoco_collision_input
    explicit_mats = RobotContactMaterialTable(
        np.asarray([[0, 0]], dtype=np.int64),
        np.asarray([0.8]),
        np.asarray([0.6]),
        torsional_friction=np.asarray([0.12]),
    )
    keep_policy = MujocoNativeContactTransformation(
        explicit_mats, "keep explicit", default_material_id=0
    )
    kept = _materials_with_condim_friction(fake_model, keep_policy, (0, 1), names)
    np.testing.assert_allclose(np.asarray(kept.torsional_friction), [0.12])

    bad_condim_model = SimpleNamespace(
        **{
            **fake_model.__dict__,
            "geom_condim": np.asarray([5, 3, 3, 3, 3, 3], dtype=np.int64),
        }
    )
    with pytest.raises(MujocoModelAdaptationError, match="condim=5"):
        _materials_with_condim_friction(bad_condim_model, auto_policy, (0, 1), names)


def test_mujoco_ball_limits_damping_friction_and_nonuniform_armature() -> None:
    edges = (
        NativeTreeJoint("hinge_a", "hinge", "base", "mid", axis=(0.0, 0.0, 1.0)),
        NativeTreeJoint("ball_b", "ball", "mid", "tip", anchor=(0.2, 0.0, 0.0)),
    )
    joint_names = RobotNameIDMap(("ball_b", "hinge_a"))
    ball_id = int(joint_names.id_for_name("ball_b"))
    hinge_id = int(joint_names.id_for_name("hinge_a"))
    hinge_map = MujocoJointMap(
        "hinge_a",
        0,
        hinge_id,
        "hinge",
        "base",
        "mid",
        0,
        0,
        0.0,
        0.1,
        False,
        (0.0, 0.0),
        (0, 0, 0),
        (0, 0, 1),
    )
    ball_map = MujocoJointMap(
        "ball_b",
        1,
        ball_id,
        "ball",
        "mid",
        "tip",
        1,
        1,
        0.0,
        0.0,
        True,
        (0.0, 0.75),
        (0.2, 0, 0),
        (0, 0, 1),
    )
    tree = _TreeJoints(
        edges, joint_names, (ball_map, hinge_map), {0: hinge_map, 1: ball_map}
    )
    topology = _RootTopology(
        root=1,
        root_motion="fixed",
        root_free_joint=-1,
        parent=np.asarray([0, 0, 1, 2], dtype=np.int64),
        joint_count=np.asarray([0, 0, 1, 1], dtype=np.int64),
    )
    options = _SourceOptions(
        disabled=(),
        enabled=(),
        limits_executed=True,
        contact_enabled=False,
        damping_executed=True,
        frictionloss_executed=True,
        equality_executed=True,
        clamp_control=True,
        filterparent=True,
        gravity=np.asarray([0.0, 0.0, -9.81]),
        timestep=0.002,
        integrator="euler",
    )
    fake_model = SimpleNamespace(
        dof_armature=np.asarray([0.05, 0.01, 0.02, 0.03], dtype=np.float64),
        dof_damping=np.asarray([0.1, 0.2, 0.3, 0.4], dtype=np.float64),
        dof_frictionloss=np.asarray([0.0, 0.05, 0.08, 0.12], dtype=np.float64),
        jnt_margin=np.asarray([0.0, 0.0], dtype=np.float64),
    )
    laws = _joint_laws(
        fake_model,
        topology,
        tree,
        options,
        MujocoJointStopTransformation("hard ball cone"),
    )
    assert isinstance(laws.multidof_limits, SwingConeLimitPlan)
    np.testing.assert_allclose(np.asarray(laws.multidof_limits.y_limit), [0.75])
    np.testing.assert_allclose(np.asarray(laws.multidof_limits.z_limit), [0.75])
    # M9: lowering MuJoCo's total-angle spherical ball limit to a swing-only cone
    # records an explicit interpretation-changing AdapterLoss + matching waiver.
    ball_losses = [
        loss
        for loss in laws.losses
        if loss.path == f"/joints/{ball_map.mujoco_joint_id}/ball_limit"
    ]
    assert len(ball_losses) == 1
    assert ball_losses[0].category == "transformed"
    assert ball_losses[0].changes_interpretation is True
    assert "swing-only" in ball_losses[0].rationale
    assert "twist" in ball_losses[0].rationale
    assert any(waiver.loss_id == ball_losses[0].loss_id for waiver in laws.waivers)
    assert isinstance(laws.multidof_damping, MultiDOFJointDampingPlan)
    np.testing.assert_allclose(
        np.asarray(laws.multidof_damping.angular_damping), [[0.2, 0.3, 0.4]]
    )
    assert isinstance(laws.multidof_friction, MultiDOFJointFrictionPlan)
    np.testing.assert_allclose(
        np.asarray(laws.multidof_friction.dry_friction),
        [[0.0, 0.0, 0.0, 0.05, 0.08, 0.12]],
    )
    # Non-uniform ball armature lowers to per-DOF JointArmaturePlan in BFS velocity order!
    assert laws.armature is not None
    assert laws.armature.joint_ids is None
    np.testing.assert_allclose(
        np.asarray(laws.armature.armature), [0.05, 0.01, 0.02, 0.03]
    )

    # Asymmetric ball limit range fails closed.
    bad_ball = MujocoJointMap(
        "ball_b",
        1,
        ball_id,
        "ball",
        "mid",
        "tip",
        1,
        1,
        0.0,
        0.0,
        True,
        (-0.2, 0.8),
        (0.2, 0, 0),
        (0, 0, 1),
    )
    bad_tree = _TreeJoints(
        edges, joint_names, (bad_ball, hinge_map), {0: hinge_map, 1: bad_ball}
    )
    with pytest.raises(MujocoModelAdaptationError, match="symmetric or"):
        _joint_laws(
            fake_model, topology, bad_tree, options, MujocoJointStopTransformation("bad")
        )


def test_mujoco_fixed_and_spatial_tendons_with_wraps_and_refusals() -> None:
    fake_mujoco: Any = ModuleType("fake_mujoco")
    fake_mujoco.mjtObj = SimpleNamespace(mjOBJ_TENDON=18)
    fake_mujoco.mjtWrap = SimpleNamespace(
        mjWRAP_NONE=0,
        mjWRAP_JOINT=1,
        mjWRAP_PULLEY=2,
        mjWRAP_SITE=3,
        mjWRAP_SPHERE=4,
        mjWRAP_CYLINDER=5,
    )
    fake_mujoco.mj_id2name = lambda model, obj_type, idx: model._tendon_names[idx]

    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_x90 = np.asarray([np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
    frames = _synthetic_frames(
        ("world", "base", "link"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.5, 0.0, 1.0]]),
        np.asarray([q_id, q_id, q_id]),
        root_motion="fixed",
    )
    joint_names = RobotNameIDMap(("j0", "j1"))
    j0 = MujocoJointMap(
        "j0",
        0,
        0,
        "hinge",
        "base",
        "link",
        0,
        0,
        0.25,
        0.0,
        False,
        (0, 0),
        (0, 0, 1),
        (0, 0, 1),
    )
    j1 = MujocoJointMap(
        "j1",
        1,
        1,
        "prismatic",
        "base",
        "link",
        1,
        1,
        -0.1,
        0.0,
        False,
        (0, 0),
        (0, 0, 1),
        (1, 0, 0),
    )
    tree = _TreeJoints((), joint_names, (j0, j1), {0: j0, 1: j1})
    options = _SourceOptions(
        disabled=(),
        enabled=(),
        limits_executed=True,
        contact_enabled=False,
        damping_executed=True,
        frictionloss_executed=True,
        equality_executed=True,
        clamp_control=True,
        filterparent=True,
        gravity=np.asarray([0.0, 0.0, -9.81]),
        timestep=0.002,
        integrator="euler",
    )
    # 3 tendons:
    # 0: fixed (j0 coef 2.0, j1 coef -1.0) -> offset = 2.0*0.25 + (-1.0)*(-0.1) = 0.6
    # 1: spatial with sphere wrap + sidesite (site 0 -> sphere geom 0 [sidesite=2] -> site 1)
    # 2: spatial with cylinder wrap rotated +90 deg about x (site 0 -> cyl geom 1 [no sidesite=-1] -> site 1)
    model = SimpleNamespace(
        ntendon=3,
        _tendon_names=("t_fixed", "t_spatial_sphere", "t_spatial_cyl"),
        tendon_adr=np.asarray([0, 2, 5], dtype=np.int64),
        tendon_num=np.asarray([2, 3, 3], dtype=np.int64),
        wrap_type=np.asarray([1, 1, 3, 4, 3, 3, 5, 3], dtype=np.int64),
        wrap_objid=np.asarray([0, 1, 0, 0, 1, 0, 1, 1], dtype=np.int64),
        wrap_prm=np.asarray([2.0, -1.0, 0.0, 2.0, 0.0, 0.0, -1.0, 0.0], dtype=np.float64),
        tendon_length0=np.asarray([0.6, 0.55, 0.55], dtype=np.float64),
        tendon_lengthspring=np.asarray(
            [[-1.0, -1.0], [0.5, 0.5], [-1.0, -1.0]], dtype=np.float64
        ),
        tendon_stiffness=np.asarray([30.0, 40.0, 20.0], dtype=np.float64),
        tendon_damping=np.asarray([1.5, 2.0, 0.5], dtype=np.float64),
        tendon_limited=np.asarray([True, True, False], dtype=np.bool_),
        tendon_range=np.asarray([[-0.5, 1.5], [0.1, 0.9], [0.0, 0.0]], dtype=np.float64),
        tendon_frictionloss=np.zeros((3,), dtype=np.float64),
        tendon_margin=np.zeros((3,), dtype=np.float64),
        site_bodyid=np.asarray([1, 2, 1], dtype=np.int64),
        site_pos=np.asarray(
            [[0.0, 0.1, 0.0], [0.0, 0.1, 0.0], [0.25, 0.25, 0.0]], dtype=np.float64
        ),
        geom_bodyid=np.asarray([1, 2], dtype=np.int64),
        geom_pos=np.asarray([[0.25, 0.1, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64),
        geom_quat=np.asarray([q_id, q_x90], dtype=np.float64),
        geom_size=np.asarray([[0.04, 0.0, 0.0], [0.03, 0.1, 0.0]], dtype=np.float64),
    )
    lowered = _lower_tendons(fake_mujoco, model, frames, tree, options)
    assert lowered.losses == ()
    assert isinstance(lowered.fixed_tendons, FixedTendonPlan)
    np.testing.assert_allclose(np.asarray(lowered.fixed_tendons.offset), [0.6])
    np.testing.assert_allclose(np.asarray(lowered.fixed_tendons.rest_length), [0.6])
    np.testing.assert_allclose(np.asarray(lowered.fixed_tendons.stiffness), [30.0])
    np.testing.assert_allclose(np.asarray(lowered.fixed_tendons.lower_limit), [-0.5])
    np.testing.assert_allclose(np.asarray(lowered.fixed_tendons.upper_limit), [1.5])

    assert isinstance(lowered.spatial_tendons, SpatialTendonPlan)
    assert lowered.spatial_tendon_local_positions is not None
    assert lowered.spatial_tendon_local_positions.shape == (4, 3)
    wraps = lowered.spatial_tendons.wraps
    assert wraps is not None
    # Sorted tendon order: ("t_spatial_cyl", "t_spatial_sphere").
    assert wraps.kinds == ("cylinder", "sphere")
    # Cylinder local axis: R_x(+90 deg) @ [0, 0, 1] = [0, -1, 0]!
    np.testing.assert_allclose(
        np.asarray(wraps.local_axes[0]), [0.0, -1.0, 0.0], atol=1e-12
    )
    # Sphere sidesite vector: (0.25, 0.25, 0) - (0.25, 0.1, 0) = (0, 0.15, 0) -> unit +y!
    assert wraps.side_directions is not None
    np.testing.assert_allclose(
        np.asarray(wraps.side_directions[1]), [0.0, 1.0, 0.0], atol=1e-12
    )

    # Refusals: deadband springlength, nonzero frictionloss, non-unit pulley divisor.
    deadband = SimpleNamespace(
        **{
            **model.__dict__,
            "tendon_lengthspring": np.asarray([[0.2, 0.4], [0.5, 0.5], [-1.0, -1.0]]),
        }
    )
    with pytest.raises(MujocoModelAdaptationError, match="deadband"):
        _lower_tendons(fake_mujoco, deadband, frames, tree, options)

    with_fric = SimpleNamespace(
        **{**model.__dict__, "tendon_frictionloss": np.asarray([0.1, 0.0, 0.0])}
    )
    with pytest.raises(MujocoModelAdaptationError, match="frictionloss"):
        _lower_tendons(fake_mujoco, with_fric, frames, tree, options)

    pulley_bad = SimpleNamespace(
        **{
            **model.__dict__,
            "ntendon": 1,
            "_tendon_names": ("t_pulley",),
            "tendon_adr": np.asarray([0], dtype=np.int64),
            "tendon_num": np.asarray([3], dtype=np.int64),
            "wrap_type": np.asarray([3, 2, 3], dtype=np.int64),
            "wrap_objid": np.asarray([0, -1, 1], dtype=np.int64),
            "wrap_prm": np.asarray([0.0, 2.0, 0.0], dtype=np.float64),
        }
    )
    with pytest.raises(MujocoModelAdaptationError, match="pulley divisor"):
        _lower_tendons(fake_mujoco, pulley_bad, frames, tree, options)


def test_mujoco_compliant_mimics_and_conflicting_loop_compliance() -> None:
    fake_mujoco: Any = ModuleType("fake_mujoco")
    fake_mujoco.mjtObj = SimpleNamespace(mjOBJ_EQUALITY=17, mjOBJ_BODY=1)
    fake_mujoco.mjtEq = SimpleNamespace(mjEQ_CONNECT=0, mjEQ_WELD=1, mjEQ_JOINT=2)
    fake_mujoco.mj_id2name = lambda model, obj_type, idx: model._eq_names[idx]

    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    frames = _synthetic_frames(
        ("world", "a", "b"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        np.asarray([q_id, q_id, q_id]),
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
        contact_enabled=False,
        damping_executed=True,
        frictionloss_executed=True,
        equality_executed=True,
        clamp_control=True,
        filterparent=True,
        gravity=np.asarray([0.0, 0.0, -9.81]),
        timestep=0.002,
        integrator="euler",
    )
    # Two compliant mimics: positive (timeconst=0.05, dampratio=0.8, dmax=0.9) and direct (-400, -20).
    joint_names = RobotNameIDMap(("j_f1", "j_f2", "j_l"))
    j_l = MujocoJointMap(
        "j_l",
        0,
        2,
        "hinge",
        "a",
        "b",
        0,
        0,
        0.0,
        0.0,
        False,
        (0, 0),
        (0, 0, 1),
        (0, 0, 1),
    )
    j_f1 = MujocoJointMap(
        "j_f1",
        1,
        0,
        "hinge",
        "a",
        "b",
        1,
        1,
        0.0,
        0.0,
        False,
        (0, 0),
        (0, 0, 1),
        (0, 0, 1),
    )
    j_f2 = MujocoJointMap(
        "j_f2",
        2,
        1,
        "hinge",
        "a",
        "b",
        2,
        2,
        0.0,
        0.0,
        False,
        (0, 0),
        (0, 0, 1),
        (0, 0, 1),
    )
    tree = _TreeJoints((), joint_names, (j_f1, j_f2, j_l), {0: j_l, 1: j_f1, 2: j_f2})
    mimic_model = SimpleNamespace(
        neq=2,
        _eq_names=("m1", "m2"),
        eq_active0=np.asarray([True, True], dtype=np.bool_),
        eq_type=np.asarray([2, 2], dtype=np.int64),
        eq_obj1id=np.asarray([1, 2], dtype=np.int64),
        eq_obj2id=np.asarray([0, 0], dtype=np.int64),
        eq_data=np.asarray(
            [
                [0.1, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [-0.2, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
        eq_solref=np.asarray([[0.05, 0.8], [-400.0, -20.0]], dtype=np.float64),
        eq_solimp=np.asarray(
            [[0.9, 0.9, 0.001, 0.5, 2.0], [0.95, 0.95, 0.001, 0.5, 2.0]],
            dtype=np.float64,
        ),
    )
    eq_res = _equalities(fake_mujoco, mimic_model, names, frames, options)
    mimic_plan = _resolve_mimics(
        tree, eq_res.mimic_source_rows, mimic_compliance=eq_res.mimic_compliance
    )
    assert mimic_plan is not None
    # H7: m1 positive solref=(0.05, 0.8) has omega_n = 1 / (0.05 * 0.8) = 25 (no 1/dmax),
    # zeta = 0.8; m2 direct solref=(-400, -20) has omega_n = 20, zeta = 0.5.
    np.testing.assert_allclose(
        np.asarray(mimic_plan.natural_frequency),
        [1.0 / (0.05 * 0.8), 20.0],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        np.asarray(mimic_plan.damping_ratio), [0.8, 0.5], rtol=1e-12
    )

    # Conflicting custom compliance across two connect loops refuses cleanly.
    conflict_loops = SimpleNamespace(
        neq=2,
        _eq_names=("c1", "c2"),
        eq_active0=np.asarray([True, True], dtype=np.bool_),
        eq_type=np.asarray([0, 0], dtype=np.int64),
        eq_objtype=np.asarray([1, 1], dtype=np.int64),
        eq_obj1id=np.asarray([1, 1], dtype=np.int64),
        eq_obj2id=np.asarray([2, 2], dtype=np.int64),
        eq_data=np.zeros((2, 11), dtype=np.float64),
        eq_solref=np.asarray([[-100.0, -10.0], [-400.0, -20.0]], dtype=np.float64),
        eq_solimp=np.asarray(
            [[0.9, 0.9, 0.001, 0.5, 2.0], [0.9, 0.9, 0.001, 0.5, 2.0]],
            dtype=np.float64,
        ),
    )
    with pytest.raises(MujocoModelAdaptationError, match="distinct custom solref"):
        _equalities(fake_mujoco, conflict_loops, names, frames, options)


@_requires_mujoco
def test_mujoco_xml_box_ball_tendons_and_condim6_end_to_end() -> None:
    xml = """
    <mujoco>
      <compiler angle="radian" autolimits="true" inertiafromgeom="false"/>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 1" condim="6" friction="0.8 0.05 0.01"/>
        <body name="base" pos="0 0 1">
          <inertial pos="0 0 0" mass="5" diaginertia="0.2 0.2 0.2"/>
          <site name="s_base" pos="0 0.1 0"/>
          <body name="upper" pos="0.2 0 0">
            <joint name="ball_j" type="ball" limited="true" range="0 0.6"
                   damping="0.1" frictionloss="0.05" armature="0.02"/>
            <inertial pos="0.1 0 0" mass="1" diaginertia="0.02 0.02 0.02"/>
            <geom name="upper_box" type="box" size="0.05 0.04 0.03"
                  condim="6" friction="0.8 0.05 0.01"/>
            <site name="s_upper" pos="0.1 0.1 0"/>
          </body>
          <body name="finger" pos="-0.2 0 0">
            <joint name="hinge_j" type="hinge" axis="0 0 1"/>
            <inertial pos="0.05 0 0" mass="0.5" diaginertia="0.01 0.01 0.01"/>
          </body>
        </body>
      </worldbody>
      <tendon>
        <fixed name="t_fix" stiffness="15" damping="1">
          <joint joint="hinge_j" coef="1.0"/>
        </fixed>
        <spatial name="t_spat" stiffness="20" damping="0.5">
          <site site="s_base"/>
          <site site="s_upper"/>
        </spatial>
      </tendon>
    </mujoco>
    """
    model = _mujoco().MjModel.from_xml_string(xml)
    adapted = adapt_mujoco_model(
        model,
        joint_stops=MujocoJointStopTransformation("hard ball cone"),
        contact=MujocoNativeContactTransformation(
            _materials(), "native contact", default_material_id=0
        ),
    )
    native = adapted.model
    assert native.collision is not None
    assert native.collision.materials.has_torsional_friction
    assert native.collision.materials.has_rolling_friction
    assert isinstance(native.multidof_limits, SwingConeLimitPlan)
    assert isinstance(native.multidof_damping, MultiDOFJointDampingPlan)
    assert isinstance(native.multidof_friction, MultiDOFJointFrictionPlan)
    assert isinstance(native.fixed_tendons, FixedTendonPlan)
    assert isinstance(native.spatial_tendons, SpatialTendonPlan)
    prepared = native.prepare()
    assert prepared.prepared_multidof_limits is not None
    assert prepared.prepared_fixed_tendons is not None
    assert prepared.prepared_spatial_tendons is not None
    assert any(
        loss.path.endswith("/ball_limit") and loss.changes_interpretation
        for loss in adapted.report.losses
    )


def test_mujoco_asymmetric_heightfield_transpose_centering_pose_material_and_nonworld_refusal() -> (
    None
):
    q_id = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    # 90 deg about +Z: maps local +X -> +Y and local +Y -> -X.
    q_z90 = np.asarray([np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)], dtype=np.float64)
    rot_z90 = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    frames = _synthetic_frames(
        ("world", "torso"),
        np.asarray([[0.0, 0.0, 0.0], [0.0, 0.0, 1.5]], dtype=np.float64),
        np.asarray([q_id, q_id], dtype=np.float64),
        root_motion="free",
    )
    nrow, ncol = 3, 5
    rx, ry, elev_z, base_z = 2.0, 0.75, 0.5, 0.15
    dx = (2.0 * rx) / float(ncol - 1)
    dy = (2.0 * ry) / float(nrow - 1)
    # Asymmetric sloped terrain in MuJoCo (nrow [Y], ncol [X]) layout.
    raw = np.zeros((nrow, ncol), dtype=np.float64)
    for iy in range(nrow):
        for ix in range(ncol):
            x_loc = -rx + ix * dx
            y_loc = -ry + iy * dy
            raw[iy, ix] = (0.15 * (x_loc + rx) + 0.04 * (y_loc + ry)) / elev_z
    geom_pos = np.asarray([[1.2, -0.4, 0.3], [0.0, 0.0, 0.0]], dtype=np.float64)
    geom_quat = np.asarray([q_z90, q_id], dtype=np.float64)
    fake_model = SimpleNamespace(
        body_weldid=np.asarray([0, 1], dtype=np.int64),
        geom_bodyid=np.asarray([0, 1], dtype=np.int64),
        geom_pos=geom_pos,
        geom_quat=geom_quat,
        geom_size=np.asarray([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]], dtype=np.float64),
        geom_dataid=np.asarray([0, -1], dtype=np.int64),
        geom_condim=np.asarray([4, 4], dtype=np.int64),
        geom_friction=np.asarray([[0.8, 0.05, 0.0], [0.8, 0.02, 0.0]], dtype=np.float64),
        hfield_nrow=np.asarray([nrow], dtype=np.int64),
        hfield_ncol=np.asarray([ncol], dtype=np.int64),
        hfield_adr=np.asarray([0], dtype=np.int64),
        hfield_size=np.asarray([[rx, ry, elev_z, base_z]], dtype=np.float64),
        hfield_data=raw.reshape((-1,)),
    )
    names = _SourceNames(
        bodies=("world", "torso"),
        joints=(),
        actuators=(),
        geoms=("sloped_hf", "ball"),
        sites=(),
        sensors=(),
        losses=(),
    )
    geom_types = ("hfield", "sphere")
    admission = _GeomPairAdmission(
        enabled=True,
        filterparent=True,
        geom_body=fake_model.geom_bodyid,
        geom_weld=fake_model.geom_bodyid,
        geom_parent_weld=np.asarray([0, 0], dtype=np.int64),
        geom_plane=np.asarray([True, False], dtype=np.bool_),
        contype=np.ones((2,), dtype=np.int64),
        conaffinity=np.ones((2,), dtype=np.int64),
        excluded_signatures=frozenset(),
        explicit_pairs=frozenset(),
    )
    materials = RobotContactMaterialTable(
        np.asarray([[0, 0], [0, 2], [2, 2]], dtype=np.int64),
        np.asarray([0.8, 0.7, 0.6], dtype=np.float64),
        np.asarray([0.6, 0.5, 0.4], dtype=np.float64),
    )
    policy = MujocoNativeContactTransformation(
        materials,
        "asymmetric heightfield",
        geom_material_ids={"sloped_hf": 2, "ball": 0},
    )
    roles: dict[int, tuple[MujocoGeomRole, str]] = {
        0: ("non-colliding", ""),
        1: ("non-colliding", ""),
    }
    plan, losses = _native_collision_plan(
        fake_model, policy, admission, (0, 1), names, geom_types, frames, roles
    )
    assert losses == ()
    assert len(plan.height_fields) == 1
    hf = plan.height_fields[0]
    assert hf.heights.shape == (ncol, nrow)
    assert hf.row_scale == pytest.approx(dx, rel=1e-12)
    assert hf.column_scale == pytest.approx(dy, rel=1e-12)
    assert hf.height_scale == pytest.approx(elev_z, rel=1e-12)
    assert hf.thickness == pytest.approx(base_z, rel=1e-12)
    np.testing.assert_allclose(np.asarray(hf.heights), raw.T, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(plan.height_field_material_ids), [2])
    np.testing.assert_allclose(
        np.asarray(plan.height_field_orientations[0]), q_z90, atol=1e-12
    )
    # Reconstruct every world vertex and verify exact match against MuJoCo geom frame!
    world_origin = np.asarray(plan.height_field_positions[0], dtype=np.float64)
    for ix in range(ncol):
        for iy in range(nrow):
            local_hf = np.asarray(
                [
                    ix * hf.row_scale,
                    iy * hf.column_scale,
                    float(hf.heights[ix, iy]) * hf.height_scale,
                ],
                dtype=np.float64,
            )
            p_native = world_origin + rot_z90 @ local_hf
            p_mujoco = geom_pos[0] + rot_z90 @ np.asarray(
                [-rx + ix * dx, -ry + iy * dy, raw[iy, ix] * elev_z],
                dtype=np.float64,
            )
            np.testing.assert_allclose(p_native, p_mujoco, atol=1e-12)
    # CONDIM4 torsional friction [m] propagated directly without unit scaling.
    assert plan.materials.has_torsional_friction
    tors_table = plan.materials.square_torsional_table(np.asarray([0, 2], dtype=np.int64))
    assert tors_table is not None
    np.testing.assert_allclose(
        tors_table,
        [[0.02, 0.05], [0.05, 0.05]],
        atol=1e-12,
    )

    # Moving (non-world) heightfield refuses cleanly.
    moving_model = SimpleNamespace(
        **{
            **fake_model.__dict__,
            "geom_bodyid": np.asarray([1, 1], dtype=np.int64),
        }
    )
    with pytest.raises(MujocoModelAdaptationError, match="not world-static"):
        _native_collision_plan(
            moving_model, policy, admission, (0, 1), names, geom_types, frames, roles
        )
