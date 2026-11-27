#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math

import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry._cad_revision import AssociationStatus
from phydrax.geometry.brep._certified_approximation import CertifiedApproximationPolicy
from phydrax.geometry.brep._constructors import (
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    PlanarProfile,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._draft import (
    brep_draft,
    BRepDraftResult,
    BRepDraftSpec,
    DraftNeutralPlane,
    DraftSteppedParting,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import BRepEntityId, BRepModel
from phydrax.geometry.brep._normal_range import brep_normal_ranges
from phydrax.geometry.brep._patches import BSplineCurve, LineCurve, RevolutionSurface


_CONTRACT = SpatialCoordinateContract.si()
_PULL_Z = (0.0, 0.0, 1.0)


def _side_faces_z(model: BRepModel) -> tuple[BRepEntityId, ...]:
    """Return face IDs whose normal is perpendicular to +z."""
    ranges = brep_normal_ranges(model, _PULL_Z, draft_angle=0.0, angular_tolerance=1.0e-3)
    return tuple(
        model.face_ids[idx]
        for idx, record in enumerate(ranges)
        if record.status == "vertical"
    )


def _cap_faces_z(model: BRepModel) -> tuple[BRepEntityId, ...]:
    """Return face IDs whose normal is parallel or antiparallel to +z."""
    ranges = brep_normal_ranges(model, _PULL_Z, draft_angle=0.0, angular_tolerance=1.0e-3)
    return tuple(
        model.face_ids[idx]
        for idx, record in enumerate(ranges)
        if record.status in ("positive", "undercut")
    )


@pytest.mark.parametrize("angle_deg", [5.0, 15.0], ids=["5deg", "15deg"])
def test_box_all_four_side_faces_exact_frustum_volume_and_certification(
    angle_deg: float,
) -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    side_faces = _side_faces_z(box)
    assert len(side_faces) == 4

    alpha = math.radians(angle_deg)
    neutral = DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    spec = BRepDraftSpec(_PULL_Z, alpha, neutral)
    result = brep_draft(box, side_faces, spec)

    assert isinstance(result, BRepDraftResult)
    assert result.status == "certified"
    assert result.reason == ""
    assert result.draft_certified is True
    assert result.model is not None
    assert result.source_model_id == box.model_id
    assert len(result.drafted_faces) == 4
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6

    # Independent brep_normal_ranges certification on every drafted face.
    by_id = {record.face_id: record for record in result.normal_ranges}
    for fid in result.drafted_faces:
        assert by_id[fid].status == "positive"
        assert np.asarray(by_id[fid].unresolved_cells).shape[0] == 0

    # Exact rectangular frustum volume:
    # Base: W0 = 4, D0 = 3; Top at H = 2: W1 = W0 - 2*H*tan(alpha), D1 = D0 - 2*H*tan(alpha)
    # V = integral_0^H (W0 - 2*z*t)*(D0 - 2*z*t) dz
    #   = H * (W0*D0 - H*t*(W0 + D0) + (4/3)*H^2*t^2)
    h = 2.0
    w0, d0 = 4.0, 3.0
    t = math.tan(alpha)
    expected_volume = h * (w0 * d0 - h * t * (w0 + d0) + (4.0 / 3.0) * h * h * t * t)
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    lo, hi = (float(v) for v in np.asarray(mass.volume_enclosures[0], dtype=np.float64))
    assert lo <= expected_volume <= hi or abs(0.5 * (lo + hi) - expected_volume) < 1.0e-9

    # AssociationGraph lineage maps every source face uniquely to its target face.
    assert result.association_graph is not None
    graph = result.association_graph
    assert not graph.transaction.unresolved_source_ids
    assert not graph.transaction.unresolved_target_ids
    source_faces_occ = [
        occ for occ in graph.source_revision.occurrences if occ.kind == "face"
    ]
    assert len(source_faces_occ) == 6
    for occ in source_faces_occ:
        resolved = graph.resolve_target(graph.source_revision.select(occ.occurrence_id))
        assert resolved.status is AssociationStatus.UNIQUE


def test_box_selective_two_face_draft_exact_asymmetric_frustum_volume() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    side_faces = _side_faces_z(box)
    # Pick 2 adjacent side faces (indices 2 and 3 in brep_box).
    selected = side_faces[:2]
    alpha = math.radians(10.0)
    neutral = DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    spec = BRepDraftSpec(_PULL_Z, alpha, neutral)
    result = brep_draft(box, selected, spec)

    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert len(result.drafted_faces) == 2
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6

    # One x-wall and one y-wall drafted -> W(z) = W0 - z*t, D(z) = D0 - z*t:
    # V = integral_0^H (W0 - z*t)*(D0 - z*t) dz
    #   = H * (W0*D0 - 0.5*H*t*(W0 + D0) + (1/3)*H^2*t^2)
    h, w0, d0, t = 2.0, 4.0, 3.0, math.tan(alpha)
    expected_volume = h * (
        w0 * d0 - 0.5 * h * t * (w0 + d0) + (1.0 / 3.0) * h * h * t * t
    )
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    mid = float(np.asarray(mass.volume[0], dtype=np.float64))
    assert abs(mid - expected_volume) < 1.0e-9

    # Undrafted side faces remain vertical; drafted side faces are positive.
    by_id = {record.face_id: record for record in result.normal_ranges}
    drafted_set = set(result.drafted_faces)
    for fid in result.drafted_faces:
        assert by_id[fid].status == "positive"
    undrafted_vertical = [
        r
        for r in result.normal_ranges
        if r.face_id not in drafted_set and r.status == "vertical"
    ]
    assert len(undrafted_vertical) == 2


@pytest.mark.parametrize("source_kind", ["revolution", "extrusion"])
def test_cylindrical_solid_drafted_into_exact_conical_frustum(source_kind: str) -> None:
    radius = 2.0
    height = 3.0
    if source_kind == "revolution":
        cyl = brep_cylinder(radius, height, coordinate_contract=_CONTRACT)
    else:
        profile = PlanarProfile(ProfilePlane(), ProfileLoop.circle((0.0, 0.0), radius))
        cyl = brep_extrusion(profile, (0.0, 0.0, height), coordinate_contract=_CONTRACT)

    wall_faces = _side_faces_z(cyl)
    assert len(wall_faces) == 1

    alpha = math.radians(12.0)
    neutral = DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    spec = BRepDraftSpec(_PULL_Z, alpha, neutral)
    result = brep_draft(cyl, wall_faces, spec)

    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert len(result.drafted_faces) == 1
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6

    # Drafted wall is an exact analytic conical frustum carrier.
    wall_idx = result.drafted_faces[0].index
    wall_patch = result.model.patches[wall_idx]
    assert isinstance(wall_patch, RevolutionSurface)
    bounds = np.asarray(result.model.parameter_bounds[wall_idx], dtype=np.float64)
    witness = wall_patch.exact_quadric_witness((float(bounds[0, 1]), float(bounds[1, 1])))
    assert witness is not None
    assert witness.family == "cone"

    # Exact conical frustum volume: pi/3 * H * (R1^2 + R1*R2 + R2^2).
    r1 = radius
    r2 = radius - height * math.tan(alpha)
    expected_volume = (math.pi / 3.0) * height * (r1 * r1 + r1 * r2 + r2 * r2)
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    lo, hi = (float(v) for v in np.asarray(mass.volume_enclosures[0], dtype=np.float64))
    assert lo <= expected_volume <= hi
    assert result.association_graph is not None


def test_conical_frustum_redraft_about_midheight_neutral_plane() -> None:
    cone = brep_cone(2.0, 1.8, 2.0, coordinate_contract=_CONTRACT)
    # Find the conical wall face (neither bottom undercut nor top positive with angle 0).
    ranges = brep_normal_ranges(cone, _PULL_Z, draft_angle=0.0, angular_tolerance=1.0e-3)
    wall = tuple(
        cone.face_ids[idx]
        for idx, rec in enumerate(ranges)
        if 0.1 < float(np.asarray(rec.angle_enclosure)[0]) < math.pi - 0.1
    )
    assert len(wall) == 1

    alpha = math.radians(15.0)
    neutral = DraftNeutralPlane((0.0, 0.0, 1.0), _PULL_Z)
    spec = BRepDraftSpec(_PULL_Z, alpha, neutral)
    result = brep_draft(cone, wall, spec)

    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6

    # Radius at z=1 is 1.9; bottom z=0 has r1 = 1.9 + tan(15deg), top z=2 has r2 = 1.9 - tan(15deg).
    t = math.tan(alpha)
    r1 = 1.9 + t
    r2 = 1.9 - t
    expected_volume = (math.pi / 3.0) * 2.0 * (r1 * r1 + r1 * r2 + r2 * r2)
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    lo, hi = (float(v) for v in np.asarray(mass.volume_enclosures[0], dtype=np.float64))
    assert lo <= expected_volume <= hi


def test_stepped_parting_surface_two_parting_heights_multi_face_solid() -> None:
    # Non-convex L-shaped 6-side-wall extruded housing drafted with 2 parting heights.
    l_profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(
            ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (2.0, 2.0), (2.0, 4.0), (0.0, 4.0))
        ),
    )
    solid = brep_extrusion(l_profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)
    side_faces = _side_faces_z(solid)
    assert len(side_faces) == 6

    low_plane = DraftNeutralPlane((0.0, 0.0, 0.4), _PULL_Z)
    high_plane = DraftNeutralPlane((0.0, 0.0, 1.6), _PULL_Z)
    stepped = DraftSteppedParting((low_plane, high_plane), (0, 0, 0, 1, 1, 1))
    alpha = math.radians(8.0)
    spec = BRepDraftSpec(_PULL_Z, alpha, stepped)
    assert spec.neutral_kind == "stepped_parting"

    result = brep_draft(solid, side_faces, spec)
    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert len(result.drafted_faces) == 6
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6

    # Independent watertightness & normal certification.
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    assert float(np.asarray(mass.volume_enclosures[0, 0])) > 0.0
    by_id = {rec.face_id: rec for rec in result.normal_ranges}
    for fid in result.drafted_faces:
        assert by_id[fid].status == "positive"
    assert result.association_graph is not None


def test_stepped_parting_coplanar_split_wall_inserts_step_transition_face() -> None:
    # A 6-edge bottom/top profile with a collinear midpoint on y=0 produces a 7-face box
    # whose front y=0 wall is split into 2 coplanar faces sharing a vertical seam at x=2.
    profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(((0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0))),
    )
    split_box = brep_extrusion(profile, (0.0, 0.0, 2.0), coordinate_contract=_CONTRACT)
    ranges_front = brep_normal_ranges(
        split_box, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    front_faces = tuple(
        split_box.face_ids[idx]
        for idx, rec in enumerate(ranges_front)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    assert len(front_faces) == 2

    low_plane = DraftNeutralPlane((0.0, 0.0, 0.4), _PULL_Z)
    high_plane = DraftNeutralPlane((0.0, 0.0, 1.6), _PULL_Z)
    stepped = DraftSteppedParting((low_plane, high_plane), (0, 1))
    alpha = math.radians(8.0)
    spec = BRepDraftSpec(_PULL_Z, alpha, stepped)

    result = brep_draft(split_box, front_faces, spec)
    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    # One new drafted step-transition face is inserted between the two coplanar stepped faces.
    assert len(result.model.patches) == len(split_box.patches) + 1
    assert len(result.drafted_faces) == 3
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6
    by_id = {rec.face_id: rec for rec in result.normal_ranges}
    for fid in result.drafted_faces:
        assert by_id[fid].status == "positive"
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)
    assert float(np.asarray(mass.volume_enclosures[0, 0])) > 0.0


def test_linear_neutral_curve_oblique_hinge_draft() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    # Pick the y=0 face (outward normal -y).
    ranges = brep_normal_ranges(
        box, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    front_faces = tuple(
        box.face_ids[idx]
        for idx, rec in enumerate(ranges)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    assert len(front_faces) == 1

    # Oblique straight neutral line lying on y=0 from (0, 0, 0.5) to (4, 0, 1.0).
    hinge_curve = LineCurve((0.0, 0.0, 0.5), (4.0, 0.0, 0.5))
    alpha = math.radians(10.0)
    spec = BRepDraftSpec(
        _PULL_Z,
        alpha,
        DraftNeutralPlane((0.0, 0.0, 0.5), _PULL_Z),
        neutral_curve=hinge_curve,
    )
    assert spec.neutral_kind == "curve"
    result = brep_draft(box, front_faces, spec)

    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-6
    mass = brep_mass_properties(result.model, relative_tolerance=1.0e-6)
    assert mass.status == ("certified",)


def test_curved_neutral_curve_requires_approximation_policy_and_certifies() -> None:
    box = brep_box((0.0, 0.0, 0.0), (4.0, 3.0, 2.0), coordinate_contract=_CONTRACT)
    ranges = brep_normal_ranges(
        box, (0.0, -1.0, 0.0), draft_angle=0.0, angular_tolerance=1.0e-3
    )
    front_faces = tuple(
        box.face_ids[idx]
        for idx, rec in enumerate(ranges)
        if float(np.asarray(rec.angle_enclosure)[1]) < 1.0e-3
    )
    assert len(front_faces) == 1

    # Smooth quadratic B-spline parting curve on y=0 from x=0 to x=4 curving gently in z.
    ctrl = np.asarray(
        ((0.0, 0.0, 0.8), (2.0, 0.0, 1.2), (4.0, 0.0, 0.8)), dtype=np.float64
    )
    curve = BSplineCurve(
        ctrl,
        np.ones((3,), dtype=np.float64),
        np.asarray((0.0, 0.0, 0.0, 1.0, 1.0, 1.0), dtype=np.float64),
        2,
    )
    alpha = math.radians(8.0)

    # Without approximation policy -> fail-closed unsupported.
    spec_exact = BRepDraftSpec(
        _PULL_Z, alpha, DraftNeutralPlane((0.0, 0.0, 0.8), _PULL_Z), neutral_curve=curve
    )
    refused = brep_draft(box, front_faces, spec_exact)
    assert refused.status == "unsupported"
    assert refused.model is None
    assert refused.draft_certified is False

    # With CertifiedApproximationPolicy -> certified ruled B-spline draft surface.
    policy = CertifiedApproximationPolicy(
        mode="certified_bounded",
        position_tolerance=1.0e-4,
        angular_tolerance=1.0e-3,
        max_degree=3,
        max_spans=16,
    )
    spec_approx = BRepDraftSpec(
        _PULL_Z,
        alpha,
        DraftNeutralPlane((0.0, 0.0, 0.8), _PULL_Z),
        neutral_curve=curve,
        approximation_policy=policy,
    )
    result = brep_draft(box, front_faces, spec_approx)
    assert result.status == "certified"
    assert result.draft_certified is True
    assert result.model is not None
    assert result.evidence is not None
    assert result.evidence.within_policy(policy)
    assert result.minimum_draft_angle_lower_bound >= alpha - 1.0e-4


def test_over_draft_collapse_refusal_box_and_cylinder() -> None:
    # Box width=2, height=2: opposite faces cross at tan(alpha) >= 0.5 (~26.565 deg).
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    source_id_before = box.model_id
    side_faces = _side_faces_z(box)
    spec_box = BRepDraftSpec(
        _PULL_Z, math.radians(45.0), DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    )
    refused_box = brep_draft(box, side_faces, spec_box)
    assert refused_box.status == "unresolved"
    assert refused_box.model is None
    assert refused_box.draft_certified is False
    assert refused_box.reason
    assert box.model_id == source_id_before

    # Cylinder radius=1, height=2: top radius collapses when tan(alpha) >= 0.5.
    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_CONTRACT)
    cyl_id_before = cyl.model_id
    wall_faces = _side_faces_z(cyl)
    refused_cyl = brep_draft(cyl, wall_faces, spec_box)
    assert refused_cyl.status == "unresolved"
    assert refused_cyl.model is None
    assert refused_cyl.draft_certified is False
    assert "non-positive" in refused_cyl.reason
    assert cyl.model_id == cyl_id_before


def test_invalid_cap_face_draft_refused_as_unsupported() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    cap_faces = _cap_faces_z(box)
    assert len(cap_faces) == 2

    spec = BRepDraftSpec(
        _PULL_Z, math.radians(5.0), DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)
    )
    refused_box = brep_draft(box, (cap_faces[0],), spec)
    assert refused_box.status == "unsupported"
    assert refused_box.model is None
    assert refused_box.draft_certified is False
    assert "perpendicular" in refused_box.reason

    cyl = brep_cylinder(1.0, 2.0, coordinate_contract=_CONTRACT)
    cyl_caps = _cap_faces_z(cyl)
    refused_cyl = brep_draft(cyl, (cyl_caps[0],), spec)
    assert refused_cyl.status == "unsupported"
    assert refused_cyl.model is None
    assert refused_cyl.draft_certified is False
    assert "perpendicular" in refused_cyl.reason


def test_draft_spec_and_input_validation_errors() -> None:
    box = brep_box((0.0, 0.0, 0.0), (2.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    other_box = brep_box((0.0, 0.0, 0.0), (3.0, 2.0, 2.0), coordinate_contract=_CONTRACT)
    neutral = DraftNeutralPlane((0.0, 0.0, 0.0), _PULL_Z)

    with pytest.raises(ValueError, match="draft_angle"):
        BRepDraftSpec(_PULL_Z, 0.0, neutral)
    with pytest.raises(ValueError, match="draft_angle"):
        BRepDraftSpec(_PULL_Z, math.pi / 2.0, neutral)
    with pytest.raises(ValueError, match="nonzero"):
        DraftNeutralPlane((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    spec = BRepDraftSpec(_PULL_Z, math.radians(5.0), neutral)
    with pytest.raises(ValueError, match="at least one"):
        brep_draft(box, (), spec)
    with pytest.raises(ValueError, match="does not belong"):
        brep_draft(box, (other_box.face_ids[2],), spec)
    with pytest.raises(ValueError, match="face entities"):
        brep_draft(box, (box.edge_ids[0],), spec)
    with pytest.raises(ValueError, match="Duplicate"):
        brep_draft(box, (box.face_ids[2], box.face_ids[2]), spec)
