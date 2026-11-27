#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Unit tests for sheet-metal flange construction and exact flat-pattern unfolding."""

from __future__ import annotations

import math
from fractions import Fraction

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._physical import SpatialCoordinateContract
from phydrax.geometry._cad_revision import AssociationStatus, CADSelector
from phydrax.geometry.brep._constructors import (
    brep_box,
    brep_cone,
    brep_cylinder,
    brep_extrusion,
    brep_sphere,
    brep_torus,
    BRepTessellationPolicy,
    PlanarProfile,
    ProfileArc,
    ProfileLoop,
    ProfilePlane,
)
from phydrax.geometry.brep._measure import brep_mass_properties
from phydrax.geometry.brep._model import BRepEntityId, BRepModel
from phydrax.geometry.brep._partition import _entity_text, cad_revision_from_brep_model
from phydrax.geometry.brep._patches import CylinderPatch, PlanePatch
from phydrax.geometry.brep._sheet_metal import (
    brep_sheet_flange,
    brep_unfold,
    SheetMetalBendDirection,
    SheetMetalBendLine,
    SheetMetalBendSpec,
    SheetMetalReliefKind,
)


_CONTRACT = SpatialCoordinateContract.si()


def _plate(length: float = 2.0, width: float = 1.0, thickness: float = 0.1) -> BRepModel:
    return brep_box(
        (0.0, 0.0, 0.0),
        (length, width, thickness),
        coordinate_contract=_CONTRACT,
    )


def _face_by_tag(model: BRepModel, tag: str, /) -> tuple[int, BRepEntityId]:
    matches = [idx for idx, value in enumerate(model.physical_tags) if value == tag]
    if len(matches) != 1:
        raise RuntimeError(f"Expected unique face with tag {tag!r}, found {matches}.")
    idx = matches[0]
    return idx, model.face_ids[idx]


def _edge_on_face_along_extreme(
    model: BRepModel,
    face_idx: int,
    direction: tuple[float, float, float],
    /,
) -> BRepEntityId:
    """Select the boundary edge of ``face_idx`` furthest in ``direction``."""
    geometry = model.geometry
    pts = np.asarray(geometry.vertex_points, dtype=np.float64)
    axis = np.asarray(direction, dtype=np.float64)
    edges = tuple({geometry.coedge_edges[c] for c in geometry.face_loops[face_idx][0]})

    def score(edge: int) -> float:
        v0, v1 = geometry.edge_vertices[edge]
        mid = 0.5 * (pts[v0] + pts[v1])
        return float(np.dot(mid, axis))

    best = max(edges, key=score)
    return model.edge_ids[best]


def _certified_volume(model: BRepModel, /) -> float:
    props = brep_mass_properties(model, relative_tolerance=1.0e-11)
    assert props.status == ("certified",)
    return float(props.volume[0])


def _qualified_entity_id(model: BRepModel, entity: BRepEntityId, /) -> str:
    records = model.geometry.qualified_entity_incidence(
        model.source_id, model.source_revision
    )
    matches = sorted(
        {
            _entity_text(rec.member)
            for rec in records
            if rec.member.kind == entity.kind and rec.member.index == entity.index
        }
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected unique qualified entity for {entity.kind}:{entity.index}."
        )
    return matches[0]


def _selector_for_entity(model: BRepModel, entity: BRepEntityId, /) -> CADSelector:
    revision = cad_revision_from_brep_model(model)
    target = _qualified_entity_id(model, entity)
    for occ in revision.occurrences:
        if occ.kind == entity.kind and occ.entity_id == target:
            return CADSelector.from_occurrence(occ)
    raise RuntimeError(f"Could not locate {entity.kind}:{entity.index} in CADRevision.")


# ---------------------------------------------------------------------------
# Contract & validation tests


def test_bend_spec_canonical_fields_and_deterministic_fingerprint() -> None:
    spec_a = SheetMetalBendSpec(
        thickness=0.1,
        inner_radius=0.2,
        flange_length=1.5,
        bend_angle=0.5 * math.pi,
        k_factor=0.4,
    )
    spec_b = SheetMetalBendSpec(
        thickness=Fraction.from_float(0.1),
        inner_radius=Fraction.from_float(0.2),
        flange_length=Fraction.from_float(1.5),
        bend_angle=0.5 * math.pi,
        k_factor=Fraction.from_float(0.4),
    )
    assert spec_a.spec_id == spec_b.spec_id
    assert spec_a.allowance_mode == "k_factor"
    assert spec_a.relief == "none"
    assert spec_a.thickness_exact == Fraction.from_float(0.1)
    assert spec_a.inner_radius_exact == Fraction.from_float(0.2)
    assert spec_a.k_factor_exact == Fraction.from_float(0.4)
    assert math.isclose(spec_a.outer_radius, 0.3, rel_tol=1.0e-15)
    assert math.isclose(spec_a.neutral_radius, 0.24, rel_tol=1.0e-15)
    assert math.isclose(spec_a.bend_allowance, 0.24 * 0.5 * math.pi, rel_tol=1.0e-15)


@pytest.mark.parametrize(
    ("kwargs", "exc_type"),
    [
        pytest.param(
            {"thickness": 0.0, "inner_radius": 0.2, "flange_length": 1.0},
            ValueError,
            id="zero-thickness",
        ),
        pytest.param(
            {"thickness": -0.1, "inner_radius": 0.2, "flange_length": 1.0},
            ValueError,
            id="negative-thickness",
        ),
        pytest.param(
            {"thickness": 0.1, "inner_radius": 0.0, "flange_length": 1.0},
            ValueError,
            id="zero-inner-radius",
        ),
        pytest.param(
            {"thickness": 0.1, "inner_radius": 0.2, "flange_length": -0.5},
            ValueError,
            id="negative-flange-length",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "k_factor": 0.0,
            },
            ValueError,
            id="k-factor-zero",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "k_factor": 1.0,
            },
            ValueError,
            id="k-factor-one",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "bend_angle": 0.0,
            },
            ValueError,
            id="bend-angle-zero",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "bend_angle": math.pi,
            },
            ValueError,
            id="bend-angle-pi",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "relief": "none",
                "relief_width": 0.1,
            },
            ValueError,
            id="none-relief-with-width",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "relief": "miter",
                "miter_angle": 0.5 * math.pi,
            },
            ValueError,
            id="miter-angle-half-pi",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "relief": "rectangular",
                "relief_width": 0.0,
                "relief_depth": 0.1,
            },
            ValueError,
            id="rectangular-zero-width",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "relief": "rectangular",
                "relief_width": 0.1,
                "relief_depth": 0.1,
                "miter_angle": 0.2,
            },
            ValueError,
            id="rectangular-with-miter",
        ),
        pytest.param(
            {
                "thickness": 0.1,
                "inner_radius": 0.2,
                "flange_length": 1.0,
                "relief": "tear",
            },
            ValueError,
            id="invalid-relief-selector",
        ),
    ],
)
def test_bend_spec_rejects_invalid_parameters(
    kwargs: dict[str, object], exc_type: type[Exception]
) -> None:
    with pytest.raises(exc_type):
        SheetMetalBendSpec(**kwargs)  # ty: ignore[invalid-argument-type]


def test_bend_line_keeps_dynamic_float64_leaves_and_validates_radii() -> None:
    plate = _plate()
    f0, f1 = plate.face_ids[0], plate.face_ids[1]
    line = SheetMetalBendLine(
        bend_index=0,
        inner_face_id=f0,
        outer_face_id=f1,
        inner_radius=0.2,
        outer_radius=0.3,
        neutral_radius=0.24,
        bend_angle=0.5 * math.pi,
        bend_allowance=0.24 * 0.5 * math.pi,
        flat_start=jnp.asarray((2.1, 0.0), dtype=jnp.float64),
        flat_end=jnp.asarray((2.1, 1.0), dtype=jnp.float64),
        bend_direction="up",
    )
    dynamic_leaves = eqx.filter(line, eqx.is_array)
    assert dynamic_leaves.flat_start.dtype == jnp.float64
    assert dynamic_leaves.flat_end.dtype == jnp.float64
    assert dynamic_leaves.flat_start.shape == (2,)
    assert dynamic_leaves.flat_end.shape == (2,)

    with pytest.raises(ValueError, match="neutral_radius"):
        SheetMetalBendLine(
            bend_index=0,
            inner_face_id=f0,
            outer_face_id=f1,
            inner_radius=0.2,
            outer_radius=0.3,
            neutral_radius=0.35,
            bend_angle=0.5 * math.pi,
            bend_allowance=0.24 * 0.5 * math.pi,
            flat_start=jnp.asarray((2.1, 0.0), dtype=jnp.float64),
            flat_end=jnp.asarray((2.1, 1.0), dtype=jnp.float64),
            bend_direction="up",
        )


# ---------------------------------------------------------------------------
# Single-bend L-brackets across angles & directions


@pytest.mark.parametrize(
    ("angle_deg", "direction", "k_factor"),
    [
        pytest.param(90.0, "up", 0.5, id="l-bracket-90-up-k05"),
        pytest.param(90.0, "down", 0.5, id="l-bracket-90-down-k05"),
        pytest.param(90.0, "up", 0.4, id="l-bracket-90-up-k04"),
        pytest.param(45.0, "up", 0.5, id="acute-45-up-k05"),
        pytest.param(135.0, "up", 0.5, id="obtuse-135-up-k05"),
        pytest.param(60.0, "down", 0.35, id="acute-60-down-k035"),
    ],
)
def test_single_bend_flange_and_unfold_exact_volume_and_area(
    angle_deg: float,
    direction: SheetMetalBendDirection,
    k_factor: float,
) -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r_in, l2 = 0.2, 1.5
    angle = math.radians(angle_deg)
    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    spec = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k_factor,
        bend_angle=angle,
        flange_length=l2,
    )
    flange = brep_sheet_flange(plate, top_id, bend_edge, spec, bend_direction=direction)
    folded = flange.model

    # Exact analytic carriers only: PlanePatch and CylinderPatch.
    assert all(isinstance(p, (PlanePatch, CylinderPatch)) for p in folded.patches)
    assert sum(isinstance(p, CylinderPatch) for p in folded.patches) == 2
    assert flange.source_model_id == plate.source_revision
    assert flange.base_face_id == top_id
    assert flange.bend_edge_id == bend_edge
    assert flange.bend_line.bend_direction == direction

    # Folded solid exact mass properties match W * t * (L1 + L2 + (r_in + t/2) * angle).
    expected_folded_vol = width * thickness * (l1 + l2 + (r_in + 0.5 * thickness) * angle)
    folded_vol = _certified_volume(folded)
    assert abs(folded_vol - expected_folded_vol) < 1.0e-10

    # AssociationGraph resolves untouched base face uniquely and records replaced wall deleted.
    base_sel = _selector_for_entity(plate, top_id)
    base_res = flange.association_graph.resolve_target(base_sel)
    assert base_res.status is AssociationStatus.UNIQUE
    _, mapped_top_id = _face_by_tag(folded, "cap:top")
    assert base_res.candidate_selectors[0].entity_id == _qualified_entity_id(
        folded, mapped_top_id
    )

    # Unfold from the stationary base face and verify exact flat-pattern solid.
    unfolded = brep_unfold(folded, mapped_top_id, k_factor=k_factor)
    flat = unfolded.flat_model
    assert all(isinstance(p, PlanePatch) for p in flat.patches)
    assert unfolded.source_model_id == folded.source_revision
    assert unfolded.stationary_face_id == mapped_top_id
    assert math.isclose(unfolded.thickness, thickness, rel_tol=1.0e-12)
    assert math.isclose(unfolded.k_factor, k_factor, rel_tol=1.0e-15)
    assert unfolded.area_relative_error < 1.0e-12

    expected_ba = (r_in + k_factor * thickness) * angle
    expected_flat_area = width * (l1 + l2 + expected_ba)
    expected_flat_vol = expected_flat_area * thickness
    assert abs(unfolded.flat_area - expected_flat_area) < 1.0e-11
    assert abs(unfolded.folded_neutral_area - expected_flat_area) < 1.0e-11
    assert abs(unfolded.flat_volume - expected_flat_vol) < 1.0e-11

    flat_vol = _certified_volume(flat)
    assert abs(flat_vol - expected_flat_vol) < 1.0e-10
    if k_factor == 0.5:
        assert abs(folded_vol - flat_vol) < 1.0e-10

    # Bend line matches exact neutral centerline position x = L1 + BA/2, y in [0, W].
    assert len(unfolded.bend_lines) == 1
    line = unfolded.bend_lines[0]
    assert line.bend_index == 0
    assert line.bend_direction == direction
    assert math.isclose(line.inner_radius, r_in, rel_tol=1.0e-12)
    assert math.isclose(line.outer_radius, r_in + thickness, rel_tol=1.0e-12)
    assert math.isclose(line.neutral_radius, r_in + k_factor * thickness, rel_tol=1.0e-12)
    assert math.isclose(line.bend_angle, angle, rel_tol=1.0e-11)
    assert math.isclose(line.bend_allowance, expected_ba, rel_tol=1.0e-11)
    assert line.inner_face_id == flange.bend_line.inner_face_id
    assert line.outer_face_id == flange.bend_line.outer_face_id

    for got_line in (flange.bend_line, line):
        start_xy = np.asarray(got_line.flat_start, dtype=np.float64)
        end_xy = np.asarray(got_line.flat_end, dtype=np.float64)
        assert abs(float(start_xy[0]) - (l1 + 0.5 * expected_ba)) < 1.0e-10
        assert abs(float(end_xy[0]) - (l1 + 0.5 * expected_ba)) < 1.0e-10
        assert abs(abs(float(end_xy[1] - start_xy[1])) - width) < 1.0e-10


# ---------------------------------------------------------------------------
# Chained sequential bends (U-channel, Z-bracket) & orthogonal multi-flange tray


@pytest.mark.parametrize(
    ("second_direction", "expected_dirs"),
    [
        pytest.param("up", ("up", "up"), id="u-channel"),
        pytest.param("down", ("up", "down"), id="z-bracket"),
    ],
)
def test_chained_two_bend_channel_and_z_bracket(
    second_direction: SheetMetalBendDirection,
    expected_dirs: tuple[SheetMetalBendDirection, SheetMetalBendDirection],
) -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r1, l2, a1 = 0.2, 1.2, 0.5 * math.pi
    r2, l3, a2 = 0.15, 1.0, 0.5 * math.pi
    k = 0.5

    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    e1 = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    spec1 = SheetMetalBendSpec(
        thickness=thickness, inner_radius=r1, k_factor=k, bend_angle=a1, flange_length=l2
    )
    step1 = brep_sheet_flange(plate, top_id, e1, spec1, bend_direction="up")
    flange1_idx, flange1_id = _face_by_tag(step1.model, "sheet:flange:flange:inner")
    e2 = _edge_on_face_along_extreme(step1.model, flange1_idx, (0.0, 0.0, 1.0))

    spec2 = SheetMetalBendSpec(
        thickness=thickness, inner_radius=r2, k_factor=k, bend_angle=a2, flange_length=l3
    )
    step2 = brep_sheet_flange(
        step1.model, flange1_id, e2, spec2, bend_direction=second_direction
    )
    folded = step2.model
    assert sum(isinstance(p, CylinderPatch) for p in folded.patches) == 4

    expected_vol = (
        width
        * thickness
        * (l1 + l2 + l3 + (r1 + 0.5 * thickness) * a1 + (r2 + 0.5 * thickness) * a2)
    )
    folded_vol = _certified_volume(folded)
    assert abs(folded_vol - expected_vol) < 1.0e-10

    _, base_top_id = _face_by_tag(folded, "cap:top")
    unfolded = brep_unfold(folded, base_top_id, k_factor=k)
    assert unfolded.area_relative_error < 1.0e-12
    flat_vol = _certified_volume(unfolded.flat_model)
    assert abs(flat_vol - expected_vol) < 1.0e-10
    assert abs(folded_vol - flat_vol) < 1.0e-10

    assert len(unfolded.bend_lines) == 2
    assert tuple(line.bend_direction for line in unfolded.bend_lines) == expected_dirs
    ba1 = (r1 + k * thickness) * a1
    ba2 = (r2 + k * thickness) * a2
    x_line1 = l1 + 0.5 * ba1
    x_line2 = l1 + ba1 + l2 + 0.5 * ba2
    assert abs(float(unfolded.bend_lines[0].flat_start[0]) - x_line1) < 1.0e-10
    assert abs(float(unfolded.bend_lines[1].flat_start[0]) - x_line2) < 1.0e-10


def test_orthogonal_two_flange_tray_unfolds_to_exact_l_blank() -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r_in, f1, f2 = 0.2, 1.0, 0.8
    angle = 0.5 * math.pi
    k = 0.5

    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    ex = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    spec1 = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k,
        bend_angle=angle,
        flange_length=f1,
    )
    step1 = brep_sheet_flange(plate, top_id, ex, spec1, bend_direction="up")
    top1_idx, top1_id = _face_by_tag(step1.model, "cap:top")
    ey = _edge_on_face_along_extreme(step1.model, top1_idx, (0.0, 1.0, 0.0))

    spec2 = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k,
        bend_angle=angle,
        flange_length=f2,
    )
    step2 = brep_sheet_flange(step1.model, top1_id, ey, spec2, bend_direction="up")
    folded = step2.model

    arc_neutral = (r_in + 0.5 * thickness) * angle
    expected_area = l1 * width + width * (arc_neutral + f1) + l1 * (arc_neutral + f2)
    expected_vol = expected_area * thickness

    folded_vol = _certified_volume(folded)
    assert abs(folded_vol - expected_vol) < 1.0e-10

    _, stat_id = _face_by_tag(folded, "cap:top")
    unfolded = brep_unfold(folded, stat_id, k_factor=k)
    assert unfolded.area_relative_error < 1.0e-12
    assert len(unfolded.bend_lines) == 2
    flat_vol = _certified_volume(unfolded.flat_model)
    assert abs(flat_vol - expected_vol) < 1.0e-10


# ---------------------------------------------------------------------------
# Corner reliefs (miter bevel & rectangular notch cutout)


def test_mitered_corner_relief_flange_exact_volume_and_flat_pattern() -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r_in, l2, angle = 0.2, 0.6, 0.5 * math.pi
    miter_angle = math.pi / 6.0  # 30 degrees
    k = 0.4

    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    spec = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k,
        bend_angle=angle,
        flange_length=l2,
        relief="miter",
        miter_angle=miter_angle,
    )
    res = brep_sheet_flange(plate, top_id, bend_edge, spec)

    flange_trap_area = (width - l2 * math.tan(miter_angle)) * l2
    expected_folded_vol = thickness * (
        l1 * width + width * (r_in + 0.5 * thickness) * angle + flange_trap_area
    )
    folded_vol = _certified_volume(res.model)
    assert abs(folded_vol - expected_folded_vol) < 1.0e-10

    _, stat_id = _face_by_tag(res.model, "cap:top")
    unfolded = brep_unfold(res.model, stat_id, k_factor=k)
    expected_flat_area = (
        l1 * width + width * (r_in + k * thickness) * angle + flange_trap_area
    )
    assert unfolded.area_relative_error < 1.0e-12
    assert abs(unfolded.flat_area - expected_flat_area) < 1.0e-11
    flat_vol = _certified_volume(unfolded.flat_model)
    assert abs(flat_vol - expected_flat_area * thickness) < 1.0e-10


def test_rectangular_bend_relief_flange_exact_volume_and_flat_pattern() -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r_in, l2, angle = 0.2, 0.8, 0.5 * math.pi
    w_r, d_r = 0.15, 0.2
    k = 0.4

    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    spec = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k,
        bend_angle=angle,
        flange_length=l2,
        relief="rectangular",
        relief_width=w_r,
        relief_depth=d_r,
    )
    res = brep_sheet_flange(plate, top_id, bend_edge, spec)

    tab_width = width - 2.0 * w_r
    base_notched_area = l1 * width - 2.0 * w_r * d_r
    expected_folded_vol = thickness * (
        base_notched_area + tab_width * ((r_in + 0.5 * thickness) * angle + l2)
    )
    folded_vol = _certified_volume(res.model)
    assert abs(folded_vol - expected_folded_vol) < 1.0e-10

    _, stat_id = _face_by_tag(res.model, "cap:top")
    unfolded = brep_unfold(res.model, stat_id, k_factor=k)
    expected_flat_area = base_notched_area + tab_width * (
        (r_in + k * thickness) * angle + l2
    )
    assert unfolded.area_relative_error < 1.0e-12
    assert abs(unfolded.flat_area - expected_flat_area) < 1.0e-11
    flat_vol = _certified_volume(unfolded.flat_model)
    assert abs(flat_vol - expected_flat_area * thickness) < 1.0e-10

    # Bend line spans only the narrowed tab width [w_r, W - w_r].
    line = unfolded.bend_lines[0]
    span = float(
        np.linalg.norm(
            np.asarray(line.flat_end, dtype=np.float64)
            - np.asarray(line.flat_start, dtype=np.float64)
        )
    )
    assert abs(span - tab_width) < 1.0e-10


# ---------------------------------------------------------------------------
# Stationary-face frame choices & optional flat-pattern tessellation


def test_unfold_from_oblique_flange_and_zero_bend_plate() -> None:
    l1, width, thickness = 2.0, 1.0, 0.1
    r_in, l2, angle = 0.2, 1.0, math.radians(45.0)
    k = 0.5

    plate = _plate(l1, width, thickness)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    flat_plate = brep_unfold(plate, top_id, k_factor=k)
    assert flat_plate.bend_lines == ()
    assert flat_plate.area_relative_error < 1.0e-12
    assert abs(flat_plate.flat_area - l1 * width) < 1.0e-12

    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))
    spec = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=r_in,
        k_factor=k,
        bend_angle=angle,
        flange_length=l2,
    )
    flange = brep_sheet_flange(plate, top_id, bend_edge, spec)

    # Hold the 45-degree rotated flange face stationary instead of the original base plate.
    _, oblique_face_id = _face_by_tag(flange.model, "sheet:flange:flange:inner")
    unfolded = brep_unfold(
        flange.model,
        oblique_face_id,
        k_factor=k,
        tessellation=BRepTessellationPolicy(),
    )
    expected_area = width * (l1 + l2 + (r_in + k * thickness) * angle)
    assert unfolded.area_relative_error < 1.0e-12
    assert abs(unfolded.flat_area - expected_area) < 1.0e-11
    assert unfolded.flat_model.tessellation is not None
    assert len(unfolded.flat_model.tessellation.triangles) > 0
    flat_vol = _certified_volume(unfolded.flat_model)
    assert abs(flat_vol - expected_area * thickness) < 1.0e-10


# ---------------------------------------------------------------------------
# Fail-closed refusal tests


def test_unfold_refuses_non_developable_and_unpaired_solids() -> None:
    sphere = brep_sphere(1.0, coordinate_contract=_CONTRACT)
    with pytest.raises(ValueError, match="developable faces"):
        brep_unfold(sphere, sphere.face_ids[0])

    torus = brep_torus(2.0, 0.5, coordinate_contract=_CONTRACT)
    with pytest.raises(ValueError, match="developable faces"):
        brep_unfold(torus, torus.face_ids[0])

    cylinder = brep_cylinder(1.0, 2.0, coordinate_contract=_CONTRACT)
    with pytest.raises(ValueError, match="developable faces|unpaired|opposite|thickness"):
        brep_unfold(cylinder, cylinder.face_ids[0])

    cone = brep_cone(1.0, 0.5, 2.0, coordinate_contract=_CONTRACT)
    with pytest.raises(ValueError, match="developable faces|unpaired|opposite|thickness"):
        brep_unfold(cone, cone.face_ids[0])

    # Extruded solid circular disk has PlanePatch caps + unpaired CylinderPatch wall.
    disk_profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop(
            ((1.0, 0.0), (-1.0, 0.0)),
            (
                ProfileArc((0.0, 0.0), counterclockwise=True),
                ProfileArc((0.0, 0.0), counterclockwise=True),
            ),
        ),
    )
    disk = brep_extrusion(disk_profile, (0.0, 0.0, 0.1), coordinate_contract=_CONTRACT)
    _, disk_top = _face_by_tag(disk, "cap:top")
    with pytest.raises(ValueError, match="non-linear|unpaired|concentric"):
        brep_unfold(disk, disk_top)


def test_unfold_refuses_invalid_inputs_and_foreign_or_curved_stationary_face() -> None:
    plate = _plate()
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))
    spec = SheetMetalBendSpec(thickness=0.1, inner_radius=0.2, flange_length=1.0)
    flange = brep_sheet_flange(plate, top_id, bend_edge, spec)
    _, mapped_top_id = _face_by_tag(flange.model, "cap:top")

    with pytest.raises(ValueError, match="k_factor"):
        brep_unfold(flange.model, mapped_top_id, k_factor=0.0)
    with pytest.raises(ValueError, match="k_factor"):
        brep_unfold(flange.model, mapped_top_id, k_factor=1.0)
    with pytest.raises(ValueError, match="opposite planar face"):
        brep_unfold(flange.model, mapped_top_id, thickness=0.25)
    with pytest.raises(ValueError, match="PlanePatch"):
        brep_unfold(flange.model, flange.bend_line.inner_face_id)
    with pytest.raises(ValueError, match="source BRepModel revision"):
        brep_unfold(flange.model, top_id)


def test_flange_refuses_mismatched_thickness_non_boundary_edge_and_oversized_relief() -> (
    None
):
    plate = _plate(2.0, 1.0, 0.1)
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))

    wrong_t_spec = SheetMetalBendSpec(thickness=0.2, inner_radius=0.2, flange_length=1.0)
    with pytest.raises(ValueError, match="opposite planar face"):
        brep_sheet_flange(plate, top_id, bend_edge, wrong_t_spec)

    # Oversized miter angle collapses tip width <= 0.
    bad_miter = SheetMetalBendSpec(
        thickness=0.1,
        inner_radius=0.2,
        flange_length=1.0,
        relief="miter",
        miter_angle=math.radians(45.0),
    )
    with pytest.raises(ValueError, match="Miter angle is too large"):
        brep_sheet_flange(plate, top_id, bend_edge, bad_miter)

    # Oversized rectangular relief width >= width / 2.
    bad_rect_w = SheetMetalBendSpec(
        thickness=0.1,
        inner_radius=0.2,
        flange_length=1.0,
        relief="rectangular",
        relief_width=0.5,
        relief_depth=0.2,
    )
    with pytest.raises(ValueError, match="strictly less than half"):
        brep_sheet_flange(plate, top_id, bend_edge, bad_rect_w)

    # Non-boundary edge: the tangent seam edge shared with the bend cylinder on an L-bracket.
    good_spec = SheetMetalBendSpec(thickness=0.1, inner_radius=0.2, flange_length=1.0)
    l_bracket = brep_sheet_flange(plate, top_id, bend_edge, good_spec)
    top_l_idx, top_l_id = _face_by_tag(l_bracket.model, "cap:top")
    seam_edge = _edge_on_face_along_extreme(l_bracket.model, top_l_idx, (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="planar thickness wall"):
        brep_sheet_flange(l_bracket.model, top_l_id, seam_edge, good_spec)


def test_unfold_refuses_self_overlapping_flat_pattern() -> None:
    """Two 3D-disjoint flanges on an L-blank interior corner that collide in 2D fail closed."""
    thickness = 0.1
    l_profile = PlanarProfile(
        ProfilePlane(),
        ProfileLoop.polygon(
            ((0.0, 0.0), (2.0, 0.0), (2.0, 1.0), (1.0, 1.0), (1.0, 2.0), (0.0, 2.0))
        ),
    )
    l_plate = brep_extrusion(
        l_profile, (0.0, 0.0, thickness), coordinate_contract=_CONTRACT
    )
    spec = SheetMetalBendSpec(
        thickness=thickness,
        inner_radius=0.15,
        k_factor=0.5,
        bend_angle=0.5 * math.pi,
        flange_length=0.8,
    )

    def _edge_matching_midpoint(
        model: BRepModel, face_idx: int, target_xy: tuple[float, float]
    ) -> BRepEntityId:
        pts = np.asarray(model.geometry.vertex_points, dtype=np.float64)
        edges = tuple(
            {
                model.geometry.coedge_edges[c]
                for c in model.geometry.face_loops[face_idx][0]
            }
        )
        best = min(
            edges,
            key=lambda e: float(
                np.linalg.norm(
                    0.5
                    * (
                        pts[model.geometry.edge_vertices[e][0], :2]
                        + pts[model.geometry.edge_vertices[e][1], :2]
                    )
                    - np.asarray(target_xy, dtype=np.float64)
                )
            ),
        )
        return model.edge_ids[best]

    top_idx, top_id = _face_by_tag(l_plate, "cap:top")
    # Interior vertical edge (1, 1)-(1, 2) bends UP; interior horizontal edge (1, 1)-(2, 1) bends DOWN.
    edge_a = _edge_matching_midpoint(l_plate, top_idx, (1.0, 1.5))
    m1 = brep_sheet_flange(l_plate, top_id, edge_a, spec, bend_direction="up").model

    top1_idx, top1_id = _face_by_tag(m1, "cap:top")
    edge_b = _edge_matching_midpoint(m1, top1_idx, (1.5, 1.0))
    m2 = brep_sheet_flange(m1, top1_id, edge_b, spec, bend_direction="down").model

    _, stat_id = _face_by_tag(m2, "cap:top")
    with pytest.raises(ValueError, match="self-intersecting|non-manifold|area parity"):
        brep_unfold(m2, stat_id, k_factor=0.5)


def test_flange_and_unfold_refuse_invalid_selector_at_runtime() -> None:
    plate = _plate()
    top_idx, top_id = _face_by_tag(plate, "cap:top")
    bend_edge = _edge_on_face_along_extreme(plate, top_idx, (1.0, 0.0, 0.0))
    spec = SheetMetalBendSpec(thickness=0.1, inner_radius=0.2, flange_length=1.0)
    bad_dir: SheetMetalBendDirection = "sideways"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValueError, match="bend_direction"):
        brep_sheet_flange(plate, top_id, bend_edge, spec, bend_direction=bad_dir)

    bad_relief: SheetMetalReliefKind = "cutout"  # ty: ignore[invalid-assignment]
    with pytest.raises(ValueError, match="relief"):
        SheetMetalBendSpec(
            thickness=0.1, inner_radius=0.2, flange_length=1.0, relief=bad_relief
        )
