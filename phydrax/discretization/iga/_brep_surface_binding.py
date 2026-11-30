#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Bind one B-Rep spline face to the existing atlas manifold geometry consumer.

This is a differential evaluation of the carrier, not an embedding, continuity,
trim-membership, or whole-face regularity certificate. Coordinates are the
normalized B-Rep face chart coordinates, not the native spline parameters.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from numbers import Real
from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...geometry._atlas import BoundaryAtlas
from ...geometry.brep._model import BRepBoundaryMap, BRepEntityId, BRepModel
from ...geometry.brep._patches import BSplineSurfacePatch
from ...geometry.brep._untrim import UntrimmedBRepAtlas
from ...linalg import ArraySpace, ConstraintMap
from ...sparse import EdgeRelation, SparseCoordinateOperator
from ...typing import checked
from ._basis import SplineAxisPlan, TensorSplineBasisSpec
from ._geometry import NURBSGeometryState
from ._identity import InterfaceId
from ._manifold import (
    AtlasManifold,
    ManifoldBasisRealization,
    ManifoldPointGeometry,
    ParametricBasisPayload,
    realize_manifold_basis,
)
from ._topology import CellComplex, PatchAtlas, SplineSpanTopology


def _at_interior_knot(
    reference: np.ndarray,
    lower: Fraction,
    upper: Fraction,
    knots: tuple[Fraction, ...],
    /,
) -> bool:
    """Reject exact knot pullbacks and affine-execution intervals crossing a knot."""
    width = upper - lower
    lower_float = float(lower)
    execution_width = float(upper) - lower_float
    if not np.isfinite(execution_width) or execution_width <= 0:
        return bool(knots)
    numeric_lower = Fraction.from_float(lower_float)
    numeric_width = Fraction.from_float(execution_width)
    for knot in knots:
        if not lower < knot < upper:
            continue
        if np.any(reference == float((knot - lower) / width)):
            return True
        for value in reference.flat:
            r = Fraction.from_float(float(value))
            exact = lower + r * width
            product = Fraction.from_float(float(r * numeric_width))
            sequential = Fraction.from_float(float(numeric_lower + product))
            fused = Fraction.from_float(float(numeric_lower + r * numeric_width))
            if min(exact, sequential, fused) <= knot <= max(exact, sequential, fused):
                return True
    return False


@dataclass(frozen=True, slots=True, init=False)
class BRepSplineManifoldBinding:
    """A revision-scoped spline face and its normalized-chart manifold.

    Query points must lie inside the closed chart and away from every interior
    spline knot. Spline-domain endpoints use the active one-sided boundary span.
    The returned geometry is numerical and only establishes rank at query points.
    Trim membership is not checked; callers must select points on the face.
    Construction and evaluation are host-side, not JIT-compatible.
    The caller must explicitly declare ``full_patch_domain=True``: numeric face
    bounds are checked against the patch's rounded exact knot endpoints, but do
    not themselves prove that declaration. Subcharts have no exact bound owner.
    Knot admission also refuses when the exact chart point and the IEEE binary64
    affine execution (including a fused multiply-add) enclose an interior knot.
    """

    model: BRepModel
    face_index: int
    face_id: BRepEntityId
    geometry_id: str
    binding_id: str
    manifold: AtlasManifold

    def __init__(
        self,
        model: BRepModel,
        face_index: int,
        /,
        *,
        full_patch_domain: bool,
        rank_tolerance: float = 1.0e-10,
    ) -> None:
        if not isinstance(model, BRepModel):
            raise TypeError("model must be a BRepModel.")
        if isinstance(face_index, bool) or not isinstance(face_index, int):
            raise TypeError("face_index must be an integer.")
        if full_patch_domain is not True:
            raise ValueError("full_patch_domain=True must be explicitly declared.")
        model.require_current()
        if not 0 <= face_index < len(model.patches):
            raise IndexError("face_index is outside the B-Rep face table.")
        patch = model.patches[face_index]
        if not isinstance(patch, BSplineSurfacePatch):
            raise TypeError("The selected B-Rep face must use a BSplineSurfacePatch.")
        bounds = np.asarray(model.parameter_bounds[face_index])
        if bounds.dtype != np.float64:
            raise ValueError("Spline manifold binding requires binary64 chart bounds.")
        domain = np.asarray(patch.parameter_domain)
        if not np.array_equal(bounds, domain):
            raise ValueError(
                "Face chart must cover the complete exact spline parameter domain."
            )
        tolerance = float(rank_tolerance)
        if not np.isfinite(tolerance) or tolerance <= 0.0:
            raise ValueError("rank_tolerance must be finite and positive.")
        face_id = model.face_ids[face_index]
        binding_id = canonical_fingerprint(
            {
                "kind": "brep-spline-manifold-binding",
                "source_id": model.source_id,
                "source_revision": model.source_revision,
                "geometry_id": model.geometry.geometry_id,
                "face_index": face_index,
                "rank_tolerance": tolerance,
            }
        )
        atlas = BoundaryAtlas(
            BRepBoundaryMap(
                (patch,), model.parameter_bounds[face_index : face_index + 1]
            ),
            source_entity_ids=jnp.asarray([face_index], dtype=jnp.int32),
            source_id=binding_id,
            physical_tags=(model.physical_tags[face_index],),
            orientation=model.orientation[face_index : face_index + 1],
            trim_domains=(model.trim_domains[face_index],),
        )
        object.__setattr__(self, "model", model)
        object.__setattr__(self, "face_index", face_index)
        object.__setattr__(self, "face_id", face_id)
        object.__setattr__(self, "geometry_id", model.geometry.geometry_id)
        object.__setattr__(self, "binding_id", binding_id)
        object.__setattr__(
            self, "manifold", AtlasManifold(atlas, rank_tolerance=tolerance)
        )

    def evaluate(self, reference: ArrayLike, /) -> ManifoldPointGeometry:
        """Evaluate first and second chart derivatives and manifold operators."""
        self.model.require_current()
        points = np.asarray(reference, dtype=np.float64)
        if points.ndim < 1 or points.shape[-1] != 2:
            raise ValueError("reference must have trailing dimension 2.")
        if not np.all(np.isfinite(points)) or np.any(points < 0) or np.any(points > 1):
            raise ValueError("Reference points must lie inside the closed unit chart.")
        patch = self.model.patches[self.face_index]
        if not isinstance(patch, BSplineSurfacePatch):
            raise RuntimeError(
                "The bound B-Rep face no longer contains a B-spline patch."
            )
        for axis, knots, degree, count in (
            (0, patch.exact_u_knots, patch.u_degree, patch.control_points.shape[0]),
            (1, patch.exact_v_knots, patch.v_degree, patch.control_points.shape[1]),
        ):
            interior = knots[degree + 1 : count]
            if _at_interior_knot(
                points[..., axis], knots[degree], knots[count], interior
            ):
                raise ValueError(
                    "Second-geometry queries at interior spline knots are unsupported."
                )
        indices = jnp.zeros(points.shape[:-1], dtype=jnp.int32)
        return self.manifold.evaluate(indices, jnp.asarray(points))

    def realize_basis(
        self, reference: ArrayLike, payload: ParametricBasisPayload, /
    ) -> ManifoldBasisRealization:
        """Transform a supplied basis through this face's second geometry jet."""
        return realize_manifold_basis(payload, self.evaluate(reference))


# Maps UntrimmedBRepAtlas side index (0=v0, 1=u1, 2=v1, 3=u0) to IGA (axis, side).
_SIDE_TO_IGA_ROUTE: tuple[tuple[int, int], ...] = (
    (1, -1),
    (0, 1),
    (1, 1),
    (0, -1),
)


@final
class UntrimmedIGAComplex(StrictModule, NonTrainableState):
    """Multi-patch IGA complex, manifold, and strong C0 constraint built from an untrimmed atlas."""

    atlas: UntrimmedBRepAtlas
    patch_ids: tuple[str, ...] = eqx.field(static=True)
    bases: tuple[TensorSplineBasisSpec, ...]
    geometries: tuple[NURBSGeometryState, ...]
    patch_atlas: PatchAtlas
    cell_complex: CellComplex
    boundary_atlas: BoundaryAtlas
    manifold: AtlasManifold
    c0_constraint: ConstraintMap
    patch_dof_offsets: tuple[int, ...] = eqx.field(static=True)
    complex_id: str = eqx.field(static=True)

    @property
    def num_patches(self) -> int:
        return len(self.patch_ids)

    @property
    def num_full_dofs(self) -> int:
        return self.c0_constraint.full_space.size

    @property
    def num_reduced_dofs(self) -> int:
        return self.c0_constraint.reduced_space.size


def _build_c0_pool_to_reduced_map(
    num_pool_points: int,
    pole_vertex_groups: tuple[tuple[int, ...], ...],
    /,
) -> tuple[np.ndarray, int]:
    """Map homogeneous pool IDs to reduced scalar DOFs, collapsing pole groups to 1 DOF."""
    pool_to_rep = {pid: group[0] for group in pole_vertex_groups for pid in group}
    rep_to_reduced: dict[int, int] = {}
    mapping = np.empty((num_pool_points,), dtype=np.int32)
    for pid in range(num_pool_points):
        rep = pool_to_rep.get(pid, pid)
        reduced = rep_to_reduced.get(rep)
        if reduced is None:
            reduced = len(rep_to_reduced)
            rep_to_reduced[rep] = reduced
        mapping[pid] = reduced
    return mapping, len(rep_to_reduced)


def _build_iga_patch_components(
    atlas: UntrimmedBRepAtlas, patch_ids: tuple[str, ...], /
) -> tuple[
    tuple[TensorSplineBasisSpec, ...],
    tuple[NURBSGeometryState, ...],
    list[SplineSpanTopology],
    tuple[int, ...],
    np.ndarray,
    int,
]:
    bases_list: list[TensorSplineBasisSpec] = []
    geometries_list: list[NURBSGeometryState] = []
    topologies_list: list[SplineSpanTopology] = []
    dof_offsets: list[int] = []
    pool_route_chunks: list[np.ndarray] = []
    running_offset = 0

    for pid, patch, pool_idx in zip(
        patch_ids, atlas.patches, atlas.patch_pool_indices, strict=True
    ):
        u_axis = SplineAxisPlan("u", patch.u_knots, degree=patch.u_degree)
        v_axis = SplineAxisPlan("v", patch.v_knots, degree=patch.v_degree)
        basis = TensorSplineBasisSpec((u_axis, v_axis))
        bases_list.append(basis)
        geometries_list.append(NURBSGeometryState(patch.control_points, patch.weights))
        topologies_list.append(SplineSpanTopology(basis, patch_id=pid))
        dof_offsets.append(running_offset)
        flat_idx = np.asarray(pool_idx, dtype=np.int32).reshape((-1,))
        pool_route_chunks.append(flat_idx)
        running_offset += flat_idx.size

    return (
        tuple(bases_list),
        tuple(geometries_list),
        topologies_list,
        tuple(dof_offsets),
        np.concatenate(pool_route_chunks, axis=0),
        running_offset,
    )


def _build_iga_c0_constraint(
    atlas: UntrimmedBRepAtlas,
    cell_complex: CellComplex,
    pool_route: np.ndarray,
    full_size: int,
    /,
) -> ConstraintMap:
    pool_to_reduced, reduced_size = _build_c0_pool_to_reduced_map(
        atlas.num_pool_points, atlas.pole_vertex_groups
    )
    reduced_route = pool_to_reduced[pool_route]
    full_space = ArraySpace(
        (full_size,),
        dtype=jnp.float64,
        space_id=canonical_fingerprint(
            {
                "kind": "iga-untrimmed-full-space",
                "atlas_id": atlas.atlas_id,
                "full_size": full_size,
            }
        ),
    )
    reduced_space = ArraySpace(
        (reduced_size,),
        dtype=jnp.float64,
        space_id=canonical_fingerprint(
            {
                "kind": "iga-untrimmed-c0-reduced-space",
                "atlas_id": atlas.atlas_id,
                "reduced_size": reduced_size,
                "pole_vertex_groups": atlas.pole_vertex_groups,
            }
        ),
    )
    relation = EdgeRelation(
        reduced_route,
        np.arange(full_size, dtype=np.int32),
        source_size=reduced_size,
        target_size=full_size,
    )
    prolongation = SparseCoordinateOperator(
        relation,
        jnp.ones((full_size,), dtype=jnp.float64),
        source=reduced_space,
        target=full_space,
        operator_id=canonical_fingerprint(
            {
                "kind": "iga-untrimmed-c0-prolongation",
                "atlas_id": atlas.atlas_id,
                "complex_id": cell_complex.complex_id,
                "pole_vertex_groups": atlas.pole_vertex_groups,
            }
        ),
    )
    return ConstraintMap(
        full_space,
        reduced_space,
        prolongation,
        constraint_id=canonical_fingerprint(
            {
                "kind": "iga-untrimmed-c0-constraint",
                "atlas_id": atlas.atlas_id,
                "complex_id": cell_complex.complex_id,
                "pole_vertex_groups": atlas.pole_vertex_groups,
            }
        ),
    )


@checked
def iga_complex_from_untrimmed_atlas(
    atlas: UntrimmedBRepAtlas,
    /,
    *,
    rank_tolerance: float = 1.0e-10,
) -> UntrimmedIGAComplex:
    """Build per-patch IGA bases, ``PatchAtlas``, ``CellComplex``, ``AtlasManifold``, and C0 ``ConstraintMap``."""
    if atlas.num_patches == 0:
        raise ValueError("iga_complex_from_untrimmed_atlas requires at least one patch.")
    if not atlas.evidence.accepted:
        raise ValueError(
            "iga_complex_from_untrimmed_atlas requires an accepted UntrimmedBRepAtlas."
        )
    if isinstance(rank_tolerance, bool) or not isinstance(rank_tolerance, Real):
        raise TypeError("rank_tolerance must be a finite positive real number.")
    tol = float(rank_tolerance)
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("rank_tolerance must be finite and positive.")

    patch_ids = tuple(f"patch_{idx}" for idx in range(atlas.num_patches))
    bases, geometries, topologies, dof_offsets, pool_route, full_size = (
        _build_iga_patch_components(atlas, patch_ids)
    )
    patch_atlas = PatchAtlas(topologies)
    interfaces = tuple(
        InterfaceId(
            patch_ids[adj.left_patch],
            patch_ids[adj.right_patch],
            _SIDE_TO_IGA_ROUTE[adj.left_side],
            _SIDE_TO_IGA_ROUTE[adj.right_side],
            periodic=(adj.left_patch == adj.right_patch),
        )
        for adj in atlas.adjacencies
    )
    cell_complex = CellComplex(patch_atlas, interfaces)
    boundary_atlas = atlas.to_boundary_atlas()
    manifold = AtlasManifold(boundary_atlas, rank_tolerance=tol)
    c0_constraint = _build_iga_c0_constraint(atlas, cell_complex, pool_route, full_size)
    complex_id = canonical_fingerprint(
        {
            "kind": "untrimmed-iga-complex",
            "atlas_id": atlas.atlas_id,
            "cell_complex": cell_complex.complex_id,
            "c0_constraint": c0_constraint.constraint_id,
            "rank_tolerance": tol,
        }
    )
    return UntrimmedIGAComplex(
        atlas=atlas,
        patch_ids=patch_ids,
        bases=bases,
        geometries=geometries,
        patch_atlas=patch_atlas,
        cell_complex=cell_complex,
        boundary_atlas=boundary_atlas,
        manifold=manifold,
        c0_constraint=c0_constraint,
        patch_dof_offsets=dof_offsets,
        complex_id=complex_id,
    )


__all__ = [
    "BRepSplineManifoldBinding",
    "UntrimmedIGAComplex",
    "iga_complex_from_untrimmed_atlas",
]
