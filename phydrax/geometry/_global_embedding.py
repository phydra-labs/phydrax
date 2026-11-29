#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Input-bound global cell embedding certificates from exact contact proofs."""

from __future__ import annotations

import sys
from types import ModuleType

from ..discretization._coordinate_enclosure import (
    restricted_polynomial_bounds as restricted_polynomial_bounds,
)
from ._embedding import _separation as _separation_module, _strata as _strata_module
from ._embedding._certificate import (
    _boundary_findings as _boundary_findings,
    _boundary_inventory as _boundary_inventory,
    _cell_map_findings as _cell_map_findings,
    _current_periodic_facet_trace_id as _current_periodic_facet_trace_id,
    _DECIMAL_IDENTITY_BITS as _DECIMAL_IDENTITY_BITS,
    _nested_restriction_outcome as _nested_restriction_outcome,
    _periodic_affine_face_traces_equal as _periodic_affine_face_traces_equal,
    _periodic_face_arguments as _periodic_face_arguments,
    _periodic_face_trace as _periodic_face_trace,
    _periodic_facet_trace_certificate_id as _periodic_facet_trace_certificate_id,
    _periodic_quotient_face_key as _periodic_quotient_face_key,
    _periodic_scalar_record as _periodic_scalar_record,
    _periodic_transform_face_trace as _periodic_transform_face_trace,
    _proof as _proof,
    _ProofOutcome as _ProofOutcome,
    _reference_chain_exact_values as _reference_chain_exact_values,
    _reference_chain_replay as _reference_chain_replay,
    _shell_measure_identity as _shell_measure_identity,
    _topological_boundary_inventory as _topological_boundary_inventory,
    certify_global_embedding as certify_global_embedding,
    GlobalEmbeddingCertificate as GlobalEmbeddingCertificate,
    ValidatedGlobalEmbedding as ValidatedGlobalEmbedding,
)
from ._embedding._contacts import (
    _nonperiodic_contacts as _nonperiodic_contacts,
    _periodic_contacts as _periodic_contacts,
)
from ._embedding._filters import (
    _PlanarTriangleFilter as _PlanarTriangleFilter,
    _polyhedral_contact_bank as _polyhedral_contact_bank,
    _rational_planar_corners as _rational_planar_corners,
    _SpatialTriangleFilter as _SpatialTriangleFilter,
    _VertexConeFilter as _VertexConeFilter,
    _VolumePieceFilter as _VolumePieceFilter,
)
from ._embedding._separation import (
    _adjacent_root_contact as _adjacent_root_contact,
    _bernstein_control_range as _bernstein_control_range,
    _bilinear_quad_triangle_contact_is_declared as _bilinear_quad_triangle_contact_is_declared,
    _cartesian_chart_contact as _cartesian_chart_contact,
    _ComposedMonomials as _ComposedMonomials,
    _coplanar_hull_contacts as _coplanar_hull_contacts,
    _divide_by_linear_factor as _divide_by_linear_factor,
    _edge_cone_control_vectors as _edge_cone_control_vectors,
    _edge_factor_quotients as _edge_factor_quotients,
    _edge_residual_side_sign as _edge_residual_side_sign,
    _exact_image_box_separation as _exact_image_box_separation,
    _facet_plane_normal as _facet_plane_normal,
    _facet_residual_side_sign as _facet_residual_side_sign,
    _factor_quotients as _factor_quotients,
    _full_column_rank_modulo_prime as _full_column_rank_modulo_prime,
    _implicit_facet_relation as _implicit_facet_relation,
    _integer_direction as _integer_direction,
    _interior_residual_signs as _interior_residual_signs,
    _line_image_residuals as _line_image_residuals,
    _linear_axis_controls as _linear_axis_controls,
    _nonnegative_control_sign as _nonnegative_control_sign,
    _nonnegative_signs as _nonnegative_signs,
    _ONE as _ONE,
    _one_dimensional_contacts as _one_dimensional_contacts,
    _physical_linear_form as _physical_linear_form,
    _prism_shared_facet_boundary_separation as _prism_shared_facet_boundary_separation,
    _projected_expression as _projected_expression,
    _quadratic_edge_residuals as _quadratic_edge_residuals,
    _RANK_PRIME as _RANK_PRIME,
    _rational_markowitz_nullspace as _rational_markowitz_nullspace,
    _rationals as _rationals,
    _reference_edge_factors as _reference_edge_factors,
    _reference_face_factor as _reference_face_factor,
    _reference_facet_factor as _reference_facet_factor,
    _reference_vertex_factors as _reference_vertex_factors,
    _root_chart_contact as _root_chart_contact,
    _root_contact_is_declared as _root_contact_is_declared,
    _root_facet_trace as _root_facet_trace,
    _same_root_map as _same_root_map,
    _scaled_axis as _scaled_axis,
    _screened_sides as _screened_sides,
    _shared_curved_facet_separation as _shared_curved_facet_separation,
    _shared_edge_cone_separation as _shared_edge_cone_separation,
    _shared_edge_separation as _shared_edge_separation,
    _shared_facet_separation as _shared_facet_separation,
    _shared_vertex_findings as _shared_vertex_findings,
    _shared_vertex_separation as _shared_vertex_separation,
    _solve_affine_values as _solve_affine_values,
    _straight_planar_polygon as _straight_planar_polygon,
    _stratum_residuals as _stratum_residuals,
    _stratum_side_sign as _stratum_side_sign,
    _strict_control_sign as _strict_control_sign,
    _strict_image_separation as _strict_image_separation,
    _strict_two_variable_solution as _strict_two_variable_solution,
    _vertex_factor_maps as _vertex_factor_maps,
    _vertex_linear_side_sign as _vertex_linear_side_sign,
    _vertex_normal_witness as _vertex_normal_witness,
    _vertex_residual_frame as _vertex_residual_frame,
    _vertex_residual_rows as _vertex_residual_rows,
    _vertex_residual_side_sign as _vertex_residual_side_sign,
    _vertex_side_screen as _vertex_side_screen,
    _VertexLinearResidual as _VertexLinearResidual,
    _VertexResidualFrame as _VertexResidualFrame,
)
from ._embedding._strata import (
    _affine_chart_cell as _affine_chart_cell,
    _block_root_chart_rows as _block_root_chart_rows,
    _cell_simplices as _cell_simplices,
    _common_corner_keys as _common_corner_keys,
    _contact_is_declared as _contact_is_declared,
    _convex_planar_face_union as _convex_planar_face_union,
    _declared_stratum as _declared_stratum,
    _DeclaredStratum as _DeclaredStratum,
    _distinct_triangle_corners as _distinct_triangle_corners,
    _exact_reference_vertices as _exact_reference_vertices,
    _face_loops as _face_loops,
    _face_plane as _face_plane,
    _full_column_rank as _full_column_rank,
    _image_bounds as _image_bounds,
    _inverse_affine_arguments as _inverse_affine_arguments,
    _junction_ids as _junction_ids,
    _local_strata as _local_strata,
    _loop_edges as _loop_edges,
    _native_volume_tetrahedra as _native_volume_tetrahedra,
    _newell_normal as _newell_normal,
    _noncoplanar as _noncoplanar,
    _off_hull_plane as _off_hull_plane,
    _orientation_sign as _orientation_sign,
    _oriented_face_triangles as _oriented_face_triangles,
    _PairStratum as _PairStratum,
    _periodic_input as _periodic_input,
    _piece_contacts as _piece_contacts,
    _planar_declared_stratum as _planar_declared_stratum,
    _planar_faced_chart_cell as _planar_faced_chart_cell,
    _plane_side_shared_contacts as _plane_side_shared_contacts,
    _point2 as _point2,
    _point3 as _point3,
    _point_in_declared_stratum as _point_in_declared_stratum,
    _point_shadow as _point_shadow,
    _polygon_cycle as _polygon_cycle,
    _polygon_triangles as _polygon_triangles,
    _proof_polynomial as _proof_polynomial,
    _reference_domain as _reference_domain,
    _retained_root_charts as _retained_root_charts,
    _root_map_injective as _root_map_injective,
    _root_reference_cell as _root_reference_cell,
    _RootChart as _RootChart,
    _shared_edge_chain as _shared_edge_chain,
    _shared_face_union as _shared_face_union,
    _shared_loops as _shared_loops,
    _sign as _sign,
    _simplex_edge_off_chord as _simplex_edge_off_chord,
    _SingularReferenceFactorMap as _SingularReferenceFactorMap,
    _standard_simplex_corners as _standard_simplex_corners,
    _star_center as _star_center,
    _STAR_DECOMPOSITION_REFUSALS as _STAR_DECOMPOSITION_REFUSALS,
    _star_ray_degree as _star_ray_degree,
    _strictly_inside as _strictly_inside,
    _tetrahedron3 as _tetrahedron3,
    _triangle2 as _triangle2,
    _triangle3 as _triangle3,
    _vertex_centroid as _vertex_centroid,
    _volume_tetrahedra as _volume_tetrahedra,
    cell_global_ids as cell_global_ids,
)
from ._embedding_state import (
    EmbeddingCounts as EmbeddingCounts,
    MeshEmbeddingWitness as MeshEmbeddingWitness,
)
from ._mapped_embedding import (
    prove_mapped_cell_injective as prove_mapped_cell_injective,
)
from ._mesh_certificates import MeshCertificateStatus as MeshCertificateStatus
from ._separating_normals import strict_separation_planes as strict_separation_planes


_SYNCED_SUBMODULES: dict[str, tuple[ModuleType, ...]] = {
    "prove_mapped_cell_injective": (_strata_module, _separation_module),
    "restricted_polynomial_bounds": (_strata_module,),
    "strict_separation_planes": (_separation_module,),
}


class _GlobalEmbeddingFacadeModule(ModuleType):
    def __setattr__(self, name: str, value: object) -> None:
        super().__setattr__(name, value)
        for submodule in _SYNCED_SUBMODULES.get(name, ()):
            setattr(submodule, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        for submodule in _SYNCED_SUBMODULES.get(name, ()):
            delattr(submodule, name)


sys.modules[__name__].__class__ = _GlobalEmbeddingFacadeModule


__all__ = [
    "EmbeddingCounts",
    "GlobalEmbeddingCertificate",
    "MeshCertificateStatus",
    "MeshEmbeddingWitness",
    "cell_global_ids",
    "certify_global_embedding",
]
