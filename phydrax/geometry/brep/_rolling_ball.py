#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Certified rolling-ball fillets, variable-radius blends, G2 blends,
curved chamfers, smooth G1 chains, and N-sided biquintic setback corners.
"""

from __future__ import annotations

from ._rolling_ball_assemble import (
    _partition_variable_law_across_chains as _partition_variable_law_across_chains,
    brep_rolling_ball_blend as brep_rolling_ball_blend,
)
from ._rolling_ball_certify import (
    _convert_and_recertify_quartic_ribbon as _convert_and_recertify_quartic_ribbon,
)
from ._rolling_ball_coons import (
    _coons_reparameterize_4sided_face as _coons_reparameterize_4sided_face,
)
from ._rolling_ball_trace import (
    _bspline_basis_row as _bspline_basis_row,
    _CoonsFaceSpec as _CoonsFaceSpec,
    _edge_arc_length as _edge_arc_length,
    _intersect_2d_bsplines as _intersect_2d_bsplines,
    _project_point_to_patch as _project_point_to_patch,
    _rational_quadratic_arc_to_quartic as _rational_quadratic_arc_to_quartic,
    _reverse_bspline_curve as _reverse_bspline_curve,
    _RollingBallRealizationSpec as _RollingBallRealizationSpec,
    _smooth_max_jax as _smooth_max_jax,
    _smooth_min_jax as _smooth_min_jax,
    _TracedEdgeData as _TracedEdgeData,
    BlendProfileMode as BlendProfileMode,
    BlendRadiusLaw as BlendRadiusLaw,
    BlendRadiusLawKind as BlendRadiusLawKind,
    CornerBlendStrategy as CornerBlendStrategy,
    propagate_g1_edge_chain as propagate_g1_edge_chain,
    RollingBallRibbonResult as RollingBallRibbonResult,
    RollingBallRibbonStatus as RollingBallRibbonStatus,
    trace_certified_blend_ribbon as trace_certified_blend_ribbon,
)


__all__ = [
    "BlendProfileMode",
    "BlendRadiusLaw",
    "BlendRadiusLawKind",
    "CornerBlendStrategy",
    "RollingBallRibbonResult",
    "RollingBallRibbonStatus",
    "brep_rolling_ball_blend",
    "propagate_g1_edge_chain",
    "trace_certified_blend_ribbon",
]
