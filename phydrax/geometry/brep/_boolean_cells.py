#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Construct source-face DCELs independently of Boolean boundary retention.

The input graph retains certified intersections and chart-sheet node identities. Every
retained geometric atom has two halfedges, and its successor is fixed before any
walk starts. Each source trim atom remains an AbstractCurve with its exact interval
and endpoint roots; sampled chords never supply intersections or topology.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import cmp_to_key
from itertools import combinations
from typing import assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ...typing import checked
from .._atlas import TrimDomain, TrimEnclosures
from .._interval_enclosure import interval_add, interval_multiply, interval_subtract
from ._boolean_arrangement import (
    Arc,
    arc_area_bounds_batch,
    Arrangement,
    Cut,
    FaceOwner,
    intersect_arc_pair,
    ordered_cuts,
    owner_enclosures,
    Piece,
    piece_nodes,
    piece_trim,
    source_pcurve_image,
)
from ._boolean_coincidence import CoincidentFaceArc, CoincidentFaceOverlay
from ._boolean_core import (
    affine_root_endpoint,
    affine_transport_source,
    BRepBooleanFailure,
    chart_add,
    chart_parts,
    chart_scale,
    ChartScalar,
    conic_rootline_endpoint_parameter,
    line_chart_coefficients,
    merge_node_aliases,
    pcurve_affine_correspondence,
    resolve_node,
    root_endpoint_id,
    root_parameter_in_source,
    same_root_endpoint,
)
from ._carrier_pieces import carrier_payload
from ._intersection import (
    _cardinal_conic_angle_bounds,
    BranchRootEndpoint,
    ConicParameterEndpoint,
    CurveIntersectionResult,
    IntersectionCurvePointRoot,
    NativePeriodEndpoint,
    TrimIntersectionRoot,
    TrimRootEndpoint,
)
from ._intersection_curve import CurveTrimSegment, IntersectionCurve, IntersectionPCurve
from ._patches import AbstractCurve, AbstractSurfacePatch, ConicRootLinePCurve
from ._root_bindings import BRepRootSupport
from ._trim_helpers import PeriodOffset


type HalfedgeKey = tuple[str, str, str, int]


def _halfedge_key(piece: Piece) -> HalfedgeKey:
    return piece.arc.token, piece.first.node, piece.last.node, piece.sense


def _curve_parameter_interval(curve: AbstractCurve, /) -> tuple[float, float]:
    domain = curve.parameter_domain
    return (-np.inf, np.inf) if domain is None else domain


@dataclass(frozen=True, slots=True)
class FaceCellUnresolved:
    reason: str
    arcs: tuple[str, ...] = ()
    nodes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FaceArrangementCell:
    owner: FaceOwner
    loops: tuple[tuple[Piece, ...], ...]
    domain: TrimDomain
    classification_key: str
    seed_box: np.ndarray
    covered_halfedges: tuple[HalfedgeKey, ...]
    root_nodes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FaceCellWorkset:
    """Retain source, branch, and overlay arcs with proved quotient ancestry.

    ``parent_tokens`` maps each quotient atom to its declared source token;
    token spelling does not define graph ancestry.
    """

    arcs: tuple[Arc, ...]
    cuts: Mapping[str, tuple[Cut, ...]]
    aliases: Mapping[str, str] = field(default_factory=dict)
    quotient_sources: Mapping[tuple[str, str, str], tuple[str, ...]] = field(
        default_factory=dict
    )
    unresolved: tuple[FaceCellUnresolved, ...] = ()
    overlay_sources: Mapping[str, CoincidentFaceArc] = field(default_factory=dict)
    source_root_ids: tuple[str, ...] = ()
    intersection_roots: Mapping[str, TrimIntersectionRoot] = field(default_factory=dict)
    branch_owners: Mapping[str, tuple[FaceOwner, FaceOwner]] = field(default_factory=dict)
    parent_tokens: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class FaceArrangementCells:
    """Publish open face cells, coverage, and explicit quotient-source tokens."""

    owner: FaceOwner
    cells: tuple[FaceArrangementCell, ...]
    covered_halfedges: tuple[HalfedgeKey, ...]
    excluded_cycles: tuple[tuple[HalfedgeKey, ...], ...]
    covered_roots: tuple[str, ...]
    unresolved_roots: tuple[str, ...]
    unresolved_cells: tuple[FaceCellUnresolved, ...]
    complete: bool
    quotient_sources: Mapping[tuple[str, str, str], tuple[str, ...]]
    overlay_sources: Mapping[str, CoincidentFaceArc]
    intersection_roots: Mapping[str, TrimIntersectionRoot]
    branch_owners: Mapping[str, tuple[FaceOwner, FaceOwner]]
    parent_tokens: Mapping[str, str] = field(default_factory=dict)


def _root_ids(cuts: Mapping[str, tuple[Cut, ...]]) -> tuple[str, ...]:
    roots: set[str] = set()
    for values in cuts.values():
        for cut in values:
            if cut.endpoint is not None:
                roots.add(root_endpoint_id(cut.endpoint))
            binding = cut.vertex_root
            if binding is None:
                continue
            primary = binding.primary
            roots.add(
                primary.root.root_id
                if isinstance(primary, BRepRootSupport)
                else primary.root_id
            )
            roots.update(support.root.root_id for support in binding.aliases)
            if binding.spatial_root is not None:
                roots.add(binding.spatial_root.root_id)
            if binding.joint_root is not None:
                roots.add(binding.joint_root.root_id)
    return tuple(sorted(roots))


def _cross_bounds(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = interval_subtract(
        interval_multiply((a[0][0], a[1][0]), (b[0][1], b[1][1])),
        interval_multiply((a[0][1], a[1][1]), (b[0][0], b[1][0])),
    )
    return np.asarray(lower, dtype=np.float64), np.asarray(upper, dtype=np.float64)


def _outward_tangent(
    piece: Piece,
) -> tuple[np.ndarray, np.ndarray]:
    cut = piece.first if piece.sense > 0 else piece.last
    lower, upper = _curve_parameter_interval(piece.arc.trim)
    # The entire root enclosure participates, not a nominal root or secant.
    first, last = max(lower, cut.lower), min(upper, cut.upper)
    if first > last:
        raise BRepBooleanFailure(
            f"face_cells.root_interval must intersect its trim carrier range; got root={(cut.lower, cut.upper)}, trim={(lower, upper)}",
            (piece.arc.token,),
        )
    lo, hi = piece.arc.trim.derivative_bounds(first, last)
    if not np.all(np.isfinite((lo, hi))):
        raise BRepBooleanFailure(
            f"face_cells.tangent_bounds must be finite; got {(lo, hi)!r}",
            (piece.arc.token,),
        )
    return (lo, hi) if piece.sense > 0 else (-hi, -lo)


def _tangent_contact_order(
    first: Piece,
    second: Piece,
    first_tangent: tuple[np.ndarray, np.ndarray],
    second_tangent: tuple[np.ndarray, np.ndarray],
    /,
) -> int | None:
    """Order a straight edge ray and a branch ray leaving one exact tangent contact.

    Both rays share a tangent direction, so no first-order determinant
    separates them. The contact vertex is an exact double root of the edge
    line on a cylinder: the edge lies in a tangent plane, and the solid
    cylinder lies in the half-space ``(x - p) . r <= 0`` for the contact's
    radial vector ``r``. The branch lies on the cylinder inside the face plane,
    so away from the contact it is strictly on the side ``g . d < 0`` of the
    edge line, with ``g`` the chart pullback of ``r``; the edge ray lies on the
    line. The sign of ``det(edge ray, -g)`` therefore orders the pair.
    """
    from ._intersection import CurveSurfaceIntersectionRoot
    from ._patches import PlanePatch

    def contact(piece: Piece, /) -> CurveSurfaceIntersectionRoot | None:
        binding = (piece.first if piece.sense > 0 else piece.last).vertex_root
        if binding is None:
            return None
        for root in (binding.primary, binding.spatial_root):
            if isinstance(root, CurveSurfaceIntersectionRoot):
                return root
        return None

    root, other = contact(first), contact(second)
    if (
        root is None
        or other is None
        or root.root_id != other.root_id
        or root.tangent_witness is None
    ):
        return None
    witness = root.tangent_witness
    pieces = ((first, first_tangent, -1), (second, second_tangent, 1))
    edges = [item for item in pieces if item[0].arc.branch is None]
    branches = [item for item in pieces if item[0].arc.branch is not None]
    if len(edges) != 1 or len(branches) != 1:
        return None
    edge, edge_tangent, edge_sign = edges[0]
    branch = branches[0][0].arc.branch
    if branch is None:
        raise RuntimeError("Tangency branch arc must reference an IntersectionCurve.")
    cylinder = witness.surface.identity_payload()
    surfaces = (branch.first, branch.second)
    owners = [region for region in surfaces if region.identity_payload() != cylinder]
    if (
        edge.arc.curve is None
        or carrier_payload(edge.arc.curve) != carrier_payload(witness.curve)
        or len(owners) != 1
        or not isinstance(owners[0].patch, PlanePatch)
    ):
        return None
    plane = owners[0].patch
    radial = witness.radial_exact
    pullback = []
    for axis in (plane.first_axis, plane.second_axis):
        components = [Fraction.from_float(float(value)) for value in np.asarray(axis)]
        if any(
            float(value) != float(source)
            for value, source in zip(components, np.asarray(axis), strict=True)
        ):
            return None
        pullback.append(
            sum((a * b for a, b in zip(components, radial, strict=True)), Fraction(0))
        )
    if pullback[0] == 0 and pullback[1] == 0:
        return None
    inward = np.asarray([float(-value) for value in pullback], dtype=np.float64)
    lo, hi = _cross_bounds(edge_tangent, (inward, inward))
    if not (lo > 0 or hi < 0):
        return None
    # The branch ray turns counterclockwise from the edge ray exactly when the
    # inward side is to the edge ray's left.
    branch_after_edge = bool(lo > 0)
    edge_first = edge_sign < 0
    return -1 if branch_after_edge == edge_first else 1


def _cyclic_order(
    pieces: tuple[Piece, ...],
) -> tuple[Piece, ...]:
    """Prove a total ray order using interval halfplanes and determinants.

    Midpoint angles propose a separating diameter only. An accepted diameter
    strictly separates every full tangent cone from its axis; each comparison
    within a halfplane then requires a strictly positive/negative determinant.
    Opposite rays reside in opposite halfplanes and need no false transversality.
    """
    tangents = tuple(_outward_tangent(piece) for piece in pieces)
    centers = np.asarray([0.5 * (lo + hi) for lo, hi in tangents])
    angles = np.arctan2(centers[:, 1], centers[:, 0]) % np.pi
    candidates = sorted(set(float(angle) for angle in angles))
    for index, angle in enumerate(candidates):
        following = candidates[(index + 1) % len(candidates)]
        if index == len(candidates) - 1:
            following += np.pi
        reference = 0.5 * (angle + following)
        axis = np.asarray((np.cos(reference), np.sin(reference)), dtype=np.float64)
        axis_bounds = (axis, axis)
        sides = []
        for tangent in tangents:
            lo, hi = _cross_bounds(axis_bounds, tangent)
            sides.append(0 if lo > 0 else 1 if hi < 0 else -1)
        if -1 in sides:
            continue

        def compare(first: int, second: int) -> int:
            if first == second:
                return 0
            if sides[first] != sides[second]:
                return -1 if sides[first] < sides[second] else 1
            lo, hi = _cross_bounds(tangents[first], tangents[second])
            if lo > 0:
                return -1
            if hi < 0:
                return 1
            touch = _tangent_contact_order(
                pieces[first], pieces[second], tangents[first], tangents[second]
            )
            if touch is not None:
                return touch
            raise BRepBooleanFailure(
                f"face_cells.tangent_determinant must exclude zero; got {(lo, hi)!r}",
                (pieces[first].arc.token, pieces[second].arc.token),
            )

        order = sorted(range(len(pieces)), key=cmp_to_key(compare))
        # Certify every pair, rather than relying on comparisons requested by sort.
        for first, second in combinations(order, 2):
            if compare(first, second) >= 0:
                raise BRepBooleanFailure(
                    "face_cells.tangent_order must order every ray pair consistently; got conflicting pair order"
                )
        return tuple(pieces[index] for index in order)
    raise BRepBooleanFailure(
        "face_cells.tangent_cones must admit a strictly separating diameter; got no certified candidate"
    )


def _box_status(
    domain: TrimDomain,
    box: np.ndarray,
    /,
    enclosures: TrimEnclosures | None = None,
) -> int:
    decision = domain.classify_boxes(box[None], enclosures=enclosures)
    if not decision.resolved[0]:
        return 0
    return 1 if decision.inside[0] else -1


@final
class _NodeAliasPair(StrictModule):
    first: str
    second: str


def _same_opposite_root_image(
    endpoint: BranchRootEndpoint,
    previous_endpoint: BranchRootEndpoint,
    columns: slice,
) -> bool:
    """Prove one UV sheet for a single root isolated on the opposite face's edge.

    The chart image on this face is the root's own isolation box in this
    face's parameters, transported by the endpoint gauge. One root id and an
    identical transported box therefore name one chart representative.
    """
    side = "first" if columns.start == 0 else "second"
    if (
        endpoint.root.root_id != previous_endpoint.root.root_id
        or endpoint.source_side in (None, side)
        or previous_endpoint.source_side in (None, side)
    ):
        return False
    try:
        image = endpoint.source_image()[:, columns]
        previous_image = previous_endpoint.source_image()[:, columns]
    except (TypeError, ValueError, NotImplementedError):
        return False
    return bool(np.array_equal(image, previous_image))


def _same_sheet_alias(
    arc: Arc,
    cut: Cut,
    endpoint: BranchRootEndpoint,
    previous_source: tuple[Arc, Cut],
    patch: AbstractSurfacePatch,
    columns: slice,
) -> _NodeAliasPair:
    previous_arc, previous_cut = previous_source
    previous_endpoint = previous_cut.endpoint
    if isinstance(previous_endpoint, BranchRootEndpoint) and _same_opposite_root_image(
        endpoint, previous_endpoint, columns
    ):
        return _NodeAliasPair(first=cut.node, second=previous_cut.node)
    if (
        cut.vertex_root is None
        or not isinstance(previous_endpoint, BranchRootEndpoint)
        or not isinstance(arc.pcurve, (AbstractCurve, IntersectionPCurve))
        or not isinstance(previous_arc.pcurve, (AbstractCurve, IntersectionPCurve))
        or not cut.vertex_root.same_uv_endpoint(
            patch,
            arc.pcurve,
            endpoint,
            previous_arc.pcurve,
            previous_endpoint,
        )
    ):
        raise BRepBooleanFailure(
            "face_cells.source_nodes must share a proved chart-sheet endpoint; got no UV alias proof",
            (arc.token, previous_arc.token),
        )
    return _NodeAliasPair(first=cut.node, second=previous_cut.node)


def _alias_fixed_trim_node(
    arc: Arc,
    cut: Cut,
    root: IntersectionCurvePointRoot,
    branch: IntersectionCurve,
    owners: tuple[FaceOwner, FaceOwner],
    columns: slice,
    points: dict[tuple[str, tuple[FaceOwner, FaceOwner], str, tuple[int, ...]], str],
    aliases: dict[str, str],
    /,
) -> None:
    """Identify integral branch nodes only in their authored periodic chart gauge."""
    if root.curve.branch_id != branch.branch_id:
        raise BRepBooleanFailure(
            f"face_cells.fixed_root.branch_id must equal {branch.branch_id!r}; got {root.curve.branch_id!r}",
            (arc.token,),
        )
    parameter = root.parameter
    if parameter != np.floor(parameter):
        return
    index = int(parameter)
    direction = 1 if cut.parameter == _curve_parameter_interval(arc.trim)[0] else 0
    shifts = tuple(
        int(value) for value in branch.node_period_shifts[index, direction, columns]
    )
    node = resolve_node(cut.node, aliases)
    key = branch.branch_id, owners, root.point_id, tuple(shifts)
    previous = points.get(key)
    if previous is None:
        points[key] = node
    else:
        previous = resolve_node(previous, aliases)
        merge_node_aliases(aliases, previous, node)


def _fixed_point_nodes(
    owner: FaceOwner,
    workset: FaceCellWorkset,
) -> Mapping[str, str]:
    """Alias fixed branch point IDs proved to share an authored chart sheet.

    Closed 0/N roots keep distinct parameter root IDs and one native point ID.
    Closed representative sheets use the native certified integer period shifts,
    not a test on floating continuation residuals. Interior seams stay split.
    """
    aliases = dict(workset.aliases)
    points: dict[tuple[str, tuple[FaceOwner, FaceOwner], str, tuple[int, ...]], str] = {}
    source_points: dict[
        tuple[str, tuple[FaceOwner, FaceOwner], str, tuple[int, ...]], tuple[Arc, Cut]
    ] = {}
    for arc in workset.arcs:
        branch = arc.branch
        if branch is None:
            continue
        first_owner, second_owner = workset.branch_owners[arc.token]
        if owner == first_owner:
            region, columns = branch.first, slice(0, 2)
        elif owner == second_owner:
            region, columns = branch.second, slice(2, 4)
        else:
            raise BRepBooleanFailure(
                f"face_cells.branch_owner must name a generating chart; got owner={owner}, generators={(first_owner, second_owner)}",
                (arc.token,),
            )
        for cut in workset.cuts[arc.token]:
            endpoint = cut.endpoint
            match endpoint:
                case None | NativePeriodEndpoint():
                    # Scalar period endpoints have no spatial fixed-point root.
                    continue
                case ConicParameterEndpoint():
                    continue
                case TrimRootEndpoint() | BranchRootEndpoint():
                    root = endpoint.root
                case _:
                    assert_never(endpoint)
            if isinstance(endpoint, BranchRootEndpoint):
                if endpoint.curve.branch_id != branch.branch_id:
                    raise BRepBooleanFailure(
                        f"face_cells.source_root.branch_id must equal {branch.branch_id!r}; got {endpoint.curve.branch_id!r}",
                        (arc.token,),
                    )
                gauges = tuple(int(value) for value in endpoint.source_gauges()[columns])
                source_key = (
                    branch.branch_id,
                    (first_owner, second_owner),
                    root.root_id,
                    gauges,
                )
                previous_source = source_points.get(source_key)
                if previous_source is None:
                    source_points[source_key] = arc, cut
                else:
                    pair = _same_sheet_alias(
                        arc,
                        cut,
                        endpoint,
                        previous_source,
                        region.patch,
                        columns,
                    )
                    merge_node_aliases(aliases, pair.first, pair.second)
                continue
            if not isinstance(root, IntersectionCurvePointRoot):
                continue
            _alias_fixed_trim_node(
                arc,
                cut,
                root,
                branch,
                (first_owner, second_owner),
                columns,
                points,
                aliases,
            )
    return {node: resolve_node(node, aliases) for node in aliases}


@final
class _BoundFaceGraph(StrictModule):
    arrangement: Arrangement
    aliases: dict[str, str]


def _bind_face_graph(
    state: Arrangement,
    owner: FaceOwner,
    workset: FaceCellWorkset,
) -> _BoundFaceGraph:
    cuts_by_arc = {
        key: [
            replace(
                cut, vertex_root=state.vertex_bindings.get(cut.vertex, cut.vertex_root)
            )
            for cut in values
        ]
        for key, values in workset.cuts.items()
    }
    local = replace(state, arcs={owner: list(workset.arcs)}, cuts=cuts_by_arc)
    bound_workset = replace(
        workset, cuts={key: tuple(values) for key, values in cuts_by_arc.items()}
    )
    aliases = dict(_fixed_point_nodes(owner, bound_workset))
    root_nodes: dict[str, list[tuple[Arc, Cut]]] = {}
    patch = state.models[owner[0]].patches[owner[1]]
    for arc in workset.arcs:
        if not isinstance(arc.pcurve, (AbstractCurve, IntersectionPCurve)):
            continue
        for cut in cuts_by_arc[arc.token]:
            endpoint = cut.endpoint
            binding = cut.vertex_root
            if binding is None or not isinstance(
                endpoint, (TrimRootEndpoint, BranchRootEndpoint)
            ):
                continue
            previous_nodes = root_nodes.setdefault(binding.root_id, [])
            for previous_arc, previous_cut in previous_nodes:
                previous_endpoint = previous_cut.endpoint
                if (
                    isinstance(previous_endpoint, (TrimRootEndpoint, BranchRootEndpoint))
                    and isinstance(
                        previous_arc.pcurve, (AbstractCurve, IntersectionPCurve)
                    )
                    and binding.same_uv_endpoint(
                        patch,
                        arc.pcurve,
                        endpoint,
                        previous_arc.pcurve,
                        previous_endpoint,
                    )
                ):
                    node = resolve_node(cut.node, aliases)
                    previous_node = resolve_node(previous_cut.node, aliases)
                    merge_node_aliases(aliases, node, previous_node)
                    break
            else:
                previous_nodes.append((arc, cut))
    aliases = {node: resolve_node(node, aliases) for node in aliases}
    return _BoundFaceGraph(arrangement=local, aliases=aliases)


@final
class _OppositeBranchTrim(StrictModule):
    domain: TrimDomain
    pcurve: IntersectionPCurve
    owner: FaceOwner = eqx.field(static=True)


def _opposite_branch_trim(
    state: Arrangement,
    owner: FaceOwner,
    workset: FaceCellWorkset,
    arc: Arc,
) -> _OppositeBranchTrim | None:
    branch = arc.branch
    if branch is None:
        return None
    first_owner, second_owner = workset.branch_owners[arc.token]
    if owner == first_owner:
        return _OppositeBranchTrim(
            domain=state.domains[second_owner],
            pcurve=branch.p_curve("second"),
            owner=second_owner,
        )
    if owner == second_owner:
        return _OppositeBranchTrim(
            domain=state.domains[first_owner],
            pcurve=branch.p_curve("first"),
            owner=first_owner,
        )
    raise BRepBooleanFailure(
        f"face_cells.branch_owner must name a generating face; got owner={owner}, generators={(first_owner, second_owner)}",
        (arc.token,),
    )


def _outside_exact_source_bounds(
    state: Arrangement, owner: FaceOwner, arc: Arc, parameter: float, /
) -> bool:
    """Exclude a branch probe strictly beyond every exact source boundary.

    Only affine chart sides with proved endpoint parameters contribute; an
    unsupported side refuses this proof. A bounded trim lies within the
    coordinate extrema of its complete boundary, including holes.
    """
    branch = arc.branch
    if (
        branch is None
        or not isinstance(arc.trim, IntersectionPCurve)
        or arc.trim.reversed
    ):
        return False
    owners = state.branch_owners[arc.parent_token or arc.token]
    columns = 0 if owner == owners[0] else 2 if owner == owners[1] else -1
    chart = min(int(parameter), branch.num_charts - 1)
    axis = int(branch.chart_axes[chart])
    if columns < 0 or axis not in (columns, columns + 1):
        return False
    local_axis = axis - columns
    start = Fraction(float(branch.chart_start[chart, axis]))
    end = Fraction(float(branch.chart_end[chart, axis]))
    query = start + (Fraction(parameter) - chart) * (end - start)
    bounds: list[tuple[Fraction, Fraction]] = []
    for source in state.arcs[owner]:
        if source.source_edge is None:
            continue
        trim = source.trim
        if not isinstance(trim, CurveTrimSegment):
            return False
        carrier = trim.curve
        if isinstance(carrier, ConicRootLinePCurve) and local_axis == 0:
            if not isinstance(carrier.phase_shift_exact, Fraction):
                return False
            enclosure = _cardinal_conic_angle_bounds(
                carrier.root, carrier.phase_shift_exact
            )
            if enclosure is None:
                return False
            bounds.append(enclosure)
            continue
        coefficients = line_chart_coefficients(carrier)
        if coefficients is None:
            return False
        origin, rate = coefficients[0][local_axis], coefficients[1][local_axis]
        if not isinstance(origin, Fraction):
            return False
        for value, root in (
            (trim.first, trim.first_root),
            (trim.last, trim.last_root),
        ):
            if root is None:
                scalar = (Fraction(value), Fraction(value))
            elif isinstance(root, ConicParameterEndpoint):
                scalar = (
                    (root.parameter_exact, root.parameter_exact)
                    if root.parameter_exact is not None
                    else _cardinal_conic_angle_bounds(root.root)
                )
                if scalar is None:
                    return False
            else:
                return False
            values = origin + rate * scalar[0], origin + rate * scalar[1]
            bounds.append((min(values), max(values)))
    return bool(bounds) and (
        query < min(lower for lower, _ in bounds)
        or query > max(upper for _, upper in bounds)
    )


def _full_pieces(
    state: Arrangement,
    owner: FaceOwner,
    workset: FaceCellWorkset,
) -> tuple[Piece, ...]:
    pieces = []
    bound = _bind_face_graph(state, owner, workset)
    local, aliases = bound.arrangement, bound.aliases
    for arc in workset.arcs:
        cuts = ordered_cuts(local, arc)
        opposite = _opposite_branch_trim(state, owner, workset, arc)
        for first, last in zip(cuts[:-1], cuts[1:], strict=True):
            if not first.upper < last.lower:
                raise BRepBooleanFailure(
                    f"face_cells.atom_endpoints must have strictly separated root enclosures; got first_upper={first.upper}, last_lower={last.lower}",
                    (arc.token,),
                )
            if opposite is not None:
                middle = 0.5 * (first.upper + last.lower)
                status = _box_status(
                    state.domains[owner],
                    source_pcurve_image(arc.trim, middle, middle),
                    owner_enclosures(state, owner),
                )
                if status == 0 and _outside_exact_source_bounds(
                    state, owner, arc, middle
                ):
                    continue
                if status == 0:
                    raise BRepBooleanFailure(
                        "face_cells.source_trim_membership must resolve the branch atom; got an unresolved classification",
                        (arc.token,),
                    )
                if status < 0:
                    continue
                # A chart rectangle is only a discovery cover. A branch atom
                # exists only inside both generating trims.
                status = _box_status(
                    opposite.domain,
                    source_pcurve_image(opposite.pcurve, middle, middle),
                    owner_enclosures(state, opposite.owner),
                )
                if status == 0 and _outside_exact_source_bounds(
                    state, opposite.owner, arc, middle
                ):
                    continue
                if status == 0:
                    raise BRepBooleanFailure(
                        "face_cells.opposite_trim_membership must resolve the branch atom; got an unresolved classification",
                        (arc.token,),
                    )
                if status < 0:
                    continue
            first = replace(first, node=aliases.get(first.node, first.node))
            last = replace(last, node=aliases.get(last.node, last.node))
            pieces.extend((Piece(arc, first, last, 1), Piece(arc, first, last, -1)))
    return tuple(pieces)


def _cycles(
    pieces: tuple[Piece, ...],
) -> tuple[tuple[tuple[Piece, ...], ...], tuple[int, ...]]:
    outgoing: dict[str, list[int]] = {}
    for index, piece in enumerate(pieces):
        outgoing.setdefault(piece_nodes(piece)[0], []).append(index)
    by_key = {_halfedge_key(piece): index for index, piece in enumerate(pieces)}
    if len(by_key) != len(pieces):
        raise BRepBooleanFailure(
            f"face_cells.halfedge_keys must be unique after quotienting; got {len(by_key)} keys for {len(pieces)} halfedges"
        )
    successor: dict[int, int] = {}
    for node, indices in outgoing.items():
        ordered = _cyclic_order(
            tuple(pieces[index] for index in indices),
        )
        for position, ray in enumerate(ordered):
            twin_key = (*_halfedge_key(ray)[:3], -ray.sense)
            twin = by_key[twin_key]
            # Clockwise predecessor of the incoming twin keeps the face on left.
            successor[twin] = by_key[_halfedge_key(ordered[position - 1])]
    if len(successor) != len(pieces) or len(set(successor.values())) != len(pieces):
        raise BRepBooleanFailure(
            f"face_cells.successor must permute all {len(pieces)} halfedges; got {len(successor)} entries and {len(set(successor.values()))} distinct images"
        )
    node_components: dict[str, int] = {}
    for node in sorted(outgoing):
        if node in node_components:
            continue
        component = len(node_components)
        pending = [node]
        while pending:
            current = pending.pop()
            if current in node_components:
                continue
            node_components[current] = component
            pending.extend(piece_nodes(pieces[index])[1] for index in outgoing[current])
    remaining = set(range(len(pieces)))
    loops = []
    components = []
    while remaining:
        start = min(remaining, key=lambda index: _halfedge_key(pieces[index]))
        current = start
        loop = []
        while current in remaining:
            remaining.remove(current)
            loop.append(pieces[current])
            current = successor[current]
        if current != start:
            raise BRepBooleanFailure(
                f"face_cells.orbit must return to its start without entering a consumed orbit; got start={start}, terminal={current}"
            )
        orbit_keys = {_halfedge_key(piece) for piece in loop}
        if any((*key[:3], -key[3]) in orbit_keys for key in orbit_keys):
            raise BRepBooleanFailure(
                "face_cells.orbit must exclude twin halfedges from the same cycle; got a bridge with unresolved endpoint closure",
                tuple(sorted({piece.arc.token for piece in loop})),
            )
        loops.append(tuple(loop))
        components.append(node_components[piece_nodes(pieces[start])[0]])
    return tuple(loops), tuple(components)


def _exact_loop(loop: tuple[Piece, ...]) -> tuple[CurveTrimSegment, ...]:
    """Retain exact source p-curve segments for a DCEL cycle."""
    return tuple(piece_trim(piece) for piece in loop)


def _area_sign(loop: tuple[CurveTrimSegment, ...]) -> int:
    """Certify the directed source-curve loop's Green-integral sign."""
    cells: list[tuple[AbstractCurve, float, float]] = [
        (curve, 0.0, 1.0) for curve in loop
    ]
    if not cells:
        raise BRepBooleanFailure(
            "face_cells.area_arcs must contain a directed curve; got no arcs"
        )

    def enclose(
        pending: list[tuple[AbstractCurve, float, float]],
    ) -> list[tuple[float, float]]:
        return [
            bound
            for start in range(0, len(pending), 64)
            for bound in arc_area_bounds_batch(pending[start : start + 64])
        ]

    bounds = enclose(cells)
    while True:
        lower, upper = np.asarray(0.0), np.asarray(0.0)
        for a, b in bounds:
            lower, upper = interval_add((lower, upper), (np.asarray(a), np.asarray(b)))
        if float(lower) > 0.0:
            return 1
        if float(upper) < 0.0:
            return -1
        widths = [b - a for a, b in bounds]
        unbounded = {
            index for index, width in enumerate(widths) if not np.isfinite(width)
        }
        if unbounded:
            selected = unbounded
        else:
            total = sum(widths)
            selected, covered = set(), 0.0
            for index in sorted(range(len(cells)), key=lambda item: -widths[item]):
                selected.add(index)
                covered += widths[index]
                if covered >= 0.5 * total:
                    break
        following: list[tuple[AbstractCurve, float, float]] = []
        retained: list[tuple[float, float] | None] = []
        for index, (curve, first, last) in enumerate(cells):
            if index not in selected:
                following.append((curve, first, last))
                retained.append(bounds[index])
                continue
            middle = first + 0.5 * (last - first)
            if not first < middle < last:
                raise BRepBooleanFailure(
                    "face_cells.area_interval remains unresolved at parameter representability"
                )
            following.extend(((curve, first, middle), (curve, middle, last)))
            retained.extend((None, None))
        refined = iter(
            enclose(
                [
                    cell
                    for cell, bound in zip(following, retained, strict=True)
                    if bound is None
                ]
            )
        )
        cells = following
        bounds = [next(refined) if bound is None else bound for bound in retained]


def _loop_signs(
    loops: tuple[tuple[Piece, ...], ...],
    exact: tuple[tuple[CurveTrimSegment, ...], ...],
) -> tuple[int, ...]:
    signed: dict[frozenset[tuple[str, float, float, int]], int] = {}
    signs = []
    for loop, curve_loop in zip(loops, exact, strict=True):
        atoms = frozenset(
            (piece.arc.token, piece.first.parameter, piece.last.parameter, piece.sense)
            for piece in loop
        )
        reverse = frozenset((*atom[:3], -atom[3]) for atom in atoms)
        sign = -signed[reverse] if reverse in signed else _area_sign(curve_loop)
        signed[atoms] = sign
        signs.append(sign)
    return tuple(signs)


def _reference_box(loop: tuple[CurveTrimSegment, ...]) -> np.ndarray:
    if not loop:
        raise BRepBooleanFailure(
            "face_cells.reference_loop must contain a source trim segment"
        )
    return source_pcurve_image(loop[0], 0.5, 0.5)


def _holes(
    exact: tuple[tuple[CurveTrimSegment, ...], ...],
    signs: tuple[int, ...],
    components: tuple[int, ...],
) -> tuple[dict[int, list[int]], tuple[int, ...]]:
    outers = tuple(index for index, sign in enumerate(signs) if sign > 0)
    holes = {index: [] for index in outers}
    exterior = []
    for index, sign in enumerate(signs):
        if sign > 0:
            continue
        matches = []
        for outer in outers:
            if components[outer] == components[index]:
                continue
            status = _box_status(
                TrimDomain.from_curve_loops((exact[outer],)),
                _reference_box(exact[index]),
            )
            if status == 0:
                raise BRepBooleanFailure(
                    f"face_cells.loop_containment must resolve disconnected loop ancestry; got unresolved pair={(index, outer)}"
                )
            if status > 0:
                matches.append(outer)
        if not matches:
            exterior.append(index)
            continue
        immediate = []
        for candidate in matches:
            statuses = [
                _box_status(
                    TrimDomain.from_curve_loops((exact[parent],)),
                    _reference_box(exact[candidate]),
                )
                for parent in matches
                if parent != candidate
            ]
            if 0 in statuses:
                raise BRepBooleanFailure(
                    f"face_cells.immediate_ancestry must resolve candidate containment; got statuses={statuses!r}"
                )
            if all(status > 0 for status in statuses):
                immediate.append(candidate)
        if len(immediate) != 1:
            raise BRepBooleanFailure(
                f"face_cells.hole_ancestor must have exactly one immediate containing loop; got candidates={immediate!r}"
            )
        holes[immediate[0]].append(index)
    return holes, tuple(exterior)


def _seed_box(
    domain: TrimDomain,
    outer: tuple[CurveTrimSegment, ...],
    weight: float = 0.5,
) -> np.ndarray:
    """Find a certified strict-interior probe box of one cell.

    Probes sit at ``weight`` along each search box; an off-center weight
    avoids symmetric points of the loop such as a tangent contact line.
    """
    enclosures = domain.prepare_enclosures()
    boxes = [source_pcurve_image(curve, 0.0, 1.0) for curve in outer]
    if not boxes:
        raise BRepBooleanFailure(
            "face_cells.seed_loop must contain a source trim segment"
        )
    bounds = np.stack(
        (
            np.min(np.stack([box[0] for box in boxes]), axis=0),
            np.max(np.stack([box[1] for box in boxes]), axis=0),
        )
    )
    pending = deque((bounds,))
    while pending:
        box = pending.popleft()
        center = box[0] + weight * (box[1] - box[0])
        probe = np.stack((np.nextafter(center, -np.inf), np.nextafter(center, np.inf)))
        if _box_status(domain, probe, enclosures) > 0:
            return probe
        axis = int(np.argmax(box[1] - box[0]))
        middle = center[axis]
        if not box[0, axis] < middle < box[1, axis]:
            continue
        lower, upper = box.copy(), box.copy()
        lower[1, axis], upper[0, axis] = middle, middle
        pending.extend((lower, upper))
    raise BRepBooleanFailure(
        "face_cells.seed must have certified interior membership; got no resolved probe in the loop bounds"
    )


@final
class _PublishedFaceCells(StrictModule):
    cells: list[FaceArrangementCell]
    excluded: list[tuple[HalfedgeKey, ...]]


def _publish_face_cells(
    state: Arrangement,
    owner: FaceOwner,
    loops: tuple[tuple[Piece, ...], ...],
    components: tuple[int, ...],
    cells: list[FaceArrangementCell],
    excluded: list[tuple[HalfedgeKey, ...]],
) -> _PublishedFaceCells:
    exact = tuple(_exact_loop(loop) for loop in loops)
    signs = _loop_signs(loops, exact)
    holes, exterior = _holes(
        exact,
        signs,
        components,
    )
    excluded.extend(
        tuple(_halfedge_key(piece) for piece in loops[index]) for index in exterior
    )
    for outer, children in holes.items():
        owned = (outer, *children)
        domain = TrimDomain.from_curve_loops(tuple(exact[index] for index in owned))
        seed = _seed_box(domain, exact[outer])
        status = _box_status(state.domains[owner], seed, owner_enclosures(state, owner))
        if status == 0:
            raise BRepBooleanFailure(
                f"face_cells.source_trim_membership must resolve the open-cell seed; got owner={owner}, unresolved classification"
            )
        edges = tuple(_halfedge_key(piece) for index in owned for piece in loops[index])
        if status < 0:
            excluded.append(edges)
            continue
        key = canonical_fingerprint(
            {
                "kind": "native-open-source-face-cell",
                "source": state.models[owner[0]].source_revision,
                "face": owner[1],
                "boundaries": edges,
            }
        )
        cells.append(
            FaceArrangementCell(
                owner,
                tuple(loops[index] for index in owned),
                domain,
                key,
                seed,
                edges,
                tuple(sorted({node for edge in edges for node in edge[1:3]})),
            )
        )
    return _PublishedFaceCells(cells=cells, excluded=excluded)


@checked
def extract_face_arrangement_cells(
    state: Arrangement,
    owner: FaceOwner,
    /,
    *,
    workset: FaceCellWorkset | None = None,
) -> FaceArrangementCells:
    """Enumerate every open region inside the source trim exhaustively."""
    if owner not in state.arcs or owner not in state.domains:
        raise ValueError(
            f"extract_face_arrangement_cells.owner must have prepared arcs and a trim domain; got owner={owner}"
        )
    if workset is None:
        workset = prepare_face_cell_workset(state, owner)
    roots = tuple(
        sorted(
            set(
                (
                    *_root_ids(workset.cuts),
                    *workset.source_root_ids,
                    *workset.intersection_roots,
                )
            )
        )
    )
    cells: list[FaceArrangementCell] = []
    covered: tuple[HalfedgeKey, ...] = ()
    excluded: list[tuple[HalfedgeKey, ...]] = []
    unresolved = list(workset.unresolved)
    if not unresolved:
        try:
            pieces = _full_pieces(state, owner, workset)
            loops, components = _cycles(pieces)
            covered = tuple(sorted(_halfedge_key(piece) for piece in pieces))
            published = _publish_face_cells(
                state, owner, loops, components, cells, excluded
            )
            cells, excluded = published.cells, published.excluded
        except BRepBooleanFailure as failure:
            unresolved.append(
                FaceCellUnresolved(str(failure), tuple(arc.token for arc in workset.arcs))
            )
    complete = not unresolved
    return FaceArrangementCells(
        owner,
        tuple(cells),
        covered,
        tuple(excluded),
        roots if complete else (),
        () if complete else roots,
        tuple(unresolved),
        complete,
        workset.quotient_sources,
        workset.overlay_sources,
        workset.intersection_roots,
        workset.branch_owners,
        workset.parent_tokens,
    )


def _chart_ratio(first: ChartScalar, second: ChartScalar) -> Fraction | None:
    """A rational quotient only when both native-period coefficients agree."""
    a, b = chart_parts(first), chart_parts(second)
    pivot = next((index for index, value in enumerate(b) if value), None)
    if pivot is None:
        return None
    ratio = a[pivot] / b[pivot]
    return ratio if all(x == ratio * y for x, y in zip(a, b, strict=True)) else None


def _arc_scalar_map(arc: Arc) -> tuple[ChartScalar, ChartScalar] | None:
    """Return the raw-carrier scalar as an affine expression in the local trim."""
    if not isinstance(arc.trim, CurveTrimSegment):
        return Fraction(arc.offset), Fraction(arc.scale)
    endpoints: list[ChartScalar] = []
    for value, root in (
        (arc.trim.first, arc.trim.first_root),
        (arc.trim.last, arc.trim.last_root),
    ):
        match root:
            case None:
                endpoints.append(Fraction(value))
            case NativePeriodEndpoint():
                endpoints.append(root.exact_parameter)
            case ConicParameterEndpoint():
                # A proved affine chart transport keeps its source parameter.
                if root.parameter_exact is None or carrier_payload(
                    root.carrier
                ) != carrier_payload(affine_transport_source(arc.trim.curve)):
                    return None
                endpoints.append(root.parameter_exact)
            case TrimRootEndpoint() as endpoint:
                parameter = conic_rootline_endpoint_parameter(arc.trim.curve, endpoint)
                if parameter is None:
                    return None
                endpoints.append(parameter)
            case BranchRootEndpoint():
                return None
            case _:
                return None
    first, last = endpoints if not arc.trim.reversed else tuple(reversed(endpoints))
    return first, chart_add(last, chart_scale(first, Fraction(-1)))


def _fixed_chart_cut(arc: Arc, cut: Cut) -> bool:
    if cut.endpoint is None:
        return True
    scalar = _arc_scalar_map(arc)
    if scalar is None:
        return False
    if isinstance(cut.endpoint, NativePeriodEndpoint):
        exact_parameter = cut.endpoint.exact_parameter
    elif isinstance(cut.endpoint, TrimRootEndpoint) and isinstance(
        arc.trim, CurveTrimSegment
    ):
        exact_parameter = conic_rootline_endpoint_parameter(arc.trim.curve, cut.endpoint)
        if exact_parameter is None:
            return False
    else:
        return False
    return exact_parameter == chart_add(
        scalar[0], chart_scale(scalar[1], Fraction(cut.parameter))
    )


def _normalized_line(
    arc: Arc,
) -> tuple[tuple[ChartScalar, ...], tuple[ChartScalar, ...]] | None:
    coefficients, scalar = line_chart_coefficients(arc.pcurve), _arc_scalar_map(arc)
    if coefficients is None or scalar is None:
        return None
    origin, direction = coefficients
    offset, scale = scalar
    return (
        tuple(
            chart_add(value, chart_scale(offset, derivative))
            for value, derivative in zip(origin, direction, strict=True)
        ),
        tuple(chart_scale(scale, value) for value in direction),
    )


def _line_corner_node(
    root: TrimIntersectionRoot, source: Arc, target: Arc, operand: int, endpoint: float
) -> str | None:
    """Use source line coefficients and root uniqueness to prove a corner alias."""
    a, b = _normalized_line(source), _normalized_line(target)
    if a is None or b is None:
        return None
    point = tuple(
        chart_add(origin, Fraction(endpoint) * direction)
        for origin, direction in zip(*a, strict=True)
    )
    pivot = next((index for index, value in enumerate(b[1]) if value), None)
    if pivot is None:
        return None
    parameter = _chart_ratio(
        chart_add(point[pivot], chart_scale(b[0][pivot], Fraction(-1))), b[1][pivot]
    )
    if parameter is None:
        return None
    if any(
        value != chart_add(origin, parameter * direction)
        for value, origin, direction in zip(point, *b, strict=True)
    ):
        return None
    other = 1 - operand
    if (
        not Fraction(float(root.parameter_lower[other]))
        <= parameter
        <= Fraction(float(root.parameter_upper[other]))
    ):
        return None
    if not root.parameter_lower[operand] <= endpoint <= root.parameter_upper[operand]:
        return None
    return (
        source.first_node
        if endpoint == _curve_parameter_interval(source.trim)[0]
        else source.last_node
    )


@checked
def scalar_phase(first: Arc, second: Arc) -> tuple[Fraction, Fraction] | None:
    """Prove first.trim(s) == second.trim(scale*s+offset) for all s."""
    a, b = _normalized_line(first), _normalized_line(second)
    if a is not None and b is not None:
        origin_a, direction_a = a
        origin_b, direction_b = b
        pivot = next(
            (index for index, value in enumerate(direction_b) if value != 0), None
        )
        if pivot is None:
            return None
        scale = _chart_ratio(direction_a[pivot], direction_b[pivot])
        offset = _chart_ratio(
            chart_add(origin_a[pivot], chart_scale(origin_b[pivot], Fraction(-1))),
            direction_b[pivot],
        )
        if scale is None or offset is None or not scale:
            return None
        if any(
            x != chart_scale(y, scale)
            for x, y in zip(direction_a, direction_b, strict=True)
        ) or any(
            x != chart_add(y, chart_scale(d, offset))
            for x, y, d in zip(origin_a, origin_b, direction_b, strict=True)
        ):
            return None
        return scale, offset
    identity = (
        ((Fraction(1), Fraction(0)), (Fraction(0), Fraction(1))),
        (Fraction(0), Fraction(0)),
    )
    correspondence = pcurve_affine_correspondence(first.pcurve, second.pcurve)
    rooted = tuple(
        arc.trim
        for arc in (first, second)
        if isinstance(arc.trim, CurveTrimSegment)
        and (arc.trim.first_root is not None or arc.trim.last_root is not None)
    )
    if rooted:
        if (
            correspondence != identity
            or not isinstance(first.trim, CurveTrimSegment)
            or not isinstance(second.trim, CurveTrimSegment)
        ):
            return None
        for a_root, b_root in (
            (first.trim.first_root, second.trim.first_root),
            (first.trim.last_root, second.trim.last_root),
        ):
            match a_root:
                case None:
                    if a_root is not b_root:
                        return None
                case NativePeriodEndpoint() if isinstance(b_root, NativePeriodEndpoint):
                    # The proved common p-curve atom establishes the carrier map.
                    # Authored period scalars compare expressions, not wrapper IDs.
                    if a_root.exact_parameter != b_root.exact_parameter or (
                        root_parameter_in_source(first.pcurve, a_root)
                        != root_parameter_in_source(second.pcurve, b_root)
                    ):
                        return None
                case ConicParameterEndpoint():
                    if not isinstance(
                        b_root, ConicParameterEndpoint
                    ) or not same_root_endpoint(a_root, b_root):
                        return None
                case TrimRootEndpoint() | BranchRootEndpoint() | NativePeriodEndpoint():
                    if b_root is None:
                        return None
                    if not same_root_endpoint(a_root, b_root) or root_parameter_in_source(
                        first.pcurve, a_root
                    ) != root_parameter_in_source(second.pcurve, b_root):
                        return None
                case _:
                    return None
        if first.trim.first != second.trim.first or first.trim.last != second.trim.last:
            return None
    if correspondence == identity:
        return Fraction(first.scale) / Fraction(second.scale), (
            Fraction(first.offset) - Fraction(second.offset)
        ) / Fraction(second.scale)
    return None


def _overlay_arcs(
    state: Arrangement,
    owner: FaceOwner,
    overlay: CoincidentFaceOverlay,
) -> tuple[Arc, ...]:
    model = state.models[owner[0]]
    if model.face_ids[owner[1]] != overlay.first_face_id:
        raise ValueError(
            f"face_cells.overlay.first_face_id must equal {model.face_ids[owner[1]]!r}; got {overlay.first_face_id!r}"
        )
    result = []
    for loops in (overlay.first_loops, overlay.second_loops):
        for loop_index, loop in enumerate(loops):
            for ordinal, source in enumerate(loop):
                first, last = source.parameter_range
                roots = source.coedge_roots
                trim = CurveTrimSegment(
                    source.pcurve,
                    first,
                    last,
                    reversed=source.sense < 0,
                    first_root=roots[0],
                    last_root=roots[1],
                )
                vertices = (
                    source.vertex_ids
                    if source.sense > 0
                    else tuple(reversed(source.vertex_ids))
                )
                prefix = f"overlay-chart:{model.face_ids[owner[1]]}:source:{source.face_id}:loop:{loop_index}"
                result.append(
                    Arc(
                        f"overlay:{source.certificate_id}",
                        owner,
                        trim,
                        source.curve,
                        source.pcurve,
                        first if source.sense > 0 else last,
                        (last - first) * source.sense,
                        f"{prefix}:corner:{ordinal}",
                        f"{prefix}:corner:{(ordinal + 1) % len(loop)}",
                        str(vertices[0]),
                        str(vertices[1]),
                        source.edge_id.index,
                        None,
                    )
                )
    return tuple(result)


@final
class _OverlayGraph(StrictModule):
    arcs: tuple[Arc, ...]
    cuts: dict[str, list[Cut]]
    sources: dict[str, CoincidentFaceArc]
    prepared_native: set[str]


def _prepare_overlay_graph(
    state: Arrangement,
    owner: FaceOwner,
    overlays: tuple[CoincidentFaceOverlay, ...],
) -> _OverlayGraph:
    unique_arcs: dict[str, Arc] = {}
    sources: dict[str, CoincidentFaceArc] = {}
    for overlay in overlays:
        for arc in _overlay_arcs(state, owner, overlay):
            unique_arcs.setdefault(arc.token, arc)
        for loops in (overlay.first_loops, overlay.second_loops):
            for loop in loops:
                for source in loop:
                    sources.setdefault(f"overlay:{source.certificate_id}", source)
    arcs = tuple(unique_arcs.values())
    cuts: dict[str, list[Cut]] = {}
    prepared_native: set[str] = set()
    parent_arcs = {arc.token: arc for arc in state.arcs[owner]}
    for arc in arcs:
        source = sources[arc.token]
        parent_token = f"source:{owner[0]}:coedge:{source.coedge}"
        if (
            source.face_id == state.models[owner[0]].face_ids[owner[1]]
            and parent_token in parent_arcs
        ):
            original = parent_arcs[parent_token]
            unique_arcs[arc.token] = replace(
                arc,
                first_node=original.first_node,
                last_node=original.last_node,
                first_vertex=original.first_vertex,
                last_vertex=original.last_vertex,
            )
            cuts[arc.token] = list(state.cuts[parent_token])
            prepared_native.add(arc.token)
            continue
        roots = (
            source.coedge_roots
            if source.sense > 0
            else tuple(reversed(source.coedge_roots))
        )
        vertex_roots = (
            source.vertex_roots
            if source.sense > 0
            else tuple(reversed(source.vertex_roots))
        )
        parameters = jnp.asarray((0.0, 1.0), dtype=jnp.float64)
        points = np.asarray(arc.trim.evaluate(parameters), dtype=np.float64)
        patch = state.models[owner[0]].patches[owner[1]]
        xyz = np.asarray(patch.evaluate(jnp.asarray(points)), dtype=np.float64)
        cuts[arc.token] = [
            Cut(
                0.0,
                0.0,
                0.0,
                arc.first_node,
                arc.first_vertex,
                roots[0],
                vertex_roots[0],
                xyz[0],
            ),
            Cut(
                1.0,
                1.0,
                1.0,
                arc.last_node,
                arc.last_vertex,
                roots[1],
                vertex_roots[1],
                xyz[1],
            ),
        ]
    arcs = tuple(unique_arcs.values())
    # The parent has already discovered all coupled branch roots.
    for arc in state.arcs[owner]:
        if arc.branch is not None:
            arcs += (arc,)
            cuts[arc.token] = list(state.cuts[arc.token])
            prepared_native.add(arc.token)
    return _OverlayGraph(
        arcs=arcs, cuts=cuts, sources=sources, prepared_native=prepared_native
    )


@final
class _ScalarPhases(StrictModule):
    phases: list[tuple[Arc, Arc, Fraction, Fraction]]
    unresolved: list[FaceCellUnresolved]


def _prepare_scalar_phases(
    arcs: tuple[Arc, ...],
    cuts: dict[str, list[Cut]],
    aliases: dict[str, str],
) -> _ScalarPhases:
    phases: list[tuple[Arc, Arc, Fraction, Fraction]] = []
    unresolved: list[FaceCellUnresolved] = []
    try:
        for first, second in combinations(arcs, 2):
            phase = scalar_phase(first, second)
            if phase is not None:
                phases.append((first, second, *phase))
        # Fixed scalar endpoint identities are established before cross-family
        # events, so identical authored corners need no new isolated root.
        for first, second, scale, offset in phases:
            for cut in cuts[first.token]:
                value = scale * Fraction(cut.parameter) + offset
                for other in cuts[second.token]:
                    fixed = _fixed_chart_cut(first, cut) and _fixed_chart_cut(
                        second, other
                    )
                    same_root = (
                        cut.endpoint is not None
                        and other.endpoint is not None
                        and same_root_endpoint(cut.endpoint, other.endpoint)
                        and root_parameter_in_source(first.pcurve, cut.endpoint)
                        == root_parameter_in_source(second.pcurve, other.endpoint)
                    )
                    if value == Fraction(other.parameter) and (fixed or same_root):
                        a_node, b_node = (
                            resolve_node(cut.node, aliases),
                            resolve_node(other.node, aliases),
                        )
                        merge_node_aliases(aliases, a_node, b_node)
    except BRepBooleanFailure as failure:
        unresolved.append(FaceCellUnresolved(str(failure)))
    return _ScalarPhases(phases=phases, unresolved=unresolved)


@final
class _OverlayEvents(StrictModule):
    roots: dict[str, TrimIntersectionRoot]


def _record_overlay_events(
    state: Arrangement,
    owner: FaceOwner,
    first: Arc,
    second: Arc,
    result: CurveIntersectionResult,
    cuts: dict[str, list[Cut]],
    aliases: dict[str, str],
    unresolved: list[FaceCellUnresolved],
) -> _OverlayEvents:
    event_roots: dict[str, TrimIntersectionRoot] = {}
    for event in result.points:
        if event.kind != "crossing":
            unresolved.append(
                FaceCellUnresolved(
                    "overlay singular junction lacks tangent order proof",
                    (first.token, second.token),
                )
            )
            continue
        root = TrimIntersectionRoot(
            first.trim,
            second.trim,
            parameter_lower=event.parameter_lower,
            parameter_upper=event.parameter_upper,
        )
        event_roots[root.root_id] = root
        node = f"overlay-root:{root.root_id}:face:{owner}"
        for operand, arc in enumerate((first, second)):
            parameter = float(root.parameters[operand])
            lower, upper = (
                float(root.parameter_lower[operand]),
                float(root.parameter_upper[operand]),
            )
            local_node = node
            domain_first, domain_last = _curve_parameter_interval(arc.trim)
            if lower <= domain_first <= upper or lower <= domain_last <= upper:
                corner = domain_first if lower <= domain_first <= upper else domain_last
                other_arc = second if operand == 0 else first
                proved_node = _line_corner_node(root, arc, other_arc, operand, corner)
                if proved_node is None:
                    unresolved.append(
                        FaceCellUnresolved(
                            "endpoint event lacks an exact source-node alias",
                            (first.token, second.token),
                            (
                                arc.first_node
                                if corner == domain_first
                                else arc.last_node,
                            ),
                        )
                    )
                    continue
                local_node = proved_node
                old_node, root_node = (
                    resolve_node(local_node, aliases),
                    resolve_node(node, aliases),
                )
                merge_node_aliases(aliases, old_node, root_node)
            endpoint = TrimRootEndpoint(root, "first" if operand == 0 else "second")
            patch = state.models[owner[0]].patches[owner[1]]
            xyz = np.asarray(
                patch.evaluate(jnp.asarray(event.point, dtype=jnp.float64)),
                dtype=np.float64,
            )
            if local_node != node:
                values = cuts[arc.token]
                index = 0 if local_node == arc.first_node else 1
                values[index] = replace(values[index], node=node)
            else:
                cuts[arc.token].append(
                    Cut(parameter, lower, upper, node, node, endpoint, None, xyz)
                )
    return _OverlayEvents(roots=event_roots)


@checked
def prepare_face_cell_workset(
    state: Arrangement,
    owner: FaceOwner,
    /,
    *,
    overlays: tuple[CoincidentFaceOverlay, ...] = (),
    intersection: Callable[[AbstractCurve, AbstractCurve], CurveIntersectionResult]
    | None = None,
) -> FaceCellWorkset:
    """Prepare a complete graph from common-chart counterparts and branches."""
    if not overlays:
        return FaceCellWorkset(
            tuple(state.arcs[owner]),
            {arc.token: tuple(state.cuts[arc.token]) for arc in state.arcs[owner]},
            branch_owners={
                arc.token: state.branch_owners[arc.token]
                for arc in state.arcs[owner]
                if arc.branch is not None
            },
        )
    graph = _prepare_overlay_graph(state, owner, overlays)
    arcs, cuts, sources = graph.arcs, graph.cuts, graph.sources
    prepared_native = graph.prepared_native
    aliases: dict[str, str] = {}
    event_roots: dict[str, TrimIntersectionRoot] = {}
    scalar_plan = _prepare_scalar_phases(arcs, cuts, aliases)
    phases, unresolved = scalar_plan.phases, scalar_plan.unresolved
    phase_pairs = {
        frozenset((first.token, second.token)) for first, second, _, _ in phases
    }
    for first, second in combinations(arcs, 2):
        if unresolved:
            break
        if frozenset((first.token, second.token)) in phase_pairs:
            continue
        if first.token in prepared_native and second.token in prepared_native:
            continue
        shared_nodes = {resolve_node(cut.node, aliases) for cut in cuts[first.token]} & {
            resolve_node(cut.node, aliases) for cut in cuts[second.token]
        }
        if (
            shared_nodes
            and _normalized_line(first) is not None
            and _normalized_line(second) is not None
        ):
            continue
        crossing = _exact_line_crossing(first, second)
        if crossing is False:
            continue
        if crossing is not None and _add_exact_line_crossing(
            state, owner, first, second, crossing, cuts, aliases
        ):
            continue
        try:
            pair = intersect_arc_pair(
                first,
                second,
                state.policy.intersection,
                intersection=intersection,
            )
        except BRepBooleanFailure as failure:
            unresolved.append(
                FaceCellUnresolved(str(failure), (first.token, second.token))
            )
            break
        result = pair.result
        if result is None:
            continue
        if not result.complete or result.coincident:
            unresolved.append(
                FaceCellUnresolved(
                    "overlay intersections or scalar-phase coincidence unresolved",
                    (first.token, second.token),
                )
            )
            continue
        try:
            events = _record_overlay_events(
                state, owner, first, second, result, cuts, aliases, unresolved
            )
        except BRepBooleanFailure as failure:
            unresolved.append(
                FaceCellUnresolved(str(failure), (first.token, second.token))
            )
            break
        event_roots.update(events.roots)
    try:
        result = _quotient_workset(arcs, cuts, aliases, phases, unresolved)
    except BRepBooleanFailure as failure:
        unresolved.append(FaceCellUnresolved(str(failure)))
        result = FaceCellWorkset(
            arcs,
            {key: tuple(values) for key, values in cuts.items()},
            unresolved=tuple(unresolved),
        )
    atom_sources = {
        arc.token: sources[arc.parent_token or arc.token]
        for arc in result.arcs
        if (arc.parent_token or arc.token) in sources
    }
    return replace(
        result,
        overlay_sources={**sources, **atom_sources},
        source_root_ids=_root_ids({key: tuple(values) for key, values in cuts.items()}),
        intersection_roots=event_roots,
        branch_owners={
            arc.token: state.branch_owners[arc.parent_token or arc.token]
            for arc in result.arcs
            if arc.branch is not None
        },
    )


def _exact_line_crossing(
    first: Arc, second: Arc
) -> tuple[Fraction, Fraction] | Literal[False] | None:
    """Solve a local affine-line crossing in Q + Q*(2*pi) using rational coefficients.

    Native 2*pi is transcendental, so a rational crossing must satisfy both
    coefficients of each chart coordinate. Non-rational crossings remain with
    the root owner; mathematical period expressions never become binary64 atoms.
    """
    a, b = _normalized_line(first), _normalized_line(second)
    if a is None or b is None:
        return None
    (origin_a, direction_a), (origin_b, direction_b) = a, b
    rows = []
    for oa, ob, da, db in zip(origin_a, origin_b, direction_a, direction_b, strict=True):
        delta = chart_add(ob, chart_scale(oa, Fraction(-1)))
        rows.extend(
            zip(chart_parts(da), chart_parts(db), chart_parts(delta), strict=True)
        )
    for left, right in combinations(rows, 2):
        ax, bx, rx = left
        ay, by, ry = right
        determinant = bx * ay - ax * by
        if not determinant:
            continue
        s = (bx * ry - by * rx) / determinant
        t = (ax * ry - ay * rx) / determinant
        if any(x * s - y * t != value for x, y, value in rows):
            return None
        a_first, a_last = _curve_parameter_interval(first.trim)
        b_first, b_last = _curve_parameter_interval(second.trim)
        if not (
            Fraction(a_first) <= s <= Fraction(a_last)
            and Fraction(b_first) <= t <= Fraction(b_last)
        ):
            return False
        return s, t
    return _collinear_line_contact(rows, first, second)


def _collinear_line_contact(
    rows: list[tuple[Fraction, Fraction, Fraction]], first: Arc, second: Arc
) -> tuple[Fraction, Fraction] | Literal[False] | None:
    """Resolve rank-one line systems ``x * s - y * t == r`` exactly.

    Parallel distinct carriers never meet. On one carrier the second parameter
    maps affinely onto the first; disjoint ranges do not meet and ranges
    touching at one parameter meet at that single endpoint. A positive-length
    overlap is a coincident segment and stays with its owner.
    """
    pivot = next((row for row in rows if row[0]), None)
    if pivot is None:
        return None
    pivot_x, pivot_y, pivot_r = pivot
    if not pivot_y:
        return None
    if any(value * pivot_x != x * pivot_r for x, _y, value in rows):
        return False
    bounds = (
        *_curve_parameter_interval(first.trim),
        *_curve_parameter_interval(second.trim),
    )
    if not all(np.isfinite(bounds)):
        return None
    a_first, a_last, b_first, b_last = (Fraction(value) for value in bounds)
    mapped = tuple((pivot_r + pivot_y * t) / pivot_x for t in (b_first, b_last))
    lower = max(a_first, min(mapped))
    upper = min(a_last, max(mapped))
    if lower > upper:
        return False
    if lower < upper:
        return None
    return lower, (pivot_x * lower - pivot_r) / pivot_y


def _add_exact_line_crossing(
    state: Arrangement,
    owner: FaceOwner,
    first: Arc,
    second: Arc,
    crossing: tuple[Fraction, Fraction],
    cuts: dict[str, list[Cut]],
    aliases: dict[str, str],
) -> bool:
    """Record a rational line crossing as fixed cuts sharing one node.

    An existing fixed cut at the proved parameter (an authored corner or a
    exactly transported endpoint) supplies the node; otherwise both arcs get a
    new fixed node. An isolated root cut whose enclosure meets the crossing, an
    unrepresentable local parameter, or a new native-period world point remains
    with its root owner. Authored period scalars retain their rational/turn coefficients.
    """
    if any(Fraction(float(value)) != value for value in crossing):
        return False
    existing: list[Cut | None] = []
    for arc, value in ((first, crossing[0]), (second, crossing[1])):
        if any(
            cut.endpoint is not None
            and not _fixed_chart_cut(arc, cut)
            and Fraction(cut.lower) <= value <= Fraction(cut.upper)
            for cut in cuts[arc.token]
        ):
            return False
        existing.append(
            next(
                (cut for cut in cuts[arc.token] if Fraction(cut.parameter) == value), None
            )
        )
    origin, direction = _normalized_line(first) or ((), ())
    point = tuple(
        chart_add(value, chart_scale(slope, crossing[0]))
        for value, slope in zip(origin, direction, strict=True)
    )
    uv = np.asarray(
        [
            float(value)
            if isinstance(value, Fraction)
            else float(value.rational) + float(value.turns) * float(np.pi * 2.0)
            for value in point
        ],
        dtype=np.float64,
    )
    if uv.shape != (2,):
        return False
    if existing[0] is not None and existing[1] is not None:
        a, b = (
            resolve_node(existing[0].node, aliases),
            resolve_node(existing[1].node, aliases),
        )
        merge_node_aliases(aliases, a, b)
        return True
    known = existing[0] if existing[0] is not None else existing[1]
    if known is None and any(isinstance(value, PeriodOffset) for value in point):
        # A nonliteral world vertex needs an isolated source root.
        return False
    if known is None:
        node = f"line-crossing:{owner}:{first.token}:{crossing[0]}:{second.token}:{crossing[1]}"
        xyz = np.asarray(
            state.models[owner[0]]
            .patches[owner[1]]
            .evaluate(jnp.asarray(uv, dtype=jnp.float64)),
            dtype=np.float64,
        )
        template = Cut(0.0, 0.0, 0.0, node, node, None, None, xyz)
    else:
        template = replace(known, endpoint=None)
    for arc, value, cut in (
        (first, crossing[0], existing[0]),
        (second, crossing[1], existing[1]),
    ):
        if cut is None:
            parameter = float(value)
            endpoint = None
            if isinstance(arc.trim, CurveTrimSegment):
                native = next(
                    (
                        root
                        for root in (arc.trim.first_root, arc.trim.last_root)
                        if isinstance(root, NativePeriodEndpoint)
                    ),
                    None,
                )
                scalar = _arc_scalar_map(arc)
                if native is not None and scalar is not None:
                    raw = chart_add(scalar[0], chart_scale(scalar[1], value))
                    rational, turns = chart_parts(raw)
                    endpoint = NativePeriodEndpoint(
                        arc.pcurve,
                        native.patch,
                        native.axis,
                        rational=rational,
                        turns=turns,
                    )
            cuts[arc.token].append(
                replace(
                    template,
                    parameter=parameter,
                    lower=parameter,
                    upper=parameter,
                    endpoint=endpoint,
                )
            )
    return True


def _transport_phase_cut(
    source: Arc, target: Arc, cut: Cut, factor: Fraction, shift: Fraction
) -> Cut | FaceCellUnresolved | None:
    value = factor * Fraction(cut.parameter) + shift
    first, last = _curve_parameter_interval(target.trim)
    if not Fraction(first) <= value <= Fraction(last):
        return None
    representative = float(value)
    endpoint = cut.endpoint
    exact_local_parameter: Fraction | None = None
    match endpoint:
        case None:
            if Fraction(representative) != value:
                return FaceCellUnresolved(
                    "overlap scalar endpoint has no exact represented parameter",
                    (source.token, target.token),
                    (cut.node,),
                )
        case NativePeriodEndpoint():
            scalar = _arc_scalar_map(target)
            if scalar is None or not _fixed_chart_cut(source, cut):
                return FaceCellUnresolved(
                    "native overlap endpoint lacks an exact local scalar map",
                    (source.token, target.token),
                    (cut.node,),
                )
            raw = chart_add(scalar[0], chart_scale(scalar[1], value))
            rational, turns = chart_parts(raw)
            endpoint = NativePeriodEndpoint(
                target.pcurve,
                endpoint.patch,
                endpoint.axis,
                rational=rational,
                turns=turns,
            )
        case TrimRootEndpoint() | BranchRootEndpoint():
            if pcurve_affine_correspondence(source.pcurve, target.pcurve) is None:
                return FaceCellUnresolved(
                    "distinct-carrier overlap root requires scalar-phase root transport",
                    (source.token, target.token),
                    (cut.node,),
                )
            raw_scale = Fraction(target.scale) * factor / Fraction(source.scale)
            raw_offset = (
                Fraction(target.offset)
                + Fraction(target.scale) * shift
                - raw_scale * Fraction(source.offset)
            )
            scale_float, offset_float = float(raw_scale), float(raw_offset)
            if Fraction(scale_float) != raw_scale or Fraction(offset_float) != raw_offset:
                return FaceCellUnresolved(
                    "overlap root affine expression is not exactly representable",
                    (source.token, target.token),
                    (cut.node,),
                )
            if raw_scale != 1 or raw_offset != 0:
                endpoint = affine_root_endpoint(endpoint, scale_float, offset_float)
        case ConicParameterEndpoint():
            if (
                not isinstance(source.trim, CurveTrimSegment)
                or not isinstance(target.trim, CurveTrimSegment)
                or pcurve_affine_correspondence(endpoint.carrier, source.trim.curve)
                is None
                or pcurve_affine_correspondence(source.pcurve, target.pcurve) is None
            ):
                return FaceCellUnresolved(
                    "conic overlap endpoint lacks an exact shared source-parameter carrier",
                    (source.token, target.token),
                    (cut.node,),
                )
            raw_scale = Fraction(target.scale) * factor / Fraction(source.scale)
            raw_offset = (
                Fraction(target.offset)
                + Fraction(target.scale) * shift
                - raw_scale * Fraction(source.offset)
            )
            if endpoint.parameter_exact is None:
                if (
                    raw_scale != 1
                    or raw_offset != 0
                    or carrier_payload(endpoint.carrier)
                    != carrier_payload(affine_transport_source(target.trim.curve))
                ):
                    return FaceCellUnresolved(
                        "conic overlap endpoint has no exact scalar parameter transport",
                        (source.token, target.token),
                        (cut.node,),
                    )
            else:
                exact_parameter = raw_scale * endpoint.parameter_exact + raw_offset
                source_lower = Fraction.from_float(float(target.trim.first))
                source_upper = Fraction.from_float(float(target.trim.last))
                if not source_lower <= exact_parameter <= source_upper:
                    return None
                # An affine chart transport keeps its source carrier's parameter.
                endpoint = ConicParameterEndpoint(
                    endpoint.root,
                    affine_transport_source(target.trim.curve),
                    exact_parameter,
                    endpoint.point_exact,
                )
                exact_local_parameter = (
                    exact_parameter - Fraction(target.offset)
                ) / Fraction(target.scale)
                if not Fraction(first) <= exact_local_parameter <= Fraction(last):
                    return None
                representative = float(exact_local_parameter)
        case _:
            assert_never(endpoint)
    lower = factor * Fraction(cut.lower) + shift
    upper = factor * Fraction(cut.upper) + shift
    lower, upper = min(lower, upper), max(lower, upper)
    lo, hi = float(lower), float(upper)
    if Fraction(lo) > lower:
        lo = np.nextafter(lo, -np.inf)
    if Fraction(hi) < upper:
        hi = np.nextafter(hi, np.inf)
    if exact_local_parameter is not None:
        if not lower <= exact_local_parameter <= upper:
            return FaceCellUnresolved(
                "conic overlap root leaves its transported isolation interval",
                (source.token, target.token),
                (cut.node,),
            )
        if representative < lo:
            lo = representative
        if representative > hi:
            hi = representative
    return replace(cut, parameter=representative, lower=lo, upper=hi, endpoint=endpoint)


@final
class _PhaseCutMatches(StrictModule):
    unresolved: tuple[FaceCellUnresolved, ...]


def _merge_phase_cut_matches(
    source: Arc,
    target: Arc,
    cut: Cut,
    transported: Cut,
    matches: list[Cut],
    aliases: dict[str, str],
) -> _PhaseCutMatches:
    unresolved: list[FaceCellUnresolved] = []
    for other in matches:
        fixed = _fixed_chart_cut(target, transported) and _fixed_chart_cut(target, other)
        same_root = (
            transported.endpoint is not None
            and other.endpoint is not None
            and same_root_endpoint(transported.endpoint, other.endpoint)
            and root_parameter_in_source(target.pcurve, transported.endpoint)
            == root_parameter_in_source(target.pcurve, other.endpoint)
        )
        if not fixed and not same_root:
            unresolved.append(
                FaceCellUnresolved(
                    "overlap endpoints lack an exact common source root",
                    (source.token, target.token),
                    (cut.node, other.node),
                )
            )
            continue
        a, b = resolve_node(other.node, aliases), resolve_node(cut.node, aliases)
        merge_node_aliases(aliases, a, b)
    return _PhaseCutMatches(unresolved=tuple(unresolved))


@final
class _PhaseCutTransport(StrictModule):
    aliases: dict[str, str]


def _transport_phase_endpoints(
    cuts: dict[str, list[Cut]],
    aliases: dict[str, str],
    phases: list[tuple[Arc, Arc, Fraction, Fraction]],
    unresolved: list[FaceCellUnresolved],
) -> _PhaseCutTransport:
    for first, second, scale, offset in phases:
        for source, target, factor, shift in (
            (first, second, scale, offset),
            (second, first, 1 / scale, -offset / scale),
        ):
            for cut in tuple(cuts[source.token]):
                same_node = [
                    other
                    for other in cuts[target.token]
                    if resolve_node(other.node, aliases)
                    == resolve_node(cut.node, aliases)
                ]
                if same_node:
                    _bind_same_node_cut(
                        source, target, cut, factor, shift, same_node, cuts
                    )
                    continue
                transported = _transport_phase_cut(source, target, cut, factor, shift)
                if transported is None:
                    continue
                if isinstance(transported, FaceCellUnresolved):
                    unresolved.append(transported)
                    continue
                matches = [
                    other
                    for other in cuts[target.token]
                    if other.parameter == transported.parameter
                ]
                if matches:
                    matched = _merge_phase_cut_matches(
                        source, target, cut, transported, matches, aliases
                    )
                    unresolved.extend(matched.unresolved)
                    continue
                cuts[target.token].append(transported)
    aliases = {node: resolve_node(node, aliases) for node in tuple(aliases)}
    return _PhaseCutTransport(aliases=aliases)


def _bind_same_node_cut(
    source: Arc,
    target: Arc,
    cut: Cut,
    factor: Fraction,
    shift: Fraction,
    same_node: list[Cut],
    cuts: dict[str, list[Cut]],
) -> None:
    """Attach a transported source root to an unbound cut at the same node.

    A fixed chart crossing can reach a scalar-phase partner's root node before
    phase transport; the transported root then binds that existing cut instead
    of leaving a source-root vertex without its edge binding.
    """
    if cut.endpoint is None or any(other.endpoint is not None for other in same_node):
        return
    transported = _transport_phase_cut(source, target, cut, factor, shift)
    if not isinstance(transported, Cut) or transported.endpoint is None:
        return
    target_cuts = cuts[target.token]
    for index, other in enumerate(target_cuts):
        if other in same_node and other.parameter == transported.parameter:
            target_cuts[index] = replace(other, endpoint=transported.endpoint)


def _quotient_workset(
    arcs: tuple[Arc, ...],
    cuts: dict[str, list[Cut]],
    aliases: dict[str, str],
    phases: list[tuple[Arc, Arc, Fraction, Fraction]],
    unresolved: list[FaceCellUnresolved],
) -> FaceCellWorkset:
    transported = _transport_phase_endpoints(cuts, aliases, phases, unresolved)
    aliases = transported.aliases
    quotient: dict[tuple[str, str, str], tuple[str, ...]] = {}
    retained: list[Arc] = []
    retained_cuts: dict[str, tuple[Cut, ...]] = {}
    atoms: dict[tuple[str, str], tuple[Arc, Cut, Cut]] = {}
    atom_sources: dict[str, str] = {}
    phase_pairs = {frozenset((a.token, b.token)) for a, b, _, _ in phases}
    for arc in arcs:
        ordered = sorted(cuts[arc.token], key=lambda cut: cut.parameter)
        unique: list[Cut] = []
        for cut in ordered:
            cut = replace(cut, node=aliases.get(cut.node, cut.node))
            if unique and cut.parameter == unique[-1].parameter:
                if cut.node != unique[-1].node:
                    unresolved.append(
                        FaceCellUnresolved(
                            "overlap endpoint root alias is unresolved",
                            (arc.token,),
                            (cut.node, unique[-1].node),
                        )
                    )
                if unique[-1].endpoint is None and cut.endpoint is not None:
                    unique[-1] = cut
                continue
            unique.append(cut)
        for first, last in zip(unique[:-1], unique[1:], strict=True):
            nodes = (min(first.node, last.node), max(first.node, last.node))
            existing = atoms.get(nodes)
            if (
                existing is not None
                and frozenset((atom_sources[existing[0].token], arc.token)) in phase_pairs
            ):
                key = (existing[0].token, existing[1].node, existing[2].node)
                quotient[key] = (*quotient.get(key, (existing[0].token,)), arc.token)
                continue
            # A private atom keeps the source carrier and edge, but uses
            # its own workset token to prevent recombining a removed overlap.
            atom = replace(
                arc,
                token=f"{arc.token}:atom:{float(first.parameter).hex()}:{float(last.parameter).hex()}",
                parent_token=arc.parent_token or arc.token,
            )
            retained.append(atom)
            retained_cuts[atom.token] = (first, last)
            atoms[nodes] = atom, first, last
            atom_sources[atom.token] = arc.token
    return FaceCellWorkset(
        tuple(retained),
        retained_cuts,
        aliases,
        quotient,
        tuple(unresolved),
        parent_tokens={arc.token: arc.parent_token or arc.token for arc in retained},
    )
