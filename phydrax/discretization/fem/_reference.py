#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import assert_never, final, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array, lax
from jax.typing import ArrayLike

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...exterior._form_type import FormType, FormValueSpec
from ...typing import parse
from .._cell_ordering import vtk_lagrange_reference_nodes
from .._reference_cell import reference_cell_topology
from .._spaces import FieldRepresentation


if TYPE_CHECKING:
    from ._form_elements import FormBasis
    from ._nodal_reference import ExactNodalReferenceNode

type ElementContinuity = Literal["conforming", "discontinuous"]
type ElementConformity = Literal["H1", "Hcurl", "Hdiv", "L2", "HLambda"]
type ElementMapping = Literal[
    "identity", "covariant_piola", "contravariant_piola", "density", "exterior"
]
SerendipityCellKind: TypeAlias = Literal[
    "quadrilateral", "hexahedron", "prism", "pyramid"
]
type _Tabulator = Callable[[Array], tuple[ArrayLike, ArrayLike]]


_EQUISPACED_CUBIC = "EquispacedCubicLagrange"


@final
class FiniteElementSpec(StrictModule, NonTrainableState):
    """Reference element with typed form values and explicit entity functionals."""

    family: str = eqx.field(static=True)
    cell_kind: str = eqx.field(static=True)
    degree: int = eqx.field(static=True)
    value_spec: FormValueSpec = eqx.field(static=True)
    continuity: ElementContinuity = eqx.field(static=True)
    representation: FieldRepresentation = eqx.field(static=True)
    reference_nodes: Array
    entity_dofs: tuple[tuple[tuple[int, ...], ...], ...] = eqx.field(static=True)
    tabulator: _Tabulator | None
    tabulator_id: str | None = eqx.field(static=True)
    form_basis: FormBasis | None
    element_id: str = eqx.field(static=True)

    def __init__(
        self,
        family: str,
        cell_kind: str,
        degree: int,
        reference_nodes: npt.ArrayLike,
        entity_dofs: tuple[tuple[tuple[int, ...], ...], ...],
        /,
        *,
        value_spec: FormValueSpec,
        continuity: ElementContinuity = "conforming",
        representation: FieldRepresentation = "point_value",
        tabulator: _Tabulator | None = None,
        tabulator_id: str | None = None,
        form_basis: FormBasis | None = None,
    ) -> None:
        if not isinstance(value_spec, FormValueSpec):
            raise TypeError("value_spec must be a FormValueSpec.")
        dimension = reference_cell_topology(cell_kind).dimension
        if dimension != value_spec.form_type.dimension:
            raise ValueError("Element cell and form dimensions must agree.")
        if not family or degree < 0:
            raise ValueError("Family must be nonempty and polynomial degree nonnegative.")
        continuity_ = parse(continuity, ElementContinuity, "continuity")
        representation_ = parse(representation, FieldRepresentation, "representation")
        nodes = np.asarray(reference_nodes, dtype=np.float64)
        if nodes.ndim != 2 or nodes.shape[1] != dimension or nodes.shape[0] == 0:
            raise ValueError(
                "Reference nodes must have shape (local_dof_count, dimension)."
            )
        if not np.all(np.isfinite(nodes)):
            raise ValueError("Reference nodes must be finite.")
        entities = tuple(
            tuple(tuple(int(dof) for dof in entity) for entity in level)
            for level in entity_dofs
        )
        if len(entities) != dimension + 1:
            raise ValueError("entity_dofs must contain every entity dimension.")
        flattened = tuple(dof for level in entities for entity in level for dof in entity)
        if tuple(sorted(flattened)) != tuple(range(nodes.shape[0])):
            raise ValueError("Each local DOF must belong to exactly one entity.")
        if tabulator is not None and not callable(tabulator):
            raise TypeError("tabulator must be callable or None.")
        if tabulator is not None and not tabulator_id:
            raise ValueError("Custom tabulators require a nonempty tabulator_id.")
        self.family = family
        self.cell_kind = cell_kind
        self.degree = degree
        self.value_spec = value_spec
        self.continuity = continuity_
        self.representation = representation_
        self.reference_nodes = jnp.asarray(nodes)
        self.entity_dofs = entities
        self.tabulator = tabulator
        self.tabulator_id = tabulator_id
        self.form_basis = form_basis
        self.element_id = canonical_fingerprint(
            {
                "kind": "finite-element-spec",
                "family": family,
                "cell_kind": cell_kind,
                "degree": degree,
                "value_spec": value_spec.value_spec_id,
                "continuity": continuity_,
                "representation": representation_,
                "reference_nodes": array_tree_fingerprint(nodes),
                "entity_dofs": entities,
                "tabulator_id": tabulator_id,
            }
        )

    @property
    def value_shape(self) -> tuple[int, ...]:
        return self.value_spec.value_shape

    @property
    def mapping(self) -> ElementMapping:
        match self.value_spec.pullback_rule:
            case "identity":
                return "identity"
            case "covariant":
                return "covariant_piola"
            case "contravariant":
                return "contravariant_piola"
            case "density":
                return "density"
            case "exterior":
                return "exterior"

    @property
    def conformity(self) -> ElementConformity:
        if self.continuity == "discontinuous":
            return "L2"
        form = self.value_spec.form_type
        if form.degree == 0:
            return "H1"
        if form.degree == form.dimension:
            return "L2"
        match self.value_spec.proxy:
            case "circulation":
                return "Hcurl"
            case "flux":
                return "Hdiv"
            case _:
                return "HLambda"

    @property
    def topological_dimension(self) -> int:
        return self.reference_nodes.shape[1]

    @property
    def local_dof_count(self) -> int:
        return self.reference_nodes.shape[0]

    @property
    def entity_vertices(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Vertex ordering paired with each level of ``entity_dofs``."""
        if self.form_basis is not None:
            return self.form_basis.entity_vertices
        return reference_cell_topology(self.cell_kind).entities

    def tabulate(self, points: ArrayLike, /) -> tuple[Array, Array]:
        locations = jnp.asarray(points)
        if locations.ndim != 2 or locations.shape[1] != self.topological_dimension:
            raise ValueError("Reference points must have shape (point_count, dimension).")
        if self.tabulator is not None:
            values, gradients = self.tabulator(locations)
            values_, gradients_ = jnp.asarray(values), jnp.asarray(gradients)
            if values_.shape[:2] != (locations.shape[0], self.local_dof_count):
                raise ValueError("Custom tabulator returned incompatible leading axes.")
            if gradients_.shape[:2] != values_.shape[:2]:
                raise ValueError("Custom gradient tabulator returned incompatible axes.")
            return values_, gradients_
        if self.family == "Serendipity" and self.degree == 2:
            return _serendipity_s2_tabulate(self.cell_kind, locations)
        if self.family == "DiscontinuousLagrange" and self.degree == 0:
            return jnp.ones((locations.shape[0], 1)), jnp.zeros(
                (locations.shape[0], 1, self.topological_dimension)
            )
        if self.cell_kind == "triangle" and self.degree == 1:
            return _triangle_p1(locations)
        if self.cell_kind == "triangle" and self.degree == 2:
            return _triangle_p2(locations)
        if self.cell_kind == "quadrilateral" and self.degree == 1:
            return _quadrilateral_q1(locations)
        if self.cell_kind == "tetrahedron" and self.degree == 1:
            return _tetrahedron_p1(locations)
        if self.family == _EQUISPACED_CUBIC:
            require_cubic_tetrahedron_geometry_element(self)
            return _tetrahedron_cubic_equispaced(locations)
        if self.cell_kind == "hexahedron" and self.degree == 1:
            return _hexahedron_q1(locations)
        raise ValueError("Finite-element tabulation is not implemented for this spec.")


def _triangle_p1(points: Array, /) -> tuple[Array, Array]:
    x = points[:, 0]
    y = points[:, 1]
    values = jnp.stack((1.0 - x - y, x, y), axis=-1)
    gradients = jnp.broadcast_to(
        jnp.asarray(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0))),
        (points.shape[0], 3, 2),
    )
    return values, gradients


def _triangle_p2(points: Array, /) -> tuple[Array, Array]:
    lambda_0 = 1.0 - points[:, 0] - points[:, 1]
    lambda_1 = points[:, 0]
    lambda_2 = points[:, 1]
    barycentric = jnp.stack((lambda_0, lambda_1, lambda_2), axis=-1)
    barycentric_gradients = jnp.asarray(((-1.0, -1.0), (1.0, 0.0), (0.0, 1.0)))
    vertex_values = barycentric * (2.0 * barycentric - 1.0)
    vertex_gradients = (4.0 * barycentric - 1.0)[..., None] * barycentric_gradients[
        None, ...
    ]
    edge_pairs = ((0, 1), (1, 2), (2, 0))
    edge_values = jnp.stack(
        tuple(
            4.0 * barycentric[:, first] * barycentric[:, second]
            for first, second in edge_pairs
        ),
        axis=-1,
    )
    edge_gradients = jnp.stack(
        tuple(
            4.0
            * (
                barycentric[:, first, None] * barycentric_gradients[second]
                + barycentric[:, second, None] * barycentric_gradients[first]
            )
            for first, second in edge_pairs
        ),
        axis=1,
    )
    return (
        jnp.concatenate((vertex_values, edge_values), axis=-1),
        jnp.concatenate((vertex_gradients, edge_gradients), axis=1),
    )


def _quadrilateral_q1(points: Array, /) -> tuple[Array, Array]:
    xi = points[:, 0]
    eta = points[:, 1]
    values = jnp.stack(
        (
            (1.0 - xi) * (1.0 - eta),
            xi * (1.0 - eta),
            xi * eta,
            (1.0 - xi) * eta,
        ),
        axis=-1,
    )
    gradients = jnp.stack(
        (
            jnp.stack((-(1.0 - eta), -(1.0 - xi)), axis=-1),
            jnp.stack((1.0 - eta, -xi), axis=-1),
            jnp.stack((eta, xi), axis=-1),
            jnp.stack((-eta, 1.0 - xi), axis=-1),
        ),
        axis=1,
    )
    return values, gradients


def _hexahedron_q1(points: Array, /) -> tuple[Array, Array]:
    xi = points[:, 0]
    eta = points[:, 1]
    zeta = points[:, 2]
    one_x = 1.0 - xi
    one_y = 1.0 - eta
    one_z = 1.0 - zeta
    values = jnp.stack(
        (
            one_x * one_y * one_z,
            xi * one_y * one_z,
            xi * eta * one_z,
            one_x * eta * one_z,
            one_x * one_y * zeta,
            xi * one_y * zeta,
            xi * eta * zeta,
            one_x * eta * zeta,
        ),
        axis=-1,
    )
    gradients = jnp.stack(
        (
            jnp.stack((-one_y * one_z, -one_x * one_z, -one_x * one_y), axis=-1),
            jnp.stack((one_y * one_z, -xi * one_z, -xi * one_y), axis=-1),
            jnp.stack((eta * one_z, xi * one_z, -xi * eta), axis=-1),
            jnp.stack((-eta * one_z, one_x * one_z, -one_x * eta), axis=-1),
            jnp.stack((-one_y * zeta, -one_x * zeta, one_x * one_y), axis=-1),
            jnp.stack((one_y * zeta, -xi * zeta, xi * one_y), axis=-1),
            jnp.stack((eta * zeta, xi * zeta, xi * eta), axis=-1),
            jnp.stack((-eta * zeta, one_x * zeta, one_x * eta), axis=-1),
        ),
        axis=1,
    )
    return values, gradients


def _tetrahedron_p1(points: Array, /) -> tuple[Array, Array]:
    x = points[:, 0]
    y = points[:, 1]
    z = points[:, 2]
    values = jnp.stack((1.0 - x - y - z, x, y, z), axis=-1)
    gradients = jnp.broadcast_to(
        jnp.asarray(
            ((-1.0, -1.0, -1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        ),
        (points.shape[0], 4, 3),
    )
    return values, gradients


_CUBIC_TETRAHEDRON_LATTICE = (
    (3, 0, 0, 0),
    (0, 3, 0, 0),
    (0, 0, 3, 0),
    (0, 0, 0, 3),
    (2, 1, 0, 0),
    (1, 2, 0, 0),
    (2, 0, 1, 0),
    (1, 0, 2, 0),
    (2, 0, 0, 1),
    (1, 0, 0, 2),
    (0, 2, 1, 0),
    (0, 1, 2, 0),
    (0, 2, 0, 1),
    (0, 1, 0, 2),
    (0, 0, 2, 1),
    (0, 0, 1, 2),
    (0, 1, 1, 1),
    (1, 0, 1, 1),
    (1, 1, 0, 1),
    (1, 1, 1, 0),
)


def _tetrahedron_cubic_equispaced(points: Array, /) -> tuple[Array, Array]:
    barycentric = jnp.concatenate(
        (1.0 - jnp.sum(points, axis=1, keepdims=True), points), axis=1
    )
    # Cardinal product along each barycentric axis, indexed by the integer
    # lattice component. The four factors have degree summing to exactly 3.
    t = 3.0 * barycentric
    t1, t2 = t - 1.0, t - 2.0
    one = jnp.ones_like(t)
    factors = jnp.stack((one, t, 0.5 * t * t1, t * t1 * t2 / 6.0), axis=-1)
    derivative = jnp.stack(
        (
            jnp.zeros_like(t),
            3.0 * one,
            1.5 * (t + t1),
            0.5 * ((t1 * t2 + t * t2) + t * t1),
        ),
        axis=-1,
    )
    indices = jnp.asarray(_CUBIC_TETRAHEDRON_LATTICE, dtype=jnp.int32)
    axes = jnp.arange(4, dtype=jnp.int32)
    values = factors[:, axes, indices]
    partials = derivative[:, axes, indices]
    a, b, c, d = (values[:, :, column] for column in range(4))
    base = partials[:, :, 0] * b * c * d
    return a * b * c * d, jnp.stack(
        (
            a * partials[:, :, 1] * c * d - base,
            a * b * partials[:, :, 2] * d - base,
            a * b * c * partials[:, :, 3] - base,
        ),
        axis=-1,
    )


@lru_cache(maxsize=2)
def cubic_tetrahedron_geometry_element(cell_kind: str, /) -> FiniteElementSpec:
    """Canonical equispaced cubic tetrahedron used for nodal CAD geometry."""
    if cell_kind not in ("tetrahedron", "simplex:3"):
        raise ValueError("Cubic tetrahedral geometry requires a tetrahedral carrier.")
    with jax.ensure_compile_time_eval():
        topology = reference_cell_topology(cell_kind)
        lattice = _CUBIC_TETRAHEDRON_LATTICE
        supports = tuple(
            frozenset(index for index, degree in enumerate(node) if degree)
            for node in lattice
        )
        dofs = tuple(
            tuple(
                tuple(
                    i
                    for i, support in enumerate(supports)
                    if support == frozenset(entity)
                )
                for entity in level
            )
            for level in topology.entities
        )
        return FiniteElementSpec(
            _EQUISPACED_CUBIC,
            cell_kind,
            3,
            np.asarray(lattice, dtype=np.float64)[:, 1:] / 3.0,
            dofs,
            value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
        )


def require_cubic_tetrahedron_geometry_element(element: FiniteElementSpec, /) -> None:
    """Refuse layouts that do not name the equispaced cubic coordinate basis."""
    if (
        element.tabulator is not None
        or element.form_basis is not None
        or element.element_id
        != cubic_tetrahedron_geometry_element(element.cell_kind).element_id
    ):
        raise ValueError("Expected the canonical equispaced cubic tetrahedral element.")


def _serendipity_s2_tabulate(cell_kind: str, points: Array, /) -> tuple[Array, Array]:
    kind = parse(cell_kind, SerendipityCellKind, "cell_kind")
    pts = (
        points.astype(jnp.float64)
        if not jnp.issubdtype(points.dtype, jnp.inexact)
        else points
    )
    match kind:
        case "quadrilateral":
            return _quadrilateral_s2(pts)
        case "hexahedron":
            return _hexahedron_s2(pts)
        case "prism":
            return _prism_s2(pts)
        case "pyramid":
            return _pyramid_s2(pts)
        case _:
            assert_never(kind)


def _quadrilateral_s2(points: Array, /) -> tuple[Array, Array]:
    dtype = points.dtype
    r = 2.0 * points[:, 0] - 1.0
    s = 2.0 * points[:, 1] - 1.0
    rs = jnp.asarray(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)), dtype=dtype)
    ri = rs[:, 0][None, :]
    si = rs[:, 1][None, :]
    rr = r[:, None]
    ss = s[:, None]
    corner_values = 0.25 * (1.0 + ri * rr) * (1.0 + si * ss) * (ri * rr + si * ss - 1.0)
    corner_dx = 0.5 * ri * (1.0 + si * ss) * (2.0 * ri * rr + si * ss)
    corner_dy = 0.5 * si * (1.0 + ri * rr) * (ri * rr + 2.0 * si * ss)
    corner_gradients = jnp.stack((corner_dx, corner_dy), axis=-1)

    one_m_r2 = 1.0 - r * r
    one_m_s2 = 1.0 - s * s
    edge_values = jnp.stack(
        (
            0.5 * one_m_r2 * (1.0 - s),
            0.5 * (1.0 + r) * one_m_s2,
            0.5 * one_m_r2 * (1.0 + s),
            0.5 * (1.0 - r) * one_m_s2,
        ),
        axis=-1,
    )
    edge_gradients = jnp.stack(
        (
            jnp.stack((-2.0 * r * (1.0 - s), -one_m_r2), axis=-1),
            jnp.stack((one_m_s2, -2.0 * (1.0 + r) * s), axis=-1),
            jnp.stack((-2.0 * r * (1.0 + s), one_m_r2), axis=-1),
            jnp.stack((-one_m_s2, -2.0 * (1.0 - r) * s), axis=-1),
        ),
        axis=1,
    )
    return (
        jnp.concatenate((corner_values, edge_values), axis=-1),
        jnp.concatenate((corner_gradients, edge_gradients), axis=1),
    )


def _hexahedron_s2(points: Array, /) -> tuple[Array, Array]:
    dtype = points.dtype
    r = 2.0 * points[:, 0] - 1.0
    s = 2.0 * points[:, 1] - 1.0
    t = 2.0 * points[:, 2] - 1.0
    corners = jnp.asarray(
        (
            (-1.0, -1.0, -1.0),
            (1.0, -1.0, -1.0),
            (1.0, 1.0, -1.0),
            (-1.0, 1.0, -1.0),
            (-1.0, -1.0, 1.0),
            (1.0, -1.0, 1.0),
            (1.0, 1.0, 1.0),
            (-1.0, 1.0, 1.0),
        ),
        dtype=dtype,
    )
    ri = corners[:, 0][None, :]
    si = corners[:, 1][None, :]
    ti = corners[:, 2][None, :]
    rr, ss, tt = r[:, None], s[:, None], t[:, None]
    fr, fs, ft = 1.0 + ri * rr, 1.0 + si * ss, 1.0 + ti * tt
    sum_rst = ri * rr + si * ss + ti * tt
    corner_values = 0.125 * fr * fs * ft * (sum_rst - 2.0)
    corner_dx = 0.25 * ri * fs * ft * (sum_rst + ri * rr - 1.0)
    corner_dy = 0.25 * si * fr * ft * (sum_rst + si * ss - 1.0)
    corner_dz = 0.25 * ti * fr * fs * (sum_rst + ti * tt - 1.0)
    corner_gradients = jnp.stack((corner_dx, corner_dy, corner_dz), axis=-1)

    one_m_r2 = 1.0 - r * r
    one_m_s2 = 1.0 - s * s
    one_m_t2 = 1.0 - t * t

    def edge_r(sm: float, tm: float) -> tuple[Array, Array]:
        fs_ = 1.0 + sm * s
        ft_ = 1.0 + tm * t
        val = 0.25 * one_m_r2 * fs_ * ft_
        grad = jnp.stack(
            (
                -r * fs_ * ft_,
                0.5 * sm * one_m_r2 * ft_,
                0.5 * tm * one_m_r2 * fs_,
            ),
            axis=-1,
        )
        return val, grad

    def edge_s(rm: float, tm: float) -> tuple[Array, Array]:
        fr_ = 1.0 + rm * r
        ft_ = 1.0 + tm * t
        val = 0.25 * fr_ * one_m_s2 * ft_
        grad = jnp.stack(
            (
                0.5 * rm * one_m_s2 * ft_,
                -s * fr_ * ft_,
                0.5 * tm * fr_ * one_m_s2,
            ),
            axis=-1,
        )
        return val, grad

    def edge_t(rm: float, sm: float) -> tuple[Array, Array]:
        fr_ = 1.0 + rm * r
        fs_ = 1.0 + sm * s
        val = 0.25 * fr_ * fs_ * one_m_t2
        grad = jnp.stack(
            (
                0.5 * rm * fs_ * one_m_t2,
                0.5 * sm * fr_ * one_m_t2,
                -t * fr_ * fs_,
            ),
            axis=-1,
        )
        return val, grad

    # Matches reference_cell_topology("hexahedron").entities[1] order.
    edge_items = (
        edge_r(-1.0, -1.0),
        edge_s(1.0, -1.0),
        edge_r(1.0, -1.0),
        edge_s(-1.0, -1.0),
        edge_r(-1.0, 1.0),
        edge_s(1.0, 1.0),
        edge_r(1.0, 1.0),
        edge_s(-1.0, 1.0),
        edge_t(-1.0, -1.0),
        edge_t(1.0, -1.0),
        edge_t(1.0, 1.0),
        edge_t(-1.0, 1.0),
    )
    edge_values = jnp.stack(tuple(item[0] for item in edge_items), axis=-1)
    edge_gradients = jnp.stack(tuple(item[1] for item in edge_items), axis=1)
    return (
        jnp.concatenate((corner_values, edge_values), axis=-1),
        jnp.concatenate((corner_gradients, edge_gradients), axis=1),
    )


def _prism_s2(points: Array, /) -> tuple[Array, Array]:
    dtype = points.dtype
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    bary = jnp.stack((1.0 - x - y, x, y), axis=-1)
    bary_dx = jnp.asarray((-1.0, 1.0, 0.0), dtype=dtype)[None, :]
    bary_dy = jnp.asarray((-1.0, 0.0, 1.0), dtype=dtype)[None, :]
    t = 2.0 * z - 1.0
    one_m_t2 = 1.0 - t * t

    vals: list[Array] = []
    grads: list[Array] = []
    for ts in (-1.0, 1.0):
        ft = 1.0 + ts * t
        for k in range(3):
            lk = bary[:, k]
            poly = 2.0 * lk - 2.0 + ts * t
            vals.append(0.5 * lk * ft * poly)
            dl = 0.5 * ft * (4.0 * lk - 2.0 + ts * t)
            dz = ts * lk * (2.0 * lk - 1.0 + 2.0 * ts * t)
            grads.append(
                jnp.stack(
                    (dl * bary_dx[:, k], dl * bary_dy[:, k], dz),
                    axis=-1,
                )
            )
    for ts in (-1.0, 1.0):
        ft = 1.0 + ts * t
        for a, b in ((0, 1), (1, 2), (2, 0)):
            la, lb = bary[:, a], bary[:, b]
            vals.append(2.0 * la * lb * ft)
            dx = 2.0 * ft * (bary_dx[:, a] * lb + la * bary_dx[:, b])
            dy = 2.0 * ft * (bary_dy[:, a] * lb + la * bary_dy[:, b])
            dz = 4.0 * ts * la * lb
            grads.append(jnp.stack((dx, dy, dz), axis=-1))
    for k in range(3):
        lk = bary[:, k]
        vals.append(lk * one_m_t2)
        dx = bary_dx[:, k] * one_m_t2
        dy = bary_dy[:, k] * one_m_t2
        dz = -4.0 * lk * t
        grads.append(jnp.stack((dx, dy, dz), axis=-1))
    return jnp.stack(tuple(vals), axis=-1), jnp.stack(tuple(grads), axis=1)


def _pyramid_s2(points: Array, /) -> tuple[Array, Array]:
    u = 2.0 * points[:, 0] - 1.0
    v = 2.0 * points[:, 1] - 1.0
    z = points[:, 2]
    w = 1.0 - z
    near_apex = w <= 1.0e-12
    safe_w = jnp.where(near_apex, 1.0, w)
    uh = jnp.where(near_apex, 0.0, u / safe_w)
    vh = jnp.where(near_apex, 0.0, v / safe_w)
    uv_over_w = u * vh
    uv_over_w2 = uh * vh

    signs = ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0))
    corner_vals: list[Array] = []
    corner_grads: list[Array] = []
    slanted_vals: list[Array] = []
    slanted_grads: list[Array] = []
    for su, sv in signs:
        su_sv = su * sv
        p = w + su * u + sv * v + su_sv * uv_over_w
        dp_du = su + su_sv * vh
        dp_dv = sv + su_sv * uh
        dp_dz = -1.0 + su_sv * uv_over_w2

        q = su * u + sv * v - 1.0
        corner_vals.append(0.25 * p * q)
        corner_grads.append(
            jnp.stack(
                (
                    0.5 * (dp_du * q + p * su),
                    0.5 * (dp_dv * q + p * sv),
                    0.25 * dp_dz * q,
                ),
                axis=-1,
            )
        )
        slanted_vals.append(z * p)
        slanted_grads.append(
            jnp.stack(
                (
                    2.0 * z * dp_du,
                    2.0 * z * dp_dv,
                    p + z * dp_dz,
                ),
                axis=-1,
            )
        )

    apex_val = z * (2.0 * z - 1.0)
    apex_grad = jnp.stack((jnp.zeros_like(z), jnp.zeros_like(z), 4.0 * z - 1.0), axis=-1)

    def base_edge_u(sv: float) -> tuple[Array, Array]:
        fv = 1.0 + sv * vh
        val = 0.5 * (w * w - u * u) * fv
        du = -u * fv
        dv = 0.5 * sv * (w - u * uh)
        dz = -w - 0.5 * sv * v * (1.0 + uh * uh)
        return val, jnp.stack((2.0 * du, 2.0 * dv, dz), axis=-1)

    def base_edge_v(su: float) -> tuple[Array, Array]:
        fu = 1.0 + su * uh
        val = 0.5 * (w * w - v * v) * fu
        du = 0.5 * su * (w - v * vh)
        dv = -v * fu
        dz = -w - 0.5 * su * u * (1.0 + vh * vh)
        return val, jnp.stack((2.0 * du, 2.0 * dv, dz), axis=-1)

    e5, g5 = base_edge_u(-1.0)
    e6, g6 = base_edge_v(1.0)
    e7, g7 = base_edge_u(1.0)
    e8, g8 = base_edge_v(-1.0)
    values = jnp.stack(
        (*corner_vals, apex_val, e5, e6, e7, e8, *slanted_vals),
        axis=-1,
    )
    gradients = jnp.stack(
        (*corner_grads, apex_grad, g5, g6, g7, g8, *slanted_grads),
        axis=1,
    )
    return values, gradients


def serendipity_element(cell_kind: str, degree: int = 2, /) -> FiniteElementSpec:
    """Construct one canonical quadratic serendipity scalar reference element."""
    if not isinstance(cell_kind, str):
        raise TypeError("cell_kind must be a string.")
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise TypeError("Serendipity degree must be an integer.")
    kind = parse(cell_kind, SerendipityCellKind, "cell_kind")
    if degree != 2:
        raise ValueError("Serendipity elements currently support polynomial degree 2.")
    return _serendipity_element(kind, degree)


@lru_cache(maxsize=32)
def _serendipity_element(cell: SerendipityCellKind, order: int, /) -> FiniteElementSpec:
    with jax.ensure_compile_time_eval():
        topology = reference_cell_topology(cell)
        vertices = np.asarray(topology.vertices, dtype=np.float64)
        edges = topology.entities[1]
        midpoints = np.asarray(
            [0.5 * (vertices[first] + vertices[second]) for first, second in edges],
            dtype=np.float64,
        )
        nodes = np.concatenate((vertices, midpoints), axis=0)
        vertex_count = len(topology.vertices)
        edge_count = len(edges)
        vertex_dofs = tuple((index,) for index in range(vertex_count))
        edge_dofs = tuple((vertex_count + index,) for index in range(edge_count))
        if topology.dimension == 2:
            entity_dofs: tuple[tuple[tuple[int, ...], ...], ...] = (
                vertex_dofs,
                edge_dofs,
                ((),),
            )
        else:
            face_count = len(topology.entities[2])
            entity_dofs = (
                vertex_dofs,
                edge_dofs,
                ((),) * face_count,
                ((),),
            )
        scalar_spec = FormValueSpec(
            FormType(topology.dimension, 0, twist="untwisted"),
            proxy="scalar",
        )
        return FiniteElementSpec(
            "Serendipity",
            cell,
            order,
            nodes,
            entity_dofs,
            value_spec=scalar_spec,
        )


def _simplex_lattice(dimension: int, order: int, /) -> tuple[tuple[int, ...], ...]:
    if dimension == 1:
        return tuple((order - k, k) for k in range(order + 1))
    if dimension == 2:
        return tuple(
            (order - i - j, i, j) for j in range(order + 1) for i in range(order + 1 - j)
        )
    if dimension == 3:
        return tuple(
            (order - i - j - k, i, j, k)
            for k in range(order + 1)
            for j in range(order + 1 - k)
            for i in range(order + 1 - j - k)
        )
    raise ValueError("Simplex lattice requires dimension 1, 2, or 3.")


def _simplex_cardinal_tabulate(
    points: Array,
    lattice: tuple[tuple[int, ...], ...],
    order: int,
    /,
) -> tuple[Array, Array]:
    pts = (
        points.astype(jnp.float64)
        if not jnp.issubdtype(points.dtype, jnp.inexact)
        else points
    )
    dimension = pts.shape[1]
    bary = jnp.concatenate(
        (1.0 - jnp.sum(pts, axis=1, keepdims=True), pts),
        axis=1,
    )
    t = float(order) * bary
    vals_list = [jnp.ones_like(t)]
    ders_list = [jnp.zeros_like(t)]
    for m in range(1, order + 1):
        prev_v = vals_list[-1]
        prev_d = ders_list[-1]
        shifted = t - float(m - 1)
        vals_list.append(shifted * prev_v / float(m))
        ders_list.append((prev_v + shifted * prev_d) / float(m))
    factors = jnp.stack(tuple(vals_list), axis=-1)
    derivs = float(order) * jnp.stack(tuple(ders_list), axis=-1)
    indices = jnp.asarray(lattice, dtype=jnp.int32)
    axes = jnp.arange(dimension + 1, dtype=jnp.int32)
    f_vals = factors[:, axes, indices]
    f_ders = derivs[:, axes, indices]
    values = jnp.prod(f_vals, axis=-1)
    d_bary = []
    for axis in range(dimension + 1):
        prod = f_ders[:, :, axis]
        for other in range(dimension + 1):
            if other != axis:
                prod = prod * f_vals[:, :, other]
        d_bary.append(prod)
    gradients = jnp.stack(
        tuple(d_bary[axis + 1] - d_bary[0] for axis in range(dimension)),
        axis=-1,
    )
    return values, gradients


@final
class _EquispacedSimplexTabulator(StrictModule, NonTrainableState):
    dimension: int = eqx.field(static=True)
    degree: int = eqx.field(static=True)
    lattice: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        return _simplex_cardinal_tabulate(points, self.lattice, self.degree)


@final
class _EquispacedPrismTabulator(StrictModule, NonTrainableState):
    degree: int = eqx.field(static=True)
    triangle_lattice: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    axial_lattice: tuple[tuple[int, ...], ...] = eqx.field(static=True)

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        pts = (
            points.astype(jnp.float64)
            if not jnp.issubdtype(points.dtype, jnp.inexact)
            else points
        )
        tri_val, tri_grad = _simplex_cardinal_tabulate(
            pts[:, :2], self.triangle_lattice, self.degree
        )
        z_val, z_grad = _simplex_cardinal_tabulate(
            pts[:, 2:3], self.axial_lattice, self.degree
        )
        point_count = pts.shape[0]
        values = (tri_val[:, :, None] * z_val[:, None, :]).reshape((point_count, -1))
        dx = (tri_grad[:, :, None, 0] * z_val[:, None, :]).reshape((point_count, -1))
        dy = (tri_grad[:, :, None, 1] * z_val[:, None, :]).reshape((point_count, -1))
        dz = (tri_val[:, :, None] * z_grad[:, None, :, 0]).reshape((point_count, -1))
        return values, jnp.stack((dx, dy, dz), axis=-1)


def _jacobi_recurrence_rows(degree: int, alpha: float, beta: float, /) -> Array:
    rows: list[tuple[float, float, float]] = []
    if degree:
        rows.append((0.5 * (alpha + beta + 2.0), 0.5 * (alpha - beta), 0.0))
    for n in range(2, degree + 1):
        s = 2.0 * n + alpha + beta
        denominator = 2.0 * n * (n + alpha + beta) * (s - 2.0)
        rows.append(
            (
                (s - 1.0) * s * (s - 2.0) / denominator,
                (s - 1.0) * (alpha * alpha - beta * beta) / denominator,
                2.0 * (n + alpha - 1.0) * (n + beta - 1.0) * s / denominator,
            )
        )
    return jnp.asarray(np.asarray(rows, dtype=np.float64).reshape((-1, 3)))


def _eval_jacobi_rows(rows: Array, argument: Array, /) -> Array:
    def step(
        carry: tuple[Array, Array], coefficients: Array
    ) -> tuple[tuple[Array, Array], None]:
        previous, current = carry
        value = (coefficients[0] * argument + coefficients[1]) * current - coefficients[
            2
        ] * previous
        return (current, value), None

    initial = (jnp.zeros_like(argument), jnp.ones_like(argument))
    return lax.scan(step, initial, rows.astype(argument.dtype))[0][1]


def _pyramid_equispaced_modal(
    points: Array,
    modal_indices: tuple[tuple[int, int, int], ...],
    jacobi_keys: tuple[tuple[int, float, float], ...],
    jacobi_recurrences: tuple[tuple[Array, Array], ...],
    /,
) -> tuple[Array, Array]:
    pts = (
        points.astype(jnp.float64)
        if not jnp.issubdtype(points.dtype, jnp.inexact)
        else points
    )
    height = pts[:, 2]
    scale = 1.0 - height
    near_apex = scale <= 1.0e-12
    safe = jnp.where(near_apex, 1.0, scale)
    first = jnp.where(near_apex, 0.5, (pts[:, 0] - 0.5 * height) / safe)
    second = jnp.where(near_apex, 0.5, (pts[:, 1] - 0.5 * height) / safe)

    def shifted(
        degree: int, alpha: float, beta: float, values: Array
    ) -> tuple[Array, Array]:
        recurrence, derivative = jacobi_recurrences[
            jacobi_keys.index((degree, alpha, beta))
        ]
        argument = 2.0 * values - 1.0
        val = _eval_jacobi_rows(recurrence, argument)
        der = (
            jnp.zeros_like(argument)
            if degree == 0
            else (degree + alpha + beta + 1.0) * _eval_jacobi_rows(derivative, argument)
        )
        return val, der

    modal_values: list[Array] = []
    modal_gradients: list[Array] = []
    first_h_der = jnp.where(near_apex, 0.0, (first - 0.5) / safe)
    second_h_der = jnp.where(near_apex, 0.0, (second - 0.5) / safe)
    for first_degree, second_degree, height_degree in modal_indices:
        maximum = max(first_degree, second_degree)
        fv, fd = shifted(first_degree, 0.0, 0.0, first)
        sv, sd = shifted(second_degree, 0.0, 0.0, second)
        hv, hd = shifted(height_degree, 2.0 * maximum + 2.0, 0.0, height)
        scale_power = scale**maximum if maximum > 0 else jnp.ones_like(scale)
        scale_m1 = scale ** (maximum - 1) if maximum > 1 else jnp.ones_like(scale)
        mode = fv * sv * scale_power * hv
        gx = fd * sv * scale_m1 * hv if maximum > 0 else jnp.zeros_like(scale)
        gy = fv * sd * scale_m1 * hv if maximum > 0 else jnp.zeros_like(scale)
        scale_der = jnp.zeros_like(scale) if maximum == 0 else -float(maximum) * scale_m1
        gz = (
            fd * first_h_der * sv * scale_power * hv
            + fv * sd * second_h_der * scale_power * hv
            + fv * sv * scale_der * hv
            + fv * sv * scale_power * hd
        )
        modal_values.append(mode)
        modal_gradients.append(jnp.stack((gx, gy, gz), axis=-1))
    return jnp.stack(tuple(modal_values), axis=-1), jnp.stack(
        tuple(modal_gradients), axis=1
    )


@final
class _EquispacedPyramidTabulator(StrictModule, NonTrainableState):
    modal_indices: tuple[tuple[int, int, int], ...] = eqx.field(static=True)
    jacobi_keys: tuple[tuple[int, float, float], ...] = eqx.field(static=True)
    jacobi_recurrences: tuple[tuple[Array, Array], ...]
    coefficients: Array

    def __call__(self, points: Array, /) -> tuple[Array, Array]:
        pts = (
            points.astype(jnp.float64)
            if not jnp.issubdtype(points.dtype, jnp.inexact)
            else points
        )
        modal, modal_gradients = _pyramid_equispaced_modal(
            pts, self.modal_indices, self.jacobi_keys, self.jacobi_recurrences
        )
        coeffs = self.coefficients.astype(pts.dtype)
        values = modal @ coeffs
        gradients = jnp.stack(
            tuple(modal_gradients[..., axis] @ coeffs for axis in range(3)),
            axis=-1,
        )
        return values, gradients


def _build_equispaced_simplex_element(cell_kind: str, order: int, /) -> FiniteElementSpec:
    topology = reference_cell_topology(cell_kind)
    lattice = _simplex_lattice(topology.dimension, order)
    nodes = np.asarray(lattice, dtype=np.float64)[:, 1:] / float(order)
    entity_dofs: list[list[list[int]]] = [
        [[] for _ in entities] for entities in topology.entities
    ]
    entity_sets = [
        tuple(frozenset(entity) for entity in entities) for entities in topology.entities
    ]
    for dof, alpha in enumerate(lattice):
        support = frozenset(index for index, value in enumerate(alpha) if value > 0)
        dim = len(support) - 1
        entity = entity_sets[dim].index(support)
        entity_dofs[dim][entity].append(dof)
    for dim, entities in enumerate(topology.entities):
        for entity, vertices in enumerate(entities):
            entity_dofs[dim][entity].sort(
                key=lambda dof, frame=vertices[:0:-1]: tuple(
                    lattice[dof][vertex] for vertex in frame
                )
            )
    tabulator = _EquispacedSimplexTabulator(topology.dimension, order, lattice)
    tabulator_id = canonical_fingerprint(
        {
            "kind": "equispaced-simplex-lagrange",
            "cell_kind": cell_kind,
            "degree": order,
        }
    )
    return FiniteElementSpec(
        "EquispacedLagrange",
        cell_kind,
        order,
        nodes,
        tuple(tuple(tuple(values) for values in dim) for dim in entity_dofs),
        value_spec=FormValueSpec(
            FormType(topology.dimension, 0, twist="untwisted"), proxy="scalar"
        ),
        tabulator=tabulator,
        tabulator_id=tabulator_id,
    )


def _build_equispaced_prism_element(order: int, /) -> FiniteElementSpec:
    topology = reference_cell_topology("prism")
    tri_lattice = _simplex_lattice(2, order)
    axial_lattice = _simplex_lattice(1, order)
    nodes = np.asarray(
        [
            (i / order, j / order, k / order)
            for _, i, j in tri_lattice
            for _, k in axial_lattice
        ],
        dtype=np.float64,
    )
    entity_dofs: list[list[list[int]]] = [
        [[] for _ in entities] for entities in topology.entities
    ]
    entity_sets = [
        tuple(frozenset(entity) for entity in entities) for entities in topology.entities
    ]
    dof = 0
    for tri_alpha in tri_lattice:
        tri_support = tuple(idx for idx, val in enumerate(tri_alpha) if val > 0)
        for z_alpha in axial_lattice:
            if z_alpha[1] == 0:
                support = frozenset(tri_support)
            elif z_alpha[0] == 0:
                support = frozenset(idx + 3 for idx in tri_support)
            else:
                support = frozenset(
                    vertex for idx in tri_support for vertex in (idx, idx + 3)
                )
            matches = tuple(
                (dim, entities_.index(support))
                for dim, entities_ in enumerate(entity_sets)
                if support in entities_
            )
            if len(matches) != 1:
                raise ValueError("Equispaced prism node has ambiguous entity ownership.")
            dim, entity = matches[0]
            entity_dofs[dim][entity].append(dof)
            dof += 1
    tabulator = _EquispacedPrismTabulator(order, tri_lattice, axial_lattice)
    tabulator_id = canonical_fingerprint(
        {"kind": "equispaced-prism-lagrange", "degree": order}
    )
    return FiniteElementSpec(
        "EquispacedLagrange",
        "prism",
        order,
        nodes,
        tuple(tuple(tuple(values) for values in dim) for dim in entity_dofs),
        value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
        tabulator=tabulator,
        tabulator_id=tabulator_id,
    )


def _pyramid_node_support(point: np.ndarray, /) -> frozenset[int]:
    tolerance = 2.0e-10
    height = float(point[2])
    if height >= 1.0 - tolerance:
        return frozenset((4,))
    scale = 1.0 - height
    first = (float(point[0]) - 0.5 * height) / scale
    second = (float(point[1]) - 0.5 * height) / scale
    base_weights = (
        (1.0 - first) * (1.0 - second),
        first * (1.0 - second),
        first * second,
        (1.0 - first) * second,
    )
    base_support = frozenset(
        idx for idx, value in enumerate(base_weights) if value > tolerance
    )
    return base_support if height <= tolerance else frozenset((*base_support, 4))


def _build_equispaced_pyramid_element(order: int, /) -> FiniteElementSpec:
    topology = reference_cell_topology("pyramid")
    nodes = vtk_lagrange_reference_nodes("pyramid", order)
    modal_indices = tuple(
        (first, second, height)
        for first in range(order + 1)
        for second in range(order + 1)
        for height in range(order - max(first, second) + 1)
    )
    jacobi_keys = tuple(
        sorted(
            {
                key
                for first, second, height in modal_indices
                for key in (
                    (first, 0.0, 0.0),
                    (second, 0.0, 0.0),
                    (height, 2.0 * max(first, second) + 2.0, 0.0),
                )
            }
        )
    )
    jacobi_recurrences = tuple(
        (
            _jacobi_recurrence_rows(deg, alpha, beta),
            _jacobi_recurrence_rows(max(deg - 1, 0), alpha + 1.0, beta + 1.0),
        )
        for deg, alpha, beta in jacobi_keys
    )
    modal_jax, _ = _pyramid_equispaced_modal(
        jnp.asarray(nodes, dtype=jnp.float64),
        modal_indices,
        jacobi_keys,
        jacobi_recurrences,
    )
    modal = np.asarray(modal_jax, dtype=np.float64)
    if modal.shape[0] != modal.shape[1]:
        raise ValueError("Equispaced pyramid node and modal counts disagree.")
    coefficients = np.linalg.solve(modal, np.eye(modal.shape[0], dtype=np.float64))
    entity_dofs: list[list[list[int]]] = [
        [[] for _ in entities] for entities in topology.entities
    ]
    entity_sets = [
        tuple(frozenset(entity) for entity in entities) for entities in topology.entities
    ]
    for dof, point in enumerate(nodes):
        support = _pyramid_node_support(point)
        matches = tuple(
            (dim, entities_.index(support))
            for dim, entities_ in enumerate(entity_sets)
            if support in entities_
        )
        if len(matches) != 1:
            raise ValueError("Equispaced pyramid node has ambiguous entity ownership.")
        dim, entity = matches[0]
        entity_dofs[dim][entity].append(dof)
    tabulator = _EquispacedPyramidTabulator(
        modal_indices,
        jacobi_keys,
        jacobi_recurrences,
        jnp.asarray(coefficients, dtype=jnp.float64),
    )
    tabulator_id = canonical_fingerprint(
        {
            "kind": "equispaced-pyramid-lagrange",
            "degree": order,
            "nodes": array_tree_fingerprint(nodes),
        }
    )
    return FiniteElementSpec(
        "EquispacedLagrange",
        "pyramid",
        order,
        nodes,
        tuple(tuple(tuple(values) for values in dim) for dim in entity_dofs),
        value_spec=FormValueSpec(FormType(3, 0, twist="untwisted"), proxy="scalar"),
        tabulator=tabulator,
        tabulator_id=tabulator_id,
    )


def equispaced_lagrange_element(cell_kind: str, degree: int, /) -> FiniteElementSpec:
    """Construct one scalar equispaced nodal Lagrange element for degree >= 1."""
    if not isinstance(cell_kind, str):
        raise TypeError("cell_kind must be a string.")
    if isinstance(degree, bool) or not isinstance(degree, int):
        raise TypeError("Equispaced Lagrange degree must be an integer.")
    if degree < 1:
        raise ValueError("Equispaced Lagrange elements require polynomial degree >= 1.")
    return _equispaced_lagrange_element(cell_kind, degree)


@lru_cache(maxsize=64)
def _equispaced_lagrange_element(cell: str, order: int, /) -> FiniteElementSpec:
    with jax.ensure_compile_time_eval():
        if order <= 2:
            return lagrange_element(cell, order)
        if cell in ("interval", "quadrilateral", "hexahedron"):
            from ._high_order import ReferenceNodalFamily

            return ReferenceNodalFamily(
                cell, order, node_set="equispaced"
            ).finite_element()
        if cell in ("tensor:1", "tensor:2", "tensor:3"):
            from ._high_order import ReferenceNodalFamily

            canonical_tensor: Literal["interval", "quadrilateral", "hexahedron"] = (
                "interval"
                if cell == "tensor:1"
                else "quadrilateral"
                if cell == "tensor:2"
                else "hexahedron"
            )
            base = ReferenceNodalFamily(
                canonical_tensor, order, node_set="equispaced"
            ).finite_element()
            return FiniteElementSpec(
                base.family,
                cell,
                order,
                np.asarray(base.reference_nodes, dtype=np.float64),
                base.entity_dofs,
                value_spec=base.value_spec,
                continuity=base.continuity,
                representation=base.representation,
                tabulator=base.tabulator,
                tabulator_id=base.tabulator_id,
            )
        if cell in ("tetrahedron", "simplex:3") and order == 3:
            return cubic_tetrahedron_geometry_element(cell)
        if cell in ("triangle", "simplex:2", "tetrahedron", "simplex:3"):
            return _build_equispaced_simplex_element(cell, order)
        if cell == "prism":
            return _build_equispaced_prism_element(order)
        if cell == "pyramid":
            return _build_equispaced_pyramid_element(order)
        raise ValueError(
            f"Equispaced Lagrange elements are not supported for cell kind {cell!r}."
        )


def lagrange_element(cell_kind: str, degree: int, /) -> FiniteElementSpec:
    """Construct one implemented scalar nodal Lagrange reference element."""

    return _lagrange_element(str(cell_kind), int(degree))


@lru_cache(maxsize=64)
def _lagrange_element(cell: str, order: int, /) -> FiniteElementSpec:
    # Reference elements are immutable and depend only on (cell, order): build
    # each once per process, with concrete arrays even inside a trace.
    with jax.ensure_compile_time_eval():
        return _build_lagrange_element(cell, order)


def _build_lagrange_element(cell: str, order: int, /) -> FiniteElementSpec:
    scalar_spec = FormValueSpec(
        FormType(reference_cell_topology(cell).dimension, 0, twist="untwisted"),
        proxy="scalar",
    )
    if cell == "triangle" and order == 1:
        return FiniteElementSpec(
            "Lagrange",
            cell,
            order,
            ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0)),
            (((0,), (1,), (2,)), ((), (), ()), ((),)),
            value_spec=scalar_spec,
        )
    if cell == "triangle" and order == 2:
        return FiniteElementSpec(
            "Lagrange",
            cell,
            order,
            (
                (0.0, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
                (0.5, 0.0),
                (0.5, 0.5),
                (0.0, 0.5),
            ),
            (((0,), (1,), (2,)), ((3,), (4,), (5,)), ((),)),
            value_spec=scalar_spec,
        )
    if cell == "quadrilateral" and order == 1:
        return FiniteElementSpec(
            "Lagrange",
            cell,
            order,
            ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
            (((0,), (1,), (2,), (3,)), ((), (), (), ()), ((),)),
            value_spec=scalar_spec,
        )
    if cell == "tetrahedron" and order == 1:
        return FiniteElementSpec(
            "Lagrange",
            cell,
            order,
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            (((0,), (1,), (2,), (3,)), ((),) * 6, ((),) * 4, ((),)),
            value_spec=scalar_spec,
        )
    if cell == "hexahedron" and order == 1:
        return FiniteElementSpec(
            "Lagrange",
            cell,
            order,
            (
                (0.0, 0.0, 0.0),
                (1.0, 0.0, 0.0),
                (1.0, 1.0, 0.0),
                (0.0, 1.0, 0.0),
                (0.0, 0.0, 1.0),
                (1.0, 0.0, 1.0),
                (1.0, 1.0, 1.0),
                (0.0, 1.0, 1.0),
            ),
            (
                tuple((index,) for index in range(8)),
                ((),) * 12,
                ((),) * 6,
                ((),),
            ),
            value_spec=scalar_spec,
        )
    if cell in ("triangle", "tetrahedron", "simplex:2", "simplex:3") and order >= 0:
        from ._high_order import SimplexNodalFamily

        return SimplexNodalFamily(cell, order).finite_element()
    if cell in ("interval", "quadrilateral", "hexahedron") and order >= 0:
        from ._high_order import ReferenceNodalFamily

        return ReferenceNodalFamily(cell, order).finite_element()
    if cell in ("prism", "pyramid") and order >= 1:
        from ._spectral_hp_completion import HybridReferenceFamily

        return HybridReferenceFamily(cell, order).finite_element()
    raise ValueError(
        "Implemented Lagrange elements require a supported simplex/tensor cell and polynomial degree."
    )


def lagrange_reference_node_data(
    element: FiniteElementSpec, /
) -> tuple[ExactNodalReferenceNode, ...]:
    """Return exact point-functional sources and separate binary64 projections."""
    from ._nodal_reference import finite_element_nodal_reference_data

    return finite_element_nodal_reference_data(element)


def canonical_nodal_entity_identity(
    node: ExactNodalReferenceNode,
    cell_vertex_global_ids: tuple[int, ...],
    /,
    *,
    cell_global_id: int | None = None,
) -> tuple[tuple[object, ...], tuple[int, ...]]:
    """Canonicalize an exact scalar nodal functional by entity vertex identity."""
    from ._nodal_reference import canonical_nodal_entity_identity as canonicalize

    return canonicalize(node, cell_vertex_global_ids, cell_global_id=cell_global_id)


def discontinuous_element(cell_kind: str, degree: int = 0, /) -> FiniteElementSpec:
    cell = str(cell_kind)
    order = int(degree)
    if order >= 1:
        if cell in ("quadrilateral", "hexahedron"):
            from ._high_order import ReferenceNodalFamily

            base = ReferenceNodalFamily(cell, order).finite_element()
        else:
            base = lagrange_element(cell, order)
        entities: list[tuple[tuple[int, ...], ...]] = [
            tuple(() for _ in dimension) for dimension in base.entity_dofs
        ]
        entities[-1] = (tuple(range(base.local_dof_count)),)
        return FiniteElementSpec(
            "DiscontinuousLagrange",
            cell,
            order,
            base.reference_nodes,
            tuple(entities),
            value_spec=base.value_spec,
            continuity="discontinuous",
            representation=base.representation,
            tabulator=base.tabulate,
            tabulator_id=f"discontinuous:{base.element_id}",
        )
    if order != 0:
        raise ValueError("Discontinuous degree must be nonnegative.")
    dimension = {
        "triangle": 2,
        "quadrilateral": 2,
        "interval": 1,
        "tetrahedron": 3,
        "hexahedron": 3,
        "prism": 3,
        "pyramid": 3,
    }.get(cell)
    if dimension is None:
        raise ValueError("Unsupported discontinuous reference cell.")
    center = {
        "interval": ((0.5,),),
        "triangle": ((1.0 / 3.0, 1.0 / 3.0),),
        "quadrilateral": ((0.5, 0.5),),
        "tetrahedron": ((0.25, 0.25, 0.25),),
        "hexahedron": ((0.5, 0.5, 0.5),),
        "prism": ((1.0 / 3.0, 1.0 / 3.0, 0.5),),
        "pyramid": ((0.5, 0.5, 0.25),),
    }[cell]
    entities = {
        "interval": (((), ()), ((0,),)),
        "triangle": (((), (), ()), ((), (), ()), ((0,),)),
        "quadrilateral": (((), (), (), ()), ((), (), (), ()), ((0,),)),
        "tetrahedron": (
            ((), (), (), ()),
            ((),) * 6,
            ((),) * 4,
            ((0,),),
        ),
        "hexahedron": (
            ((),) * 8,
            ((),) * 12,
            ((),) * 6,
            ((0,),),
        ),
        "prism": (((),) * 6, ((),) * 9, ((),) * 5, ((0,),)),
        "pyramid": (((),) * 5, ((),) * 8, ((),) * 5, ((0,),)),
    }[cell]
    return FiniteElementSpec(
        "DiscontinuousLagrange",
        cell,
        0,
        center,
        entities,
        value_spec=FormValueSpec(
            FormType(dimension, 0, twist="untwisted"), proxy="scalar"
        ),
        continuity="discontinuous",
    )


__all__ = [
    "ElementConformity",
    "ElementContinuity",
    "ElementMapping",
    "FiniteElementSpec",
    "SerendipityCellKind",
    "discontinuous_element",
    "equispaced_lagrange_element",
    "canonical_nodal_entity_identity",
    "lagrange_element",
    "lagrange_reference_node_data",
    "serendipity_element",
]
