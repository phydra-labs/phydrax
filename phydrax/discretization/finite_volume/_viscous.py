#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from typing import Any, assert_never, Literal, TYPE_CHECKING, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike

from phydrax import ein

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...linalg._dense_inverse import dense_inverse
from ...linalg._small_batched import SmallLinearSolvePlan, solve_small_linear
from ...typing import checked, parse
from ._halo import _is_no_slip_wall_boundary, PreparedFiniteVolumeHaloPlan
from ._mapped import MappedFiniteVolumeDiscretization
from ._physical_boundaries import PrescribedHeatFluxWallBoundary
from ._rarefied_wall import MaxwellSmoluchowskiContinuumWallPlan
from ._structured import FiniteVolumeDiscretization


if TYPE_CHECKING:
    from ._unstructured import UnstructuredFiniteVolumeDiscretization


ViscousGradientScheme: TypeAlias = Literal["cell-averaged", "diamond", "thin-layer"]

_WALL_DISTANCE_FLOOR = 1.0e-12


def _unit_face_normal(
    discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
    axis: int,
    /,
) -> Array:
    area_vector = discretization.face_area_vectors[axis]
    measure = discretization.face_measures[axis]
    if (
        isinstance(discretization, MappedFiniteVolumeDiscretization)
        and discretization.allow_degenerate_faces
    ):
        nonzero = measure > 0.0
        safe_measure = jnp.where(nonzero, measure, jnp.ones_like(measure))
        return jnp.where(
            nonzero[..., None],
            area_vector / safe_measure[..., None],
            jnp.zeros_like(area_vector),
        )
    return area_vector / measure[..., None]


def _validate_mapped_periodic_seams(
    discretization: MappedFiniteVolumeDiscretization, /
) -> None:
    periodic_axes = tuple(
        axis
        for axis, structured_axis in enumerate(discretization.grid.structured_axes)
        if structured_axis.periodic
    )
    seam_axes = frozenset(seam.axis for seam in discretization.periodic_seams)
    missing = tuple(axis for axis in periodic_axes if axis not in seam_axes)
    if missing:
        raise ValueError(
            f"Mapped periodic viscous flux requires prepared isometry evidence for axes {missing!r}."
        )


def _interpolate_face_args(
    args: Any,
    axis: int,
    periodic: bool,
    pair: Any,
    /,
) -> Any:
    from ...equations._spalart_allmaras import SpalartAllmarasArguments

    if not isinstance(args, SpalartAllmarasArguments):
        return args
    distance = args.wall_distance
    floor = jnp.asarray(_WALL_DISTANCE_FLOOR, dtype=distance.dtype)
    if distance.ndim == 0:
        return SpalartAllmarasArguments(jnp.maximum(distance, floor), args.transport_args)
    moved = jnp.moveaxis(distance, axis, 0)
    if periodic:
        faces = 0.5 * (moved + jnp.roll(moved, 1, axis=0))
    else:
        interior = 0.5 * (moved[:-1] + moved[1:])
        lower_is_wall = pair is not None and _is_no_slip_wall_boundary(pair.lower)
        upper_is_wall = pair is not None and _is_no_slip_wall_boundary(pair.upper)
        lower_face = (
            jnp.full_like(moved[:1], floor)
            if lower_is_wall
            else jnp.maximum(moved[:1], floor)
        )
        upper_face = (
            jnp.full_like(moved[-1:], floor)
            if upper_is_wall
            else jnp.maximum(moved[-1:], floor)
        )
        faces = jnp.concatenate((lower_face, interior, upper_face), axis=0)
    return SpalartAllmarasArguments(
        jnp.moveaxis(jnp.maximum(faces, floor), 0, axis),
        args.transport_args,
    )


def _face_scoped_system(
    system: Any,
    axis: int,
    periodic: bool,
    /,
    *,
    include_periodic_endpoint: bool = False,
) -> Any:
    from ...equations._gas_dynamics import (
        HomogeneousMixtureCompressibleNavierStokesSystem,
    )

    if not isinstance(system, HomogeneousMixtureCompressibleNavierStokesSystem):
        return system
    favre = system.favre_les
    if favre is None:
        return system
    widths = favre.filter_scale.directional_widths
    if widths.shape == (3,):
        return system
    if periodic and include_periodic_endpoint:
        moved = jnp.moveaxis(widths, axis, 0)
        seam = 0.5 * (moved[-1:] + moved[:1])
        interior = 0.5 * (moved[:-1] + moved[1:])
        face_widths = jnp.moveaxis(
            jnp.concatenate((seam, interior, seam), axis=0), 0, axis
        )
    else:
        face_widths = _cell_to_faces(widths, axis, periodic)
    updated_scale = eqx.tree_at(
        lambda item: item.directional_widths, favre.filter_scale, face_widths
    )
    updated_favre = eqx.tree_at(lambda item: item.filter_scale, favre, updated_scale)
    return eqx.tree_at(lambda item: item.favre_les, system, updated_favre)


def _solve_mapped_least_squares_gradient(
    matrix: Array, right_hand_side: Array, dimension: int, /
) -> Array:
    regularization = jnp.finfo(matrix.dtype).eps * jnp.eye(dimension, dtype=matrix.dtype)
    solved = solve_small_linear(
        SmallLinearSolvePlan(dimension),
        matrix + regularization,
        jnp.swapaxes(right_hand_side, -1, -2),
    )
    grad_t = jnp.where(solved.successful[..., None, None], solved.value, 0.0)
    return jnp.swapaxes(grad_t, -1, -2)


def _average_eight(array: Array, /) -> Array:
    return 0.125 * (
        array[:-1, :-1, :-1]
        + array[1:, :-1, :-1]
        + array[:-1, 1:, :-1]
        + array[1:, 1:, :-1]
        + array[:-1, :-1, 1:]
        + array[1:, :-1, 1:]
        + array[:-1, 1:, 1:]
        + array[1:, 1:, 1:]
    )


def _diamond_face_gradients_from_full_halo(
    u_full: Array,
    x_full: Array,
    face_counts: tuple[int, ...],
    /,
) -> tuple[tuple[Array, ...], tuple[Array, ...]]:
    dimension = len(face_counts)
    if dimension == 1:
        n0 = face_counts[0]
        u_l = u_full[:n0]
        u_r = u_full[1 : n0 + 1]
        dx = x_full[1 : n0 + 1, 0] - x_full[:n0, 0]
        eps = jnp.asarray(jnp.finfo(u_full.dtype).eps, dtype=u_full.dtype) ** 2
        valid = jnp.abs(dx) > eps
        safe_dx = jnp.where(valid, dx, jnp.ones_like(dx))
        grad = jnp.where(
            valid[..., None, None],
            ((u_r - u_l) / safe_dx[..., None])[..., None],
            jnp.zeros(u_l.shape + (1,), dtype=u_full.dtype),
        )
        return (0.5 * (u_l + u_r),), (grad,)
    if dimension == 2:
        u_node = 0.25 * (
            u_full[:-1, :-1] + u_full[1:, :-1] + u_full[:-1, 1:] + u_full[1:, 1:]
        )
        x_node = 0.25 * (
            x_full[:-1, :-1] + x_full[1:, :-1] + x_full[:-1, 1:] + x_full[1:, 1:]
        )
        solver = SmallLinearSolvePlan(2)
        n0, n1 = face_counts
        u_l0, u_r0 = u_full[:n0, 1:-1], u_full[1 : n0 + 1, 1:-1]
        x_l0, x_r0 = x_full[:n0, 1:-1], x_full[1 : n0 + 1, 1:-1]
        mat0 = jnp.stack((x_r0 - x_l0, x_node[:n0, 1:] - x_node[:n0, :-1]), axis=-2)
        rhs0 = jnp.stack((u_r0 - u_l0, u_node[:n0, 1:] - u_node[:n0, :-1]), axis=-2)
        sol0 = solve_small_linear(solver, mat0, rhs0)
        grad0 = jnp.swapaxes(
            jnp.where(sol0.successful[..., None, None], sol0.value, 0.0), -1, -2
        )
        u_l1, u_r1 = u_full[1:-1, :n1], u_full[1:-1, 1 : n1 + 1]
        x_l1, x_r1 = x_full[1:-1, :n1], x_full[1:-1, 1 : n1 + 1]
        mat1 = jnp.stack((x_r1 - x_l1, x_node[1:, :n1] - x_node[:-1, :n1]), axis=-2)
        rhs1 = jnp.stack((u_r1 - u_l1, u_node[1:, :n1] - u_node[:-1, :n1]), axis=-2)
        sol1 = solve_small_linear(solver, mat1, rhs1)
        grad1 = jnp.swapaxes(
            jnp.where(sol1.successful[..., None, None], sol1.value, 0.0), -1, -2
        )
        return (0.5 * (u_l0 + u_r0), 0.5 * (u_l1 + u_r1)), (grad0, grad1)
    if dimension != 3:
        raise ValueError("Diamond viscous gradients support 1D, 2D, or 3D grids.")
    u_node = _average_eight(u_full)
    x_node = _average_eight(x_full)
    solver = SmallLinearSolvePlan(3)
    face_states: list[Array] = []
    face_gradients: list[Array] = []
    for axis in range(3):
        nf = face_counts[axis]
        tangential = tuple(index for index in range(3) if index != axis)
        slice_l = [slice(1, -1), slice(1, -1), slice(1, -1)]
        slice_r = [slice(1, -1), slice(1, -1), slice(1, -1)]
        slice_l[axis] = slice(0, nf)
        slice_r[axis] = slice(1, nf + 1)
        u_l = u_full[tuple(slice_l)]
        u_r = u_full[tuple(slice_r)]
        x_l = x_full[tuple(slice_l)]
        x_r = x_full[tuple(slice_r)]

        def _vertex(b0: int, b1: int) -> tuple[Array, Array]:
            idx = [slice(None), slice(None), slice(None)]
            idx[axis] = slice(0, nf)
            idx[tangential[0]] = slice(0, -1) if b0 == 0 else slice(1, None)
            idx[tangential[1]] = slice(0, -1) if b1 == 0 else slice(1, None)
            key = tuple(idx)
            return u_node[key], x_node[key]

        u00, x00 = _vertex(0, 0)
        u10, x10 = _vertex(1, 0)
        u01, x01 = _vertex(0, 1)
        u11, x11 = _vertex(1, 1)
        matrix = jnp.stack((x_r - x_l, x11 - x00, x10 - x01), axis=-2)
        rhs = jnp.stack((u_r - u_l, u11 - u00, u10 - u01), axis=-2)
        solved = solve_small_linear(solver, matrix, rhs)
        grad = jnp.swapaxes(
            jnp.where(solved.successful[..., None, None], solved.value, 0.0), -1, -2
        )
        face_states.append(0.5 * (u_l + u_r))
        face_gradients.append(grad)
    return tuple(face_states), tuple(face_gradients)


def _cell_gradient_from_diamond_faces(
    face_gradients: tuple[Array, ...],
    face_measures: tuple[Array, ...],
    periodic_flags: tuple[bool, ...],
    /,
) -> Array:
    dimension = len(face_gradients)
    dtype = face_gradients[0].dtype
    cell_shape = tuple(
        face_gradients[axis].shape[axis]
        if periodic_flags[axis]
        else face_gradients[axis].shape[axis] - 1
        for axis in range(dimension)
    )
    component_count = face_gradients[0].shape[-2]
    grad_sum = jnp.zeros(cell_shape + (component_count, dimension), dtype=dtype)
    weight_sum = jnp.zeros(cell_shape, dtype=dtype)
    for axis, (grad, measure, periodic) in enumerate(
        zip(face_gradients, face_measures, periodic_flags, strict=True)
    ):
        active = (measure > 0.0).astype(dtype)
        if periodic:
            lower_g = grad
            upper_g = jnp.roll(grad, -1, axis=axis)
            lower_w = active
            upper_w = jnp.roll(active, -1, axis=axis)
        else:
            lower_idx = [slice(None)] * grad.ndim
            upper_idx = [slice(None)] * grad.ndim
            lower_idx[axis] = slice(0, cell_shape[axis])
            upper_idx[axis] = slice(1, cell_shape[axis] + 1)
            lower_g = grad[tuple(lower_idx)]
            upper_g = grad[tuple(upper_idx)]
            lower_w = active[tuple(lower_idx[:-2])]
            upper_w = active[tuple(upper_idx[:-2])]
        grad_sum = (
            grad_sum
            + lower_w[..., None, None] * lower_g
            + upper_w[..., None, None] * upper_g
        )
        weight_sum = weight_sum + lower_w + upper_w
    return grad_sum / jnp.maximum(weight_sum, 1.0)[..., None, None]


def _thin_layer_face_data(
    u_l: Array,
    u_r: Array,
    x_l: Array,
    x_r: Array,
    unit_normal: Array,
    /,
) -> tuple[Array, Array, Array]:
    ds = ein.contract("...d,...d->...", x_r - x_l, unit_normal)
    eps = jnp.asarray(jnp.finfo(u_l.dtype).eps, dtype=u_l.dtype) ** 2
    valid = jnp.abs(ds) > eps
    safe_ds = jnp.where(valid, ds, jnp.ones_like(ds))
    normal_deriv = jnp.where(
        valid[..., None],
        (u_r - u_l) / safe_ds[..., None],
        jnp.zeros_like(u_l),
    )
    grad_f = normal_deriv[..., :, None] * unit_normal[..., None, :]
    return 0.5 * (u_l + u_r), grad_f, normal_deriv


def _cell_gradient_from_thin_layer_faces(
    normal_derivs: tuple[Array, ...],
    face_normals: tuple[Array, ...],
    face_measures: tuple[Array, ...],
    periodic_flags: tuple[bool, ...],
    /,
) -> Array:
    dimension = len(normal_derivs)
    dtype = normal_derivs[0].dtype
    cell_shape = tuple(
        normal_derivs[axis].shape[axis]
        if periodic_flags[axis]
        else normal_derivs[axis].shape[axis] - 1
        for axis in range(dimension)
    )
    component_count = normal_derivs[0].shape[-1]
    matrix = jnp.zeros(cell_shape + (dimension, dimension), dtype=dtype)
    rhs = jnp.zeros(cell_shape + (dimension, component_count), dtype=dtype)
    for axis, (deriv, normal, measure, periodic) in enumerate(
        zip(normal_derivs, face_normals, face_measures, periodic_flags, strict=True)
    ):
        active = (measure > 0.0).astype(dtype)
        outer_n = normal[..., :, None] * normal[..., None, :]
        weighted_n = active[..., None, None] * outer_n
        weighted_rhs = active[..., None, None] * (
            normal[..., :, None] * deriv[..., None, :]
        )
        if periodic:
            matrix = matrix + weighted_n + jnp.roll(weighted_n, -1, axis=axis)
            rhs = rhs + weighted_rhs + jnp.roll(weighted_rhs, -1, axis=axis)
        else:
            low = [slice(None)] * weighted_n.ndim
            high = [slice(None)] * weighted_n.ndim
            low[axis] = slice(0, cell_shape[axis])
            high[axis] = slice(1, cell_shape[axis] + 1)
            matrix = matrix + weighted_n[tuple(low)] + weighted_n[tuple(high)]
            rhs = rhs + weighted_rhs[tuple(low)] + weighted_rhs[tuple(high)]
    solved = solve_small_linear(SmallLinearSolvePlan(dimension), matrix, rhs)
    grad_t = jnp.where(solved.successful[..., None, None], solved.value, 0.0)
    return jnp.swapaxes(grad_t, -1, -2)


def _cell_to_faces(values: Array, axis: int, periodic: bool, /) -> Array:
    moved = jnp.moveaxis(values, axis, 0)
    if periodic:
        faces = 0.5 * (moved + jnp.roll(moved, 1, axis=0))
    else:
        interior = 0.5 * (moved[:-1] + moved[1:])
        faces = jnp.concatenate((moved[:1], interior, moved[-1:]), axis=0)
    return jnp.moveaxis(faces, 0, axis)


def _ghosted_center_gradient(
    values: Array,
    coordinates: Array,
    axis: int,
    depth: int,
    interior_count: int,
    /,
) -> Array:
    moved = jnp.moveaxis(values, axis, 0)
    denominator = (
        coordinates[depth + 1 : depth + interior_count + 1]
        - coordinates[depth - 1 : depth + interior_count - 1]
    )
    shape = (interior_count,) + (1,) * (moved.ndim - 1)
    gradient = (
        moved[depth + 1 : depth + interior_count + 1]
        - moved[depth - 1 : depth + interior_count - 1]
    ) / denominator.reshape(shape)
    return jnp.moveaxis(gradient, 0, axis)


def _structured_conserved_gradient(
    system: Any,
    time: Array,
    state: Array,
    discretization: FiniteVolumeDiscretization,
    halo: PreparedFiniteVolumeHaloPlan,
    args: Any,
    /,
) -> Array:
    derivatives = []
    for axis in range(system.dimension):
        ghosted = halo.materialize_axis(system, time, state, axis, args)
        derivatives.append(
            _ghosted_center_gradient(
                ghosted.values,
                ghosted.axis_coordinates,
                axis,
                ghosted.depth,
                discretization.cell_shape[axis],
            )
        )
    return jnp.stack(tuple(derivatives), axis=-1)


def _mapped_conserved_gradient(
    system: Any,
    time: Array,
    state: Array,
    discretization: MappedFiniteVolumeDiscretization,
    halo: PreparedFiniteVolumeHaloPlan,
    args: Any,
    /,
) -> Array:
    dimension = system.dimension
    matrix = jnp.zeros(
        discretization.cell_shape + (dimension, dimension), dtype=state.dtype
    )
    right_hand_side = jnp.zeros(
        discretization.cell_shape + (system.component_count, dimension),
        dtype=state.dtype,
    )
    for axis in range(dimension):
        ghosted = halo.materialize_axis(system, time, state, axis, args)
        moved_values = jnp.moveaxis(ghosted.values, axis, 0)
        moved_centers = jnp.moveaxis(ghosted.physical_centers, axis, 0)
        depth = ghosted.depth
        count = discretization.cell_shape[axis]
        current_values = moved_values[depth : depth + count]
        current_centers = moved_centers[depth : depth + count]
        for offset in (-1, 1):
            neighbor_values = moved_values[depth + offset : depth + count + offset]
            neighbor_centers = moved_centers[depth + offset : depth + count + offset]
            displacement = jnp.moveaxis(neighbor_centers - current_centers, 0, axis)
            difference = jnp.moveaxis(neighbor_values - current_values, 0, axis)
            matrix = matrix + displacement[..., :, None] * displacement[..., None, :]
            right_hand_side = (
                right_hand_side + difference[..., :, None] * displacement[..., None, :]
            )
    return _solve_mapped_least_squares_gradient(matrix, right_hand_side, dimension)


class FiniteVolumeDiffusionEvaluation(StrictModule):
    """Shared face fluxes and gradient-coupled cell source."""

    face_fluxes: tuple[Array, ...]
    cell_source: Array
    source_step: Array
    finite: Array
    successful: Array


class ViscousStabilityReport(StrictModule):
    maximum_diffusive_rate: Array
    selected_step: Array
    limiting_cell_flat_index: Array
    minimum_source_step: Array


class ViscousFluxPlan(StrictModule, NonTrainableState):
    """Conservative projection of an equation-owned diffusive tensor."""

    gradient_scheme: ViscousGradientScheme = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        gradient_scheme: ViscousGradientScheme = "cell-averaged",
    ) -> None:
        scheme = parse(gradient_scheme, ViscousGradientScheme, "gradient_scheme")
        self.gradient_scheme = scheme
        self.plan_id = canonical_fingerprint(
            {
                "kind": "equation-owned-viscous-flux",
                "gradient_scheme": scheme,
            }
        )

    @staticmethod
    def _check_system(system: Any, /) -> None:
        from ...equations._hyperbolic_systems import AbstractEntropyDiffusionSystem

        if not isinstance(system, AbstractEntropyDiffusionSystem):
            raise TypeError("ViscousFluxPlan requires an AbstractEntropyDiffusionSystem.")

    def _thin_layer_axes(
        self,
        system: Any,
        time: Array,
        value: Array,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        args: Any,
        /,
    ) -> tuple[
        tuple[Array, ...], tuple[Array, ...], tuple[Array, ...], tuple[Array, ...]
    ]:
        face_states: list[Array] = []
        face_gradients: list[Array] = []
        normal_derivs: list[Array] = []
        face_normals: list[Array] = []
        mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
        dimension = system.dimension
        for axis in range(dimension):
            ghosted = halo.materialize_axis(system, time, value, axis, args, depth=1)
            nf = discretization.face_layouts[axis].shape[axis]
            u_moved = jnp.moveaxis(ghosted.values, axis, 0)
            x_moved = jnp.moveaxis(ghosted.physical_centers, axis, 0)
            u_l = jnp.moveaxis(u_moved[:nf], 0, axis)
            u_r = jnp.moveaxis(u_moved[1 : nf + 1], 0, axis)
            x_l = jnp.moveaxis(x_moved[:nf], 0, axis)
            x_r = jnp.moveaxis(x_moved[1 : nf + 1], 0, axis)
            if mapped:
                unit_normal = _unit_face_normal(discretization, axis)
            else:
                unit_normal = jnp.broadcast_to(
                    jax.nn.one_hot(axis, dimension, dtype=value.dtype),
                    discretization.face_layouts[axis].shape + (dimension,),
                )
            u_f, grad_f, normal_deriv = _thin_layer_face_data(
                u_l, u_r, x_l, x_r, unit_normal
            )
            face_states.append(u_f)
            face_gradients.append(grad_f)
            normal_derivs.append(normal_deriv)
            face_normals.append(unit_normal)
        return (
            tuple(face_states),
            tuple(face_gradients),
            tuple(normal_derivs),
            tuple(face_normals),
        )

    def conserved_gradient(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        args: Any = None,
        /,
    ) -> Array:
        self._check_system(system)
        value = jnp.asarray(state)
        if value.shape != discretization.cell_shape + (system.component_count,):
            raise ValueError("Viscous state does not match the prepared FV shape.")
        if isinstance(discretization, MappedFiniteVolumeDiscretization):
            _validate_mapped_periodic_seams(discretization)
        periodic_flags = tuple(
            structured_axis.periodic
            for structured_axis in discretization.grid.structured_axes
        )
        match self.gradient_scheme:
            case "cell-averaged":
                if isinstance(discretization, MappedFiniteVolumeDiscretization):
                    return _mapped_conserved_gradient(
                        system, time, value, discretization, halo, args
                    )
                return _structured_conserved_gradient(
                    system, time, value, discretization, halo, args
                )
            case "diamond":
                full = halo.materialize_full(system, time, value, args, depth=1)
                face_counts = tuple(
                    layout.shape[axis]
                    for axis, layout in enumerate(discretization.face_layouts)
                )
                _, face_gradients = _diamond_face_gradients_from_full_halo(
                    full.values, full.physical_centers, face_counts
                )
                return _cell_gradient_from_diamond_faces(
                    face_gradients, discretization.face_measures, periodic_flags
                )
            case "thin-layer":
                _, _, normal_derivs, face_normals = self._thin_layer_axes(
                    system, time, value, discretization, halo, args
                )
                return _cell_gradient_from_thin_layer_faces(
                    normal_derivs,
                    face_normals,
                    discretization.face_measures,
                    periodic_flags,
                )
            case invalid:
                assert_never(invalid)

    def _apply_physical_wall_flux(
        self,
        system: Any,
        time: Array,
        state: Array,
        conserved_gradient: Array,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        fluxes: tuple[Array, ...],
        args: Any,
        /,
    ) -> tuple[tuple[Array, ...], Array]:
        output = list(fluxes)
        successful = jnp.asarray(True)
        for axis, pair in enumerate(halo.plan.boundaries.pairs):
            if pair is None:
                continue
            for side, boundary in (("lower", pair.lower), ("upper", pair.upper)):
                face_index = 0 if side == "lower" else output[axis].shape[axis] - 1
                cell_index = 0 if side == "lower" else state.shape[axis] - 1
                interior = jnp.take(state, cell_index, axis=axis)
                interior_gradient = jnp.take(conserved_gradient, cell_index, axis=axis)
                coordinates = jnp.take(
                    discretization.face_centers[axis], face_index, axis=axis
                )
                normal = discretization.outward_normal(axis, side)
                face_flux = jnp.take(output[axis], face_index, axis=axis)
                sign = -1.0 if side == "lower" else 1.0
                if isinstance(boundary, MaxwellSmoluchowskiContinuumWallPlan):
                    full_distance = self._face_distances(discretization, axis)
                    wall_distance = 0.5 * jnp.take(full_distance, face_index, axis=axis)
                    evaluation = boundary.evaluate_normal_flux(
                        system,
                        interior,
                        interior_gradient,
                        wall_distance,
                        normal,
                        args,
                    )
                    replacement = sign * evaluation.normal_diffusive_flux
                    successful = successful & evaluation.header.globally_eligible
                elif isinstance(boundary, PrescribedHeatFluxWallBoundary):
                    outward_heat = boundary.normal_heat_flux(
                        time, interior, coordinates, normal, args
                    )
                    traction = face_flux[..., system.momentum_slice]
                    mechanical = jnp.sum(boundary.wall_velocity * traction, axis=-1)
                    replacement = face_flux.at[..., system.energy_index].set(
                        mechanical + sign * outward_heat
                    )
                else:
                    continue
                index: list[slice | int] = [slice(None)] * output[axis].ndim
                index[axis] = face_index
                output[axis] = output[axis].at[tuple(index)].set(replacement)
        return tuple(output), successful

    def _evaluate_face_gradient_scheme(
        self,
        system: Any,
        time: Array,
        value: Array,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        face_states: tuple[Array, ...],
        face_gradients: tuple[Array, ...],
        cell_gradient: Array,
        args: Any,
        /,
    ) -> FiniteVolumeDiffusionEvaluation:
        mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
        output: list[Array] = []
        face_finite = jnp.asarray(True)
        face_successful = jnp.asarray(True)
        for axis in range(system.dimension):
            periodic = discretization.grid.structured_axes[axis].periodic
            pair = halo.plan.boundaries.pairs[axis]
            face_args = _interpolate_face_args(args, axis, periodic, pair)
            face_system = _face_scoped_system(system, axis, periodic)
            face_eval = face_system.diffusion_evaluation(
                face_states[axis], face_gradients[axis], face_args
            )
            face_finite = face_finite & face_eval.finite
            face_successful = face_successful & face_eval.successful
            if mapped:
                normal = _unit_face_normal(discretization, axis)
                output.append(ein.contract("...cd,...d->...c", face_eval.flux, normal))
            else:
                output.append(face_eval.flux[..., axis])
        cell_equation = system.diffusion_evaluation(value, cell_gradient, args)
        fluxes, wall_successful = self._apply_physical_wall_flux(
            system,
            time,
            value,
            cell_gradient,
            discretization,
            halo,
            tuple(output),
            args,
        )
        finite = (
            cell_equation.finite
            & face_finite
            & jnp.all(jnp.stack(tuple(jnp.all(jnp.isfinite(flux)) for flux in fluxes)))
        )
        return FiniteVolumeDiffusionEvaluation(
            fluxes,
            cell_equation.source,
            cell_equation.source_step,
            finite,
            cell_equation.successful & face_successful & wall_successful & finite,
        )

    def evaluate(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        args: Any = None,
        /,
    ) -> FiniteVolumeDiffusionEvaluation:
        self._check_system(system)
        value = jnp.asarray(state)
        if value.shape != discretization.cell_shape + (system.component_count,):
            raise ValueError("Viscous state does not match the prepared FV shape.")
        mapped = isinstance(discretization, MappedFiniteVolumeDiscretization)
        if mapped:
            _validate_mapped_periodic_seams(discretization)
        periodic_flags = tuple(
            structured_axis.periodic
            for structured_axis in discretization.grid.structured_axes
        )
        match self.gradient_scheme:
            case "cell-averaged":
                gradient = (
                    _mapped_conserved_gradient(
                        system, time, value, discretization, halo, args
                    )
                    if mapped
                    else _structured_conserved_gradient(
                        system, time, value, discretization, halo, args
                    )
                )
                equation = system.diffusion_evaluation(value, gradient, args)
                output: list[Array] = []
                for axis in range(system.dimension):
                    periodic = periodic_flags[axis]
                    tensor = _cell_to_faces(equation.flux, axis, periodic)
                    if mapped:
                        normal = _unit_face_normal(discretization, axis)
                        output.append(ein.contract("...cd,...d->...c", tensor, normal))
                    else:
                        output.append(tensor[..., axis])
                fluxes, wall_successful = self._apply_physical_wall_flux(
                    system,
                    time,
                    value,
                    gradient,
                    discretization,
                    halo,
                    tuple(output),
                    args,
                )
                finite = equation.finite & jnp.all(
                    jnp.stack(tuple(jnp.all(jnp.isfinite(flux)) for flux in fluxes))
                )
                return FiniteVolumeDiffusionEvaluation(
                    fluxes,
                    equation.source,
                    equation.source_step,
                    finite,
                    equation.successful & wall_successful & finite,
                )
            case "diamond":
                full = halo.materialize_full(system, time, value, args, depth=1)
                face_counts = tuple(
                    layout.shape[axis]
                    for axis, layout in enumerate(discretization.face_layouts)
                )
                face_states, face_gradients = _diamond_face_gradients_from_full_halo(
                    full.values, full.physical_centers, face_counts
                )
                cell_gradient = _cell_gradient_from_diamond_faces(
                    face_gradients, discretization.face_measures, periodic_flags
                )
                return self._evaluate_face_gradient_scheme(
                    system,
                    time,
                    value,
                    discretization,
                    halo,
                    face_states,
                    face_gradients,
                    cell_gradient,
                    args,
                )
            case "thin-layer":
                face_states, face_gradients, normal_derivs, face_normals = (
                    self._thin_layer_axes(system, time, value, discretization, halo, args)
                )
                cell_gradient = _cell_gradient_from_thin_layer_faces(
                    normal_derivs,
                    face_normals,
                    discretization.face_measures,
                    periodic_flags,
                )
                return self._evaluate_face_gradient_scheme(
                    system,
                    time,
                    value,
                    discretization,
                    halo,
                    face_states,
                    face_gradients,
                    cell_gradient,
                    args,
                )
            case invalid:
                assert_never(invalid)

    def face_fluxes(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        args: Any = None,
        /,
    ) -> tuple[Array, ...]:
        return self.evaluate(system, time, state, discretization, halo, args).face_fluxes

    @staticmethod
    def _face_distances(
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        axis: int,
        /,
    ) -> Array:
        measure = discretization.face_measures[axis]
        periodic = discretization.grid.structured_axes[axis].periodic
        if periodic and not isinstance(discretization, MappedFiniteVolumeDiscretization):
            widths = discretization.grid.structured_axes[axis].interval_widths
            distance = 0.5 * (widths + jnp.roll(widths, 1))
            shape = [1] * measure.ndim
            shape[axis] = distance.size
            return jnp.broadcast_to(distance.reshape(tuple(shape)), measure.shape)
        centers = jnp.moveaxis(discretization.cell_centers, axis, 0)
        face_centers = jnp.moveaxis(discretization.face_centers[axis], axis, 0)
        normals = jnp.moveaxis(_unit_face_normal(discretization, axis), axis, 0)
        if periodic and isinstance(discretization, MappedFiniteVolumeDiscretization):
            matching = tuple(
                seam for seam in discretization.periodic_seams if seam.axis == axis
            )
            if matching:
                prev_center = matching[0].image(centers[-1], inverse=True)
                seam_distance = jnp.abs(
                    jnp.sum((centers[0] - prev_center) * normals[0], axis=-1)
                )
            else:
                seam_distance = 2.0 * jnp.abs(
                    jnp.sum((centers[0] - face_centers[0]) * normals[0], axis=-1)
                )
            interior_distance = jnp.abs(
                jnp.sum((centers[1:] - centers[:-1]) * normals[1:], axis=-1)
            )
            return jnp.moveaxis(
                jnp.concatenate((seam_distance[None, ...], interior_distance), axis=0),
                0,
                axis,
            )
        lower_distance = 2.0 * jnp.abs(
            jnp.sum((centers[0] - face_centers[0]) * normals[0], axis=-1)
        )
        upper_distance = 2.0 * jnp.abs(
            jnp.sum((face_centers[-1] - centers[-1]) * normals[-1], axis=-1)
        )
        interior_distance = jnp.abs(
            jnp.sum((centers[1:] - centers[:-1]) * normals[1:-1], axis=-1)
        )
        return jnp.moveaxis(
            jnp.concatenate(
                (
                    lower_distance[None, ...],
                    interior_distance,
                    upper_distance[None, ...],
                ),
                axis=0,
            ),
            0,
            axis,
        )

    def unstructured_conserved_gradient(
        self,
        system: Any,
        state: ArrayLike,
        discretization: UnstructuredFiniteVolumeDiscretization,
        /,
    ) -> Array:
        """Least-squares conserved gradient on polygonal/polyhedral FV graphs.

        Across owner-local periodic seams the neighbor's center is taken at its
        lattice image beside the owner.
        """

        from ._unstructured import UnstructuredFiniteVolumeDiscretization

        self._check_system(system)
        if self.gradient_scheme != "cell-averaged":
            raise ValueError(
                "Unstructured viscous gradients support only gradient_scheme="
                f"'cell-averaged'; got {self.gradient_scheme!r}."
            )
        if not isinstance(discretization, UnstructuredFiniteVolumeDiscretization):
            raise TypeError(
                "Unstructured viscous gradients require prepared unstructured FV."
            )
        value = jnp.asarray(state)
        if value.shape != discretization.state_shape:
            raise ValueError("Unstructured viscous state has incompatible shape.")
        owner = discretization.owner_cells
        neighbor = discretization.neighbor_cells
        internal = neighbor >= 0
        internal_owner = owner[internal]
        internal_neighbor = neighbor[internal]
        displacement = (
            discretization.cell_centers[internal_neighbor]
            - discretization.cell_centers[internal_owner]
        )
        if discretization.periodic_face_translations is not None:
            displacement = displacement - discretization.periodic_face_translations[
                internal
            ].astype(displacement.dtype)
        difference = value[internal_neighbor] - value[internal_owner]
        matrix_terms = displacement[..., :, None] * displacement[..., None, :]
        rhs_terms = difference[..., :, None] * displacement[..., None, :]
        dimension = discretization.cell_dimension
        matrix = jnp.zeros(
            (discretization.cell_count, dimension, dimension), dtype=value.dtype
        )
        right_hand_side = jnp.zeros(
            (discretization.cell_count, system.component_count, dimension),
            dtype=value.dtype,
        )
        matrix = matrix.at[internal_owner].add(matrix_terms)
        matrix = matrix.at[internal_neighbor].add(matrix_terms)
        right_hand_side = right_hand_side.at[internal_owner].add(rhs_terms)
        right_hand_side = right_hand_side.at[internal_neighbor].add(rhs_terms)
        length_scale = jnp.maximum(
            jnp.max(jnp.abs(discretization.cell_centers), axis=-1),
            jnp.asarray(1.0, dtype=value.dtype),
        )
        regularization = (
            64.0
            * jnp.finfo(value.dtype).eps
            * length_scale[:, None, None] ** 2
            * jnp.eye(dimension, dtype=value.dtype)[None, :, :]
        )
        inverse = dense_inverse(matrix + regularization, positive_definite=True)
        return ein.contract("nij,ncj->nci", inverse, right_hand_side)

    def evaluate_unstructured(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: UnstructuredFiniteVolumeDiscretization,
        args: Any = None,
        /,
        *,
        boundary_normal_flux: ArrayLike | None = None,
    ) -> FiniteVolumeDiffusionEvaluation:
        """Evaluate equation-owned diffusion on arbitrary explicit FV faces."""

        from ._unstructured import UnstructuredFiniteVolumeDiscretization

        if self.gradient_scheme != "cell-averaged":
            raise ValueError(
                "Unstructured viscous evaluation supports only gradient_scheme="
                f"'cell-averaged'; got {self.gradient_scheme!r}."
            )
        if not isinstance(discretization, UnstructuredFiniteVolumeDiscretization):
            raise TypeError(
                "Unstructured viscous evaluation requires prepared unstructured FV."
            )
        value = jnp.asarray(state)
        gradient = self.unstructured_conserved_gradient(
            system,
            value,
            discretization,
        )
        equation = system.diffusion_evaluation(value, gradient, args)
        owner = discretization.owner_cells
        neighbor = discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        neighbor_tensor = equation.flux[safe_neighbor]
        tensor = 0.5 * (equation.flux[owner] + neighbor_tensor)
        normal = discretization.area_vectors / discretization.face_measures[..., None]
        face_flux = ein.contract("fcd,fd->fc", tensor, normal)
        boundary = neighbor < 0
        owner_flux = ein.contract("fcd,fd->fc", equation.flux[owner], normal)
        face_flux = jnp.where(boundary[:, None], owner_flux, face_flux)
        if boundary_normal_flux is not None:
            prescribed = jnp.asarray(boundary_normal_flux)
            if prescribed.shape != face_flux.shape:
                raise ValueError(
                    "boundary_normal_flux must contain one component flux per face."
                )
            face_flux = jnp.where(boundary[:, None], prescribed, face_flux)
        finite = equation.finite & jnp.all(jnp.isfinite(face_flux))
        return FiniteVolumeDiffusionEvaluation(
            (face_flux,),
            equation.source,
            equation.source_step,
            finite,
            equation.successful & finite,
        )

    def unstructured_residual_from_evaluation(
        self,
        evaluation: FiniteVolumeDiffusionEvaluation,
        discretization: UnstructuredFiniteVolumeDiscretization,
        /,
    ) -> Array:
        """Scatter one owner-oriented unstructured diffusive face ledger."""

        from ._unstructured import UnstructuredFiniteVolumeDiscretization

        if not isinstance(evaluation, FiniteVolumeDiffusionEvaluation) or not isinstance(
            discretization, UnstructuredFiniteVolumeDiscretization
        ):
            raise TypeError(
                "Unstructured viscous residual requires evaluation and discretization."
            )
        if len(evaluation.face_fluxes) != 1:
            raise ValueError("Unstructured viscous evaluation requires one face block.")
        integrated = evaluation.face_fluxes[0] * discretization.face_measures[..., None]
        owner = discretization.owner_cells
        neighbor = discretization.neighbor_cells
        residual = jnp.asarray(evaluation.cell_source)
        residual = residual.at[owner].add(
            integrated / discretization.cell_volumes[owner, None]
        )
        internal = neighbor >= 0
        residual = residual.at[neighbor[internal]].add(
            -integrated[internal] / discretization.cell_volumes[neighbor[internal], None]
        )
        return residual

    def unstructured_residual(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: UnstructuredFiniteVolumeDiscretization,
        args: Any = None,
        /,
        *,
        boundary_normal_flux: ArrayLike | None = None,
    ) -> Array:
        evaluation = self.evaluate_unstructured(
            system,
            time,
            state,
            discretization,
            args,
            boundary_normal_flux=boundary_normal_flux,
        )
        return self.unstructured_residual_from_evaluation(evaluation, discretization)

    def unstructured_stability_report(
        self,
        system: Any,
        state: ArrayLike,
        discretization: UnstructuredFiniteVolumeDiscretization,
        args: Any = None,
        /,
        *,
        safety: float = 0.45,
    ) -> ViscousStabilityReport:
        """Conservative graph-based explicit diffusion step bound."""

        from ._unstructured import UnstructuredFiniteVolumeDiscretization

        self._check_system(system)
        if self.gradient_scheme != "cell-averaged":
            raise ValueError(
                "Unstructured viscous stability supports only gradient_scheme="
                f"'cell-averaged'; got {self.gradient_scheme!r}."
            )
        if not isinstance(discretization, UnstructuredFiniteVolumeDiscretization):
            raise TypeError(
                "Unstructured viscous stability requires prepared unstructured FV."
            )
        value = jnp.asarray(state)
        diffusivity = jnp.broadcast_to(
            jnp.asarray(system.maximum_diffusivity(value, args)),
            (discretization.cell_count,),
        )
        owner = discretization.owner_cells
        neighbor = discretization.neighbor_cells
        safe_neighbor = jnp.maximum(neighbor, 0)
        face_diffusivity = jnp.where(
            neighbor >= 0,
            0.5 * (diffusivity[owner] + diffusivity[safe_neighbor]),
            diffusivity[owner],
        )
        owner_distance = jnp.abs(
            jnp.sum(
                (discretization.face_centers - discretization.cell_centers[owner])
                * (discretization.area_vectors / discretization.face_measures[:, None]),
                axis=-1,
            )
        )
        # A seam neighbor's center is resident at another lattice image.
        neighbor_centers = discretization.cell_centers[safe_neighbor]
        if discretization.periodic_face_translations is not None:
            neighbor_centers = (
                neighbor_centers - discretization.periodic_face_translations
            )
        neighbor_distance = jnp.where(
            neighbor >= 0,
            jnp.abs(
                jnp.sum(
                    (neighbor_centers - discretization.face_centers)
                    * (
                        discretization.area_vectors
                        / discretization.face_measures[:, None]
                    ),
                    axis=-1,
                )
            ),
            owner_distance,
        )
        distance = owner_distance + neighbor_distance
        distance = eqx.error_if(
            distance,
            jnp.any(~jnp.isfinite(distance) | (distance <= 0.0)),
            "Unstructured viscous stability requires positive face distances.",
        )
        weight = 2.0 * discretization.face_measures * face_diffusivity / distance
        rate = jnp.zeros((discretization.cell_count,), dtype=value.dtype)
        rate = rate.at[owner].add(weight)
        internal = neighbor >= 0
        rate = rate.at[neighbor[internal]].add(weight[internal])
        rate = rate / discretization.cell_volumes
        maximum_rate = jnp.max(rate)
        step = jnp.where(
            maximum_rate > 0.0,
            jnp.asarray(safety, dtype=value.dtype) / maximum_rate,
            jnp.asarray(jnp.inf, dtype=value.dtype),
        )
        return ViscousStabilityReport(
            maximum_rate,
            step,
            jnp.argmax(rate),
            jnp.asarray(jnp.inf, dtype=value.dtype),
        )

    def stability_report(
        self,
        system: Any,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        args: Any = None,
        /,
        *,
        safety: float = 0.45,
        time: Array | None = None,
        halo: PreparedFiniteVolumeHaloPlan | None = None,
    ) -> ViscousStabilityReport:
        self._check_system(system)
        value = jnp.asarray(state)
        diffusivity = jnp.asarray(system.maximum_diffusivity(value, args))
        diffusivity = jnp.broadcast_to(diffusivity, discretization.cell_shape)
        cell_rate = jnp.zeros(discretization.cell_shape, dtype=value.dtype)
        allow_degenerate = (
            isinstance(discretization, MappedFiniteVolumeDiscretization)
            and discretization.allow_degenerate_faces
        )
        for axis in range(system.dimension):
            periodic = discretization.grid.structured_axes[axis].periodic
            face_diffusivity = _cell_to_faces(diffusivity, axis, periodic)
            measure = discretization.face_measures[axis]
            distance = self._face_distances(discretization, axis)
            if allow_degenerate:
                active = measure > 0.0
                distance = eqx.error_if(
                    distance,
                    jnp.any(active & (~jnp.isfinite(distance) | (distance <= 0.0))),
                    "Viscous stability requires finite positive face distance.",
                )
                safe_distance = jnp.where(active, distance, jnp.ones_like(distance))
                weight = jnp.where(
                    active,
                    2.0 * measure * face_diffusivity / safe_distance,
                    jnp.zeros_like(measure),
                )
            else:
                distance = eqx.error_if(
                    distance,
                    jnp.any(~jnp.isfinite(distance) | (distance <= 0.0)),
                    "Viscous stability requires finite positive face distance.",
                )
                weight = 2.0 * measure * face_diffusivity / distance
            if periodic:
                contribution = weight + jnp.roll(weight, -1, axis=axis)
            else:
                lower: list[slice | int] = [slice(None)] * measure.ndim
                upper: list[slice | int] = [slice(None)] * measure.ndim
                lower[axis] = slice(0, measure.shape[axis] - 1)
                upper[axis] = slice(1, measure.shape[axis])
                contribution = weight[tuple(lower)] + weight[tuple(upper)]
            cell_rate = cell_rate + contribution / discretization.cell_volumes
        maximum_rate = jnp.max(cell_rate)
        spatial_step = jnp.where(
            maximum_rate > 0.0,
            jnp.asarray(safety, dtype=value.dtype) / maximum_rate,
            jnp.asarray(jnp.inf, dtype=value.dtype),
        )
        source_step = jnp.asarray(jnp.inf, dtype=value.dtype)
        if time is not None and halo is not None:
            source_step = jnp.min(
                self.evaluate(
                    system,
                    time,
                    value,
                    discretization,
                    halo,
                    args,
                ).source_step
            )
        return ViscousStabilityReport(
            maximum_rate,
            jnp.minimum(spatial_step, source_step),
            jnp.argmax(cell_rate),
            source_step,
        )

    def stable_step(
        self,
        system: Any,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        args: Any = None,
        /,
        *,
        safety: float = 0.45,
        time: Array | None = None,
        halo: PreparedFiniteVolumeHaloPlan | None = None,
    ) -> Array:
        return self.stability_report(
            system,
            state,
            discretization,
            args,
            safety=safety,
            time=time,
            halo=halo,
        ).selected_step

    @checked
    def residual_from_evaluation(
        self,
        evaluation: FiniteVolumeDiffusionEvaluation,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        /,
    ) -> Array:
        residual = evaluation.cell_source
        for axis, flux in enumerate(evaluation.face_fluxes):
            integrated = flux * discretization.face_measures[axis][..., None]
            if discretization.grid.structured_axes[axis].periodic:
                difference = jnp.roll(integrated, -1, axis=axis) - integrated
            else:
                lower: list[slice | int] = [slice(None)] * integrated.ndim
                upper: list[slice | int] = [slice(None)] * integrated.ndim
                lower[axis] = slice(0, integrated.shape[axis] - 1)
                upper[axis] = slice(1, integrated.shape[axis])
                difference = integrated[tuple(upper)] - integrated[tuple(lower)]
            residual = residual + difference / discretization.cell_volumes[..., None]
        return residual

    def residual(
        self,
        system: Any,
        time: Array,
        state: ArrayLike,
        discretization: FiniteVolumeDiscretization | MappedFiniteVolumeDiscretization,
        halo: PreparedFiniteVolumeHaloPlan,
        args: Any = None,
        /,
    ) -> Array:
        evaluation = self.evaluate(system, time, state, discretization, halo, args)
        return self.residual_from_evaluation(evaluation, discretization)


__all__ = [
    "FiniteVolumeDiffusionEvaluation",
    "ViscousFluxPlan",
    "ViscousGradientScheme",
    "ViscousStabilityReport",
]
