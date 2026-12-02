#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

import phydrax as phx
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.applications.solid_mechanics import (
    Aggregation,
    certify_state_adjoint,
    FiniteElementStateSolver,
    HiddenPhiNucleationPolicy,
    ImplicitDesignMode,
    ImplicitShapeTopologyDesign,
    LoadCase,
    MaterialInterpolation,
    MechanicsStateCandidate,
    solve_implicit_shape_topology,
)
from phydrax.discretization import (
    audit_unfitted_resolution,
    certify_support_rigid_modes,
    ForestFieldTransition,
)
from phydrax.geometry import (
    ImplicitBoundaryPatchBlend,
    reinitialize_sdf_pde,
    RussoSmerekaPolicy,
    SurfaceDistanceTrustPolicy,
)
from phydrax.geometry.simplicial import SegmentBVH, TriangleBVH, TriangleMesh
from phydrax.linalg import (
    ArraySpace,
    ConstraintMap,
    GMRES,
    LinearSolvePolicy,
    TolerancePolicy,
)
from phydrax.optim import (
    Bounds,
    ConicDensityFilterPlan,
    HelmholtzDensityFilterPlan,
    MMAPolicy,
    OptimizationDiagnostics,
    OptimizationTermination,
    pullback_natural_gradient,
    ReducedMMA,
    solve_state_design,
    StateAcceptancePolicy,
)
from phydrax.sparse import EdgeRelation, SparseCoordinateOperator
from phydrax.typing import PyTree


@final
class _CoupledStiffnessResidual(StrictModule, NonTrainableState):
    """Array-bearing StrictModule FE stiffness residual on a 2D triangulated mesh."""

    triangles: Array
    element_stiffness: Array
    dirichlet_penalty: Array

    def assemble(self, material: Array, /) -> Array:
        node_count = material.shape[0]
        elem_e = jnp.mean(material[self.triangles], axis=-1)
        weighted = elem_e[:, None, None] * self.element_stiffness
        rows = jnp.repeat(self.triangles, 3, axis=1).reshape((-1,))
        cols = jnp.tile(self.triangles, (1, 3)).reshape((-1,))
        matrix = jnp.zeros((node_count, node_count), dtype=material.dtype)
        matrix = matrix.at[rows, cols].add(weighted.reshape((-1,)))
        return matrix + jnp.diag(self.dirichlet_penalty.astype(material.dtype))

    def __call__(
        self,
        state: Array,
        material: Array,
        case: LoadCase,
        args: object,
    ) -> Array:
        del args
        load = jnp.asarray(case.load, dtype=state.dtype)
        return self.assemble(material) @ state - load


def _triangulated_grid(
    nx: int,
    ny: int,
    *,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs = np.linspace(x_bounds[0], x_bounds[1], nx, dtype=np.float64)
    ys = np.linspace(y_bounds[0], y_bounds[1], ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    triangles: list[list[int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            v0 = i * ny + j
            v1 = (i + 1) * ny + j
            v2 = (i + 1) * ny + (j + 1)
            v3 = i * ny + (j + 1)
            triangles.append([v0, v1, v2])
            triangles.append([v0, v2, v3])
    tris = np.asarray(triangles, dtype=np.int32)
    areas = np.zeros((coords.shape[0],), dtype=np.float64)
    elem_k = np.zeros((tris.shape[0], 3, 3), dtype=np.float64)
    for t_idx, (a, b, c) in enumerate(tris):
        p0, p1, p2 = coords[a], coords[b], coords[c]
        mat = np.asarray(
            [[1.0, p0[0], p0[1]], [1.0, p1[0], p1[1]], [1.0, p2[0], p2[1]]],
            dtype=np.float64,
        )
        area = 0.5 * abs(float(np.linalg.det(mat)))
        inv_m = np.linalg.inv(mat)
        grads = inv_m[1:, :]  # (2, 3)
        elem_k[t_idx] = area * (grads.T @ grads)
        areas[a] += area / 3.0
        areas[b] += area / 3.0
        areas[c] += area / 3.0
    return coords, tris, elem_k


def _coupled_residual_and_solver(
    coords: np.ndarray,
    tris: np.ndarray,
    elem_k: np.ndarray,
    *,
    dirichlet_mask: np.ndarray,
    penalty: float = 1.0e4,
) -> tuple[_CoupledStiffnessResidual, FiniteElementStateSolver]:
    residual = _CoupledStiffnessResidual(
        triangles=jnp.asarray(tris, dtype=jnp.int32),
        element_stiffness=jnp.asarray(elem_k, dtype=jnp.float64),
        dirichlet_penalty=jnp.where(
            jnp.asarray(dirichlet_mask, dtype=jnp.bool_),
            jnp.asarray(penalty, dtype=jnp.float64),
            jnp.asarray(0.0, dtype=jnp.float64),
        ),
    )

    def solve(
        problem: Any,
        design: Any,
        initial_state: Any,
        args: Any,
    ) -> MechanicsStateCandidate:
        del args
        zero_states = jax.tree.map(jnp.zeros_like, initial_state)
        zero_res = problem.residual(zero_states, design)
        solved_cases: list[Array] = []
        for idx, state_leaf in enumerate(initial_state):
            n = state_leaf.shape[0]
            rhs = -zero_res[idx]

            def action(vec: Array, case_index: int = idx) -> Array:
                trial = tuple(
                    vec if j == case_index else z for j, z in enumerate(zero_states)
                )
                return problem.residual(trial, design)[case_index] - zero_res[case_index]

            stiffness = jax.jacfwd(action)(jnp.zeros((n,), dtype=state_leaf.dtype))
            solved_cases.append(jnp.linalg.solve(stiffness, rhs))
        return MechanicsStateCandidate(
            tuple(solved_cases),
            diagnostics=OptimizationDiagnostics(residual_evaluations=2),
        )

    return residual, FiniteElementStateSolver(solve, solver_id="coupled-fe-direct")


def _conic_filter(
    coords: np.ndarray,
    *,
    radius: float = 0.25,
    design_mask: np.ndarray | None = None,
    fixed_density: np.ndarray | None = None,
    measures: np.ndarray | None = None,
) -> phx.optim.PreparedConicDensityFilter:
    n = coords.shape[0]
    mask = np.ones((n,), dtype=np.bool_) if design_mask is None else design_mask
    return ConicDensityFilterPlan(
        jnp.asarray(coords, dtype=jnp.float64),
        radius,
        jnp.asarray(mask, dtype=jnp.bool_),
        None if fixed_density is None else jnp.asarray(fixed_density, dtype=jnp.float64),
        None if measures is None else jnp.asarray(measures, dtype=jnp.float64),
    ).prepare()


def _strict_acceptance() -> StateAcceptancePolicy:
    return StateAcceptancePolicy(
        state_relative_tolerance=1.0e-10,
        state_absolute_tolerance=1.0e-11,
        adjoint_relative_tolerance=1.0e-9,
        adjoint_absolute_tolerance=1.0e-10,
    )


def _strict_adjoint_policy() -> LinearSolvePolicy:
    return LinearSolvePolicy(
        GMRES(restart=64),
        tolerance=TolerancePolicy(relative=1.0e-12, absolute=1.0e-13, max_steps=256),
    )


def _outward_box_mesh(
    lo: tuple[float, float, float],
    hi: tuple[float, float, float],
) -> TriangleMesh:
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    vertices = np.asarray(
        (
            (x0, y0, z0),
            (x1, y0, z0),
            (x1, y1, z0),
            (x0, y1, z0),
            (x0, y0, z1),
            (x1, y0, z1),
            (x1, y1, z1),
            (x0, y1, z1),
        ),
        dtype=np.float64,
    )
    faces = np.asarray(
        (
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (2, 3, 7),
            (2, 7, 6),
            (1, 2, 6),
            (1, 6, 5),
            (3, 0, 4),
            (3, 4, 7),
        ),
        dtype=np.int32,
    )
    return TriangleMesh(vertices, faces)


def _make_grid_design(
    mode: ImplicitDesignMode,
    *,
    nx: int = 4,
    ny: int = 4,
    radius: float = 0.3,
    volume_fraction: float = 0.65,
    bc_patch_blend: ImplicitBoundaryPatchBlend | None = None,
    reference_sdf: np.ndarray | None = None,
    constraint_map: ConstraintMap | None = None,
    nucleation_policy: HiddenPhiNucleationPolicy | None = None,
    trust_policy: SurfaceDistanceTrustPolicy | None = None,
    load_objective: Callable[..., Array] | None = None,
    load_vector: np.ndarray | None = None,
) -> tuple[ImplicitShapeTopologyDesign, np.ndarray, _CoupledStiffnessResidual]:
    coords, tris, elem_k = _triangulated_grid(nx, ny)
    dirichlet = coords[:, 0] <= 1.0e-12
    residual, solver = _coupled_residual_and_solver(
        coords, tris, elem_k, dirichlet_mask=dirichlet
    )
    if load_vector is None:
        right_edge = coords[:, 0] >= 1.0 - 1.0e-12
        load_vec = np.where(right_edge, 1.0, 0.0).astype(np.float64)
    else:
        load_vec = load_vector
    cases = (
        LoadCase(
            jnp.asarray(load_vec, dtype=jnp.float64),
            objective=load_objective,
            weight=1.0,
            case_id="traction-right",
        ),
    )
    design = ImplicitShapeTopologyDesign(
        residual,
        cases,
        _conic_filter(coords, radius=radius),
        MaterialInterpolation(10.0, minimum=1.0e-3, penalty=3.0),
        volume_fraction,
        solver,
        coords,
        aggregation=Aggregation("weighted_sum"),
        acceptance_policy=_strict_acceptance(),
        reference_sdf=reference_sdf,
        bc_patch_blend=bc_patch_blend,
        constraint_map=constraint_map,
        nucleation_policy=nucleation_policy,
        trust_policy=trust_policy,
        mode=mode,
        problem_id=f"test-implicit-{mode}",
    )
    return design, coords, residual


def _direct_density_objective(
    design: ImplicitShapeTopologyDesign,
    residual: _CoupledStiffnessResidual,
    rho: Array,
    /,
) -> Array:
    material = design.material_interpolation(rho)
    k_mat = residual.assemble(material)
    case = design.load_cases[0]
    u = jnp.linalg.solve(k_mat, jnp.asarray(case.load, dtype=material.dtype))
    return case.value(u, material)


@pytest.mark.parametrize(
    "mode",
    ["boundary_shape", "hidden_phi_topology", "coupled_shape_topology"],
)
def test_split_sensitivities_match_central_fd_single_adjoint_all_modes(
    mode: ImplicitDesignMode,
) -> None:
    design, coords, residual = _make_grid_design(
        mode,
        nx=4,
        ny=4,
        radius=0.35,
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.1,
            void_floor=1.0e-5,
        ),
    )
    n = coords.shape[0]
    master_sdf = jnp.asarray(
        0.12 * (coords[:, 0] - 0.45) + 0.08 * (coords[:, 1] - 0.5),
        dtype=jnp.float64,
    )
    phi_interior = jnp.linspace(0.25, 0.85, n, dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    sens = design.split_sensitivities(
        master_sdf,
        phi_interior,
        initial_state,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(sens.accepted)
    assert bool(sens.state_acceptance.accepted)
    assert bool(sens.adjoint_acceptance.accepted)
    assert int(sens.adjoint_solves) == 1

    dir_s = jnp.cos(jnp.arange(n, dtype=jnp.float64) + 0.3)
    dir_s = dir_s / jnp.linalg.norm(dir_s)
    dir_p = jnp.sin(jnp.arange(n, dtype=jnp.float64) + 0.7)
    dir_p = dir_p / jnp.linalg.norm(dir_p)
    eps = 1.0e-6

    def obj_from_sdf(sdf_val: Array) -> Array:
        return _direct_density_objective(design, residual, design.sdf_indicator(sdf_val))

    fd_sdf = (
        obj_from_sdf(master_sdf + eps * dir_s) - obj_from_sdf(master_sdf - eps * dir_s)
    ) / (2.0 * eps)
    fd_vol_sdf = (
        design.volume_ratio(master_sdf + eps * dir_s, phi_interior)
        - design.volume_ratio(master_sdf - eps * dir_s, phi_interior)
    ) / (2.0 * eps)

    h_base = design.sdf_indicator(master_sdf)
    f_base = design.density_filter.apply(phi_interior)
    delta_f_plus = design.density_filter.apply(phi_interior + eps * dir_p) - f_base
    delta_f_minus = design.density_filter.apply(phi_interior - eps * dir_p) - f_base
    fd_phi = (
        _direct_density_objective(design, residual, h_base + delta_f_plus)
        - _direct_density_objective(design, residual, h_base + delta_f_minus)
    ) / (2.0 * eps)
    measures = design.density_filter.plan.measures
    fd_vol_phi = (
        jnp.sum((h_base + delta_f_plus) * measures) / jnp.sum(measures)
        - jnp.sum((h_base + delta_f_minus) * measures) / jnp.sum(measures)
    ) / (2.0 * eps)

    if mode == "boundary_shape":
        np.testing.assert_allclose(
            jnp.vdot(sens.sdf_gradient, dir_s), fd_sdf, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.volume_sdf_gradient, dir_s),
            fd_vol_sdf,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        np.testing.assert_array_equal(
            sens.phi_gradient, jnp.zeros((n,), dtype=jnp.float64)
        )
        np.testing.assert_array_equal(
            sens.volume_phi_gradient, jnp.zeros((n,), dtype=jnp.float64)
        )
    elif mode == "hidden_phi_topology":
        np.testing.assert_array_equal(
            sens.sdf_gradient, jnp.zeros((n,), dtype=jnp.float64)
        )
        np.testing.assert_array_equal(
            sens.volume_sdf_gradient, jnp.zeros((n,), dtype=jnp.float64)
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.phi_gradient, dir_p), fd_phi, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.volume_phi_gradient, dir_p),
            fd_vol_phi,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
    else:
        np.testing.assert_allclose(
            jnp.vdot(sens.sdf_gradient, dir_s), fd_sdf, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.volume_sdf_gradient, dir_s),
            fd_vol_sdf,
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.phi_gradient, dir_p), fd_phi, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            jnp.vdot(sens.volume_phi_gradient, dir_p),
            fd_vol_phi,
            rtol=1.0e-6,
            atol=1.0e-6,
        )


def test_constraint_map_master_space_pullback_consistency() -> None:
    nx, ny = 4, 4
    coords, _, _ = _triangulated_grid(nx, ny)
    n = coords.shape[0]
    # Hanging-node constraint: interior slaves are averages of adjacent master nodes.
    slaves = {5: (1, 4), 6: (2, 7), 10: (11, 14)}
    masters = [idx for idx in range(n) if idx not in slaves]
    master_index = {node: pos for pos, node in enumerate(masters)}
    m = len(masters)

    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []
    for node in range(n):
        if node in master_index:
            sources.append(master_index[node])
            targets.append(node)
            weights.append(1.0)
        else:
            left_m, right_m = slaves[node]
            sources.extend((master_index[left_m], master_index[right_m]))
            targets.extend((node, node))
            weights.extend((0.5, 0.5))

    full_space = ArraySpace((n,), dtype=np.float64)
    reduced_space = ArraySpace((m,), dtype=np.float64)
    prolongation = SparseCoordinateOperator(
        EdgeRelation(
            np.asarray(sources, dtype=np.int32),
            np.asarray(targets, dtype=np.int32),
            source_size=m,
            target_size=n,
        ),
        jnp.asarray(weights, dtype=jnp.float64),
        source=reduced_space,
        target=full_space,
    )
    constraint_map = ConstraintMap(full_space, reduced_space, prolongation)

    design, _, residual = _make_grid_design(
        "coupled_shape_topology",
        nx=nx,
        ny=ny,
        constraint_map=constraint_map,
        nucleation_policy=HiddenPhiNucleationPolicy(heaviside_bandwidth=0.1),
    )
    master_sdf = jnp.linspace(-0.08, 0.12, m, dtype=jnp.float64)
    phi_interior = jnp.full((n,), 0.7, dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    expanded = design.expand_sdf(master_sdf)
    for slave_node, (left_m, right_m) in slaves.items():
        expected = 0.5 * (
            master_sdf[master_index[left_m]] + master_sdf[master_index[right_m]]
        )
        np.testing.assert_allclose(expanded[slave_node], expected, atol=1.0e-14)

    sens = design.split_sensitivities(
        master_sdf,
        phi_interior,
        initial_state,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(sens.accepted)
    expected_master_grad = constraint_map.pullback_dual(sens.full_sdf_gradient)
    np.testing.assert_allclose(
        sens.sdf_gradient, expected_master_grad, rtol=1.0e-13, atol=1.0e-13
    )

    direction = jnp.cos(jnp.arange(m, dtype=jnp.float64) + 0.2)
    direction = direction / jnp.linalg.norm(direction)
    eps = 1.0e-6
    fd_master = (
        _direct_density_objective(
            design, residual, design.sdf_indicator(master_sdf + eps * direction)
        )
        - _direct_density_objective(
            design, residual, design.sdf_indicator(master_sdf - eps * direction)
        )
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        jnp.vdot(sens.sdf_gradient, direction), fd_master, rtol=1.0e-6, atol=1.0e-6
    )

    result = solve_implicit_shape_topology(
        design,
        master_sdf,
        initial_state,
        initial_phi_interior=phi_interior,
        steps=4,
        step_size=0.04,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    np.testing.assert_allclose(
        result.final_full_sdf,
        constraint_map.homogeneous_correction(result.final_sdf),
        rtol=1.0e-13,
        atol=1.0e-13,
    )


def test_bc_patch_blend_freezes_boundary_patch_gradients_and_sdf() -> None:
    nx, ny = 5, 5
    coords, _, _ = _triangulated_grid(nx, ny)
    n = coords.shape[0]
    # Preserve the clamped left boundary segment x = 0, y in [0, 1].
    seg_vertices = np.asarray(((0.0, 0.0), (0.0, 1.0)), dtype=np.float64)
    seg_edges = np.asarray(((0, 1),), dtype=np.int32)
    patch_bvh = SegmentBVH(seg_vertices, seg_edges)
    blend = ImplicitBoundaryPatchBlend(
        patch_bvh,
        inner_radius=0.15,
        outer_radius=0.35,
        profile="quintic_smoothstep",
    )
    reference_sdf = -0.2 * np.ones((n,), dtype=np.float64)

    design, _, _ = _make_grid_design(
        "coupled_shape_topology",
        nx=nx,
        ny=ny,
        volume_fraction=0.6,
        bc_patch_blend=blend,
        reference_sdf=reference_sdf,
        nucleation_policy=HiddenPhiNucleationPolicy(heaviside_bandwidth=0.08),
    )
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    phi_interior = jnp.ones((n,), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    sens = design.split_sensitivities(
        initial_sdf,
        phi_interior,
        initial_state,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(sens.accepted)
    distances = np.asarray(patch_bvh.query(coords).distance, dtype=np.float64)
    frozen_mask = distances <= blend.inner_radius
    free_mask = distances >= blend.outer_radius
    assert np.any(frozen_mask) and np.any(free_mask)

    np.testing.assert_array_equal(
        np.asarray(sens.sdf_gradient)[frozen_mask],
        np.zeros((int(np.count_nonzero(frozen_mask)),), dtype=np.float64),
    )
    np.testing.assert_array_equal(
        np.asarray(sens.volume_sdf_gradient)[frozen_mask],
        np.zeros((int(np.count_nonzero(frozen_mask)),), dtype=np.float64),
    )
    assert float(np.max(np.abs(np.asarray(sens.sdf_gradient)[free_mask]))) > 0.0

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        initial_phi_interior=phi_interior,
        steps=6,
        step_size=0.05,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    np.testing.assert_allclose(
        np.asarray(result.final_full_sdf)[frozen_mask],
        reference_sdf[frozen_mask],
        rtol=0.0,
        atol=1.0e-15,
    )


def _u_shaped_fe_problem() -> tuple[
    phx.discretization.FiniteElementDiscretization,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    xs = np.asarray([0.0, 0.2, 0.4, 0.5, 0.7, 0.9], dtype=np.float64)
    ys = np.asarray([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    nx, ny = xs.shape[0], ys.shape[0]
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    vertices = np.stack((gx.ravel(), gy.ravel()), axis=-1)
    triangles: list[list[int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            if i == 2 and j >= 1:
                continue
            v0 = i * ny + j
            v1 = (i + 1) * ny + j
            v2 = (i + 1) * ny + (j + 1)
            v3 = i * ny + (j + 1)
            triangles.append([v0, v1, v2])
            triangles.append([v0, v2, v3])
    tris = np.asarray(triangles, dtype=np.int32)
    mesh = phx.discretization.CellMesh.from_triangles(
        jnp.asarray(vertices, dtype=jnp.float64),
        jnp.asarray(tris, dtype=jnp.int32),
    )
    element = phx.discretization.lagrange_element("triangle", 1)
    discretization = phx.discretization.FiniteElementPlan(
        mesh, phx.discretization.FiniteElementFieldSpec("rho", element)
    ).prepare()

    elem_k = np.zeros((tris.shape[0], 3, 3), dtype=np.float64)
    for t_idx, (a, b, c) in enumerate(tris):
        p0, p1, p2 = vertices[a], vertices[b], vertices[c]
        mat = np.asarray(
            [[1.0, p0[0], p0[1]], [1.0, p1[0], p1[1]], [1.0, p2[0], p2[1]]],
            dtype=np.float64,
        )
        area = 0.5 * abs(float(np.linalg.det(mat)))
        grads = np.linalg.inv(mat)[1:, :]
        elem_k[t_idx] = area * (grads.T @ grads)
    return discretization, vertices, tris, elem_k


def test_helmholtz_density_filter_no_gap_bleeding_in_implicit_design() -> None:
    discretization, vertices, tris, elem_k = _u_shaped_fe_problem()
    n = vertices.shape[0]
    mask = jnp.ones((n,), dtype=jnp.bool_)
    radius = 0.35

    helmholtz_filter = HelmholtzDensityFilterPlan(
        discretization, "rho", radius, mask
    ).prepare()
    conic_filter = ConicDensityFilterPlan(
        jnp.asarray(vertices, dtype=jnp.float64),
        radius,
        mask,
        None,
        helmholtz_filter.plan.measures,
    ).prepare()

    # Clamp bottom bridge y == 0; load ONLY the top of the left arm.
    dirichlet = vertices[:, 1] <= 1.0e-12
    left_tip = (vertices[:, 0] <= 0.4 + 1.0e-12) & (vertices[:, 1] >= 0.8 - 1.0e-12)
    right_tip = (vertices[:, 0] >= 0.5 - 1.0e-12) & (vertices[:, 1] >= 0.8 - 1.0e-12)
    left_mid = (vertices[:, 0] <= 0.4 + 1.0e-12) & (
        np.abs(vertices[:, 1] - 0.6) < 1.0e-12
    )
    residual, solver = _coupled_residual_and_solver(
        vertices, tris, elem_k, dirichlet_mask=dirichlet
    )
    load_case = LoadCase(
        jnp.asarray(left_tip, dtype=jnp.float64),
        weight=1.0,
        case_id="left-arm-tip",
    )
    interp = MaterialInterpolation(10.0, minimum=1.0e-3, penalty=3.0)
    policy = HiddenPhiNucleationPolicy(heaviside_bandwidth=0.1)

    helmholtz_design = ImplicitShapeTopologyDesign(
        residual,
        (load_case,),
        helmholtz_filter,
        interp,
        0.7,
        solver,
        vertices,
        acceptance_policy=_strict_acceptance(),
        nucleation_policy=policy,
        mode="coupled_shape_topology",
        problem_id="u-gap-helmholtz",
    )
    conic_design = ImplicitShapeTopologyDesign(
        residual,
        (load_case,),
        conic_filter,
        interp,
        0.7,
        solver,
        vertices,
        acceptance_policy=_strict_acceptance(),
        nucleation_policy=policy,
        mode="coupled_shape_topology",
        problem_id="u-gap-conic",
    )

    sdf = jnp.full((n,), -0.2, dtype=jnp.float64)
    phi = jnp.full((n,), 0.8, dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    sens_h = helmholtz_design.split_sensitivities(
        sdf, phi, initial_state, linear_policy=_strict_adjoint_policy()
    )
    sens_c = conic_design.split_sensitivities(
        sdf, phi, initial_state, linear_policy=_strict_adjoint_policy()
    )
    assert bool(sens_h.accepted) and bool(sens_c.accepted)

    g_h = np.asarray(sens_h.phi_gradient, dtype=np.float64)
    g_c = np.asarray(sens_c.phi_gradient, dtype=np.float64)

    # Conic filter bleeds left-arm sensitivity across the 0.1 gap to the unloaded right tip.
    conic_bleed = float(np.max(np.abs(g_c[right_tip])))
    helmholtz_bleed = float(np.max(np.abs(g_h[right_tip])))
    helmholtz_left = float(np.max(np.abs(g_h[left_mid])))
    assert conic_bleed > 0.05 * float(np.max(np.abs(g_c[left_tip])))
    assert helmholtz_bleed < 0.02 * conic_bleed
    assert helmholtz_left > 10.0 * helmholtz_bleed


def test_interior_void_nucleation_from_fully_solid_domain() -> None:
    nx, ny = 5, 5
    coords, tris, elem_k = _triangulated_grid(nx, ny)
    n = coords.shape[0]
    # Clamped left edge; load along top and bottom right chords so interior center has
    # lowest strain energy density.
    top_bottom_load = (coords[:, 0] >= 1.0 - 1.0e-12) & (
        (coords[:, 1] <= 1.0e-12) | (coords[:, 1] >= 1.0 - 1.0e-12)
    )
    load_vec = np.where(top_bottom_load, 1.0, 0.0).astype(np.float64)
    interior_center = (
        (coords[:, 0] > 0.2)
        & (coords[:, 0] < 0.8)
        & (coords[:, 1] > 0.2)
        & (coords[:, 1] < 0.8)
    )

    # Compliance + material-cost objective so carving low-energy interior cavities lowers J.
    def compliance_plus_mass(
        state: Array,
        material: Array,
        case: LoadCase,
        args: object,
    ) -> Array:
        del args
        compliance = jnp.vdot(jnp.asarray(case.load, dtype=state.dtype), state)
        mass_cost = 0.08 * jnp.mean(material)
        return compliance + mass_cost

    policy = HiddenPhiNucleationPolicy(
        heaviside_bandwidth=0.05,
        void_floor=1.0e-5,
        nucleation_threshold=0.5,
        allow_interior_nucleation=True,
        reinitialize_interval=10,
    )
    design, _, residual = _make_grid_design(
        "coupled_shape_topology",
        nx=nx,
        ny=ny,
        radius=0.18,
        volume_fraction=0.72,
        nucleation_policy=policy,
        load_objective=compliance_plus_mass,
        load_vector=load_vec,
    )

    # Start from a completely solid domain where boundary shape sensitivity is ~0.
    initial_sdf = jnp.full((n,), -0.35, dtype=jnp.float64)
    initial_phi = jnp.ones((n,), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    initial_sens = design.split_sensitivities(
        initial_sdf, initial_phi, initial_state, linear_policy=_strict_adjoint_policy()
    )
    assert float(jnp.max(jnp.abs(initial_sens.sdf_gradient))) < 1.0e-3
    assert float(jnp.max(jnp.abs(initial_sens.phi_gradient))) > 1.0e-2

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        initial_phi_interior=initial_phi,
        steps=10,
        step_size=0.06,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    assert bool(result.state_acceptance.accepted)
    assert bool(result.adjoint_evidence.accepted)
    assert float(result.objective) < float(initial_sens.objective)
    assert float(result.volume_ratio) < float(initial_sens.volume_ratio) - 0.1
    assert any(float(step.void_nucleated_fraction) > 0.0 for step in result.step_history)

    final_sdf_host = np.asarray(result.final_full_sdf, dtype=np.float64)
    # Interior low-strain-energy cavity nucleates (sdf > 0) while loaded chords stay solid.
    assert np.any(final_sdf_host > 0.0)
    assert float(np.mean(final_sdf_host[interior_center])) > float(
        np.mean(final_sdf_host[top_bottom_load])
    )
    assert np.all(final_sdf_host[top_bottom_load] < 0.0)

    # Pure compliance check: compare pure compliance at nucleated topology vs eroding chords.
    pure_design, _, pure_residual = _make_grid_design(
        "hidden_phi_topology",
        nx=nx,
        ny=ny,
        radius=0.18,
        volume_fraction=0.72,
        nucleation_policy=policy,
        load_vector=load_vec,
    )
    pure_result = solve_implicit_shape_topology(
        pure_design,
        initial_sdf,
        initial_state,
        initial_phi_interior=initial_phi,
        steps=8,
        step_size=0.06,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(pure_result.accepted)
    assert any(
        float(step.void_nucleated_fraction) > 0.0 for step in pure_result.step_history
    )
    # Eroding loaded chord nodes instead of the nucleated low-energy nodes gives worse compliance.
    rho_opt = pure_result.physical_density
    void_count = int(np.count_nonzero(np.asarray(pure_result.final_full_sdf) > 0.0))
    assert void_count > 0
    bad_rho = jnp.ones((n,), dtype=jnp.float64)
    loaded_indices = np.flatnonzero(top_bottom_load | (coords[:, 0] <= 1.0e-12))[
        :void_count
    ]
    bad_rho = bad_rho.at[loaded_indices].set(policy.void_floor)
    assert float(_direct_density_objective(pure_design, pure_residual, rho_opt)) < float(
        _direct_density_objective(pure_design, pure_residual, bad_rho)
    )


def test_surface_distance_trust_policy_atomic_rollback_and_step_halving() -> None:
    trust_policy = SurfaceDistanceTrustPolicy(
        max_percentile_distance=0.04,
        percentile=0.99,
        max_hausdorff_distance=0.06,
        certify_hausdorff_bounds=True,
    )
    design, coords, _ = _make_grid_design(
        "boundary_shape",
        nx=4,
        ny=4,
        volume_fraction=0.5,
        trust_policy=trust_policy,
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.08,
            subresolution_rollback=True,
        ),
    )
    n = coords.shape[0]
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    initial_host = np.asarray(initial_sdf, dtype=np.float64)

    def surface_extractor(full_sdf: Array, _: Array) -> TriangleMesh:
        # Map maximum SDF change to rigid surface displacement so Hausdorff drift equals
        # the L-inf SDF step size (pure function of full_sdf).
        full_host = np.asarray(full_sdf, dtype=np.float64)
        shift = float(np.max(np.abs(full_host - initial_host)))
        return _outward_box_mesh((shift, 0.0, 0.0), (1.0 + shift, 1.0, 1.0))

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=6,
        step_size=0.2,
        surface_extractor=surface_extractor,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    assert not bool(result.step_history[0].trust_accepted)
    assert bool(result.step_history[0].rollback_applied)
    # Atomic rollback preserves objective while halving step size until trust passes.
    np.testing.assert_allclose(
        result.step_history[0].objective,
        result.step_history[1].objective,
        rtol=0.0,
        atol=1.0e-15,
    )
    # After step halving, subsequent steps pass the surface-distance trust gate.
    assert any(
        bool(step.trust_accepted) and not bool(step.rollback_applied)
        for step in result.step_history
    )
    assert not np.allclose(result.final_sdf, initial_sdf)


def test_subresolution_and_rigid_mode_auditor_atomic_rollback() -> None:
    design, coords, _ = _make_grid_design(
        "boundary_shape",
        nx=4,
        ny=4,
        volume_fraction=0.5,
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.08,
            subresolution_rollback=True,
        ),
    )
    n = coords.shape[0]
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    # 1. Sub-resolution thin-wall audit via real audit_unfitted_resolution.
    def thin_wall_auditor(
        full_sdf: Array,
        _: Array,
        mesh: TriangleMesh | None,
    ) -> Any:
        del full_sdf, mesh
        # Thin wall of thickness 0.05 fails wall_thickness_factor=4.0 with mesh_spacing=0.1.
        thin_box = _outward_box_mesh((0.0, 0.0, 0.0), (0.05, 1.0, 1.0))
        return audit_unfitted_resolution(
            TriangleBVH(thin_box),
            mesh_spacing=0.1,
            ray_samples=32,
            seed=0,
        )

    res_thin = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=3,
        step_size=0.05,
        resolution_auditor=thin_wall_auditor,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(res_thin.accepted)
    assert all(not bool(step.resolution_accepted) for step in res_thin.step_history)
    assert all(bool(step.rollback_applied) for step in res_thin.step_history)
    # Atomic rollback preserves exact initial certified SDF.
    np.testing.assert_array_equal(res_thin.final_sdf, initial_sdf)

    # 2. Rigid-body mode audit via real certify_support_rigid_modes (collinear 3D points).
    def unconstrained_rigid_auditor(
        full_sdf: Array,
        _: Array,
        mesh: TriangleMesh | None,
    ) -> Any:
        del full_sdf, mesh
        collinear_pts = jnp.asarray(
            ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0)), dtype=jnp.float64
        )
        wts = jnp.ones((3,), dtype=jnp.float64)
        return certify_support_rigid_modes(collinear_pts, wts, dimension=3)

    res_rigid = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=2,
        step_size=0.05,
        resolution_auditor=unconstrained_rigid_auditor,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(res_rigid.accepted)
    assert all(not bool(step.resolution_accepted) for step in res_rigid.step_history)
    assert all(bool(step.rollback_applied) for step in res_rigid.step_history)
    np.testing.assert_array_equal(res_rigid.final_sdf, initial_sdf)


def test_reinitialization_forest_transition_and_dynamic_pytree_leaves() -> None:
    nx, ny = 4, 4
    design, coords, _ = _make_grid_design(
        "coupled_shape_topology",
        nx=nx,
        ny=ny,
        volume_fraction=0.6,
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.08,
            reinitialize_interval=2,
        ),
    )
    # Verify array-bearing state_residual remains a dynamic PyTree leaf (never static=True).
    dynamic_part, static_part = eqx.partition(design, eqx.is_array)
    assert eqx.is_array(dynamic_part.state_residual.element_stiffness)
    assert static_part.state_residual.element_stiffness is None

    n = coords.shape[0]
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    def pde_reinitializer(full_sdf: Array, _: Array) -> tuple[Array, Any]:
        reinit_grid, evidence = reinitialize_sdf_pde(
            full_sdf.reshape((nx, ny)),
            1.0 / (nx - 1),
            policy=RussoSmerekaPolicy(steps=8, eikonal_tolerance=0.5),
        )
        return reinit_grid.reshape((-1,)), evidence

    # Build a real ForestFieldTransition between two consecutive epochs of a 2D forest.
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
            phx.discretization.UniformCellAxisSpec(4, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    forest_plan = phx.discretization.ForestPlan(
        grid,
        maximum_level=1,
        balance=phx.discretization.AMRBalanceStencil("face"),
        maximum_leaf_capacity=64,
    )
    compiler = phx.discretization.ForestTopologyCompiler(forest_plan)
    epoch0 = compiler.initialize(0).topology
    marks = np.zeros((epoch0.signature.leaf_capacity,), dtype=np.int8)
    marks[0] = 1
    epoch1 = compiler.adapt(epoch0, marks).topology
    transition = ForestFieldTransition(epoch0, epoch1)

    transition_calls = 0

    def warm_transition(
        prev_state: PyTree[Array],
        prev_sdf: Array,
        cand_sdf: Array,
    ) -> PyTree[Array]:
        nonlocal transition_calls
        del prev_sdf, cand_sdf
        transition_calls += 1
        # Exercise ForestFieldTransition.routes.apply on a padded leaf buffer.
        padded = jnp.zeros((epoch0.signature.leaf_capacity,), dtype=jnp.float64)
        padded = padded.at[:n].set(prev_state[0])
        transferred = transition.routes.apply(padded)
        assert bool(transferred.successful)
        return (transferred.values[:n],)

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=4,
        step_size=0.04,
        reinitializer=pde_reinitializer,
        state_transition=warm_transition,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    assert transition_calls == 4
    reinit_flags = [bool(step.reinitialized) for step in result.step_history]
    assert reinit_flags == [False, True, False, True]


def test_reduced_gcmma_fail_closed_certification_and_pullback_natural_gradient() -> None:
    design, coords, _ = _make_grid_design(
        "boundary_shape",
        nx=4,
        ny=4,
        volume_fraction=0.75,
        nucleation_policy=HiddenPhiNucleationPolicy(heaviside_bandwidth=0.12),
    )
    n = coords.shape[0]
    state_problem = design.as_state_design_problem(
        sdf_bounds=Bounds(-0.4, 0.4),
        phi_bounds=Bounds(0.0, 1.0),
    )
    # Start feasible (volume_ratio <= 0.75) inside design bounds.
    initial_sdf = jnp.full((n,), 0.02, dtype=jnp.float64)
    initial_phi = jnp.full((n,), 0.5, dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)
    assert float(design.volume_ratio(initial_sdf, initial_phi)) <= 0.75

    initial_solved = state_problem.solve_state((initial_sdf, initial_phi), initial_state)
    initial_obj, _ = state_problem.value(initial_solved.state, (initial_sdf, initial_phi))

    mma_method = ReducedMMA(
        policy=MMAPolicy(
            globalization="gcmma",
            move_limit=0.15,
            max_inner_steps=6,
        ),
        linear_policy=_strict_adjoint_policy(),
    )
    mma_result = solve_state_design(
        state_problem,
        initial_state,
        (initial_sdf, initial_phi),
        method=mma_method,
        termination=OptimizationTermination(maximum_steps=12),
    )
    assert bool(mma_result.state_acceptance.accepted)
    assert mma_result.adjoint_acceptance is not None
    assert bool(mma_result.adjoint_acceptance.accepted)
    final_sdf, final_phi = mma_result.design
    assert float(mma_result.objective) < float(initial_obj)
    assert (
        float(design.volume_ratio(final_sdf, final_phi))
        <= design.volume_fraction + 1.0e-5
    )
    # Phi remained untouched in boundary_shape mode.
    np.testing.assert_allclose(final_phi, initial_phi, atol=1.0e-12)

    cert_ok = certify_state_adjoint(
        state_problem,
        mma_result.state,
        mma_result.design,
        mma_result.adjoint,
        reference_state=initial_state,
    )
    assert bool(cert_ok.accepted)
    assert bool(cert_ok.state.accepted)
    assert bool(cert_ok.adjoint.accepted)

    # Fail-closed certification rejects a corrupted adjoint even with an exact primal state.
    cert_bad = certify_state_adjoint(
        state_problem,
        mma_result.state,
        mma_result.design,
        (jnp.zeros((n,), dtype=jnp.float64),),
        reference_state=initial_state,
    )
    assert bool(cert_bad.state.accepted)
    assert not bool(cert_bad.adjoint.accepted)
    assert not bool(cert_bad.accepted)

    # Fail-closed rejection when the primal solver does not solve the residual.
    bad_solver = FiniteElementStateSolver(
        lambda problem, d, init, args: MechanicsStateCandidate(init),
        solver_id="bad-unconverged-fe",
    )
    coords_b, tris_b, elem_k_b = _triangulated_grid(3, 3)
    res_b, _ = _coupled_residual_and_solver(
        coords_b, tris_b, elem_k_b, dirichlet_mask=coords_b[:, 0] <= 1.0e-12
    )
    bad_design = ImplicitShapeTopologyDesign(
        res_b,
        (LoadCase(jnp.ones((9,), dtype=jnp.float64), case_id="load"),),
        _conic_filter(coords_b, radius=0.2),
        MaterialInterpolation(5.0, minimum=1.0e-2, penalty=2.0),
        0.6,
        bad_solver,
        coords_b,
        acceptance_policy=_strict_acceptance(),
        mode="boundary_shape",
    )
    bad_result = solve_implicit_shape_topology(
        bad_design,
        jnp.zeros((9,), dtype=jnp.float64),
        (jnp.zeros((9,), dtype=jnp.float64),),
        steps=1,
        step_size=0.05,
        linear_policy=_strict_adjoint_policy(),
    )
    assert not bool(bad_result.accepted)
    assert not bool(bad_result.state_acceptance.accepted)
    assert not bool(bad_result.adjoint_evidence.accepted)

    # Pullback natural gradient composes directly with split sensitivities.
    sens = design.split_sensitivities(
        initial_sdf, initial_phi, initial_state, linear_policy=_strict_adjoint_policy()
    )
    basis = jnp.stack(
        (jnp.ones((n,), dtype=jnp.float64), jnp.asarray(coords[:, 0], dtype=jnp.float64)),
        axis=-1,
    )
    latent = jnp.asarray((0.02, 0.0), dtype=jnp.float64)
    ng_result = pullback_natural_gradient(
        lambda z: basis @ z,
        latent,
        sens.sdf_gradient,
    )
    assert bool(ng_result.accepted)
    assert float(jnp.vdot(ng_result.step, ng_result.raw_gradient)) > 0.0


def test_policy_and_design_validation_contracts() -> None:
    with pytest.raises(ValueError, match="heaviside_bandwidth"):
        HiddenPhiNucleationPolicy(heaviside_bandwidth=0.0)
    with pytest.raises(ValueError, match="void_floor"):
        HiddenPhiNucleationPolicy(void_floor=1.0)
    with pytest.raises(ValueError, match="nucleation_threshold"):
        HiddenPhiNucleationPolicy(nucleation_threshold=0.0)
    with pytest.raises(TypeError, match="reinitialize_interval"):
        HiddenPhiNucleationPolicy(reinitialize_interval=True)
    with pytest.raises(ValueError, match="reinitialize_interval"):
        HiddenPhiNucleationPolicy(reinitialize_interval=0)

    coords, tris, elem_k = _triangulated_grid(3, 3)
    residual, solver = _coupled_residual_and_solver(
        coords, tris, elem_k, dirichlet_mask=coords[:, 0] <= 1.0e-12
    )
    cases = (LoadCase(jnp.ones((9,), dtype=jnp.float64), case_id="c0"),)
    filt = _conic_filter(coords, radius=0.2)
    interp = MaterialInterpolation(5.0, minimum=1.0e-2, penalty=2.0)

    with pytest.raises(ValueError, match="mode"):
        ImplicitShapeTopologyDesign(
            residual,
            cases,
            filt,
            interp,
            0.5,
            solver,
            coords,
            mode="invalid_mode",  # ty: ignore[invalid-argument-type]
        )

    seg = SegmentBVH(
        np.asarray(((0.0, 0.0), (0.0, 1.0)), dtype=np.float64),
        np.asarray(((0, 1),), dtype=np.int32),
    )
    blend = ImplicitBoundaryPatchBlend(seg, 0.1, 0.2)
    with pytest.raises(ValueError, match="reference_sdf"):
        ImplicitShapeTopologyDesign(
            residual,
            cases,
            filt,
            interp,
            0.5,
            solver,
            coords,
            bc_patch_blend=blend,
        )

    trust_design = ImplicitShapeTopologyDesign(
        residual,
        cases,
        filt,
        interp,
        0.5,
        solver,
        coords,
        trust_policy=SurfaceDistanceTrustPolicy(0.1),
    )
    with pytest.raises(ValueError, match="surface_extractor"):
        solve_implicit_shape_topology(
            trust_design,
            jnp.zeros((9,), dtype=jnp.float64),
            (jnp.zeros((9,), dtype=jnp.float64),),
            steps=1,
        )


def test_trust_gate_always_rolls_back_when_subresolution_rollback_disabled() -> None:
    trust_policy = SurfaceDistanceTrustPolicy(
        max_percentile_distance=0.04,
        percentile=0.99,
        max_hausdorff_distance=0.06,
        certify_hausdorff_bounds=True,
    )
    design, coords, _ = _make_grid_design(
        "boundary_shape",
        nx=4,
        ny=4,
        volume_fraction=0.5,
        trust_policy=trust_policy,
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.08,
            subresolution_rollback=False,
        ),
    )
    n = coords.shape[0]
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)
    initial_host = np.asarray(initial_sdf, dtype=np.float64)

    def surface_extractor(full_sdf: Array, _: Array) -> TriangleMesh:
        full_host = np.asarray(full_sdf, dtype=np.float64)
        shift = float(np.max(np.abs(full_host - initial_host)))
        return _outward_box_mesh((shift, 0.0, 0.0), (1.0 + shift, 1.0, 1.0))

    # Even with subresolution_rollback=False, a trust violation MUST roll back and halve step.
    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=5,
        step_size=0.2,
        surface_extractor=surface_extractor,
        resolution_auditor=lambda full_sdf, pts, mesh: False,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    assert not bool(result.step_history[0].trust_accepted)
    assert bool(result.step_history[0].rollback_applied)
    # Once step halving satisfies trust, resolution_ok=False does NOT roll back when disabled.
    assert any(
        bool(step.trust_accepted)
        and (not bool(step.resolution_accepted))
        and (not bool(step.rollback_applied))
        for step in result.step_history
    )


def test_hidden_phi_policy_bounds_as_state_design_and_complex_bool_refusal() -> None:
    with pytest.raises(ValueError, match="void_floor"):
        HiddenPhiNucleationPolicy(void_floor=0.5)
    with pytest.raises(ValueError, match="void_floor"):
        HiddenPhiNucleationPolicy(void_floor=0.6)
    with pytest.raises(ValueError, match="nucleation_threshold"):
        HiddenPhiNucleationPolicy(void_floor=0.1, nucleation_threshold=0.6)
    with pytest.raises(ValueError, match="nucleation_threshold"):
        HiddenPhiNucleationPolicy(void_floor=0.2, nucleation_threshold=0.2)
    with pytest.raises(ValueError, match="nucleation_threshold"):
        HiddenPhiNucleationPolicy(void_floor=0.3, nucleation_threshold=0.2)

    for mode in ("hidden_phi_topology", "coupled_shape_topology"):
        design, coords, _ = _make_grid_design(mode, nx=3, ny=3)
        with pytest.raises(ValueError, match="boundary_shape"):
            design.as_state_design_problem()

    design, coords, _ = _make_grid_design("coupled_shape_topology", nx=3, ny=3)
    n = coords.shape[0]
    sdf = jnp.zeros((n,), dtype=jnp.float64)
    state = (jnp.zeros((n,), dtype=jnp.float64),)
    for bad_phi in (
        jnp.ones((n,), dtype=jnp.bool_),
        jnp.ones((n,), dtype=jnp.complex128) + 1j,
    ):
        with pytest.raises(TypeError, match="real numeric"):
            design.effective_density(sdf, bad_phi)
        with pytest.raises(TypeError, match="real numeric"):
            design.split_sensitivities(sdf, bad_phi, state)


def test_partial_design_mask_freezes_fixed_sdf_dofs() -> None:
    nx, ny = 4, 4
    coords, tris, elem_k = _triangulated_grid(nx, ny)
    n = coords.shape[0]
    dirichlet = coords[:, 0] <= 1.0e-12
    right_edge = coords[:, 0] >= 1.0 - 1.0e-12
    residual, solver = _coupled_residual_and_solver(
        coords, tris, elem_k, dirichlet_mask=dirichlet
    )
    cases = (
        LoadCase(
            jnp.asarray(np.where(right_edge, 1.0, 0.0), dtype=jnp.float64),
            weight=1.0,
            case_id="traction",
        ),
    )
    # Freeze the left column nodes in design_mask.
    design_mask = ~dirichlet
    fixed_density = np.where(dirichlet, 1.0, 0.0).astype(np.float64)
    filt = _conic_filter(
        coords, radius=0.3, design_mask=design_mask, fixed_density=fixed_density
    )
    design = ImplicitShapeTopologyDesign(
        residual,
        cases,
        filt,
        MaterialInterpolation(10.0, minimum=1.0e-3, penalty=3.0),
        0.6,
        solver,
        coords,
        acceptance_policy=_strict_acceptance(),
        nucleation_policy=HiddenPhiNucleationPolicy(
            heaviside_bandwidth=0.08, reinitialize_interval=2
        ),
        mode="coupled_shape_topology",
        problem_id="partial-mask-sdf",
    )
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.35), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    def shifted_reinitializer(full_sdf: Array, _: Array) -> Array:
        return full_sdf + 0.05

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=4,
        step_size=0.05,
        reinitializer=shifted_reinitializer,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    np.testing.assert_array_equal(
        np.asarray(result.final_sdf)[~design_mask],
        np.asarray(initial_sdf)[~design_mask],
    )
    assert not np.allclose(
        np.asarray(result.final_sdf)[design_mask],
        np.asarray(initial_sdf)[design_mask],
    )

    # Also verify with a ConstraintMap: fixed full-space nodes remain unchanged.
    slaves = {5: (1, 4), 10: (11, 14)}
    masters = [idx for idx in range(n) if idx not in slaves]
    master_index = {node: pos for pos, node in enumerate(masters)}
    m = len(masters)
    sources: list[int] = []
    targets: list[int] = []
    weights: list[float] = []
    for node in range(n):
        if node in master_index:
            sources.append(master_index[node])
            targets.append(node)
            weights.append(1.0)
        else:
            left_m, right_m = slaves[node]
            sources.extend((master_index[left_m], master_index[right_m]))
            targets.extend((node, node))
            weights.extend((0.5, 0.5))
    full_space = ArraySpace((n,), dtype=np.float64)
    reduced_space = ArraySpace((m,), dtype=np.float64)
    prolongation = SparseCoordinateOperator(
        EdgeRelation(
            np.asarray(sources, dtype=np.int32),
            np.asarray(targets, dtype=np.int32),
            source_size=m,
            target_size=n,
        ),
        jnp.asarray(weights, dtype=jnp.float64),
        source=reduced_space,
        target=full_space,
    )
    constrained_design = ImplicitShapeTopologyDesign(
        residual,
        cases,
        filt,
        MaterialInterpolation(10.0, minimum=1.0e-3, penalty=3.0),
        0.6,
        solver,
        coords,
        acceptance_policy=_strict_acceptance(),
        constraint_map=ConstraintMap(full_space, reduced_space, prolongation),
        nucleation_policy=HiddenPhiNucleationPolicy(heaviside_bandwidth=0.08),
        mode="boundary_shape",
        problem_id="partial-mask-constrained-sdf",
    )
    init_master = jnp.asarray(
        [0.1 * (coords[node, 0] - 0.35) for node in masters], dtype=jnp.float64
    )
    init_full = constrained_design.realize_full_sdf(init_master)
    constrained_result = solve_implicit_shape_topology(
        constrained_design,
        init_master,
        initial_state,
        steps=3,
        step_size=0.05,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(constrained_result.accepted)
    np.testing.assert_allclose(
        np.asarray(constrained_result.final_full_sdf)[~design_mask],
        np.asarray(init_full)[~design_mask],
        rtol=0.0,
        atol=1.0e-15,
    )


def test_forest_field_transition_one_shot_and_capacity_validation() -> None:
    # Build a real ForestFieldTransition with capacity 16 (9 -> 12 active leaves)
    # so padded leaf buffers match a 4x4 (16-DOF) mechanics state.
    grid = phx.discretization.TensorGridPlan(
        (
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
            phx.discretization.UniformCellAxisSpec(3, periodic=False),
        ),
        axis_names=("x", "y"),
    ).prepare(jnp.asarray(((0.0, 0.0), (1.0, 1.0)), dtype=jnp.float64))
    forest_plan = phx.discretization.ForestPlan(
        grid,
        maximum_level=1,
        balance=phx.discretization.AMRBalanceStencil("face"),
        maximum_leaf_capacity=16,
    )
    compiler = phx.discretization.ForestTopologyCompiler(forest_plan)
    epoch0 = compiler.initialize(0).topology
    marks = np.zeros((epoch0.signature.leaf_capacity,), dtype=np.int8)
    marks[0] = 1
    epoch1 = compiler.adapt(epoch0, marks).topology
    transition = ForestFieldTransition(epoch0, epoch1)
    assert transition.routes.relation.source_size == 16

    # Mismatched state capacity (9 vs 16) is refused upfront with ValueError.
    small_design, _, _ = _make_grid_design("boundary_shape", nx=3, ny=3)
    with pytest.raises(ValueError, match="source capacity"):
        solve_implicit_shape_topology(
            small_design,
            jnp.zeros((9,), dtype=jnp.float64),
            (jnp.zeros((9,), dtype=jnp.float64),),
            steps=2,
            state_transition=transition,
        )

    # Matching capacity (16): transition applies ONCE on the first step, never P(P(...)).
    coords, tris, elem_k = _triangulated_grid(4, 4)
    n = coords.shape[0]
    dirichlet = coords[:, 0] <= 1.0e-12
    residual, base_solver = _coupled_residual_and_solver(
        coords, tris, elem_k, dirichlet_mask=dirichlet
    )
    received_initial_states: list[np.ndarray] = []

    def recording_solve(
        problem: Any,
        design_val: Any,
        init_state: Any,
        args: Any,
    ) -> MechanicsStateCandidate:
        received_initial_states.append(np.asarray(init_state[0], dtype=np.float64))
        solved = base_solver.solve(problem, design_val, init_state, args=args)
        return MechanicsStateCandidate(solved.state, diagnostics=solved.diagnostics)

    design = ImplicitShapeTopologyDesign(
        residual,
        (
            LoadCase(
                jnp.asarray(
                    np.where(coords[:, 0] >= 1.0 - 1.0e-12, 1.0, 0.0), dtype=jnp.float64
                ),
                case_id="right-load",
            ),
        ),
        _conic_filter(coords, radius=0.3),
        MaterialInterpolation(10.0, minimum=1.0e-3, penalty=3.0),
        0.65,
        FiniteElementStateSolver(recording_solve, solver_id="recording-fe"),
        coords,
        acceptance_policy=_strict_acceptance(),
        nucleation_policy=HiddenPhiNucleationPolicy(heaviside_bandwidth=0.08),
        mode="boundary_shape",
        problem_id="one-shot-forest-transition",
    )
    initial_sdf = jnp.asarray(0.1 * (coords[:, 0] - 0.5), dtype=jnp.float64)
    initial_state = (jnp.zeros((n,), dtype=jnp.float64),)

    result = solve_implicit_shape_topology(
        design,
        initial_sdf,
        initial_state,
        steps=3,
        step_size=0.04,
        state_transition=transition,
        linear_policy=_strict_adjoint_policy(),
    )
    assert bool(result.accepted)
    # Step 0 warm start (received_initial_states[1]) came from ForestFieldTransition
    # (which zeros inactive padded slots 12..15 of epoch1).
    # Steps 1 and 2 (received_initial_states[2], [3]) must NOT re-apply transition:
    # they keep nonzero solved displacements on nodes 12..15 (the loaded right edge!).
    np.testing.assert_array_equal(received_initial_states[1][12:], np.zeros((4,)))
    assert float(np.max(np.abs(received_initial_states[2][12:]))) > 1.0e-3
    assert float(np.max(np.abs(received_initial_states[3][12:]))) > 1.0e-3
