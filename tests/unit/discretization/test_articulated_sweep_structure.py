from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.extend import core

from phydrax._identity import execution_metadata_payload
from phydrax.applications.contact._pgs_mosaic import (
    _pgs_whitened_p,
    pgs_whitened_sweep,
)
from phydrax.backends._result_storage import _publish_p, _reserve_p
from phydrax.discretization.particle._articulated_kinematics import (
    _motion_general_p,
    _motion_p,
    _poses_general_p,
    _poses_p,
    _velocity_general_p,
    _velocity_p,
    _velocity_transpose_general_p,
    _velocity_transpose_p,
    articulated_body_velocity,
    articulated_body_velocity_transpose,
    articulated_motion,
    articulated_poses,
)
from phydrax.discretization.particle._articulated_sweeps import (
    _factor_blocks_p,
    _factor_p,
    _forces_p,
    _reduce_blocks_p,
    _solve_blocks_p,
    _solve_p,
    factor_articulated_inertia,
    factor_articulated_inertia_blocks,
    reduce_articulated_forces,
    reduce_articulated_forces_blocks,
    solve_articulated_factor,
    solve_articulated_factor_blocks,
)
from phydrax.discretization.particle._core import ParticleSetPlan
from phydrax.discretization.particle._reduced_articulation import (
    PreparedReducedArticulation,
    ReducedArticulationPlan,
)
from phydrax.discretization.particle._reduced_dynamics import reduced_forward_dynamics
from phydrax.discretization.particle._rigid_body import (
    RigidBodyKinematics,
    RigidBodySetPlan,
)
from phydrax.discretization.particle._rigid_joints import (
    BallJointSetPlan,
    D6JointSetPlan,
    HingeJointSetPlan,
    RigidJointGraphPlan,
)
from phydrax.sparse._structural_trace import trace_sparse_pattern
from tests._support.native_articulated import slider_model


pytestmark = pytest.mark.strict_jax


def _tree(chain: bool) -> tuple[Array, Array, Array, Array]:
    transforms = jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (2, 6, 6))
    subspaces = jnp.zeros((2, 6), dtype=jnp.float64).at[:, 0].set(1.0)
    parents = jnp.asarray([0, 1] if chain else [0, 0], dtype=jnp.int32)
    children = jnp.asarray([1, 2], dtype=jnp.int32)
    return transforms, subspaces, parents, children


def _response(values: Array, chain: bool) -> Array:
    transforms, subspaces, parents, children = _tree(chain)
    spatial = jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (3, 6, 6))
    articulated, projected, _, _, reciprocal = factor_articulated_inertia(
        spatial, transforms, subspaces, jnp.ones((2,), dtype=jnp.bool_), parents, children
    )
    acceleration = solve_articulated_factor(
        articulated,
        transforms,
        subspaces,
        projected,
        reciprocal,
        parents,
        children,
        values[:, None],
        None,
        None,
    )
    force = jnp.zeros((3, 6, 1), dtype=jnp.float64).at[1:, 0, 0].set(values)
    effort = reduce_articulated_forces(transforms, subspaces, parents, children, force)
    return jnp.concatenate((acceleration[:, 0], effort[:, 0]))


def test_sweep_execution_identity_binds_topology_not_dynamic_inputs() -> None:
    values = jnp.asarray([2.0, 3.0], dtype=jnp.float64)
    branch = lambda value: _response(value, False)
    chain = lambda value: _response(value, True)
    identity = execution_metadata_payload(jax.make_jaxpr(branch)(values))
    assert identity == execution_metadata_payload(jax.make_jaxpr(branch)(values * 2))
    assert identity != execution_metadata_payload(jax.make_jaxpr(chain)(values))
    np.testing.assert_allclose(jax.jit(branch)(values), [2.0, 3.0, 2.0, 3.0])
    np.testing.assert_allclose(jax.jit(chain)(values), [-1.0, 4.0, 5.0, 3.0])


@pytest.mark.parametrize(
    "owned",
    (
        _factor_p,
        _solve_p,
        _forces_p,
        _factor_blocks_p,
        _solve_blocks_p,
        _reduce_blocks_p,
        _poses_p,
        _poses_general_p,
        _velocity_p,
        _velocity_general_p,
        _velocity_transpose_p,
        _velocity_transpose_general_p,
        _motion_p,
        _motion_general_p,
        _pgs_whitened_p,
        _reserve_p,
        _publish_p,
    ),
    ids=(
        "factor",
        "solve",
        "forces",
        "factor-blocks",
        "solve-blocks",
        "reduce-blocks",
        "poses",
        "poses-general",
        "velocity",
        "velocity-general",
        "velocity-transpose",
        "velocity-transpose-general",
        "motion",
        "motion-general",
        "pgs-whitened",
        "result-reservation",
        "result-publication",
    ),
)
def test_foreign_execution_primitive_name_requires_owned_object(
    owned: core.Primitive,
) -> None:
    foreign = core.Primitive(owned.name)
    foreign.def_impl(lambda value: value)
    foreign.def_abstract_eval(lambda value: value)
    with pytest.raises(TypeError, match="Foreign compiler primitive"):
        execution_metadata_payload(
            jax.make_jaxpr(foreign.bind)(jnp.ones((2,), dtype=jnp.float64))
        )
    with pytest.raises(NotImplementedError):
        trace_sparse_pattern(
            lambda value, _args: foreign.bind(value),
            jnp.ones((2,), dtype=jnp.float64),
            None,
            source_size=2,
            target_size=2,
            derivative_kind="jacobian",
        )


@pytest.mark.parametrize("chain", (False, True), ids=("branches", "chain"))
def test_force_sweep_sparse_jacobian_covers_tree_ancestry(chain: bool) -> None:
    transforms, subspaces, parents, children = _tree(chain)

    def function(values: Array, args: None) -> Array:
        del args
        force = jnp.zeros((3, 6, 1), dtype=jnp.float64).at[1:, 0, 0].set(values)
        return reduce_articulated_forces(transforms, subspaces, parents, children, force)[
            :, 0
        ]

    values = jnp.asarray([2.0, 3.0], dtype=jnp.float64)
    pattern = trace_sparse_pattern(
        function, values, None, source_size=2, target_size=2, derivative_kind="jacobian"
    )
    actual = set(
        zip(
            np.asarray(pattern.rows).tolist(),
            np.asarray(pattern.cols).tolist(),
            strict=True,
        )
    )
    expected = {(0, 0), (1, 1)} | ({(0, 1)} if chain else set())
    # Loop-index alternatives may overapproximate support, never omit it.
    assert expected <= actual
    np.testing.assert_array_equal(
        jax.jacfwd(function)(values, None), [[1.0, 1.0 if chain else 0.0], [0.0, 1.0]]
    )


def test_factor_solve_hessian_preserves_independent_branches() -> None:
    transforms, subspaces, parents, children = _tree(False)

    def function(values: Array, args: None) -> Array:
        del args
        spatial = (
            jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (3, 6, 6))
            .at[1:, 0, 0]
            .set(values)
        )
        articulated, projected, _, _, reciprocal = factor_articulated_inertia(
            spatial,
            transforms,
            subspaces,
            jnp.ones((2,), dtype=jnp.bool_),
            parents,
            children,
        )
        acceleration = solve_articulated_factor(
            articulated,
            transforms,
            subspaces,
            projected,
            reciprocal,
            parents,
            children,
            jnp.ones((2, 1), dtype=jnp.float64),
            None,
            None,
        )
        return jnp.sum(acceleration)

    values = jnp.asarray([1.5, 2.0], dtype=jnp.float64)
    pattern = trace_sparse_pattern(
        function, values, None, source_size=2, target_size=2, derivative_kind="hessian"
    )
    actual = set(
        zip(
            np.asarray(pattern.rows).tolist(),
            np.asarray(pattern.cols).tolist(),
            strict=True,
        )
    )
    assert {(0, 0), (1, 1)} <= actual
    np.testing.assert_allclose(
        jax.hessian(function)(values, None),
        np.diag(2.0 / np.asarray(values) ** 3),
        rtol=1e-11,
        atol=1e-11,
    )


def _slider_query(mass: float) -> Callable[[Array, None], Array]:
    articulation = slider_model(mass=mass, floor=False).prepare().articulation
    body = articulation.dof_body_indices[0]

    def query(values: Array, args: None) -> Array:
        del args
        point, force = values[:1], values[1:]
        position = articulation.body_transforms(point)[body, 2, 3]
        result = reduced_forward_dynamics(
            articulation,
            point,
            jnp.zeros((1,), dtype=jnp.float64),
            force,
            jnp.zeros((3,), dtype=jnp.float64),
        )
        return jnp.stack((position, result.acceleration[0]))

    return query


def test_certified_kinematic_identity_preserves_dynamic_and_captured_roles() -> None:
    query = _slider_query(2.0)
    heavier = _slider_query(3.0)
    values = jnp.asarray([0.2, 4.0], dtype=jnp.float64)
    identity = execution_metadata_payload(jax.make_jaxpr(query)(values, None))
    assert identity == execution_metadata_payload(
        jax.make_jaxpr(query)(values + 0.1, None)
    )
    assert identity != execution_metadata_payload(jax.make_jaxpr(heavier)(values, None))
    np.testing.assert_allclose(jax.jit(query)(values, None), [0.3, 2.0], atol=1.0e-12)
    np.testing.assert_allclose(
        jax.jit(heavier)(values, None), [0.3, 4.0 / 3.0], atol=1.0e-12
    )


def test_certified_kinematic_sparse_support_covers_analytic_slider_actions() -> None:
    query = _slider_query(2.0)
    values = jnp.asarray([0.2, 4.0], dtype=jnp.float64)
    pattern = trace_sparse_pattern(
        query, values, None, source_size=2, target_size=2, derivative_kind="jacobian"
    )
    support = set(
        zip(
            np.asarray(pattern.rows).tolist(),
            np.asarray(pattern.cols).tolist(),
            strict=True,
        )
    )
    assert {(0, 0), (1, 1)} <= support
    np.testing.assert_allclose(
        jax.jacfwd(query)(values, None), [[1.0, 0.0], [0.0, 0.5]], atol=1.0e-12
    )


def _general_multidof_articulation() -> PreparedReducedArticulation:
    """Two-tree forest: FREE root -> BALL -> D6(euler-2) plus FIXED root -> HINGE."""

    body_ids = jnp.asarray([0, 1, 2, 3, 4], dtype=jnp.int64)
    particles = ParticleSetPlan(
        body_ids,
        jnp.asarray([3.0, 1.5, 1.0, 4.0, 1.2], dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    inertias = jnp.stack(
        tuple(
            jnp.diag(jnp.asarray([0.08, 0.1, 0.09], dtype=jnp.float64))
            * jnp.asarray(1.0 + 0.1 * i, dtype=jnp.float64)
            for i in range(5)
        )
    )
    bodies = RigidBodySetPlan(
        jnp.asarray([1, 2, 3, 4, 5], dtype=jnp.int32),
        inertias,
        fixed_mask=jnp.asarray([False, False, False, True, False], dtype=jnp.bool_),
    ).prepare(particles)
    ref_pos = jnp.asarray(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.0, 0.0],
            [0.8, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.3, 1.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    reference = RigidBodyKinematics(
        position=ref_pos,
        velocity=jnp.zeros((5, 3), dtype=jnp.float64),
        orientation=jnp.broadcast_to(
            jnp.asarray([1.0, 0.0, 0.0, 0.0], dtype=jnp.float64), (5, 4)
        ),
        angular_velocity=jnp.zeros((5, 3), dtype=jnp.float64),
    )
    graph = RigidJointGraphPlan(
        ball=BallJointSetPlan(
            jnp.asarray([10], dtype=jnp.int64),
            jnp.asarray([0], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([[0.2, 0.0, 0.0]], dtype=jnp.float64),
        ),
        d6=D6JointSetPlan(
            jnp.asarray([11], dtype=jnp.int64),
            jnp.asarray([1], dtype=jnp.int64),
            jnp.asarray([2], dtype=jnp.int64),
            jnp.asarray([[0.6, 0.05, 0.0]], dtype=jnp.float64),
            translation_mask=(True, False, False),
            rotation_mode="euler-2",
        ),
        hinge=HingeJointSetPlan(
            jnp.asarray([12], dtype=jnp.int64),
            jnp.asarray([3], dtype=jnp.int64),
            jnp.asarray([4], dtype=jnp.int64),
            jnp.asarray([[0.15, 1.0, 0.0]], dtype=jnp.float64),
            jnp.asarray([[0.0, 0.0, 1.0]], dtype=jnp.float64),
        ),
    ).prepare(bodies, reference)
    return ReducedArticulationPlan(
        0,
        jnp.asarray([10, 11, 12], dtype=jnp.int64),
        jnp.asarray([0, 1, 3], dtype=jnp.int64),
        jnp.asarray([1, 2, 4], dtype=jnp.int64),
        root_motion="free",
        root_body_ids=(0, 3),
        root_motions=("free", "fixed"),
    ).prepare(graph, reference)


def test_general_articulated_primitives_sparse_jacobian_covers_analytic_support() -> None:
    """Verify all 7 general articulated primitives propagate structural sparsity cleanly."""

    art = _general_multidof_articulation()
    topo = art._kinematic_topology()
    geometry = art._tree_geometry()
    q0 = art.zero_configuration()
    v0 = jnp.linspace(-0.2, 0.3, art.nv, dtype=jnp.float64)

    def kinematic_program(x: Array, args: None) -> Array:
        del args
        q = q0 + x[: art.nq]
        v = v0 + x[art.nq :]
        pos, ori = articulated_poses(topo, *geometry, q, frames=art.parent_frames)
        twists = articulated_body_velocity(
            topo,
            art.parent_axes,
            art.parent_anchors,
            pos,
            ori,
            v[None],
            frames=art.parent_frames,
            configuration=q,
            child_anchors=art.child_anchors,
        )
        pulled = articulated_body_velocity_transpose(
            topo,
            art.parent_axes,
            art.parent_anchors,
            pos,
            ori,
            twists,
            velocity_size=art.nv,
            velocity_dtype=jnp.float64,
            frames=art.parent_frames,
            configuration=q,
            child_anchors=art.child_anchors,
        )
        m_pos, _, m_twists, m_deriv = articulated_motion(
            topo, *geometry, q, v[None], v[None], frames=art.parent_frames
        )
        return jnp.concatenate(
            (
                pos.reshape((-1,)),
                m_pos.reshape((-1,)),
                twists.reshape((-1,)),
                pulled.reshape((-1,)),
                m_twists.reshape((-1,)),
                m_deriv.reshape((-1,)),
            )
        )

    x_in = jnp.zeros((art.nq + art.nv,), dtype=jnp.float64)
    kin_jaxpr = jax.make_jaxpr(kinematic_program)(x_in, None)
    kin_prims = {eqn.primitive.name for eqn in kin_jaxpr.jaxpr.eqns}
    assert {
        "phydrax_articulated_poses_general",
        "phydrax_articulated_body_velocity_general",
        "phydrax_articulated_body_velocity_transpose_general",
        "phydrax_articulated_motion_general",
    } <= kin_prims

    y_kin = kinematic_program(x_in, None)
    kin_pattern = trace_sparse_pattern(
        kinematic_program,
        x_in,
        None,
        source_size=x_in.size,
        target_size=y_kin.size,
        derivative_kind="jacobian",
    )
    kin_support = set(
        zip(
            np.asarray(kin_pattern.rows).tolist(),
            np.asarray(kin_pattern.cols).tolist(),
            strict=True,
        )
    )
    kin_jac = np.asarray(jax.jacfwd(kinematic_program)(x_in, None))
    kin_nz = set(zip(*np.nonzero(np.abs(kin_jac) > 1.0e-12), strict=True))
    assert kin_nz <= kin_support

    # Block ABA sweeps: factor_blocks, solve_blocks, and reduce_blocks on 2-root forest.
    spatial = jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (4, 6, 6))
    transforms = jnp.broadcast_to(jnp.eye(6, dtype=jnp.float64), (2, 6, 6))
    subspaces = jnp.zeros((2, 6, 3), dtype=jnp.float64)
    subspaces = subspaces.at[0, 0, 0].set(1.0).at[0, 1, 1].set(1.0).at[0, 2, 2].set(1.0)
    subspaces = subspaces.at[1, 3, 0].set(1.0)
    widths = jnp.asarray([3, 1], dtype=jnp.int32)
    parents = jnp.asarray([0, 2], dtype=jnp.int32)
    children = jnp.asarray([1, 3], dtype=jnp.int32)

    def block_sweep_program(loads: Array, args: None) -> Array:
        del args
        sp = spatial.at[1, 0, 0].add(loads[0] * 0.1).at[3, 3, 3].add(loads[1] * 0.1)
        art_i, proj, _, chol_l, _, _, root_l, _ = factor_articulated_inertia_blocks(
            sp,
            transforms,
            subspaces,
            widths,
            parents,
            children,
            free_root_indices=(0,),
        )
        edge_eff = (
            jnp.zeros((2, 3, 1), dtype=jnp.float64)
            .at[0, 0, 0]
            .set(loads[0])
            .at[1, 0, 0]
            .set(loads[1])
        )
        root_eff = jnp.zeros((1, 6, 1), dtype=jnp.float64).at[0, 0, 0].set(loads[2])
        edge_acc, root_acc = solve_articulated_factor_blocks(
            art_i,
            transforms,
            subspaces,
            widths,
            proj,
            chol_l,
            parents,
            children,
            edge_eff,
            free_root_indices=(0,),
            root_cholesky_L=root_l,
            free_root_effort=root_eff,
        )
        body_f = (
            jnp.zeros((4, 6, 1), dtype=jnp.float64)
            .at[1, 0, 0]
            .set(loads[0])
            .at[3, 3, 0]
            .set(loads[1])
        )
        red_edge, red_root = reduce_articulated_forces_blocks(
            transforms,
            subspaces,
            widths,
            parents,
            children,
            body_f,
            free_root_indices=(0,),
        )
        return jnp.concatenate(
            (
                edge_acc[:, 0, 0],
                root_acc[0, :1, 0],
                red_edge[:, 0, 0],
                red_root[0, :1, 0],
            )
        )

    loads_in = jnp.asarray([1.5, 2.5, -0.5], dtype=jnp.float64)
    blk_jaxpr = jax.make_jaxpr(block_sweep_program)(loads_in, None)
    blk_prims = {eqn.primitive.name for eqn in blk_jaxpr.jaxpr.eqns}
    assert {
        "phydrax_articulated_factor_blocks",
        "phydrax_articulated_solve_blocks",
        "phydrax_articulated_reduce_blocks",
    } <= blk_prims

    blk_out = block_sweep_program(loads_in, None)
    blk_pattern = trace_sparse_pattern(
        block_sweep_program,
        loads_in,
        None,
        source_size=loads_in.size,
        target_size=blk_out.size,
        derivative_kind="jacobian",
    )
    blk_support = set(
        zip(
            np.asarray(blk_pattern.rows).tolist(),
            np.asarray(blk_pattern.cols).tolist(),
            strict=True,
        )
    )
    blk_jac = np.asarray(jax.jacfwd(block_sweep_program)(loads_in, None))
    blk_nz = set(zip(*np.nonzero(np.abs(blk_jac) > 1.0e-12), strict=True))
    assert blk_nz <= blk_support


def test_pgs_whitened_sweep_sparse_jacobian_preserves_world_decoupling() -> None:
    """Verify _pgs_whitened_p propagates sound per-world dependency masks."""

    z_val = jnp.asarray(
        [[[1.0], [0.5], [-0.3]], [[0.8], [-0.2], [0.4]]], dtype=jnp.float64
    )
    z_dofs = jnp.asarray([[0], [1]], dtype=jnp.int32)
    z_mask = jnp.asarray([[True], [True]], dtype=jnp.bool_)
    diag = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (2, 3, 3))
    comp = jnp.full((2, 3), 0.05, dtype=jnp.float64)
    fric = jnp.asarray([0.6, 0.5], dtype=jnp.float64)
    adh = jnp.zeros((2,), dtype=jnp.float64)
    valid = jnp.asarray([True, True], dtype=jnp.bool_)
    init_p = jnp.zeros((2, 3), dtype=jnp.float64)

    def single_world(free_v: Array, args: None) -> Array:
        del args
        p_out, y_out = pgs_whitened_sweep(
            z_val,
            z_dofs,
            z_mask,
            diag,
            free_v.reshape((2, 3)),
            comp,
            fric,
            adh,
            valid,
            init_p,
            dof_count=2,
            iterations=4,
        )
        return jnp.concatenate((p_out.reshape((-1,)), y_out))

    fv0 = jnp.asarray([-1.0, 0.2, -0.1, -0.8, -0.3, 0.2], dtype=jnp.float64)
    pgs_jaxpr = jax.make_jaxpr(single_world)(fv0, None)
    assert any(
        eqn.primitive.name == "phydrax_pgs_whitened_sweep" for eqn in pgs_jaxpr.jaxpr.eqns
    )
    pat_single = trace_sparse_pattern(
        single_world, fv0, None, source_size=6, target_size=8, derivative_kind="jacobian"
    )
    sup_single = set(
        zip(
            np.asarray(pat_single.rows).tolist(),
            np.asarray(pat_single.cols).tolist(),
            strict=True,
        )
    )
    jac_single = np.asarray(jax.jacfwd(single_world)(fv0, None))
    nz_single = set(zip(*np.nonzero(np.abs(jac_single) > 1.0e-12), strict=True))
    assert nz_single <= sup_single

    # Batched 2-world sweep: worlds must remain structurally decoupled!
    def two_worlds(free_v_batch: Array, args: None) -> Array:
        del args

        def one_world(fv: Array) -> Array:
            p_out, y_out = pgs_whitened_sweep(
                z_val,
                z_dofs,
                z_mask,
                diag,
                fv,
                comp,
                fric,
                adh,
                valid,
                init_p,
                dof_count=2,
                iterations=4,
            )
            return jnp.concatenate((p_out.reshape((-1,)), y_out))

        return jax.vmap(one_world)(free_v_batch.reshape((2, 2, 3))).reshape((-1,))

    fv_pair = jnp.concatenate((fv0, fv0 * 0.7))
    pat_pair = trace_sparse_pattern(
        two_worlds,
        fv_pair,
        None,
        source_size=12,
        target_size=16,
        derivative_kind="jacobian",
    )
    sup_pair = set(
        zip(
            np.asarray(pat_pair.rows).tolist(),
            np.asarray(pat_pair.cols).tolist(),
            strict=True,
        )
    )
    jac_pair = np.asarray(jax.jacfwd(two_worlds)(fv_pair, None))
    nz_pair = set(zip(*np.nonzero(np.abs(jac_pair) > 1.0e-12), strict=True))
    assert nz_pair <= sup_pair
    # Zero cross-world dependency entries between world 0 (rows 0..7, cols 0..5) and world 1 (rows 8..15, cols 6..11).
    assert not any((r < 8 and c >= 6) or (r >= 8 and c < 6) for r, c in sup_pair)
