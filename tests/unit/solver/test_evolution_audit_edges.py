#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from jax import Array

import phydrax as phx


def test_dae_regularity_accepts_heterogeneous_concrete_enclosures() -> None:
    def enclosure(center: Array, args: None) -> tuple[Array, Array]:
        del args
        if float(center[0]) < 1.0:
            return jnp.asarray([[2.0]]), jnp.asarray(0.25)
        return jnp.diag(jnp.asarray([4.0, 1.0])), jnp.asarray(1.5)

    domain = phx.solver.DAERegularityDomain(
        jnp.asarray([[0.0], [1.0]]),
        jnp.asarray([[1.0], [2.0]]),
        domain_id="heterogeneous-enclosure-cells",
    )
    plan = phx.solver.DAERegularityCertificatePlan(
        domain, enclosure, operator_id="cell-specific-dense-operators"
    )
    certificate = phx.solver.certify_dae_regularity(plan)

    assert jnp.allclose(
        certificate.lower_singular_value_bounds, jnp.asarray([1.75, -0.5])
    )
    assert jnp.array_equal(certificate.uncovered_cells, jnp.asarray([1, -1]))
    assert not certificate.certified
    assert certificate.plan_id == plan.plan_id


@pytest.mark.strict_jax
def test_backsolve_keeps_both_advanced_delay_actions() -> None:
    tape = phx.solver.DelayPrimalTape(
        jnp.asarray([-0.5, -0.25, 0.0, 0.25, 0.5]),
        jnp.zeros((5, 1)),
        jnp.ones((5,), dtype=jnp.bool_),
        solve_start_time=0.0,
        problem_id="two-constant-delays",
    )
    policy = phx.solver.BacksolveDelayAdjoint(2, 1)

    def drift(time: Array, state: Array, delayed: Array, args: Array) -> Array:
        del time, state
        return args[0] * delayed[0] + args[1] * delayed[1]

    def backsolve(
        terminal: Array, coefficients: Array
    ) -> tuple[Array, Array, phx.solver.DelayBacksolveEvidence]:
        return phx.solver.backsolve_delay_adjoint(
            policy, tape, drift, (0.25, 0.5), terminal, args=coefficients
        )

    gradient, parameters, evidence = jax.jit(backsolve)(
        jnp.asarray([1.0]), jnp.asarray([0.5, 2.0])
    )

    # At t=.25 only the shorter lag contributes; at t=0 both are in range.
    intermediate = 1.0 + 0.25 * 0.5
    expected = intermediate + 0.25 * (0.5 * intermediate + 2.0)
    assert evidence.valid and evidence.backward_steps == 2
    assert jnp.allclose(gradient, jnp.asarray([expected]))
    assert jnp.array_equal(parameters, jnp.zeros((2,)))


def test_neural_jump_dispatches_the_concrete_channel_then_recomputes_rates() -> None:
    def project(channel: int, parameters: Array) -> tuple[Array, Array]:
        # The projection is a legitimate host callback; tuple dispatch requires int.
        return jnp.full_like(parameters, (1.0, -1.0)[channel]), jnp.asarray(0.0)

    problem = phx.solver.NeuralNoJumpTDVPProblem(
        jnp.asarray([0.25]),
        lambda parameters, vector: vector,
        jnp.zeros_like,
        lambda parameters: jnp.stack(
            (jnp.zeros_like(parameters[0]), jnp.where(parameters[0] > 0, 1000.0, 0.0))
        ),
        project,
    )
    result = phx.solver.solve_neural_no_jump_tdvp(
        problem, jax.random.key(17), step_size=0.1, steps=2, maximum_events=1
    )

    assert result.valid and not result.saturated
    assert jnp.array_equal(result.event_channels, jnp.asarray([1], dtype=jnp.int32))
    assert 0.0 < result.event_times[0] < 0.1
    assert jnp.array_equal(
        result.parameter_history[:, 0], jnp.asarray([0.25, -1.0, -1.0])
    )
    assert jnp.array_equal(result.rate_history, jnp.asarray([[0.0, 1000.0], [0.0, 0.0]]))


def test_mps_jump_keeps_the_committed_state_after_a_localized_crossing() -> None:
    initial = phx.tensor_network.product_mps(
        jnp.asarray([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.complex128)
    )
    hamiltonian = phx.tensor_network.NearestNeighborHamiltonian(
        (jnp.zeros((4, 4), dtype=jnp.complex128),), (2, 2), hamiltonian_id="zero"
    )
    lowering = jnp.asarray([[0.0, 10.0], [0.0, 0.0]], dtype=jnp.complex128)
    problem = phx.solver.MPSQuantumJumpProblem(
        hamiltonian, (phx.solver.LocalMPSJump(0, lowering, jump_id="loss"),), initial
    )
    result = phx.solver.solve_mps_quantum_jump(
        problem,
        jax.random.key(4),
        step_size=0.1,
        steps=2,
        maximum_bond_dimension=2,
        maximum_events=1,
    )

    assert result.valid and result.event_count == 1
    assert not result.event_capacity_saturated
    assert result.jump_channels[0] == 0
    assert 0.0 < result.jump_times[0] < 0.1
    assert jnp.abs(result.final_state.to_dense().reshape(-1)[0]) == pytest.approx(1.0)
