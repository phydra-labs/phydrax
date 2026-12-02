import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


def test_dmrg_refuses_environment_budget_for_reachable_bond_growth() -> None:
    site = jnp.asarray([1.0, 0.0], dtype=jnp.complex128)
    z = jnp.diag(jnp.asarray([1.0, -1.0], dtype=jnp.complex128))
    state = phx.tensor_network.product_mps(jnp.stack((site, site, site)))
    hamiltonian = phx.tensor_network.product_mpo(jnp.stack((z, z, z)))
    problem = phx.solver.FiniteDMRGProblem(state, hamiltonian)
    policy = phx.solver.FiniteDMRGPolicy(
        maximum_bond_dimension=2,
        maximum_sweeps=1,
        maximum_environment_elements=3,
    )

    with pytest.raises(MemoryError, match="DMRG environments"):
        phx.solver.plan_finite_dmrg(problem, policy)


def test_tomography_failed_line_search_keeps_density_and_accepted_evidence() -> None:
    physical_density = jnp.asarray([[0.7, 0.1], [0.1, 0.3]], dtype=jnp.complex128)
    problem = phx.solver.tetrahedral_qubit_tomography(physical_density, shots=2000)
    likelihood = phx.uq.tomography_log_likelihood(
        problem.povm, problem.data, problem.initial_density
    ).log_likelihood
    result = phx.solver.solve_quantum_tomography(
        problem,
        policy=phx.solver.QuantumTomographyPolicy(
            iterations=3, learning_rate=1000.0, maximum_backtracks=0
        ),
    )

    np.testing.assert_array_equal(result.density, problem.initial_density)
    np.testing.assert_array_equal(result.accepted_history, [False])
    np.testing.assert_array_equal(result.log_likelihood_history, [likelihood])
    np.testing.assert_allclose(
        result.minimum_eigenvalue_history,
        [jnp.min(jnp.linalg.eigvalsh(problem.initial_density))],
    )
    assert bool(result.valid)
