"""Native response checks for skew, partially periodic atomistic cells."""

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from phydrax.atomistic import (
    AbstractAtomisticPotential,
    atomistic_energy_derivatives,
    AtomisticBatch,
    AtomisticConditioning,
    AtomisticGraphExecutionPlan,
    AtomisticGraphLayout,
)
from phydrax.discretization import ParticleImageCapacity


def assert_partial_periodic_response(
    model: AbstractAtomisticPotential,
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray,
    periodic_axes: np.ndarray,
    *,
    conditioning: AtomisticConditioning | None = None,
) -> None:
    """Check the force/stress sign and rotation on a native scalar potential."""
    # A proper rotation mixing all three Cartesian components, not a relabeling
    # of the lattice axes. Reflecting one lattice row is a separate operation.
    rotation = np.asarray([[1, 8, 4], [8, 1, -4], [-4, 4, -7]]) / 9.0
    reflected = cell.copy()
    reflected[np.flatnonzero(periodic_axes)[0]] *= -1
    xyz = np.stack((positions, positions, positions @ rotation.T))
    cells = np.stack((cell, reflected, cell @ rotation.T))
    batch = AtomisticBatch(
        np.broadcast_to(numbers, xyz.shape[:2]),
        xyz,
        np.ones(xyz.shape[:2]),
        model.scale,
        cells=cells,
        periodic_axes=np.broadcast_to(periodic_axes, xyz.shape[:1] + (3,)),
    )
    execution = AtomisticGraphExecutionPlan(
        32,
        maximum_dense_atoms=numbers.size,
        image_capacity=ParticleImageCapacity(
            maximum_particles_per_cell=8,
            maximum_edges=192,
            maximum_degree=32,
            maximum_images=125,
        ),
    )
    # Keep the image list unchanged during the finite differences, with
    # enough headroom in the graph certificate for each small perturbation.
    cutoff = model.configuration.cutoff
    payload = AtomisticGraphLayout.for_batch(
        batch, execution, cutoff=cutoff, skin=0.1
    ).prepare(batch)
    assert payload.cells is not None
    graph = payload.graph(cutoff=cutoff)
    np.testing.assert_array_equal(graph.valid, [True, True, True])
    active = graph.graph.edge_mask
    assert active is not None
    assert bool(
        jnp.any(
            active
            & (graph.topology.edge_cases == 0)
            & jnp.any(graph.topology.image_shifts != 0, axis=1)
        )
    )
    result = atomistic_energy_derivatives(
        model, payload, batch.positions, conditioning=conditioning, compute_stress=True
    )
    assert result.forces is not None and result.stress is not None
    np.testing.assert_array_equal(result.successful, [True, True, True])
    np.testing.assert_array_equal(result.stress_available, [True, True, True])
    energy = np.asarray(result.energy)
    forces = np.asarray(result.forces)
    stress = np.asarray(result.stress)
    np.testing.assert_allclose(stress, stress.swapaxes(-1, -2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(energy[1:], energy[0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(forces[1], forces[0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(stress[1], stress[0], rtol=0, atol=1e-9)
    np.testing.assert_allclose(forces[2], forces[0] @ rotation.T, rtol=0, atol=1e-8)
    np.testing.assert_allclose(
        stress[2], rotation @ stress[0] @ rotation.T, rtol=0, atol=1e-9
    )

    @jax.jit
    def energy_at(cartesian: Array, vectors: Array) -> Array:
        return atomistic_energy_derivatives(
            model,
            payload,
            cartesian,
            conditioning=conditioning,
            cell_vectors=vectors,
            compute_forces=False,
        ).energy

    step = 1e-5
    direction = np.asarray(
        [[0.23, -0.11, 0.07], [-0.19, 0.27, -0.13], [0.09, 0.05, 0.17]]
    )
    plus = np.asarray(energy_at(jnp.asarray(xyz + step * direction), payload.cells))
    minus = np.asarray(energy_at(jnp.asarray(xyz - step * direction), payload.cells))
    force_work = np.sum(forces * direction, axis=(1, 2))
    assert abs(force_work[0]) > 1e-7
    np.testing.assert_allclose(
        (plus - minus) / (2 * step), -force_work, rtol=2e-5, atol=2e-8
    )

    # Keep the actual fractional positions, including any unwrapped atom, and
    # move them with the lattice. The physical volume uses all three rows.
    strain = np.asarray([[0.21, 0.5, -0.11], [0.5, -0.10, 0.16], [-0.11, 0.16, 0.14]])
    fractional = np.linalg.solve(cells.swapaxes(-1, -2), xyz.swapaxes(-1, -2)).swapaxes(
        -1, -2
    )
    plus_cell = cells @ (np.eye(3) + step * strain)
    minus_cell = cells @ (np.eye(3) - step * strain)
    plus = np.asarray(
        energy_at(jnp.asarray(fractional @ plus_cell), jnp.asarray(plus_cell))
    )
    minus = np.asarray(
        energy_at(jnp.asarray(fractional @ minus_cell), jnp.asarray(minus_cell))
    )
    strain_work = np.abs(np.linalg.det(cells)) * np.sum(stress * strain, axis=(1, 2))
    assert abs(strain_work[0]) > 1e-7
    np.testing.assert_allclose(
        (plus - minus) / (2 * step), strain_work, rtol=2e-5, atol=2e-8
    )
