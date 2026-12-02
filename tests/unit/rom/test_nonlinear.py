from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


class _Residual(phx.rom.AbstractResidualProvider):
    state_space: phx.linalg.AbstractVectorSpace
    residual_space: phx.linalg.AbstractVectorSpace
    residual_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    def __init__(self, state_space: Any) -> None:
        self.state_space = state_space
        self.residual_space = phx.linalg.DualSpace(state_space)
        self.residual_id = "quadratic-residual"
        self.support_id = "fixed-support"
        self.geometry_id = "fixed-geometry"

    def residual(
        self, coordinate: Any, state: Any, state_rate: Any, inputs: Any, /
    ) -> Any:
        del coordinate, state_rate, inputs
        return jnp.asarray([state[0] ** 2, state[1] ** 2, state[0] + state[1]])


class _StageResidual(phx.rom.AbstractStageResidualProvider):
    state_space: phx.linalg.AbstractVectorSpace
    residual_space: phx.linalg.AbstractVectorSpace
    residual_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    def __init__(self, state_space: Any) -> None:
        self.state_space = state_space
        self.residual_space = phx.linalg.DualSpace(state_space)
        self.residual_id = "manufactured-stage-residual"
        self.support_id = "fixed-support"
        self.geometry_id = "fixed-geometry"

    def residual(
        self,
        source_coordinate: Any,
        target_coordinate: Any,
        source_state: Any,
        target_state: Any,
        inputs: Any,
        /,
    ) -> Any:
        del inputs
        step = target_coordinate - source_coordinate
        return target_state - source_state - step * jnp.asarray([1.0, 2.0, 0.0])


class _SampledNonlinear(phx.rom.AbstractSampledNonlinearProvider):
    provider_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.provider_id = "sampled-quadratic"
        self.support_id = "fixed-support"
        self.geometry_id = "fixed-geometry"

    def evaluate_selected(self, state: Any, node_indices: Any, inputs: Any, /) -> Any:
        del inputs
        values = jnp.asarray([state[0] ** 2, state[1] ** 2, 0.0])
        return values[node_indices]


class _SampledStage(phx.rom.AbstractSampledStageResidualProvider):
    provider_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)

    def __init__(self) -> None:
        self.provider_id = "sampled-stage"
        self.support_id = "fixed-support"
        self.geometry_id = "fixed-geometry"

    def evaluate_selected(
        self,
        source_coordinate: Any,
        target_coordinate: Any,
        source_state: Any,
        target_state: Any,
        node_indices: Any,
        inputs: Any,
        /,
    ) -> Any:
        del inputs
        step = target_coordinate - source_coordinate
        residual = target_state - source_state - step * jnp.asarray([1.0, 2.0, 0.0])
        return residual[node_indices]


class _Elements(phx.rom.AbstractElementResidualProvider):
    provider_id: str = eqx.field(static=True)
    reduction_id: str = eqx.field(static=True)
    support_id: str = eqx.field(static=True)
    geometry_id: str = eqx.field(static=True)
    contributions: jnp.ndarray

    def __init__(self, reduction_id: Any, contributions: Any) -> None:
        self.provider_id = "manufactured-elements"
        self.reduction_id = reduction_id
        self.support_id = "fixed-support"
        self.geometry_id = "fixed-geometry"
        self.contributions = jnp.asarray(contributions)

    def evaluate_elements(self, state: Any, element_indices: Any, inputs: Any, /) -> Any:
        del state, inputs
        return self.contributions[element_indices]


def _reduction() -> Any:
    full = phx.linalg.ArraySpace((3,), dtype=jnp.float64, space_id="nonlinear-full")
    basis = phx.rom.ReducedBasisArtifact(
        phx.linalg.LinearSubspace(
            full,
            jnp.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float64),
            orthonormal=True,
            subspace_id="nonlinear-state-subspace",
        ),
        role="state",
        state_contract_id="three-component-state",
        support_id="fixed-support",
        measure_id="euclidean-measure",
        geometry_id="fixed-geometry",
        source_artifact_ids=("nonlinear-snapshots",),
    )
    return full, phx.rom.trial_test_reduction_from_bases(basis)


def _residual_basis(full: Any, role: Any, source: Any) -> Any:
    dual = phx.linalg.DualSpace(full)
    return phx.rom.ReducedBasisArtifact(
        phx.linalg.LinearSubspace(
            dual,
            jnp.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], dtype=jnp.float64),
            orthonormal=True,
            subspace_id=f"{role}-subspace",
        ),
        role=role,
        state_contract_id="three-component-residual",
        support_id="fixed-support",
        measure_id="euclidean-measure",
        geometry_id="fixed-geometry",
        source_artifact_ids=(source,),
    )


def test_full_galerkin_and_deim_agree_on_collateral_span() -> None:
    full, reduction = _reduction()
    state = jnp.asarray([2.0, 3.0, 0.0], dtype=jnp.float64)
    galerkin = phx.rom.FullResidualGalerkin(reduction, _Residual(full))
    expected = galerkin.residual(0.0, jnp.asarray([2.0, 3.0]))
    provider = _SampledNonlinear()
    deim = phx.rom.prepare_deim(
        reduction,
        _residual_basis(full, "nonlinear-term", "nonlinear-term-snapshots"),
        provider,
    )

    np.testing.assert_allclose(deim.evaluate(provider, state), expected)
    assert deim.node_indices.size == 2


def test_lspg_and_gnat_solve_same_time_discrete_residual() -> None:
    full, reduction = _reduction()
    stage = _StageResidual(full)
    lspg = phx.rom.ReducedLSPGProblem(reduction, stage)
    context = phx.rom.LSPGStepContext(
        jnp.asarray(0.0),
        jnp.asarray(0.5),
        jnp.asarray([0.0, 0.0]),
        None,
    )
    full_result = lspg.solve(jnp.asarray([0.1, 0.1]), context)

    sampled = _SampledStage()
    gnat = phx.rom.prepare_gnat(
        _residual_basis(full, "residual", "stage-residual-snapshots"),
        sampled,
    )
    reduced_result = phx.rom.GNATLSPGProblem(lspg, sampled, gnat).solve(
        jnp.asarray([0.1, 0.1]),
        context,
    )

    np.testing.assert_allclose(
        full_result.parameters,
        np.asarray([0.5, 1.0]),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        reduced_result.parameters,
        full_result.parameters,
        atol=1e-7,
    )


def test_ecsw_selects_nonnegative_element_quadrature_and_reproduces_target() -> None:
    _, reduction = _reduction()
    training_contributions = jnp.asarray(
        [
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[2.0, 0.0], [0.0, 2.0], [1.0, -1.0]],
        ],
        dtype=jnp.float64,
    )
    target = 2.0 * training_contributions[:, 1, :]
    online_contributions = jnp.asarray(
        [[3.0, 0.0], [0.0, 4.0], [1.0, 1.0]],
        dtype=jnp.float64,
    )
    provider = _Elements(reduction.reduction_id, online_contributions)
    artifact = phx.rom.prepare_ecsw(
        training_contributions,
        target,
        reduction,
        provider,
        phx.rom.ECSWPlan(1),
    )
    result = phx.rom.evaluate_ecsw(
        artifact,
        provider,
        jnp.zeros((3,), dtype=jnp.float64),
    )

    assert jnp.all(artifact.weights >= 0.0)
    np.testing.assert_allclose(result, np.asarray([0.0, 8.0]), atol=1e-5)


def test_thin_gnat_rejects_nonintegral_duplicate_and_out_of_range_nodes() -> None:
    full, _ = _reduction()
    residual = _residual_basis(full, "residual", "thin-gnat-snapshots")
    metric = jnp.eye(3, dtype=jnp.float64)

    with pytest.raises(TypeError, match="integers"):
        phx.rom.prepare_thin_gnat(
            residual,
            jnp.asarray([0.9, 1.1]),
            metric,
            provider_id="sampled-residual",
        )
    for nodes, message in (
        (jnp.asarray([-1, 1]), "outside"),
        (jnp.asarray([0, 3]), "outside"),
        (jnp.asarray([0, 0]), "unique"),
    ):
        with pytest.raises(ValueError, match=message):
            phx.rom.prepare_thin_gnat(
                residual,
                nodes,
                metric,
                provider_id="sampled-residual",
            )


@pytest.mark.parametrize(
    "metric",
    [
        np.diag([1.0, 1.0, -np.finfo(np.float64).eps]),
        np.diag([1.0, 1.0, np.nan]),
        np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    ],
    ids=["indefinite", "nonfinite", "nonhermitian"],
)
def test_thin_gnat_refuses_invalid_full_metric(metric: np.ndarray) -> None:
    full, _ = _reduction()
    residual = _residual_basis(full, "residual", "thin-metric")
    with pytest.raises(ValueError, match="metric"):
        phx.rom.prepare_thin_gnat(residual, np.arange(3), metric, provider_id="samples")


@pytest.mark.parametrize(
    "metric",
    [
        np.diag([2.0, 0.0, 7.0]),
        np.asarray([[3.0, 1j, 0.0], [-1j, 2.0, 0.0], [0.0, 0.0, 4.0]]),
    ],
    ids=["semidefinite", "complex-hermitian"],
)
def test_thin_gnat_squared_norm_and_gradient_match_full_reconstruction(
    metric: np.ndarray,
) -> None:
    full, _ = _reduction()
    basis = _residual_basis(full, "residual", "thin-norm")
    # Reordered and oversampled. The third full-space coordinate is not in the basis.
    nodes = np.asarray([2, 1, 0], dtype=np.int32)
    artifact = phx.rom.prepare_thin_gnat(
        basis, nodes, metric, provider_id="weighted-samples"
    )
    samples = jnp.asarray([9.0, -2.0, 3.0], dtype=jnp.float64)

    def energy(s: jax.Array) -> jax.Array:
        value = artifact.residual(s)
        return jnp.real(jnp.vdot(value, value))

    reconstructed = np.asarray([3.0, -2.0, 0.0])
    expected = metric @ reconstructed
    assert float(energy(samples)) == pytest.approx(
        float(np.real(np.vdot(reconstructed, expected)))
    )
    np.testing.assert_allclose(
        jax.grad(energy)(samples),
        [0.0, 2 * expected[1].real, 2 * expected[0].real],
        atol=1e-12,
    )


def test_thin_gnat_refuses_original_wide_node_before_jax_narrowing() -> None:
    full, _ = _reduction()
    basis = _residual_basis(full, "residual", "thin-index")
    with (
        phx.config.context(phx.config.NumericsConfig(enable_x64=False)),
        pytest.raises(ValueError, match="outside"),
    ):
        phx.rom.prepare_thin_gnat(
            basis,
            np.asarray([2**32, 1], dtype=np.uint64),
            jnp.eye(3),
            provider_id="oversized",
        )
