#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#


import json
import os
from collections.abc import Callable
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx
import phydrax.backends.amg as amg


la = phx.linalg


def _problem(matrix: Any, *, operator_id: Any = "amg-system") -> Any:
    size = matrix.shape[0]
    structure = {
        "velocity": jax.ShapeDtypeStruct((size - 1,), matrix.dtype),
        "pressure": jax.ShapeDtypeStruct((1,), matrix.dtype),
    }
    space = la.PyTreeSpace(structure, space_id="amg-pytree-space")
    rows, columns = jnp.nonzero(matrix)
    relation = phx.sparse.EdgeRelation(
        columns,
        rows,
        source_size=size,
        target_size=size,
    )
    operator = phx.sparse.SparseCoordinateOperator(
        relation,
        matrix[rows, columns],
        source=space,
        target=space,
        operator_id=operator_id,
    )
    return la.LinearSystem(operator)


def _rhs() -> Any:
    return {
        "velocity": jnp.asarray([[1.0, -0.5], [2.0, 1.5]]),
        "pressure": jnp.asarray([[0.25, -1.0]]),
    }


def _available(capabilities: Any) -> Any:
    return phx.backends.BackendAvailability(
        capabilities=capabilities,
        available=True,
        requirement="test provider",
        reason="source-shaped fake provider",
    )


def test_pyamgcl_dependency_absence_is_precise(
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        "phydrax.backends._availability.importlib.util.find_spec",
        lambda name: None,
    )

    cpu = amg.PyAMGCLBackend().availability()

    assert not cpu.available
    assert "not installed" in cpu.reason
    with pytest.raises(phx.backends.BackendUnavailableError, match="pyamgcl"):
        cpu.require("linear-system")


def test_policy_configuration_is_canonical_and_fingerprinted() -> None:
    left = amg.AmgXPolicy(
        {
            "solver": {"tolerance": 1e-9, "solver": "FGMRES"},
            "config_version": 2,
        }
    )
    right = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {"solver": "FGMRES", "tolerance": 1e-9},
        }
    )

    assert left.config == right.config
    assert left.policy_id == right.policy_id
    assert left.hierarchy_cache_capacity == 2
    assert (
        amg.AmgXPolicy(hierarchy_cache_capacity=1).policy_id
        != amg.AmgXPolicy(hierarchy_cache_capacity=2).policy_id
    )


@pytest.mark.parametrize("capacity", [0, -1])
def test_amgx_cache_capacity_must_be_positive(capacity: int) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        amg.AmgXPolicy(hierarchy_cache_capacity=capacity)


class _FakePyAMGCLSolver:
    def __init__(self, matrix: Any) -> None:
        self.matrix = matrix.toarray()
        self.calls = 0

    def __call__(self, right_hand_side: Any, initial_guess: Any = None) -> Any:
        del initial_guess
        self.calls += 1
        return np.linalg.solve(self.matrix, right_hand_side), {
            "iterations": 4,
            "reason": "converged",
        }


class _FakePyAMGCL:
    def __init__(self) -> None:
        self.arguments = None
        self.solver = None

    def make_solver(self, matrix: Any, *, solver: Any, prm: Any) -> Any:
        self.arguments = (solver, prm)
        self.solver = _FakePyAMGCLSolver(matrix)
        return self.solver


def test_pyamgcl_source_api_preserves_pytree_rhs_and_refreshes(monkeypatch: Any) -> None:
    provider = _FakePyAMGCL()
    monkeypatch.setattr(
        amg.PyAMGCLBackend,
        "availability",
        lambda self: _available(self.capabilities),
    )
    monkeypatch.setattr(amg, "import_backend_module", lambda *args: provider)
    matrix = jnp.asarray([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 3.0]])
    problem = _problem(matrix)
    policy = amg.PyAMGCLPolicy(
        solver="bicgstab",
        config={"solver": {"maxiter": 40, "tol": 1e-6}},
    )
    plan = amg.plan_pyamgcl(problem, policy)
    prepared = amg.prepare_pyamgcl(problem, plan)
    result = amg.solve_pyamgcl(prepared, _rhs())

    coordinates = jax.vmap(problem.operator.source.flatten, in_axes=1, out_axes=1)(
        result.value
    )
    expected_rhs = jax.vmap(problem.operator.target.flatten, in_axes=1, out_axes=1)(
        _rhs()
    )
    assert provider.arguments == (
        "bicgstab",
        {"solver": {"maxiter": 40, "tol": 1e-6}},
    )
    # ty: ignore[missing-union-attribute]
    assert provider.solver.calls == 2
    assert jnp.allclose(matrix @ coordinates, expected_rhs)
    assert jnp.all(result.success)
    assert jnp.all(result.diagnostics.iterations == 4)
    assert result.diagnostics.provider_reasons == ("converged", "converged")
    assert result.provenance.plan_id == plan.plan_id
    assert result.transfers.host_to_device_bytes == 0

    refreshed_matrix = matrix + 0.5 * jnp.eye(3)
    refreshed = amg.refresh_pyamgcl(prepared, _problem(refreshed_matrix))
    refreshed_result = amg.solve_pyamgcl(refreshed, _rhs())
    refreshed_coordinates = jax.vmap(
        refreshed.problem.operator.source.flatten, in_axes=1, out_axes=1
    )(refreshed_result.value)
    assert refreshed.plan.plan_id == prepared.plan.plan_id
    assert refreshed.prepared_id == prepared.prepared_id
    assert int(refreshed.numeric_version) == 1
    assert jnp.allclose(refreshed_matrix @ refreshed_coordinates, expected_rhs)

    changed_pattern = refreshed_matrix.at[0, 1].set(0.0)
    with pytest.raises(ValueError, match="unchanged CSR pattern"):
        amg.refresh_pyamgcl(prepared, _problem(changed_pattern))


@pytest.fixture
def native_amgx() -> None:
    availability = amg.amgx_availability()
    if not availability.available:
        pytest.skip(availability.reason)


def _poisson_problem(
    *, dtype: Any = jnp.float64, operator_id: str = "amgx-native-poisson"
) -> tuple[Any, jax.Array, jax.Array]:
    # Large enough to exercise multigrid rather than exact tiny Krylov breakdown.
    size = 64
    matrix = (
        2.0 * jnp.eye(size, dtype=dtype)
        - jnp.eye(size, k=1, dtype=dtype)
        - jnp.eye(size, k=-1, dtype=dtype)
    )
    rows, columns = np.nonzero(np.asarray(matrix))
    space = la.ArraySpace((size,), dtype=dtype)
    operator = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(columns, rows, source_size=size, target_size=size),
        matrix[rows, columns],
        source=space,
        target=space,
        operator_id=operator_id,
    )
    rhs = jnp.stack(
        (
            jnp.ones((size,), dtype=dtype),
            jnp.linspace(-1.0, 1.0, size, dtype=dtype),
        ),
        axis=1,
    )
    return la.LinearSystem(operator), matrix, rhs


def _assert_dense_parity(
    result: Any, matrix: jax.Array, rhs: jax.Array, *, rtol: float = 1e-5
) -> None:
    reference = np.linalg.solve(np.asarray(matrix), np.asarray(rhs))
    np.testing.assert_allclose(result.value, reference, rtol=rtol, atol=1e-7)
    assert jnp.all(result.success)
    assert jnp.all(result.diagnostics.native_status == 0)
    assert result.diagnostics.native_status.shape == rhs.shape[1:]
    assert result.diagnostics.iterations.shape == rhs.shape[1:]
    assert result.diagnostics.native_residual_norm.shape == rhs.shape[1:]
    assert jnp.all(jnp.isfinite(result.diagnostics.native_residual_norm))
    assert jnp.all(result.diagnostics.iterations >= 0)


def _amgx_partition(prepared: Any) -> Any:
    from phydrax._cuda_native import cuda_partition_key

    jax.effects_barrier()
    partition = cuda_partition_key(prepared.plan.plan_id)
    matches = tuple(
        entry
        for entry in phx.backends.cuda_native_resources().partitions
        if entry.component == "amgx" and entry.partition == partition
    )
    assert len(matches) == 1
    return matches[0]


def _amgx_live_count(prepared: amg.PreparedAmgX) -> int:
    jax.effects_barrier()
    return sum(
        entry.live
        for entry in phx.backends.cuda_native_resources().partitions
        if entry.component == "amgx" and entry.partition == prepared.partition
    )


@pytest.mark.cuda_native
@pytest.mark.parametrize("multi_rhs", [False, True], ids=("single-rhs", "multi-rhs"))
def test_amgx_native_dense_parity(native_amgx: None, multi_rhs: bool) -> None:
    problem, matrix, rhs = _poisson_problem()
    if not multi_rhs:
        rhs = rhs[:, 0]
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem))
    try:
        result = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(result, matrix, rhs)
        assert result.diagnostics.native_rebuilds is not None
        assert int(result.diagnostics.native_rebuilds) == 0
        assert not result.provenance.promoted_to_float64
        assert int(result.transfers.host_to_device_bytes) == 0
        assert int(result.transfers.device_to_host_bytes) == 0
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_native_jit_matches_eager(native_amgx: None) -> None:
    problem, matrix, rhs = _poisson_problem(operator_id="amgx-jit-parity")
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem))
    try:
        eager = amg.solve_amgx(prepared, rhs)
        compiled = eqx.filter_jit(amg.solve_amgx)(prepared, rhs)
        _assert_dense_parity(compiled, matrix, rhs)
        np.testing.assert_allclose(compiled.value, eager.value, rtol=1e-12, atol=1e-12)
        np.testing.assert_array_equal(
            compiled.diagnostics.native_status, eager.diagnostics.native_status
        )
        np.testing.assert_array_equal(compiled.status, eager.status)
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_refresh_is_independent_and_old_coefficients_rebuild(
    native_amgx: None,
) -> None:
    problem, matrix, rhs = _poisson_problem(operator_id="amgx-refresh-independent")
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem))
    changed = eqx.tree_at(
        lambda item: item.operator.coefficients,
        problem,
        2.0 * problem.operator.coefficients,
    )
    refreshed = amg.refresh_amgx(prepared, changed)
    fresh = amg.prepare_amgx(changed, amg.plan_amgx(changed))
    try:
        assert refreshed is not prepared
        assert not jnp.array_equal(refreshed.native_id, prepared.native_id)
        assert int(refreshed.native_rebuilds) == 0
        assert int(refreshed.numeric_version) == int(prepared.numeric_version) + 1
        refreshed_result = amg.solve_amgx(refreshed, rhs)
        fresh_result = amg.solve_amgx(fresh, rhs)
        _assert_dense_parity(refreshed_result, 2.0 * matrix, rhs)
        np.testing.assert_allclose(
            refreshed_result.value, fresh_result.value, rtol=1e-12, atol=1e-12
        )
        before = _amgx_partition(prepared).rebuilds
        original_result = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(original_result, matrix, rhs)
        assert original_result.diagnostics.native_rebuilds is not None
        assert int(original_result.diagnostics.native_rebuilds) == 1
        assert _amgx_partition(prepared).rebuilds == before + 1
    finally:
        amg.release_amgx(fresh)
        amg.release_amgx(refreshed)
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
@pytest.mark.parametrize("traced", [False, True], ids=("eager", "traced"))
def test_amgx_failed_resetup_rebuilds_original_preparation(
    native_amgx: None, traced: bool
) -> None:
    problem, matrix, rhs = _poisson_problem(
        operator_id=f"amgx-failed-resetup-{'traced' if traced else 'eager'}"
    )
    policy = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {
                "solver": "DENSE_LU_SOLVER",
                "max_iters": 1,
                "monitor_residual": 1,
                "norm": "L2",
            },
        },
        hierarchy_cache_capacity=1,
    )
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem, policy))
    refresh = eqx.filter_jit(amg.refresh_amgx) if traced else amg.refresh_amgx
    try:
        _assert_dense_parity(amg.solve_amgx(prepared, rhs), matrix, rhs)
        before = _amgx_partition(prepared).rebuilds
        # Keep the CSR pattern intact: cuSolver's dense LU detects a zero pivot
        # during numeric resetup, after the resident matrix has been overwritten.
        singular = eqx.tree_at(
            lambda item: item.operator.coefficients,
            problem,
            jnp.zeros_like(problem.operator.coefficients),
        )
        with pytest.raises(jax.errors.JaxRuntimeError, match="AmgX:"):
            refresh(prepared, singular).native_id.block_until_ready()
        # JAX separately retains the failed side effect until its public barrier.
        with pytest.raises(jax.errors.JaxRuntimeError, match="AmgX:"):
            jax.effects_barrier()
        live_after_failure = _amgx_live_count(prepared)
        assert _amgx_partition(prepared).rebuilds == before
        recovered = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(recovered, matrix, rhs)
        assert live_after_failure == 0
        assert recovered.diagnostics.native_rebuilds is not None
        assert int(recovered.diagnostics.native_rebuilds) == 1
        resources = _amgx_partition(prepared)
        assert resources.rebuilds == before + 1
        assert resources.capacity == 1
        assert resources.live == 1
    finally:
        # A read-only solve rebuild does not resurrect the old immutable ID.
        # Evict its anonymous memo so this test can release every live hierarchy.
        cleanup = amg.prepare_amgx(problem, prepared.plan)
        amg.release_amgx(cleanup)
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_nonconvergence_preserves_per_rhs_provider_failure(
    native_amgx: None,
) -> None:
    problem, _, rhs = _poisson_problem(operator_id="amgx-nonconvergence")
    policy = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {
                "solver": "CG",
                "preconditioner": {"solver": "NOSOLVER"},
                "max_iters": 1,
                "tolerance": 1e-14,
                "norm": "L2",
                "monitor_residual": 1,
                "convergence": "RELATIVE_INI_CORE",
            },
        }
    )
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem, policy))
    try:
        result = amg.solve_amgx(prepared, rhs)
        assert result.status.shape == (2,)
        assert jnp.all(result.status == int(amg.AMGSolveStatus.PROVIDER_FAILURE))
        assert jnp.all(~result.success)
        assert result.diagnostics.native_status is not None
        assert result.diagnostics.native_status.shape == (2,)
        assert jnp.all(result.diagnostics.native_status != 0)
        assert result.diagnostics.iterations is not None
        assert jnp.all(result.diagnostics.iterations <= 1)
        assert jnp.all(result.diagnostics.relative_residual_norm > 1e-14)
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
@pytest.mark.strict_jax
def test_amgx_float32_promotion_is_recorded(native_amgx: None) -> None:
    problem, matrix, rhs = _poisson_problem(
        dtype=jnp.float32, operator_id="amgx-float32-promotion"
    )
    policy = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {
                "solver": "CG",
                "max_iters": 100,
                "tolerance": 1e-4,
                "norm": "L2",
                "monitor_residual": 1,
                "convergence": "RELATIVE_INI_CORE",
            },
        }
    )
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem, policy))
    try:
        result = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(result, matrix, rhs, rtol=1e-2)
        assert prepared.values.dtype == jnp.float64
        assert result.provenance.promoted_to_float64
        assert result.diagnostics.native_residual_norm is not None
        assert result.diagnostics.native_residual_norm.dtype == jnp.float64
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_cuda13_classical_amg_pr386_regression(native_amgx: None) -> None:
    problem, matrix, rhs = _poisson_problem(operator_id="amgx-classical-cuda13")
    policy = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {
                "solver": "FGMRES",
                "preconditioner": {
                    "solver": "AMG",
                    "algorithm": "CLASSICAL",
                    "selector": "PMIS",
                    "interpolator": "D2",
                    "coarse_solver": "DENSE_LU_SOLVER",
                    "max_iters": 1,
                    "max_levels": 10,
                    "min_coarse_rows": 2,
                },
                "max_iters": 100,
                "tolerance": 1e-8,
                "norm": "L2",
                "monitor_residual": 1,
                "convergence": "RELATIVE_INI_CORE",
            },
        }
    )
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem, policy))
    try:
        _assert_dense_parity(amg.solve_amgx(prepared, rhs), matrix, rhs)
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
@pytest.mark.parametrize("capacity", [1, 2], ids=("capacity-one", "capacity-two"))
def test_amgx_repeated_traced_refreshes_bound_native_resources(
    native_amgx: None, capacity: int
) -> None:
    problem, matrix, rhs = _poisson_problem(
        operator_id=f"amgx-traced-capacity-{capacity}"
    )
    policy = amg.AmgXPolicy(hierarchy_cache_capacity=capacity)
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem, policy))
    refresh = eqx.filter_jit(amg.refresh_amgx)
    current = prepared
    try:
        for step in range(8):
            scale = 1.0 + (step + 1) / 8.0
            changed = eqx.tree_at(
                lambda item: item.operator.coefficients,
                problem,
                scale * problem.operator.coefficients,
            )
            current = refresh(current, changed)
            result = amg.solve_amgx(current, rhs)
            _assert_dense_parity(result, scale * matrix, rhs)
            resources = _amgx_partition(current)
            assert resources.capacity == capacity
            assert 0 < resources.live <= capacity
        old_result = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(old_result, matrix, rhs)
        assert old_result.diagnostics.native_rebuilds is not None
        assert int(old_result.diagnostics.native_rebuilds) == 1
        assert _amgx_partition(prepared).live <= capacity
    finally:
        amg.release_amgx(current)
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_arrays_on_nondefault_gpu(native_amgx: None) -> None:
    from phydrax._jax_config import default_device

    devices = tuple(device for device in jax.devices() if device.platform == "gpu")
    count = int(os.environ.get("PHYDRAX_CUDA_QUALIFICATION_GPUS", len(devices)))
    devices = devices[:count]
    if len(devices) < 2:
        pytest.skip("Non-default GPU AmgX qualification requires at least two GPUs")
    device = devices[1]
    with default_device(device):
        problem, matrix, rhs = _poisson_problem(operator_id="amgx-nondefault-gpu")
        prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem))
        try:
            result = eqx.filter_jit(amg.solve_amgx)(prepared, rhs)
            _assert_dense_parity(result, matrix, rhs)
            assert result.value.devices() == {device}
            assert _amgx_partition(prepared).device == device.id
        finally:
            amg.release_amgx(prepared)


@pytest.mark.cuda_native
@pytest.mark.parametrize("traced", [False, True], ids=("eager", "traced"))
def test_amgx_release_is_idempotent_and_preparation_rebuilds(
    native_amgx: None, traced: bool
) -> None:
    problem, matrix, rhs = _poisson_problem(
        operator_id=f"amgx-release-{'traced' if traced else 'eager'}"
    )
    prepared = amg.prepare_amgx(problem, amg.plan_amgx(problem))
    release = eqx.filter_jit(amg.release_amgx) if traced else amg.release_amgx
    try:
        assert _amgx_partition(prepared).live == 1
        release(prepared)
        assert _amgx_live_count(prepared) == 0
        release(prepared)
        assert _amgx_live_count(prepared) == 0
        result = amg.solve_amgx(prepared, rhs)
        _assert_dense_parity(result, matrix, rhs)
        assert result.diagnostics.native_rebuilds is not None
        assert int(result.diagnostics.native_rebuilds) == 1
        assert _amgx_partition(prepared).live == 1
    finally:
        amg.release_amgx(prepared)


@pytest.mark.cuda_native
def test_amgx_same_plan_isolated_across_selected_devices(
    native_amgx: None, record_property: Callable[[str, object], None]
) -> None:
    from phydrax._jax_config import default_device

    visible = jax.devices("gpu")
    count = int(os.environ.get("PHYDRAX_CUDA_QUALIFICATION_GPUS", len(visible)))
    assert 0 < count <= len(visible), (
        "Required AmgX qualification devices are unavailable"
    )
    devices = visible[:count]
    prepared: list[amg.PreparedAmgX] = []
    alternatives: list[amg.PreparedAmgX] = []
    matrices: list[jax.Array] = []
    forcings: list[jax.Array] = []
    problems: list[Any] = []
    policy = amg.AmgXPolicy(hierarchy_cache_capacity=1)
    solve = eqx.filter_jit(amg.solve_amgx)

    def check(index: int, item: amg.PreparedAmgX, scale: int = 1) -> int:
        with default_device(devices[index]):
            result = solve(item, forcings[index])
            _assert_dense_parity(result, matrices[index] * scale, forcings[index])
            assert result.value.devices() == {devices[index]}
            assert result.diagnostics.native_rebuilds is not None
            return int(result.diagnostics.native_rebuilds)

    def partitions() -> list[Any]:
        jax.effects_barrier()
        return [
            entry
            for entry in phx.backends.cuda_native_resources().partitions
            if entry.component == "amgx" and entry.partition == prepared[0].partition
        ]

    try:
        for index, device in enumerate(devices):
            with default_device(device):
                problem, matrix, rhs = _poisson_problem(
                    operator_id="amgx-same-plan-selected-devices"
                )
                scale = index + 1
                problem = eqx.tree_at(
                    lambda item: item.operator.coefficients,
                    problem,
                    problem.operator.coefficients * scale,
                )
                matrices.append(matrix * scale)
                problems.append(problem)
                forcings.append(rhs)
                prepared.append(amg.prepare_amgx(problem, amg.plan_amgx(problem, policy)))
        assert len({item.plan.plan_id for item in prepared}) == 1
        assert len({item.prepared_id for item in prepared}) == 1
        assert [check(index, item) for index, item in enumerate(prepared)] == [0] * count
        assert {(entry.device, entry.live, entry.capacity) for entry in partitions()} == {
            (device.id, 1, 1) for device in devices
        }
        # AmgX remains serialized. Device-local release must not invalidate peers.
        for released in range(count):
            with default_device(devices[released]):
                amg.release_amgx(prepared[released])
                amg.release_amgx(prepared[released])
            assert {entry.device for entry in partitions()} == {
                device.id for index, device in enumerate(devices) if index != released
            }
            assert [check(index, item) for index, item in enumerate(prepared)] == [
                int(index == released) for index in range(count)
            ]
            # Read-only rebuilds intentionally never resurrect an immutable ID.
            with default_device(devices[released]):
                prepared[released] = amg.prepare_amgx(
                    problems[released], prepared[released].plan
                )
        for index, device in enumerate(devices):
            with default_device(device):
                problem, _, _ = _poisson_problem(
                    operator_id="amgx-same-plan-selected-devices"
                )
                changed = eqx.tree_at(
                    lambda item: item.operator.coefficients,
                    problem,
                    problem.operator.coefficients * (2 * (index + 1)),
                )
                alternatives.append(amg.refresh_amgx(prepared[index], changed))
                assert int(alternatives[-1].native_rebuilds) == 0
        assert {item.plan.plan_id for item in (*prepared, *alternatives)} == {
            prepared[0].plan.plan_id
        }
        for items, scale in ((prepared, 1), (alternatives, 2)) * 3:
            # Revisit devices in reverse order after every device owns a pool.
            assert [
                check(index, items[index], scale) for index in reversed(range(count))
            ] == [1] * count
            assert {
                (entry.device, entry.live, entry.capacity) for entry in partitions()
            } == {(device.id, 1, 1) for device in devices}
        # Re-own each capacity-one partition, evicting anonymous read-rebuild memos.
        for index, device in enumerate(devices):
            with default_device(device):
                prepared[index] = amg.prepare_amgx(problems[index], prepared[index].plan)
    finally:
        for item in (*prepared, *alternatives):
            amg.release_amgx(item)
    assert not partitions()
    record_property("cuda_native_devices", json.dumps([device.id for device in devices]))


def test_amgx_noise_guard_policy_validation_and_fingerprint_preservation() -> None:
    from phydrax._fingerprint import canonical_fingerprint

    assert phx.backends.AmgXNoiseGuardMode is amg.AmgXNoiseGuardMode

    default = amg.AmgXPolicy()
    assert default.block_size == 1
    assert default.noise_guard == "none"
    assert default.component_noise_floor == 1e-12
    assert default.quantize_tolerance_decade is False
    assert default.policy_id == canonical_fingerprint(
        {
            "kind": "amgx-policy",
            "config": default.config,
            "hierarchy_cache_capacity": 2,
        }
    )

    assert amg.AmgXPolicy(block_size=3).policy_id != default.policy_id
    assert amg.AmgXPolicy(noise_guard="component-relative").policy_id != default.policy_id
    assert (
        amg.AmgXPolicy(noise_guard="block-zero-noise").policy_id
        != amg.AmgXPolicy(noise_guard="component-relative").policy_id
    )
    assert amg.AmgXPolicy(component_noise_floor=1e-10).policy_id != default.policy_id
    assert amg.AmgXPolicy(quantize_tolerance_decade=True).policy_id != default.policy_id

    with pytest.raises(ValueError, match="noise_guard"):
        amg.AmgXPolicy(noise_guard="invalid")  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="block_size"):
        amg.AmgXPolicy(block_size=0)
    with pytest.raises(TypeError, match="block_size"):
        amg.AmgXPolicy(block_size=True)
    with pytest.raises(ValueError, match="component_noise_floor"):
        amg.AmgXPolicy(component_noise_floor=-1e-12)
    with pytest.raises(ValueError, match="component_noise_floor"):
        amg.AmgXPolicy(component_noise_floor=float("nan"))
    with pytest.raises(TypeError, match="component_noise_floor"):
        amg.AmgXPolicy(component_noise_floor=True)
    with pytest.raises(TypeError, match="quantize_tolerance_decade"):
        amg.AmgXPolicy(quantize_tolerance_decade="yes")  # ty: ignore[invalid-argument-type]

    matrix = jnp.asarray([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 3.0]])
    problem = _problem(matrix)
    with pytest.raises(ValueError, match="block_size"):
        amg.plan_amgx(problem, amg.AmgXPolicy(block_size=2))


def test_amgx_decade_tolerance_quantization_shares_plan_cache_key() -> None:
    matrix = jnp.asarray([[4.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 3.0]])
    problem = _problem(matrix)

    def make_policy(tol: float, *, quantize: bool) -> amg.AmgXPolicy:
        return amg.AmgXPolicy(
            {
                "config_version": 2,
                "solver": {
                    "solver": "FGMRES",
                    "max_iters": 50,
                    "tolerance": tol,
                    "norm": "L2",
                },
            },
            quantize_tolerance_decade=quantize,
        )

    plan_a = amg.plan_amgx(problem, make_policy(2.5e-8, quantize=True))
    plan_b = amg.plan_amgx(problem, make_policy(7.9e-8, quantize=True))
    plan_next_decade = amg.plan_amgx(problem, make_policy(1.5e-7, quantize=True))
    plan_unquantized_a = amg.plan_amgx(problem, make_policy(2.5e-8, quantize=False))
    plan_unquantized_b = amg.plan_amgx(problem, make_policy(7.9e-8, quantize=False))

    assert plan_a.plan_id == plan_b.plan_id
    assert plan_a.plan_id != plan_next_decade.plan_id
    assert plan_unquantized_a.plan_id != plan_unquantized_b.plan_id

    attrs_a = amg._amgx_attributes(plan_a, 0)
    attrs_b = amg._amgx_attributes(plan_b, 0)
    attrs_next = amg._amgx_attributes(plan_next_decade, 0)
    assert attrs_a["config"] == attrs_b["config"]
    assert json.loads(attrs_a["config"])["solver"]["tolerance"] == pytest.approx(1e-8)
    assert json.loads(attrs_next["config"])["solver"]["tolerance"] == pytest.approx(1e-7)


def test_amgx_component_noise_guard_helper_cpu() -> None:
    # 4 nodes x 3 components = 12 DOFs, 2 RHS columns.
    # Col 0: only component 2 loaded (O(1)), components 0 & 1 have 1e-15 noise.
    # Col 1: components 0 & 2 loaded, component 1 has 1e-16 noise.
    rhs = np.zeros((12, 2), dtype=np.float64)
    rhs[0::3, 0] = 1e-15
    rhs[1::3, 0] = -2e-15
    rhs[2::3, 0] = 1.5
    rhs[0::3, 1] = 2.0
    rhs[1::3, 1] = 1e-16
    rhs[2::3, 1] = -3.0
    rhs_jax = jnp.asarray(rhs)

    none_rhs, none_active = amg._apply_amgx_component_noise_guard(
        rhs_jax,
        block_size=3,
        noise_guard="none",
        component_noise_floor=1e-12,
    )
    assert jnp.array_equal(none_rhs, rhs_jax)
    assert bool(jnp.all(none_active))

    rel_rhs, rel_active = amg._apply_amgx_component_noise_guard(
        rhs_jax,
        block_size=3,
        noise_guard="component-relative",
        component_noise_floor=1e-12,
    )
    assert jnp.array_equal(rel_rhs, rhs_jax)
    np.testing.assert_array_equal(
        np.asarray(rel_active),
        np.asarray([[False, True], [False, False], [True, True]]),
    )

    zeroed_rhs, zeroed_active = jax.jit(
        lambda value: amg._apply_amgx_component_noise_guard(
            value,
            block_size=3,
            noise_guard="block-zero-noise",
            component_noise_floor=1e-12,
        )
    )(rhs_jax)
    np.testing.assert_array_equal(
        np.asarray(zeroed_active),
        np.asarray([[False, True], [False, False], [True, True]]),
    )
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[0::3, 0]), np.zeros(4))
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[1::3, 0]), np.zeros(4))
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[2::3, 0]), rhs[2::3, 0])
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[0::3, 1]), rhs[0::3, 1])
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[1::3, 1]), np.zeros(4))
    np.testing.assert_array_equal(np.asarray(zeroed_rhs[2::3, 1]), rhs[2::3, 1])

    with pytest.raises(ValueError, match="block_size"):
        amg._apply_amgx_component_noise_guard(
            rhs_jax[:10],
            block_size=3,
            noise_guard="block-zero-noise",
            component_noise_floor=1e-12,
        )


def test_amgx_convergence_classification_helper_cpu() -> None:
    # 2 nodes x 3 components = 6 DOFs, single RHS with noise-only comp 0 and active comps 1, 2.
    rhs = jnp.asarray([[1e-15], [1.0], [100.0], [1e-15], [1.0], [100.0]])
    solution = jnp.ones((6, 1), dtype=jnp.float64)
    _, active = amg._apply_amgx_component_noise_guard(
        rhs,
        block_size=3,
        noise_guard="component-relative",
        component_noise_floor=1e-12,
    )

    # 1. Clean convergence.
    tiny_res = jnp.full((6, 1), 1e-11, dtype=jnp.float64)
    status, reasons = amg._classify_amgx_convergence(
        rhs,
        tiny_res,
        solution,
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([12], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="none",
    )
    assert int(status) == int(amg.AMGSolveStatus.SUCCESS)
    assert reasons == (None,)

    # 2. Noise-guard rescues verified solution despite native stall on noise-only component.
    # Comp 0 has ||r_0||/||b_0|| = 1e4 (noise!), but global and active comps 1, 2 are <= 1e-8.
    noisy_comp_res = jnp.asarray([[1e-11], [1e-10], [1e-9], [1e-11], [1e-10], [1e-9]])
    status_recovered, reasons_recovered = amg._classify_amgx_convergence(
        rhs,
        noisy_comp_res,
        solution,
        jnp.asarray([3], dtype=jnp.int32),
        jnp.asarray([18], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="component-relative",
        active_components=active,
    )
    assert int(status_recovered) == int(amg.AMGSolveStatus.SUCCESS)
    assert reasons_recovered == ("verified-under-noise-guard",)

    # 3. Active component fails ratio even though global residual passes (< 1e-8).
    bad_active_res = jnp.asarray([[0.0], [5e-7], [1e-10], [0.0], [5e-7], [1e-10]])
    status_comp_fail, reasons_comp_fail = amg._classify_amgx_convergence(
        rhs,
        bad_active_res,
        solution,
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([20], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="component-relative",
        active_components=active,
    )
    assert int(status_comp_fail) == int(amg.AMGSolveStatus.PROVIDER_FAILURE)
    assert reasons_comp_fail == ("component-residual-above-tolerance",)

    # 4. Iteration-cap exhaustion vs stall before iteration cap.
    large_res = jnp.full((6, 1), 1.0, dtype=jnp.float64)
    status_cap, reasons_cap = amg._classify_amgx_convergence(
        rhs,
        large_res,
        solution,
        jnp.asarray([3], dtype=jnp.int32),
        jnp.asarray([100], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="component-relative",
        active_components=active,
    )
    assert int(status_cap) == int(amg.AMGSolveStatus.PROVIDER_FAILURE)
    assert reasons_cap == ("iteration-cap-exhausted",)

    status_stall, reasons_stall = amg._classify_amgx_convergence(
        rhs,
        large_res,
        solution,
        jnp.asarray([3], dtype=jnp.int32),
        jnp.asarray([14], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="component-relative",
        active_components=active,
    )
    assert int(status_stall) == int(amg.AMGSolveStatus.PROVIDER_FAILURE)
    assert reasons_stall == ("stalled-before-iteration-cap",)

    # 5. Nonfinite solution.
    status_nan, reasons_nan = amg._classify_amgx_convergence(
        rhs,
        tiny_res,
        solution.at[0, 0].set(jnp.nan),
        jnp.asarray([0], dtype=jnp.int32),
        jnp.asarray([5], dtype=jnp.int32),
        (),
        tolerance=1e-8,
        max_iters=100,
        block_size=3,
        noise_guard="component-relative",
        active_components=active,
    )
    assert int(status_nan) == int(amg.AMGSolveStatus.NONFINITE)
    assert reasons_nan == ("nonfinite-output",)

    # 6. JIT tracing preserves exact status without host sync (provider_reasons == ()).
    def traced_classify(res: jax.Array) -> tuple[jax.Array, tuple[str | None, ...]]:
        return amg._classify_amgx_convergence(
            rhs,
            res,
            solution,
            jnp.asarray([3], dtype=jnp.int32),
            jnp.asarray([18], dtype=jnp.int32),
            (),
            tolerance=1e-8,
            max_iters=100,
            block_size=3,
            noise_guard="component-relative",
            active_components=active,
        )

    jitted_status, jitted_reasons = jax.jit(traced_classify)(noisy_comp_res)
    assert int(jitted_status) == int(status_recovered)
    assert jitted_reasons == ()

    # 7. tolerance=None MUST respect native_status != 0 under noise-guard modes.
    for guard in ("component-relative", "block-zero-noise"):
        status_div, _ = amg._classify_amgx_convergence(
            rhs,
            tiny_res,
            solution,
            jnp.asarray([2], dtype=jnp.int32),
            jnp.asarray([10], dtype=jnp.int32),
            (),
            tolerance=None,
            max_iters=100,
            block_size=3,
            noise_guard=guard,
            active_components=active,
        )
        assert int(status_div) == int(amg.AMGSolveStatus.PROVIDER_FAILURE)
        status_ok, _ = amg._classify_amgx_convergence(
            rhs,
            tiny_res,
            solution,
            jnp.asarray([0], dtype=jnp.int32),
            jnp.asarray([10], dtype=jnp.int32),
            (),
            tolerance=None,
            max_iters=100,
            block_size=3,
            noise_guard=guard,
            active_components=active,
        )
        assert int(status_ok) == int(amg.AMGSolveStatus.SUCCESS)


def test_amgx_quantize_tolerance_decade_boundaries_and_subnormals() -> None:
    below_decade = 9.99999999999e-9
    q_below = amg._quantize_tolerance_decade(below_decade)
    assert q_below <= below_decade
    assert q_below == pytest.approx(1e-9)

    below_one = 0.999999999999
    q_one = amg._quantize_tolerance_decade(below_one)
    assert q_one <= below_one
    assert q_one == pytest.approx(0.1)

    ulp_below_one = float(np.nextafter(1.0, 0.0))
    assert amg._quantize_tolerance_decade(ulp_below_one) <= ulp_below_one
    assert amg._quantize_tolerance_decade(1e-8) == pytest.approx(1e-8)

    q_subnormal = amg._quantize_tolerance_decade(5e-324)
    assert q_subnormal > 0.0
    assert np.isfinite(q_subnormal)
    assert amg._quantize_tolerance_decade(1e308) <= 1e308


@pytest.mark.cuda_native
def test_amgx_native_component_noise_guard_and_decade_quantization(
    native_amgx: None,
) -> None:
    size = 66  # 22 nodes x 3 components
    matrix = (
        2.0 * jnp.eye(size, dtype=jnp.float64)
        - jnp.eye(size, k=1, dtype=jnp.float64)
        - jnp.eye(size, k=-1, dtype=jnp.float64)
    )
    rows, columns = np.nonzero(np.asarray(matrix))
    space = la.ArraySpace((size,), dtype=jnp.float64)
    operator = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(columns, rows, source_size=size, target_size=size),
        matrix[rows, columns],
        source=space,
        target=space,
        operator_id="amgx-native-noise-guard",
    )
    problem = la.LinearSystem(operator)
    rhs = np.zeros((size,), dtype=np.float64)
    rhs[0::3] = 1e-15
    rhs[1::3] = -1e-15
    rhs[2::3] = 1.0
    rhs_jax = jnp.asarray(rhs)
    policy = amg.AmgXPolicy(
        {
            "config_version": 2,
            "solver": {
                "solver": "FGMRES",
                "preconditioner": {
                    "solver": "AMG",
                    "algorithm": "AGGREGATION",
                    "selector": "SIZE_2",
                    "max_iters": 1,
                },
                "max_iters": 100,
                "tolerance": 3.0e-8,
                "norm": "L2",
                "monitor_residual": 1,
                "convergence": "RELATIVE_INI_CORE",
            },
        },
        block_size=3,
        noise_guard="block-zero-noise",
        quantize_tolerance_decade=True,
    )
    plan = amg.plan_amgx(problem, policy)
    prepared = amg.prepare_amgx(problem, plan)
    try:
        eager = amg.solve_amgx(prepared, rhs_jax)
        compiled = eqx.filter_jit(amg.solve_amgx)(prepared, rhs_jax)
        reference = np.linalg.solve(np.asarray(matrix), rhs)
        np.testing.assert_allclose(eager.value, reference, rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(compiled.value, eager.value, rtol=1e-12, atol=1e-12)
        assert bool(eager.success)
        assert bool(compiled.success)
    finally:
        amg.release_amgx(prepared)
