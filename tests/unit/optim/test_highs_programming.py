#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import sys
from enum import Enum
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

import phydrax as phx
from phydrax.backends import highs as highs_backend


def _make_fake_highspy(
    *,
    solution_provider: Any,
    recorded_options: dict[str, Any] | None = None,
    recorded_models: list[Any] | None = None,
    recorded_starts: list[Any] | None = None,
) -> ModuleType:
    """Create a faithful mock ``highspy`` module matching real HiGHS APIs."""
    module = ModuleType("highspy")
    module.__spec__ = ModuleSpec("highspy", None)
    options_store = recorded_options if recorded_options is not None else {}
    models_store = recorded_models if recorded_models is not None else []
    starts_store = recorded_starts if recorded_starts is not None else []

    class ObjSense(Enum):
        kMinimize = 1
        kMaximize = -1

    class MatrixFormat(Enum):
        kColwise = 1
        kRowwise = 2

    class HessianFormat(Enum):
        kTriangular = 1
        kSquare = 2

    class HighsVarType(Enum):
        kContinuous = 0
        kInteger = 1

    class HighsModelStatus(Enum):
        kNotset = 0
        kOptimal = 7
        kInfeasible = 8
        kUnboundedOrInfeasible = 9
        kUnbounded = 10
        kObjectiveBound = 11
        kObjectiveTarget = 12
        kTimeLimit = 13
        kIterationLimit = 14
        kSolutionLimit = 15
        kInterrupt = 16
        kMemoryLimit = 17

    class HighsSparseMatrix:
        def __init__(self) -> None:
            self.format_: Any = MatrixFormat.kColwise
            self.start_: Any = np.zeros(1, dtype=np.int32)
            self.index_: Any = np.zeros(0, dtype=np.int32)
            self.value_: Any = np.zeros(0, dtype=np.float64)

    class HighsHessian:
        def __init__(self) -> None:
            self.dim_: int = 0
            self.format_: Any = HessianFormat.kTriangular
            self.start_: Any = np.zeros(1, dtype=np.int32)
            self.index_: Any = np.zeros(0, dtype=np.int32)
            self.value_: Any = np.zeros(0, dtype=np.float64)

    class HighsLp:
        def __init__(self) -> None:
            self.num_col_: int = 0
            self.num_row_: int = 0
            self.sense_: Any = ObjSense.kMinimize
            self.col_cost_: Any = np.zeros(0, dtype=np.float64)
            self.col_lower_: Any = np.zeros(0, dtype=np.float64)
            self.col_upper_: Any = np.zeros(0, dtype=np.float64)
            self.row_lower_: Any = np.zeros(0, dtype=np.float64)
            self.row_upper_: Any = np.zeros(0, dtype=np.float64)
            self.a_matrix_: HighsSparseMatrix = HighsSparseMatrix()
            self.integrality_: list[Any] = []

    class HighsModel:
        def __init__(self) -> None:
            self.lp_: HighsLp = HighsLp()
            self.hessian_: HighsHessian = HighsHessian()

    class HighsSolution:
        def __init__(self) -> None:
            self.value_valid: bool = False
            self.dual_valid: bool = False
            self.col_value: list[float] | np.ndarray = []
            self.col_dual: list[float] | np.ndarray = []
            self.row_value: list[float] | np.ndarray = []
            self.row_dual: list[float] | np.ndarray = []

    class HighsInfo:
        def __init__(self) -> None:
            self.simplex_iteration_count: int = 0
            self.ipm_iteration_count: int = 0
            self.qp_iteration_count: int = 0
            self.mip_node_count: int = 0
            self.mip_dual_bound: float = -np.inf
            self.objective_function_value: float = 0.0

    class Highs:
        def __init__(self) -> None:
            self._model: Any = None
            self._result: dict[str, Any] = {}

        def getInfinity(self) -> float:
            return 1.0e200

        def setOptionValue(self, option: str, value: Any) -> None:
            options_store[option] = value

        def passModel(self, model: Any) -> None:
            self._model = model
            models_store.append(model)

        def setSolution(self, solution: HighsSolution) -> None:
            starts_store.append(solution)

        def run(self) -> None:
            self._result = solution_provider(self._model, HighsModelStatus)

        def getModelStatus(self) -> Any:
            return self._result["status"]

        def getSolution(self) -> HighsSolution:
            sol = HighsSolution()
            sol.value_valid = bool(self._result.get("value_valid", True))
            sol.dual_valid = bool(self._result.get("dual_valid", True))
            sol.col_value = self._result.get("col_value", [])
            sol.col_dual = self._result.get("col_dual", [])
            sol.row_value = self._result.get("row_value", [])
            sol.row_dual = self._result.get("row_dual", [])
            return sol

        def getInfo(self) -> HighsInfo:
            info = HighsInfo()
            info.simplex_iteration_count = int(self._result.get("simplex_iters", 3))
            info.ipm_iteration_count = int(self._result.get("ipm_iters", 0))
            info.qp_iteration_count = int(self._result.get("qp_iters", 0))
            info.mip_node_count = int(self._result.get("mip_nodes", 1))
            info.mip_dual_bound = float(self._result.get("mip_dual_bound", -np.inf))
            info.objective_function_value = float(self._result.get("objective", 0.0))
            return info

        def getDualRay(self) -> tuple[int, bool, np.ndarray]:
            ray = self._result.get("dual_ray")
            if ray is None:
                return 0, False, np.empty(0, dtype=np.float64)
            return 0, True, np.asarray(ray, dtype=np.float64)

        def getPrimalRay(self) -> tuple[int, bool, np.ndarray]:
            ray = self._result.get("primal_ray")
            if ray is None:
                return 0, False, np.empty(0, dtype=np.float64)
            return 0, True, np.asarray(ray, dtype=np.float64)

    setattr(module, "ObjSense", ObjSense)
    setattr(module, "MatrixFormat", MatrixFormat)
    setattr(module, "HessianFormat", HessianFormat)
    setattr(module, "HighsVarType", HighsVarType)
    setattr(module, "HighsModelStatus", HighsModelStatus)
    setattr(module, "HighsSparseMatrix", HighsSparseMatrix)
    setattr(module, "HighsHessian", HighsHessian)
    setattr(module, "HighsLp", HighsLp)
    setattr(module, "HighsModel", HighsModel)
    setattr(module, "HighsSolution", HighsSolution)
    setattr(module, "HighsInfo", HighsInfo)
    setattr(module, "Highs", Highs)
    return module


def _install_fake_highspy(
    monkeypatch: pytest.MonkeyPatch,
    *,
    solution_provider: Any,
    recorded_options: dict[str, Any] | None = None,
    recorded_models: list[Any] | None = None,
    recorded_starts: list[Any] | None = None,
) -> None:
    fake = _make_fake_highspy(
        solution_provider=solution_provider,
        recorded_options=recorded_options,
        recorded_models=recorded_models,
        recorded_starts=recorded_starts,
    )
    monkeypatch.setitem(sys.modules, "highspy", fake)
    availability = phx.backends.BackendAvailability(
        capabilities=phx.backends.HIGHS_CAPABILITIES,
        available=True,
        requirement="install phydrax[highs]",
        reason="mocked highspy provider",
        versions=(("highspy", "1.10.0-mock"),),
    )
    monkeypatch.setattr(highs_backend, "highs_availability", lambda: availability)


def test_highs_methods_validate_capabilities_before_provider_import() -> None:
    # HiGHSConvex rejects second-order cones at plan time.
    soc_program = phx.optim.ConicProgram(
        None,
        jnp.asarray([1.0, 0.0], dtype=jnp.float64),
        jnp.eye(2, dtype=jnp.float64),
        jnp.zeros(2, dtype=jnp.float64),
        phx.optim.SecondOrderCone(2),
    )
    with pytest.raises(ValueError, match="zero/nonnegative"):
        phx.optim.plan_convex_program(
            soc_program,
            phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex()),
        )

    # HiGHSMixedInteger rejects quadratic relaxations and reflects determinism via threads == 1.
    qp_mip = phx.optim.MixedIntegerProgram(
        phx.optim.QuadraticProgram(
            jnp.eye(1, dtype=jnp.float64),
            jnp.zeros(1, dtype=jnp.float64),
            bounds=phx.optim.Bounds(0.0, 1.0),
            convexity_evidence="construction",
        ),
        binary_indices=(0,),
    )
    with pytest.raises(ValueError, match="does not support"):
        phx.optim.plan_mixed_integer_program(
            qp_mip,
            phx.optim.MixedIntegerSolvePolicy(phx.optim.HiGHSMixedInteger()),
        )
    assert phx.optim.HiGHSMixedInteger(threads=1).capabilities.deterministic
    assert not phx.optim.HiGHSMixedInteger(threads=2).capabilities.deterministic


def test_mocked_highs_convex_lp_qp_and_conic_pass_independent_kkt_audit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, Any] = {}
    models: list[Any] = []

    # Solve min -x0 - 2*x1 s.t. x0 + x1 <= 2, x0 >= 0, x1 >= 0 -> x=(0, 2)
    # KKT: c = [-1, -2], A = [[1, 1]], b = [2]; dual = 2 (row_dual = -2),
    # lower_dual = [1, 0], upper_dual = [0, 0] (col_dual = [1, 0]).
    def lp_provider(model: Any, statuses: Any) -> dict[str, Any]:
        return {
            "status": statuses.kOptimal,
            "col_value": [0.0, 2.0],
            "row_value": [2.0],
            "row_dual": [-2.0],
            "col_dual": [1.0, 0.0],
            "simplex_iters": 2,
        }

    _install_fake_highspy(
        monkeypatch,
        solution_provider=lp_provider,
        recorded_options=options,
        recorded_models=models,
    )
    lp = phx.optim.LinearProgram(
        jnp.asarray([-1.0, -2.0], dtype=jnp.float64),
        inequality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
        inequality_rhs=jnp.asarray([2.0], dtype=jnp.float64),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    policy = phx.optim.ConvexSolvePolicy(
        phx.optim.HiGHSConvex(presolve=False, threads=1, random_seed=7, time_limit=5.0)
    )
    execution = phx.optim.solve_convex_program(lp, policy=policy)
    result = execution.result
    assert result.valid
    assert int(result.status) == int(phx.optim.ConvexProgramStatus.OPTIMAL)
    assert result.provenance.backend == "highs"
    assert result.provenance.method_id == "highs-convex"
    np.testing.assert_allclose(result.primal, [0.0, 2.0])
    np.testing.assert_allclose(result.objective, -4.0)
    assert options["presolve"] == "off"
    assert options["threads"] == 1
    assert options["random_seed"] == 7
    assert options["time_limit"] == 5.0
    assert options["qp_iteration_limit"] == policy.termination.maximum_steps

    # Convex QP: min 0.5 * (2 x0^2 + 2 x1^2) - 2 x0 - 4 x1 s.t. x0 + x1 = 2
    # Stationarity: 2x0 - 2 + y = 0, 2x1 - 4 + y = 0, x0 + x1 = 2 -> y=1, x0=0.5, x1=1.5
    # HiGHS row_dual = -y = -1.0.
    qp_models: list[Any] = []
    qp_options: dict[str, Any] = {}

    def qp_provider(model: Any, statuses: Any) -> dict[str, Any]:
        return {
            "status": statuses.kOptimal,
            "col_value": [0.5, 1.5],
            "row_value": [2.0],
            "row_dual": [-1.0],
            "col_dual": [0.0, 0.0],
            "simplex_iters": 0,
            "qp_iters": 6,
        }

    _install_fake_highspy(
        monkeypatch,
        solution_provider=qp_provider,
        recorded_options=qp_options,
        recorded_models=qp_models,
    )
    qp = phx.optim.QuadraticProgram(
        jnp.asarray([[2.0, 0.0], [0.0, 2.0]], dtype=jnp.float64),
        jnp.asarray([-2.0, -4.0], dtype=jnp.float64),
        equality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
        equality_rhs=jnp.asarray([2.0], dtype=jnp.float64),
        convexity_evidence="construction",
    )
    qp_policy = phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    qp_result = phx.optim.solve_convex_program(qp, policy=qp_policy).result
    assert qp_result.valid
    assert int(qp_result.status) == int(phx.optim.ConvexProgramStatus.OPTIMAL)
    assert int(qp_result.iterations) == 6
    assert qp_options["qp_iteration_limit"] == qp_policy.termination.maximum_steps
    np.testing.assert_allclose(qp_result.primal, [0.5, 1.5])
    # Verify lower-triangular Hessian was passed to HiGHS.
    passed_hessian = qp_models[-1].hessian_
    assert passed_hessian.dim_ == 2
    reconstructed_tril = sp.csc_matrix(
        (passed_hessian.value_, passed_hessian.index_, passed_hessian.start_),
        shape=(2, 2),
    ).toarray()
    np.testing.assert_allclose(reconstructed_tril, [[2.0, 0.0], [0.0, 2.0]])


def test_mocked_highs_infeasibility_rays_and_adversarial_audit_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Primal infeasible LP: x <= -1, x >= 0. Farkas dual ray: y = 1 (HiGHS row_dual = -1).
    infeasible = phx.optim.ConicProgram(
        None,
        jnp.zeros(1, dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([-1.0], dtype=jnp.float64),
        phx.optim.NonnegativeCone(1),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kInfeasible,
            "dual_ray": [-1.0],
        },
    )
    inf_result = phx.optim.solve_conic_program(
        infeasible,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex()),
    )
    assert int(inf_result.status) == int(phx.optim.ConvexProgramStatus.PRIMAL_INFEASIBLE)
    assert bool(inf_result.certificate.dual_ray_valid)
    assert not bool(inf_result.valid)

    # Adversarial invalid dual ray is refused by independent audit barrier!
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kInfeasible,
            "dual_ray": [0.0],
        },
    )
    bad_inf = phx.optim.solve_conic_program(
        infeasible,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex()),
    )
    assert int(bad_inf.status) != int(phx.optim.ConvexProgramStatus.PRIMAL_INFEASIBLE)
    assert not bool(bad_inf.certificate.dual_ray_valid)

    # Dual infeasible (unbounded) LP: min -x s.t. x >= 0 -> primal ray d = [1.0].
    unbounded = phx.optim.ConicProgram(
        None,
        jnp.asarray([-1.0], dtype=jnp.float64),
        jnp.zeros((0, 1), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.float64),
        phx.optim.NonnegativeCone(0),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kUnbounded,
            "primal_ray": [1.0],
        },
    )
    unb_result = phx.optim.solve_conic_program(
        unbounded,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex()),
    )
    assert int(unb_result.status) == int(phx.optim.ConvexProgramStatus.DUAL_INFEASIBLE)
    assert bool(unb_result.certificate.primal_ray_valid)

    # Adversarial fake "kOptimal" solution violating KKT is refused!
    lp = phx.optim.LinearProgram(
        jnp.asarray([-1.0], dtype=jnp.float64),
        bounds=phx.optim.Bounds(0.0, 1.0),
    )
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "col_value": [0.5],  # Not optimal: violates complementarity!
            "row_value": [],
            "row_dual": [],
            "col_dual": [-1.0],
        },
    )
    corrupted = phx.optim.solve_linear_program(
        lp,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex()),
    )
    assert not bool(corrupted.valid)
    assert int(corrupted.status) != int(phx.optim.ConvexProgramStatus.OPTIMAL)


@pytest.mark.parametrize("vendor_status", ["kOptimal", "kTimeLimit"])
def test_highs_qp_does_not_certify_missing_vendor_solution(
    monkeypatch: pytest.MonkeyPatch, vendor_status: str
) -> None:
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": getattr(statuses, vendor_status),
            "value_valid": False,
            "dual_valid": False,
            "col_value": [0.0],
            "col_dual": [0.0],
        },
    )
    # The placeholder returned without a solution happens to satisfy KKT.
    qp = phx.optim.QuadraticProgram(
        jnp.asarray([[2.0]], dtype=jnp.float64),
        jnp.asarray([0.0], dtype=jnp.float64),
        convexity_evidence="construction",
    )
    result = phx.optim.solve_convex_program(
        qp, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    ).result
    assert not result.valid
    assert int(result.status) != int(phx.optim.ConvexProgramStatus.OPTIMAL)


def test_mocked_highs_mixed_integer_audit_barrier_and_option_forwarding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    options: dict[str, Any] = {}
    starts: list[Any] = []
    program = phx.optim.MixedIntegerProgram(
        phx.optim.LinearProgram(
            jnp.asarray([-2.0, -1.0], dtype=jnp.float64),
            inequality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
            inequality_rhs=jnp.asarray([1.0], dtype=jnp.float64),
            bounds=phx.optim.Bounds(0.0, 1.0),
        ),
        binary_indices=(0, 1),
    )
    policy = phx.optim.MixedIntegerSolvePolicy(
        phx.optim.HiGHSMixedInteger(
            mip_max_nodes=200,
            time_limit=10.0,
            mip_abs_gap=1e-5,
            mip_rel_gap=1e-4,
            presolve=False,
            threads=1,
            random_seed=19,
        )
    )

    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "value_valid": True,
            "col_value": [1.0, 0.0],
            "objective": -2.0,
            "mip_dual_bound": -2.0,
            "mip_nodes": 3,
        },
        recorded_options=options,
        recorded_starts=starts,
    )
    valid_candidate = phx.optim.MixedIntegerCandidate(
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        source_kind="caller",
    )
    invalid_candidate = phx.optim.MixedIntegerCandidate(
        jnp.asarray([0.5, 0.5], dtype=jnp.float64),
        source_kind="caller",
    )
    prepared = phx.optim.prepare_mixed_integer_program(program, policy)
    execution = phx.optim.solve_prepared_mixed_integer_program(
        prepared,
        candidates=(valid_candidate, invalid_candidate),
    )
    result = execution.result
    assert int(result.status) == int(phx.optim.MixedIntegerStatus.OPTIMAL)
    assert result.feasible
    assert result.certificate.provider_solved
    assert result.certificate.proof_kind == "provider-reported"
    assert not result.certified
    assert not result.successful
    np.testing.assert_allclose(result.primal, [1.0, 0.0])
    assert len(starts) == 1
    assert options["threads"] == 1
    assert options["random_seed"] == 19
    assert options["time_limit"] == 10.0
    assert options["mip_abs_gap"] == 1e-5
    assert options["mip_rel_gap"] == 1e-4
    assert options["mip_max_nodes"] == 200
    assert options["presolve"] == "off"

    # Adversarial fractional solution claiming kOptimal must fail certification!
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "value_valid": True,
            "col_value": [0.5, 0.5],
            "objective": -1.5,
            "mip_dual_bound": -2.0,
            "mip_nodes": 1,
        },
    )
    failed = phx.optim.solve_mixed_integer_program(program, policy)
    assert int(failed.status) == int(phx.optim.MixedIntegerStatus.CERTIFICATION_FAILURE)
    assert not failed.feasible
    assert not failed.certificate.provider_solved


def test_mocked_highs_presolve_retry_best_warm_start_and_mip_failure_statuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Convex kUnboundedOrInfeasible under presolve retries with presolve="off"
    # and recovers the exact Farkas dual ray.
    infeasible = phx.optim.ConicProgram(
        None,
        jnp.zeros(1, dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([-1.0], dtype=jnp.float64),
        phx.optim.NonnegativeCone(1),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    convex_opts: dict[str, Any] = {}
    presolve_history: list[str] = []

    def retry_infeasible_provider(model: Any, statuses: Any) -> dict[str, Any]:
        presolve_history.append(str(convex_opts["presolve"]))
        if convex_opts["presolve"] == "on":
            return {"status": statuses.kUnboundedOrInfeasible, "simplex_iters": 1}
        return {
            "status": statuses.kInfeasible,
            "dual_ray": [-1.0],
            "simplex_iters": 2,
        }

    _install_fake_highspy(
        monkeypatch,
        solution_provider=retry_infeasible_provider,
        recorded_options=convex_opts,
    )
    retried_inf = phx.optim.solve_conic_program(
        infeasible,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex(presolve=True)),
    )
    assert presolve_history == ["on", "off"]
    assert int(retried_inf.status) == int(phx.optim.ConvexProgramStatus.PRIMAL_INFEASIBLE)
    assert bool(retried_inf.certificate.dual_ray_valid)
    assert int(retried_inf.iterations) == 3

    # Convex kUnboundedOrInfeasible under presolve retries and recovers primal ray.
    unbounded = phx.optim.ConicProgram(
        None,
        jnp.asarray([-1.0], dtype=jnp.float64),
        jnp.zeros((0, 1), dtype=jnp.float64),
        jnp.zeros((0,), dtype=jnp.float64),
        phx.optim.NonnegativeCone(0),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    unb_opts: dict[str, Any] = {}

    def retry_unbounded_provider(model: Any, statuses: Any) -> dict[str, Any]:
        if unb_opts["presolve"] == "on":
            return {"status": statuses.kUnboundedOrInfeasible, "simplex_iters": 1}
        return {
            "status": statuses.kUnbounded,
            "primal_ray": [1.0],
            "simplex_iters": 4,
        }

    _install_fake_highspy(
        monkeypatch,
        solution_provider=retry_unbounded_provider,
        recorded_options=unb_opts,
    )
    retried_unb = phx.optim.solve_conic_program(
        unbounded,
        policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex(presolve=True)),
    )
    assert int(retried_unb.status) == int(phx.optim.ConvexProgramStatus.DUAL_INFEASIBLE)
    assert bool(retried_unb.certificate.primal_ray_valid)
    assert int(retried_unb.iterations) == 5

    # MILP: best warm-start selection (single call with lowest objective), -1 node clamp,
    # and float32 scalar dtype preservation.
    mip_f32 = phx.optim.MixedIntegerProgram(
        phx.optim.LinearProgram(
            jnp.asarray([-2.0, -1.0], dtype=jnp.float32),
            inequality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float32),
            inequality_rhs=jnp.asarray([1.0], dtype=jnp.float32),
            bounds=phx.optim.Bounds(0.0, 1.0),
        ),
        binary_indices=(0, 1),
    )
    starts: list[Any] = []
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "value_valid": True,
            "col_value": [1.0, 0.0],
            "objective": -2.0,
            "mip_dual_bound": -2.0,
            "mip_nodes": -1,
        },
        recorded_starts=starts,
    )
    worse = phx.optim.MixedIntegerCandidate(
        jnp.asarray([0.0, 1.0], dtype=jnp.float32), source_kind="caller"
    )
    better = phx.optim.MixedIntegerCandidate(
        jnp.asarray([1.0, 0.0], dtype=jnp.float32), source_kind="caller"
    )
    infeasible_cand = phx.optim.MixedIntegerCandidate(
        jnp.asarray([0.5, 0.5], dtype=jnp.float32), source_kind="caller"
    )
    f32_result = phx.optim.solve_mixed_integer_program(
        mip_f32,
        phx.optim.MixedIntegerSolvePolicy(phx.optim.HiGHSMixedInteger()),
        candidates=(worse, better, infeasible_cand),
    )
    assert int(f32_result.status) == int(phx.optim.MixedIntegerStatus.OPTIMAL)
    assert int(f32_result.explored_nodes) == 0
    assert len(starts) == 1
    np.testing.assert_allclose(starts[0].col_value, [1.0, 0.0])
    assert int(f32_result.work.candidates_audited) == 4
    assert int(f32_result.work.candidates_accepted) == 3
    assert f32_result.primal.dtype == jnp.float32
    assert f32_result.objective.dtype == jnp.float32
    assert f32_result.global_lower_bound.dtype == jnp.float32
    assert f32_result.absolute_gap.dtype == jnp.float32
    assert f32_result.relative_gap.dtype == jnp.float32

    # MILP failure statuses: INFEASIBLE, UNBOUNDED, WORK_LIMIT, presolve retry, and
    # unresolved kUnboundedOrInfeasible -> BACKEND_FAILURE with search_complete=False.
    mip_policy_presolve = phx.optim.MixedIntegerSolvePolicy(
        phx.optim.HiGHSMixedInteger(presolve=True)
    )
    mip_policy_no_presolve = phx.optim.MixedIntegerSolvePolicy(
        phx.optim.HiGHSMixedInteger(presolve=False)
    )
    for status_name, expected_status, expected_complete in (
        ("kInfeasible", phx.optim.MixedIntegerStatus.INFEASIBLE, True),
        ("kUnbounded", phx.optim.MixedIntegerStatus.UNBOUNDED, True),
        ("kTimeLimit", phx.optim.MixedIntegerStatus.WORK_LIMIT, False),
    ):
        _install_fake_highspy(
            monkeypatch,
            solution_provider=lambda model, statuses, name=status_name: {
                "status": statuses[name],
                "value_valid": False,
                "mip_nodes": -1,
            },
        )
        res = phx.optim.solve_mixed_integer_program(mip_f32, mip_policy_no_presolve)
        assert int(res.status) == int(expected_status)
        assert bool(res.certificate.search_complete) is expected_complete
        assert int(res.explored_nodes) == 0
        assert not bool(res.feasible)

    # Presolve retry on MILP kUnboundedOrInfeasible resolves to INFEASIBLE.
    mip_retry_opts: dict[str, Any] = {}
    mip_retry_history: list[str] = []

    def mip_retry_provider(model: Any, statuses: Any) -> dict[str, Any]:
        mip_retry_history.append(str(mip_retry_opts["presolve"]))
        if mip_retry_opts["presolve"] == "on":
            return {"status": statuses.kUnboundedOrInfeasible, "value_valid": False}
        return {"status": statuses.kInfeasible, "value_valid": False, "mip_nodes": 0}

    _install_fake_highspy(
        monkeypatch,
        solution_provider=mip_retry_provider,
        recorded_options=mip_retry_opts,
    )
    resolved_mip = phx.optim.solve_mixed_integer_program(mip_f32, mip_policy_presolve)
    assert mip_retry_history == ["on", "off"]
    assert int(resolved_mip.status) == int(phx.optim.MixedIntegerStatus.INFEASIBLE)
    assert bool(resolved_mip.certificate.search_complete)

    # Unresolved kUnboundedOrInfeasible maps to BACKEND_FAILURE with search_complete=False.
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kUnboundedOrInfeasible,
            "value_valid": False,
            "mip_nodes": -1,
        },
    )
    unresolved_mip = phx.optim.solve_mixed_integer_program(mip_f32, mip_policy_presolve)
    assert int(unresolved_mip.status) == int(phx.optim.MixedIntegerStatus.BACKEND_FAILURE)
    assert not bool(unresolved_mip.certificate.search_complete)
    assert not bool(unresolved_mip.feasible)


def test_mocked_highs_nonfinite_inputs_sparse_operators_and_batched_conic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Non-finite convex input is refused before calling HiGHS.
    nonfinite_models: list[Any] = []
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "col_value": [0.0],
        },
        recorded_models=nonfinite_models,
    )
    bad_lp = phx.optim.ConicProgram(
        None,
        jnp.asarray([jnp.nan], dtype=jnp.float64),
        jnp.asarray([[1.0]], dtype=jnp.float64),
        jnp.asarray([1.0], dtype=jnp.float64),
        phx.optim.NonnegativeCone(1),
        bounds=phx.optim.Bounds(0.0, 1.0),
    )
    bad_result = phx.optim.solve_conic_program(
        bad_lp, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    )
    assert nonfinite_models == []
    assert not bool(bad_result.valid)
    assert int(bad_result.status) == int(phx.optim.ConvexProgramStatus.NONFINITE_INPUT)

    # Sparse operator constraints and quadratic Hessian pass exact CSC matrices.
    variables = phx.linalg.ArraySpace((2,), dtype=jnp.float64, space_id="highs-sparse:x")
    constraints = phx.linalg.ArraySpace(
        (1,), dtype=jnp.float64, space_id="highs-sparse:c"
    )
    sparse_a = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            jnp.asarray([0, 1], dtype=jnp.int32),
            jnp.asarray([0, 0], dtype=jnp.int32),
            source_size=2,
            target_size=1,
        ),
        jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        source=variables,
        target=constraints,
    )
    sparse_q = phx.sparse.SparseCoordinateOperator(
        phx.sparse.EdgeRelation(
            jnp.asarray([0, 1], dtype=jnp.int32),
            jnp.asarray([0, 1], dtype=jnp.int32),
            source_size=2,
            target_size=2,
        ),
        jnp.asarray([2.0, 2.0], dtype=jnp.float64),
        source=variables,
        target=variables,
        properties=phx.linalg.OperatorProperties(
            self_adjoint=True,
            positive_semidefinite=True,
            evidence={
                "self_adjoint": "construction",
                "positive_semidefinite": "construction",
            },
        ),
    )
    sparse_models: list[Any] = []
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "col_value": [0.5, 1.5],
            "row_value": [2.0],
            "row_dual": [-1.0],
            "col_dual": [0.0, 0.0],
            "simplex_iters": 0,
            "qp_iters": 3,
        },
        recorded_models=sparse_models,
    )
    sparse_program = phx.optim.ConicProgram(
        sparse_q,
        jnp.asarray([-2.0, -4.0], dtype=jnp.float64),
        sparse_a,
        jnp.asarray([2.0], dtype=jnp.float64),
        phx.optim.ZeroCone(1),
    )
    sparse_result = phx.optim.solve_conic_program(
        sparse_program, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    )
    assert bool(sparse_result.valid)
    np.testing.assert_allclose(sparse_result.primal, [0.5, 1.5])
    assert int(sparse_result.iterations) == 3
    passed_a = sparse_models[-1].lp_.a_matrix_
    np.testing.assert_allclose(
        sp.csc_matrix(
            (passed_a.value_, passed_a.index_, passed_a.start_), shape=(1, 2)
        ).toarray(),
        [[1.0, 1.0]],
    )
    passed_h = sparse_models[-1].hessian_
    np.testing.assert_allclose(
        sp.csc_matrix(
            (passed_h.value_, passed_h.index_, passed_h.start_), shape=(2, 2)
        ).toarray(),
        [[2.0, 0.0], [0.0, 2.0]],
    )

    # Batched ConicProgram (batch_shape = (2,)) solves each case independently.
    batch_program = phx.optim.ConicProgram(
        None,
        jnp.asarray([[-1.0, -2.0], [-3.0, -1.0]], dtype=jnp.float64),
        jnp.asarray([[[1.0, 1.0]], [[1.0, 1.0]]], dtype=jnp.float64),
        jnp.asarray([[2.0], [4.0]], dtype=jnp.float64),
        phx.optim.NonnegativeCone(1),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )

    def batched_provider(model: Any, statuses: Any) -> dict[str, Any]:
        rhs_val = float(model.lp_.row_upper_[0])
        if rhs_val < 3.0:
            return {
                "status": statuses.kOptimal,
                "col_value": [0.0, 2.0],
                "row_value": [2.0],
                "row_dual": [-2.0],
                "col_dual": [1.0, 0.0],
                "simplex_iters": 2,
            }
        return {
            "status": statuses.kOptimal,
            "col_value": [4.0, 0.0],
            "row_value": [4.0],
            "row_dual": [-3.0],
            "col_dual": [0.0, 2.0],
            "simplex_iters": 3,
        }

    _install_fake_highspy(monkeypatch, solution_provider=batched_provider)
    batch_result = phx.optim.solve_conic_program(
        batch_program, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    )
    assert batch_result.primal.shape == (2, 2)
    assert np.all(np.asarray(batch_result.valid))
    np.testing.assert_allclose(batch_result.primal, [[0.0, 2.0], [4.0, 0.0]])
    np.testing.assert_allclose(batch_result.objective, [-4.0, -12.0])
    np.testing.assert_array_equal(batch_result.iterations, [2, 3])


def test_live_highs_lp_qp_and_milp_when_installed() -> None:
    if not phx.backends.highs_availability().available:
        pytest.skip("highspy is not installed in this environment.")

    lp = phx.optim.LinearProgram(
        jnp.asarray([-1.0, -2.0], dtype=jnp.float64),
        inequality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
        inequality_rhs=jnp.asarray([2.0], dtype=jnp.float64),
        bounds=phx.optim.Bounds(0.0, jnp.inf),
    )
    lp_result = phx.optim.solve_linear_program(
        lp, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    )
    assert lp_result.valid
    np.testing.assert_allclose(lp_result.primal, [0.0, 2.0], atol=1e-6)

    qp = phx.optim.QuadraticProgram(
        jnp.asarray([[2.0, 0.0], [0.0, 2.0]], dtype=jnp.float64),
        jnp.asarray([-2.0, -4.0], dtype=jnp.float64),
        equality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
        equality_rhs=jnp.asarray([2.0], dtype=jnp.float64),
        convexity_evidence="construction",
    )
    qp_result = phx.optim.solve_convex_program(
        qp, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    ).result
    assert qp_result.valid
    np.testing.assert_allclose(qp_result.primal, [0.5, 1.5], atol=1e-6)

    milp = phx.optim.MixedIntegerProgram(
        phx.optim.LinearProgram(
            jnp.asarray([-1.0], dtype=jnp.float64),
            bounds=phx.optim.Bounds(0.0, 1.0),
        ),
        binary_indices=(0,),
    )
    mip_result = phx.optim.solve_mixed_integer_program(
        milp,
        phx.optim.MixedIntegerSolvePolicy(phx.optim.HiGHSMixedInteger()),
    )
    assert int(mip_result.status) == int(phx.optim.MixedIntegerStatus.OPTIMAL)
    assert mip_result.feasible
    assert mip_result.certificate.proof_kind == "provider-reported"
    assert mip_result.primal[0] == 1.0


def test_live_highs_qp_stabilization_preserves_singular_objective() -> None:
    if not phx.backends.highs_availability().available:
        pytest.skip("highspy is not installed in this environment.")

    # The objective only depends on x + y. A bounded nullspace direction
    # makes both the bias and disabled vendor stabilization visible.
    qp = phx.optim.QuadraticProgram(
        jnp.asarray([[2.0, 2.0], [2.0, 2.0]], dtype=jnp.float64),
        jnp.asarray([-2.0, -2.0], dtype=jnp.float64),
        equality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
        equality_rhs=jnp.asarray([2.0], dtype=jnp.float64),
        bounds=phx.optim.Bounds(0.0, 4.0),
        convexity_evidence="construction",
    )
    qp_result = phx.optim.solve_convex_program(
        qp, policy=phx.optim.ConvexSolvePolicy(phx.optim.HiGHSConvex())
    ).result
    assert qp_result.valid
    np.testing.assert_allclose(qp_result.primal.sum(), 2.0, atol=1e-12)
    np.testing.assert_allclose(qp_result.equality_dual, [-2.0], atol=1e-12)


@pytest.mark.parametrize(("absolute", "relative"), [(5.0, 0.0), (0.0, 0.5)])
def test_highs_mip_gap_is_not_completed_search(
    monkeypatch: pytest.MonkeyPatch, absolute: float, relative: float
) -> None:
    # The provider reports kOptimal after accepting the incumbent gap, even
    # though selecting the first variable instead improves the objective.
    _install_fake_highspy(
        monkeypatch,
        solution_provider=lambda model, statuses: {
            "status": statuses.kOptimal,
            "col_value": [0.0, 1.0],
            "objective": -11.0,
            "mip_dual_bound": -13.0,
        },
    )
    program = phx.optim.MixedIntegerProgram(
        phx.optim.LinearProgram(
            jnp.asarray([-13.0, -11.0], dtype=jnp.float64),
            inequality_matrix=jnp.asarray([[1.0, 1.0]], dtype=jnp.float64),
            inequality_rhs=jnp.asarray([1.0], dtype=jnp.float64),
            bounds=phx.optim.Bounds(0.0, 1.0),
        ),
        binary_indices=(0, 1),
    )
    result = phx.optim.solve_mixed_integer_program(
        program,
        phx.optim.MixedIntegerSolvePolicy(
            phx.optim.HiGHSMixedInteger(mip_abs_gap=absolute, mip_rel_gap=relative)
        ),
    )
    assert int(result.status) == int(phx.optim.MixedIntegerStatus.GAP_REACHED)
    assert result.feasible
    assert not result.certificate.search_complete
    assert not result.certificate.provider_solved
    assert float(result.absolute_gap) == 2.0
