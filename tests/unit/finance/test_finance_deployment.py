#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from phydrax._strict import StrictModule
from phydrax.backends._types import BackendUnavailableError
from phydrax.execution import CompiledPipelinePlan, PipelineEdgeSpec, PipelineStageSpec
from phydrax.export import tensorrt_availability
from phydrax.finance.core import FinanceEvidenceBinding, PricingLaw
from phydrax.finance.deployment import (
    execute_finance_pipeline,
    export_finance_callable,
    FinanceDeploymentSpec,
    FinanceExportParityEvidence,
    FinancePipelineSpec,
    load_finance_artifact,
    prepare_finance_pipeline,
)
from phydrax.finance.models import BlackScholesModel
from phydrax.finance.valuation import evaluate_black_scholes_european


class _CallbackFreeCallPricer(StrictModule):
    """Pure device Black-Scholes kernel returning (price, valid_mask) without host callbacks."""

    volatility: Array
    rate: Array
    maturity: Array

    def __call__(self, spots: Array, strikes: Array) -> tuple[Array, Array]:
        valid = (
            (spots > 0.0) & (strikes > 0.0) & jnp.isfinite(spots) & jnp.isfinite(strikes)
        )
        ones = jnp.ones_like(spots)
        safe_s = jax.lax.select(valid, spots, ones)
        safe_k = jax.lax.select(valid, strikes, ones)
        sqrt_t = jnp.sqrt(self.maturity)
        vol_t = self.volatility * sqrt_t
        d1 = (
            jnp.log(safe_s / safe_k)
            + (self.rate + 0.5 * self.volatility**2) * self.maturity
        ) / vol_t
        d2 = d1 - vol_t
        inv_sqrt2 = jnp.asarray(0.7071067811865475, dtype=jnp.float64)
        n_d1 = 0.5 * (1.0 + jax.lax.erf(d1 * inv_sqrt2))
        n_d2 = 0.5 * (1.0 + jax.lax.erf(d2 * inv_sqrt2))
        price = safe_s * n_d1 - safe_k * jnp.exp(-self.rate * self.maturity) * n_d2
        nans = jnp.full_like(spots, jnp.nan)
        return jax.lax.select(valid, price, nans), valid


def _make_pricer(vol: float) -> _CallbackFreeCallPricer:
    return _CallbackFreeCallPricer(
        jnp.asarray(vol, dtype=jnp.float64),
        jnp.asarray(0.03, dtype=jnp.float64),
        jnp.asarray(1.0, dtype=jnp.float64),
    )


def _law() -> PricingLaw:
    return PricingLaw(
        "synthetic-deploy-q",
        "authored synthetic deployment law",
        "spot-strike-layout",
        "synthetic-filtration",
        "synthetic-q",
        "synthetic-money-market",
        "uncollateralized",
    )


def _evidence() -> FinanceEvidenceBinding:
    return FinanceEvidenceBinding(
        ("synthetic-data",),
        ("synthetic-model",),
        ("synthetic-numerical",),
        ("synthetic-deployment-test",),
    )


def test_stablehlo_export_and_parity() -> None:
    pricer = _make_pricer(0.22)
    spots = jnp.asarray([95.0, 100.0, 105.0], dtype=jnp.float64)
    strikes = jnp.asarray([100.0, 100.0, 100.0], dtype=jnp.float64)
    analytic_ref = evaluate_black_scholes_european(
        BlackScholesModel(0.22), spots, strikes, 1.0, 0.03
    ).value
    np.testing.assert_allclose(
        np.asarray(pricer(spots, strikes)[0]), np.asarray(analytic_ref), rtol=1.0e-12
    )
    spec = FinanceDeploymentSpec(
        deployment_id="synthetic-bs-stablehlo",
        target="stablehlo",
        law=_law(),
        evidence=_evidence(),
        input_names=("spots", "strikes"),
        output_names=("present_values", "valid"),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    artifact = export_finance_callable(pricer, (spots, strikes), spec)
    assert artifact.target == "stablehlo"
    assert artifact.stablehlo_mlir is not None
    assert "func.func" in artifact.stablehlo_mlir
    assert bool(artifact.parity.passed)
    assert float(artifact.parity.maximum_absolute_error) <= 1.0e-12
    with pytest.raises(ValueError, match="StableHLO"):
        load_finance_artifact(artifact)


class _SVISurfaceKernel(StrictModule):
    """Pure single-entry-function SVI implied-volatility kernel for IREE export."""

    level: Array
    slope: Array
    correlation: Array
    center: Array
    width: Array
    expiry: Array

    def __call__(self, log_moneyness: Array) -> Array:
        shifted = log_moneyness - self.center
        total_var = self.level + self.slope * (
            self.correlation * shifted + jnp.sqrt(shifted**2 + self.width**2)
        )
        return jnp.sqrt(total_var / self.expiry)


def test_iree_export_reload_and_parity(tmp_path: Path) -> None:
    kernel = _SVISurfaceKernel(
        level=jnp.asarray(0.02, dtype=jnp.float64),
        slope=jnp.asarray(0.15, dtype=jnp.float64),
        correlation=jnp.asarray(-0.4, dtype=jnp.float64),
        center=jnp.asarray(0.01, dtype=jnp.float64),
        width=jnp.asarray(0.2, dtype=jnp.float64),
        expiry=jnp.asarray(0.5, dtype=jnp.float64),
    )
    strikes = jnp.asarray([-0.3, -0.1, 0.0, 0.1, 0.3], dtype=jnp.float64)
    spec = FinanceDeploymentSpec(
        deployment_id="synthetic-svi-iree",
        target="iree",
        law=_law(),
        evidence=_evidence(),
        input_names=("log_moneyness",),
        output_names=("implied_volatility",),
        rtol=1.0e-6,
        atol=1.0e-8,
    )
    artifact = export_finance_callable(
        kernel, (strikes,), spec, path=tmp_path / "svi_surface"
    )
    assert artifact.target == "iree"
    assert bool(artifact.parity.passed)
    executable = load_finance_artifact(artifact)
    out = np.asarray(executable(np.asarray(strikes)))
    ref = np.asarray(kernel(strikes))
    np.testing.assert_allclose(out, ref, rtol=1.0e-6, atol=1.0e-8)


def test_tensorrt_export_refuses_cleanly_when_unavailable(tmp_path: Path) -> None:
    if tensorrt_availability().available:
        pytest.skip("TensorRT is available on this host.")
    pricer = _make_pricer(0.20)
    spots = jnp.asarray([100.0], dtype=jnp.float64)
    strikes = jnp.asarray([100.0], dtype=jnp.float64)
    spec = FinanceDeploymentSpec(
        deployment_id="synthetic-bs-trt",
        target="tensorrt",
        law=_law(),
        evidence=_evidence(),
        input_names=("spots", "strikes"),
        output_names=("present_values", "valid"),
    )
    with pytest.raises(BackendUnavailableError):
        export_finance_callable(pricer, (spots, strikes), spec, path=tmp_path / "bs_trt")


def test_finance_compiled_pipeline_execution_and_non_claims() -> None:
    with pytest.raises(ValueError, match="live_trading"):
        FinanceDeploymentSpec(
            deployment_id="illegal-live",
            target="stablehlo",
            law=_law(),
            evidence=_evidence(),
            input_names=("x",),
            output_names=("y",),
            live_trading=True,
        )

    def stage_scale(x: Array, params: Array | None) -> Array:
        scale = jnp.asarray(1.0, dtype=jnp.float64) if params is None else params
        return x * scale

    def stage_payoff(spots: Array, _params: Array | None) -> Array:
        return jnp.maximum(spots - 100.0, 0.0)

    plan = CompiledPipelinePlan(
        "synthetic-payoff-pipeline",
        (
            PipelineStageSpec(
                "scale",
                fn=stage_scale,
                estimated_latency_ns=1_000_000,
            ),
            PipelineStageSpec(
                "payoff",
                fn=stage_payoff,
                estimated_latency_ns=1_000_000,
            ),
        ),
        (PipelineEdgeSpec("scale-to-payoff", "scale", "payoff"),),
        execution_mode="eager-jax",
    )
    spec = FinancePipelineSpec(
        plan,
        law=_law(),
        evidence=_evidence(),
        latency_budget_ns=5_000_000_000,
    )
    x = jnp.asarray([95.0, 100.0, 110.0], dtype=jnp.float64)
    prepared = prepare_finance_pipeline(
        spec,
        warmup_inputs={"scale": x},
        warmup_params={"scale": jnp.asarray(1.02, dtype=jnp.float64)},
    )
    result = execute_finance_pipeline(
        prepared,
        {"scale": x},
        dynamic_params={"scale": jnp.asarray(1.05, dtype=jnp.float64)},
        step_index=1,
    )
    expected = jnp.maximum(x * 1.05 - 100.0, 0.0)
    np.testing.assert_allclose(np.asarray(result.outputs["payoff"]), np.asarray(expected))
    assert result.within_latency_budget
    assert result.law_id == "synthetic-deploy-q"
    assert result.live_trading is False


def test_deployment_and_pipeline_hardening_contracts(tmp_path: Path) -> None:
    # 1) Non-bool live_trading raises TypeError on both FinanceDeploymentSpec and FinancePipelineSpec.
    for bad_flag in (1, "no"):
        with pytest.raises(TypeError, match="live_trading"):
            FinanceDeploymentSpec(
                deployment_id="bad-flag-export",
                target="stablehlo",
                law=_law(),
                evidence=_evidence(),
                input_names=("x",),
                output_names=("y",),
                live_trading=bad_flag,  # ty: ignore[invalid-argument-type]
            )

    def _stage_id(x: Array, _params: Array | None) -> Array:
        return x

    base_plan = CompiledPipelinePlan(
        "synthetic-hardening-pipeline",
        (PipelineStageSpec("id", fn=_stage_id, estimated_latency_ns=1_000_000),),
        (),
        execution_mode="eager-jax",
    )
    for bad_flag in (1, "no"):
        with pytest.raises(TypeError, match="live_trading"):
            FinancePipelineSpec(
                base_plan,
                law=_law(),
                evidence=_evidence(),
                live_trading=bad_flag,  # ty: ignore[invalid-argument-type]
            )

    # 2) Incomplete FinanceEvidenceBinding is refused; distinct evidence changes artifact_id / spec_id.
    incomplete_evidence = FinanceEvidenceBinding(("d",), (), ("n",), ("u",))
    with pytest.raises(ValueError, match="evidence"):
        FinanceDeploymentSpec(
            deployment_id="incomplete-evidence",
            target="stablehlo",
            law=_law(),
            evidence=incomplete_evidence,
            input_names=("x",),
            output_names=("y",),
        )
    with pytest.raises(ValueError, match="evidence"):
        FinancePipelineSpec(base_plan, law=_law(), evidence=incomplete_evidence)

    other_evidence = FinanceEvidenceBinding(("d2",), ("m2",), ("n2",), ("u2",))
    pipe_a = FinancePipelineSpec(base_plan, law=_law(), evidence=_evidence())
    pipe_b = FinancePipelineSpec(base_plan, law=_law(), evidence=other_evidence)
    assert pipe_a.spec_id != pipe_b.spec_id

    pricer = _make_pricer(0.22)
    spots = jnp.asarray([100.0], dtype=jnp.float64)
    strikes = jnp.asarray([100.0], dtype=jnp.float64)
    art_a = export_finance_callable(
        pricer,
        (spots, strikes),
        FinanceDeploymentSpec(
            deployment_id="ev-id-check",
            target="stablehlo",
            law=_law(),
            evidence=_evidence(),
            input_names=("spots", "strikes"),
            output_names=("pv", "valid"),
        ),
    )
    art_b = export_finance_callable(
        pricer,
        (spots, strikes),
        FinanceDeploymentSpec(
            deployment_id="ev-id-check",
            target="stablehlo",
            law=_law(),
            evidence=other_evidence,
            input_names=("spots", "strikes"),
            output_names=("pv", "valid"),
        ),
    )
    assert art_a.artifact_id != art_b.artifact_id

    # 3) Zero-size outputs succeed without empty-array max crash; NaN parity fails closed.
    class _ScaleKernel(StrictModule):
        def __call__(self, x: Array) -> Array:
            return x * 2.0

    class _NaNKernel(StrictModule):
        def __call__(self, x: Array) -> Array:
            return jnp.full_like(x, jnp.nan)

    empty_x = jnp.zeros((0,), dtype=jnp.float64)
    empty_art = export_finance_callable(
        _ScaleKernel(),
        (empty_x,),
        FinanceDeploymentSpec(
            deployment_id="empty-out-check",
            target="stablehlo",
            law=_law(),
            evidence=_evidence(),
            input_names=("x",),
            output_names=("y",),
        ),
    )
    assert bool(empty_art.parity.passed)
    assert float(empty_art.parity.maximum_absolute_error) == 0.0

    with pytest.raises(ValueError, match="parity"):
        export_finance_callable(
            _NaNKernel(),
            (jnp.asarray([1.0], dtype=jnp.float64),),
            FinanceDeploymentSpec(
                deployment_id="nan-parity-fail",
                target="stablehlo",
                law=_law(),
                evidence=_evidence(),
                input_names=("x",),
                output_names=("y",),
            ),
        )

    # Failed parity artifact is refused at load_finance_artifact boundary.
    kernel = _SVISurfaceKernel(
        level=jnp.asarray(0.02, dtype=jnp.float64),
        slope=jnp.asarray(0.15, dtype=jnp.float64),
        correlation=jnp.asarray(-0.4, dtype=jnp.float64),
        center=jnp.asarray(0.01, dtype=jnp.float64),
        width=jnp.asarray(0.2, dtype=jnp.float64),
        expiry=jnp.asarray(0.5, dtype=jnp.float64),
    )
    k_vec = jnp.asarray([-0.1, 0.0, 0.1], dtype=jnp.float64)
    iree_art = export_finance_callable(
        kernel,
        (k_vec,),
        FinanceDeploymentSpec(
            deployment_id="iree-parity-load-check",
            target="iree",
            law=_law(),
            evidence=_evidence(),
            input_names=("k",),
            output_names=("iv",),
        ),
        path=tmp_path / "svi_parity_check",
    )
    bad_parity = FinanceExportParityEvidence(
        maximum_absolute_error=jnp.asarray(1.0, dtype=jnp.float64),
        maximum_relative_error=jnp.asarray(1.0, dtype=jnp.float64),
        rtol=1.0e-5,
        atol=1.0e-7,
        passed=jnp.asarray(False, dtype=jnp.bool_),
        checked_outputs=1,
    )
    tampered = eqx.tree_at(lambda a: a.parity, iree_art, bad_parity)
    with pytest.raises(ValueError, match="parity"):
        load_finance_artifact(tampered)

    # 4) execute_finance_pipeline validates step_index (rejects negative and bool).
    x_pipe = jnp.asarray([1.0, 2.0], dtype=jnp.float64)
    prepared_pipe = prepare_finance_pipeline(pipe_a, warmup_inputs={"id": x_pipe})
    with pytest.raises(ValueError, match="step_index"):
        execute_finance_pipeline(prepared_pipe, {"id": x_pipe}, step_index=-1)
    with pytest.raises(TypeError, match="step_index"):
        execute_finance_pipeline(prepared_pipe, {"id": x_pipe}, step_index=True)
