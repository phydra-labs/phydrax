#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Law-bound multi-stage compiled execution pipelines for finance workloads."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, final

import equinox as eqx

from ..._fingerprint import canonical_fingerprint
from ..._frozendict import frozendict
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...execution import (
    CompiledPipelinePlan,
    execute_compiled_pipeline,
    PipelineStepEvidence,
    prepare_compiled_pipeline,
    PreparedCompiledPipeline,
)
from ...typing import checked
from ..core import FinanceEvidenceBinding, FinancialLaw


@final
class FinancePipelineSpec(StrictModule, NonTrainableState):
    """Explicit law, evidence, and latency-budget binding over a compiled DAG."""

    plan: CompiledPipelinePlan
    law: FinancialLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    latency_budget_ns: int | None = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        plan: CompiledPipelinePlan,
        *,
        law: FinancialLaw,
        evidence: FinanceEvidenceBinding,
        latency_budget_ns: int | None = None,
        live_trading: bool = False,
    ) -> None:
        if not isinstance(live_trading, bool):
            raise TypeError("live_trading must be a boolean.")
        if live_trading:
            raise ValueError(
                "Finance compiled pipelines do not authorize live_trading=True."
            )
        if not (
            evidence.data_evidence_ids
            and evidence.model_evidence_ids
            and evidence.numerical_evidence_ids
            and evidence.use_evidence_ids
        ):
            raise ValueError(
                "Finance compiled pipelines require non-empty data, model, numerical, and use evidence bindings."
            )
        budget: int | None = None
        if latency_budget_ns is not None:
            if isinstance(latency_budget_ns, bool) or not isinstance(
                latency_budget_ns, int
            ):
                raise TypeError("latency_budget_ns must be an integer or None.")
            if latency_budget_ns <= 0:
                raise ValueError("latency_budget_ns must be strictly positive.")
            budget = latency_budget_ns
        self.plan = plan
        self.law = law
        self.evidence = evidence
        self.latency_budget_ns = budget
        self.live_trading = False
        self.spec_id = canonical_fingerprint(
            {
                "kind": "finance-pipeline-spec",
                "pipeline_id": plan.pipeline_id,
                "execution_mode": plan.execution_mode,
                "law_id": law.law_id,
                "evidence_binding_id": evidence.binding_id,
                "latency_budget_ns": budget,
            }
        )


@final
class PreparedFinancePipeline(StrictModule, NonTrainableState):
    """Warmed compiled pipeline bound to its finance law and evidence plane."""

    spec: FinancePipelineSpec
    prepared: PreparedCompiledPipeline
    prepared_id: str = eqx.field(static=True)


@final
class FinancePipelineExecutionResult(StrictModule):
    """Stage outputs, step latency telemetry, and law provenance from one run."""

    outputs: frozendict[str, Any]
    step_evidence: PipelineStepEvidence = eqx.field(static=True)
    within_latency_budget: bool = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    pipeline_id: str = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True, default=False)


@checked
def prepare_finance_pipeline(
    spec: FinancePipelineSpec,
    /,
    *,
    warmup_inputs: Mapping[str, Any] | None = None,
    warmup_params: Mapping[str, Any] | None = None,
) -> PreparedFinancePipeline:
    """Prepare and optionally warm up a compiled finance execution pipeline."""

    prepared = prepare_compiled_pipeline(
        spec.plan,
        warmup_inputs=warmup_inputs,
        warmup_params=warmup_params,
    )
    prepared_id = canonical_fingerprint(
        {
            "kind": "prepared-finance-pipeline",
            "spec_id": spec.spec_id,
            "prepared_id": prepared.prepared_id,
        }
    )
    return PreparedFinancePipeline(spec=spec, prepared=prepared, prepared_id=prepared_id)


@checked
def execute_finance_pipeline(
    prepared: PreparedFinancePipeline,
    inputs: Mapping[str, Any],
    /,
    *,
    dynamic_params: Mapping[str, Any] | None = None,
    step_index: int = 0,
) -> FinancePipelineExecutionResult:
    """Execute one prepared finance pipeline step and audit its latency budget."""

    if isinstance(step_index, bool) or not isinstance(step_index, int):
        raise TypeError("step_index must be an integer.")
    if step_index < 0:
        raise ValueError("step_index must be non-negative.")
    outputs, evidence = execute_compiled_pipeline(
        prepared.prepared,
        inputs,
        dynamic_params=dynamic_params,
        step_index=step_index,
    )
    budget = prepared.spec.latency_budget_ns
    within_budget = (not evidence.overrun) and (
        True if budget is None else evidence.elapsed_ns <= budget
    )
    return FinancePipelineExecutionResult(
        outputs=frozendict(outputs),
        step_evidence=evidence,
        within_latency_budget=within_budget,
        law_id=prepared.spec.law.law_id,
        pipeline_id=prepared.spec.plan.pipeline_id,
        live_trading=False,
    )


__all__ = [
    "FinancePipelineExecutionResult",
    "FinancePipelineSpec",
    "PreparedFinancePipeline",
    "execute_finance_pipeline",
    "prepare_finance_pipeline",
]
