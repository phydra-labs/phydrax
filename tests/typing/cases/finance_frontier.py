"""Static typing contracts for frontier quantitative finance public surfaces."""

from __future__ import annotations

from typing import assert_type

import jax
import jax.numpy as jnp

from phydrax._execution_pipeline import CompiledPipelinePlan
from phydrax.finance.arbitrage import (
    BoundKind,
    CapacitatedArbitrageResult,
    decompose_pricing_graph_hodge,
    extract_capacitated_graph_arbitrage,
    HodgePricingDecomposition,
    MomentArbitrageProblem,
    RelativePricingGraph,
    solve_sos_model_free_bounds,
    SOSArbitrageBoundResult,
)
from phydrax.finance.calibration import (
    CalibratedGreekRoute,
    JointIndexVolatilityCalibrationPlan,
    JointVolModelKind,
    SignatureEvaluationMode,
)
from phydrax.finance.core import FinanceEvidenceBinding, PhysicalLaw, PricingLaw
from phydrax.finance.deployment import (
    FinanceDeploymentSpec,
    FinanceExportTarget,
    FinancePipelineSpec,
    prepare_finance_pipeline,
    PreparedFinancePipeline,
)
from phydrax.finance.econometrics import (
    CPCVPlan,
    IndexWalkForwardPlan,
    RIECleaningDefinition,
    SequentialTestSpec,
    StreamingSignatureEncoder,
    walk_forward_splits,
    WalkForwardSplit,
)
from phydrax.finance.execution import (
    CrowdingEquilibriumMode,
    MultiAssetTransientPropagator,
)
from phydrax.finance.models import (
    PathDependentVolatilityModel,
    RoughBergomiModel,
    SignatureVolatilityModel,
)
from phydrax.finance.portfolio import (
    DifferentiablePortfolioLayer,
    PortfolioProblem,
    PowerImpactTerm,
    prepare_differentiable_portfolio,
    WassersteinDROObjective,
)
from phydrax.finance.qualification import (
    causal_finance_support,
    create_reusable_holdout,
    deployment_support,
    ReusableHoldoutLedger,
    ReusableHoldoutSpec,
    ThresholdoutMechanism,
    validation_support,
)
from phydrax.finance.risk import (
    ConformalMode,
    FinancialConformalPlan,
    RareEventSamplerKind,
)
from phydrax.finance.valuation import (
    CubatureRecombinationMode,
    CubatureValuationPlan,
    TensorPDEValuationPlan,
)
from phydrax.privacy import PrivacyBudget, PrivateDataScope
from phydrax.qualification import SupportTuple
from phydrax.stochastic import SumOfExponentialsHawkesProcess


def positive_contracts(
    graph: RelativePricingGraph,
    sos_problem: MomentArbitrageProblem,
    law: PhysicalLaw,
    pricing_law: PricingLaw,
    evidence: FinanceEvidenceBinding,
    plan: CompiledPipelinePlan,
    scope: PrivateDataScope,
    budget: PrivacyBudget,
    portfolio_problem: PortfolioProblem,
) -> None:
    target: FinanceExportTarget = "stablehlo"
    dep_spec = FinanceDeploymentSpec(
        deployment_id="ty-dep",
        target=target,
        law=law,
        evidence=evidence,
        input_names=("x",),
        output_names=("y",),
    )
    assert_type(dep_spec.target, FinanceExportTarget)

    pipe_spec = FinancePipelineSpec(plan, law=law, evidence=evidence)
    prepared = prepare_finance_pipeline(pipe_spec)
    assert_type(prepared, PreparedFinancePipeline)

    hodge = decompose_pricing_graph_hodge(graph)
    assert_type(hodge, HodgePricingDecomposition)
    flow = extract_capacitated_graph_arbitrage(graph)
    assert_type(flow, CapacitatedArbitrageResult)

    sos = solve_sos_model_free_bounds(sos_problem, evidence)
    assert_type(sos, SOSArbitrageBoundResult)

    def _accept_bound(kind: BoundKind) -> BoundKind:
        return kind

    assert_type(_accept_bound("upper"), BoundKind)

    wf_plan = IndexWalkForwardPlan(10, 2, step=2, embargo=1)
    splits = walk_forward_splits(20, wf_plan)
    assert_type(splits, tuple[WalkForwardSplit, ...])

    cpcv = CPCVPlan(n_groups=6, n_test_groups=2, embargo_bars=1)
    assert_type(cpcv, CPCVPlan)
    seq_spec = SequentialTestSpec(law, null_mean=0.0, alpha=0.05, method="ons")
    assert_type(seq_spec, SequentialTestSpec)
    sig_enc = StreamingSignatureEncoder(2, depth=2)
    assert_type(sig_enc, StreamingSignatureEncoder)
    rie_def = RIECleaningDefinition()
    assert_type(rie_def, RIECleaningDefinition)

    # Joint rough/signature volatility calibration & models
    joint_kind: JointVolModelKind = "signature_vol"
    sig_mode: SignatureEvaluationMode = "cubature"
    cal_plan = JointIndexVolatilityCalibrationPlan(
        joint_kind,
        pricing_law,
        signature_mode=sig_mode,
    )
    assert_type(cal_plan.model_kind, JointVolModelKind)

    def _accept_greek_route(route: CalibratedGreekRoute) -> CalibratedGreekRoute:
        return route

    assert_type(_accept_greek_route("implicit_stationarity"), CalibratedGreekRoute)

    rberg = RoughBergomiModel(
        0.12,
        1.4,
        -0.75,
        jnp.asarray([0.0, 1.0], dtype=jnp.float64),
        jnp.asarray([0.04, 0.04], dtype=jnp.float64),
    )
    assert_type(rberg, RoughBergomiModel)
    sig_vol = SignatureVolatilityModel(
        jnp.asarray([0.2, 0.02, -0.04], dtype=jnp.float64),
        depth=1,
        noise_dimension=1,
        correlation=-0.6,
    )
    assert_type(sig_vol, SignatureVolatilityModel)
    pdv = PathDependentVolatilityModel(0.06, 0.04, 0.25)
    assert_type(pdv, PathDependentVolatilityModel)

    # Portfolio frontier contracts
    power = PowerImpactTerm(jnp.asarray([0.1, 0.2], dtype=jnp.float64), exponent=1.5)
    assert_type(power, PowerImpactTerm)
    dro = WassersteinDROObjective(0.05, risk_weight=1.0)
    assert_type(dro, WassersteinDROObjective)
    diff_layer = prepare_differentiable_portfolio(portfolio_problem, mode="qp_implicit")
    assert_type(diff_layer, DifferentiablePortfolioLayer)

    # Execution, risk, valuation frontier contracts
    def _accept_crowding(mode: CrowdingEquilibriumMode) -> CrowdingEquilibriumMode:
        return mode

    assert_type(_accept_crowding("feedback_nash"), CrowdingEquilibriumMode)
    prop = MultiAssetTransientPropagator(
        jnp.asarray([[[0.2]]], dtype=jnp.float64),
        jnp.asarray([1.5], dtype=jnp.float64),
        temporary_impact=jnp.asarray([[0.05]], dtype=jnp.float64),
        model_id="ty-prop",
    )
    assert_type(prop, MultiAssetTransientPropagator)
    conf_mode: ConformalMode = "adaptive_aci"
    conf_plan = FinancialConformalPlan(law, alpha=0.1, mode=conf_mode)
    assert_type(conf_plan, FinancialConformalPlan)

    def _accept_sampler(kind: RareEventSamplerKind) -> RareEventSamplerKind:
        return kind

    assert_type(_accept_sampler("retis"), RareEventSamplerKind)
    recomb: CubatureRecombinationMode = "moment_recombine"
    cub_plan = CubatureValuationPlan(pricing_law, time_steps=4, recombination_mode=recomb)
    assert_type(cub_plan, CubatureValuationPlan)
    qtt_plan = TensorPDEValuationPlan((16,), ((-2.0, 2.0),), time_steps=8)
    assert_type(qtt_plan, TensorPDEValuationPlan)

    mech: ThresholdoutMechanism = "laplace"
    holdout_spec = ReusableHoldoutSpec(
        scope,
        budget,
        mechanism=mech,
        threshold=0.05,
        noise_scale=0.02,
    )
    ledger = create_reusable_holdout(
        jnp.zeros((8,), dtype=jnp.float64),
        holdout_spec,
        key=jax.random.key(0),
    )
    assert_type(ledger, ReusableHoldoutLedger)

    sup_dep = deployment_support(
        "static-abi",
        export_target="stablehlo",
        pipeline_execution="eager-jax",
        parity_certified=True,
    )
    sup_causal = causal_finance_support(
        "impact-deconfounding",
        estimator="aipw",
        law="physical",
        identifiable=True,
    )
    sup_val = validation_support(
        "cpcv",
        method="cpcv-pbo",
        physical_law="synthetic-p",
        budget_governed=True,
    )
    assert_type(sup_dep, SupportTuple)
    assert_type(sup_causal, SupportTuple)
    assert_type(sup_val, SupportTuple)

    soe = SumOfExponentialsHawkesProcess(
        jnp.asarray([0.5], dtype=jnp.float64),
        jnp.asarray([[[0.2]], [[0.1]]], dtype=jnp.float64),
        jnp.asarray([1.0, 2.0], dtype=jnp.float64),
    )
    assert_type(soe, SumOfExponentialsHawkesProcess)


def negative_contracts(
    law: PhysicalLaw,
    pricing_law: PricingLaw,
    evidence: FinanceEvidenceBinding,
    scope: PrivateDataScope,
    budget: PrivacyBudget,
) -> None:
    FinanceDeploymentSpec(
        deployment_id="bad-target",
        target="onnx",  # ty: ignore[invalid-argument-type]
        law=law,
        evidence=evidence,
        input_names=("x",),
        output_names=("y",),
    )
    ReusableHoldoutSpec(
        scope,
        budget,
        mechanism="uniform",  # ty: ignore[invalid-argument-type]
        threshold=0.05,
        noise_scale=0.02,
    )
    JointIndexVolatilityCalibrationPlan(
        "heston",  # ty: ignore[invalid-argument-type]
        pricing_law,
    )
    JointIndexVolatilityCalibrationPlan(
        "rough_bergomi",
        law,  # ty: ignore[invalid-argument-type]
    )
