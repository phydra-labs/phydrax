#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Law-bound StableHLO, IREE, and TensorRT export for finance callables."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from math import isfinite
from pathlib import Path
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ..._validation import canonical_identifier
from ...backends._types import BackendUnavailableError
from ...export import (
    export_stablehlo_module,
    IREEExecutable,
    IREEExportPolicy,
    IREEExportResult,
    load_iree,
    load_tensorrt,
    save_iree,
    save_tensorrt,
    tensorrt_availability,
    TensorRTExecutable,
    TensorRTExportPolicy,
    TensorRTExportResult,
)
from ...typing import checked, parse
from ..core import FinanceEvidenceBinding, FinancialLaw


type FinanceExportTarget = Literal["stablehlo", "iree", "tensorrt"]


def _names(values: Sequence[str], owner: str, /) -> tuple[str, ...]:
    resolved = tuple(canonical_identifier(str(item), owner) for item in values)
    if not resolved:
        raise ValueError(f"{owner} must be non-empty.")
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{owner} must contain unique identifiers.")
    return resolved


def _flatten_outputs(value: Any, /) -> tuple[Array, ...]:
    leaves = jax.tree.leaves(value)
    if not leaves:
        raise ValueError("Finance deployment callable produced no array outputs.")
    arrays: list[Array] = []
    for leaf in leaves:
        array = jnp.asarray(leaf)
        if not jnp.issubdtype(array.dtype, jnp.number) and not jnp.issubdtype(
            array.dtype, jnp.bool_
        ):
            raise TypeError(
                "Finance deployment outputs must contain numeric or boolean arrays."
            )
        arrays.append(array)
    return tuple(arrays)


def _parity_evidence(
    reference: tuple[Array, ...],
    candidate: tuple[Array, ...],
    /,
    *,
    rtol: float,
    atol: float,
) -> FinanceExportParityEvidence:
    if len(reference) != len(candidate):
        raise ValueError("Exported artifact output arity does not match native JAX.")
    max_abs = jnp.asarray(0.0, dtype=jnp.float64)
    max_rel = jnp.asarray(0.0, dtype=jnp.float64)
    passed = jnp.asarray(True, dtype=jnp.bool_)
    for ref_leaf, cand_leaf in zip(reference, candidate, strict=True):
        ref_arr = jnp.asarray(ref_leaf, dtype=jnp.float64)
        cand_arr = jnp.asarray(cand_leaf, dtype=jnp.float64)
        if ref_arr.shape != cand_arr.shape:
            raise ValueError(
                f"Exported output shape {cand_arr.shape} differs from native {ref_arr.shape}."
            )
        diff = jnp.abs(cand_arr - ref_arr)
        rel = diff / jnp.maximum(jnp.abs(ref_arr), 1.0e-12)
        leaf_finite = jnp.all(jnp.isfinite(ref_arr)) & jnp.all(jnp.isfinite(cand_arr))
        leaf_close = jnp.all(diff <= atol + rtol * jnp.abs(ref_arr))
        if ref_arr.size > 0:
            max_abs = jnp.maximum(max_abs, jnp.max(diff))
            max_rel = jnp.maximum(max_rel, jnp.max(rel))
        passed = passed & leaf_finite & leaf_close
    return FinanceExportParityEvidence(
        maximum_absolute_error=max_abs,
        maximum_relative_error=max_rel,
        rtol=rtol,
        atol=atol,
        passed=passed,
        checked_outputs=len(reference),
    )


def _validate_complete_evidence(evidence: FinanceEvidenceBinding, /) -> None:
    if not (
        evidence.data_evidence_ids
        and evidence.model_evidence_ids
        and evidence.numerical_evidence_ids
        and evidence.use_evidence_ids
    ):
        raise ValueError(
            "Finance deployment requires non-empty data, model, numerical, and use evidence bindings."
        )


def _require_parity_passed(
    parity: FinanceExportParityEvidence, target: FinanceExportTarget, /
) -> None:
    if not bool(parity.passed):
        raise ValueError(
            f"Exported {target} artifact failed numerical parity against native JAX "
            f"(max_abs={float(parity.maximum_absolute_error):.3e}, "
            f"max_rel={float(parity.maximum_relative_error):.3e})."
        )


@final
class FinanceDeploymentSpec(StrictModule, NonTrainableState):
    """Immutable law, evidence, ABI, and parity contract for compiled export."""

    deployment_id: str = eqx.field(static=True)
    target: FinanceExportTarget = eqx.field(static=True)
    law: FinancialLaw = eqx.field(static=True)
    evidence: FinanceEvidenceBinding = eqx.field(static=True)
    input_names: tuple[str, ...] = eqx.field(static=True)
    output_names: tuple[str, ...] = eqx.field(static=True)
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    live_trading: bool = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        deployment_id: str,
        target: FinanceExportTarget,
        law: FinancialLaw,
        evidence: FinanceEvidenceBinding,
        input_names: Sequence[str],
        output_names: Sequence[str],
        rtol: float = 1.0e-5,
        atol: float = 1.0e-7,
        live_trading: bool = False,
    ) -> None:
        resolved_target = parse(target, FinanceExportTarget, "target")
        if not isinstance(live_trading, bool):
            raise TypeError("live_trading must be a boolean.")
        if live_trading:
            raise ValueError(
                "Finance compiled export artifacts do not authorize live_trading=True."
            )
        _validate_complete_evidence(evidence)
        rtol_ = float(rtol)
        atol_ = float(atol)
        if not isfinite(rtol_) or rtol_ < 0.0 or not isfinite(atol_) or atol_ < 0.0:
            raise ValueError("rtol and atol must be finite and nonnegative.")
        self.deployment_id = canonical_identifier(deployment_id, "deployment_id")
        self.target = resolved_target
        self.law = law
        self.evidence = evidence
        self.input_names = _names(input_names, "input_names")
        self.output_names = _names(output_names, "output_names")
        self.rtol = rtol_
        self.atol = atol_
        self.live_trading = False


@final
class FinanceExportParityEvidence(StrictModule):
    """Observed numerical parity between native JAX and the exported artifact."""

    maximum_absolute_error: Array
    maximum_relative_error: Array
    rtol: float = eqx.field(static=True)
    atol: float = eqx.field(static=True)
    passed: Array
    checked_outputs: int = eqx.field(static=True)


@final
class FinanceCompiledArtifact(StrictModule, NonTrainableState):
    """Checksummed, law-bound compiled artifact with explicit parity evidence."""

    spec: FinanceDeploymentSpec
    target: FinanceExportTarget = eqx.field(static=True)
    artifact_path: str | None = eqx.field(static=True)
    artifact_sha256: str = eqx.field(static=True)
    law_id: str = eqx.field(static=True)
    stablehlo_mlir: str | None = eqx.field(static=True)
    iree_result: IREEExportResult | None = eqx.field(static=True)
    tensorrt_result: TensorRTExportResult | None = eqx.field(static=True)
    parity: FinanceExportParityEvidence
    artifact_id: str = eqx.field(static=True)


def _export_stablehlo(
    function: Callable[..., Any],
    prepared_inputs: tuple[Array, ...],
    reference_outputs: tuple[Array, ...],
    spec: FinanceDeploymentSpec,
) -> FinanceCompiledArtifact:
    def _invoke(*args: Array) -> Any:
        return function(*args)

    exported = export_stablehlo_module(_invoke, prepared_inputs)
    mlir_text = str(exported.mlir_module())
    digest = hashlib.sha256(mlir_text.encode("utf-8")).hexdigest()
    replayed = _flatten_outputs(exported.call(*prepared_inputs))
    parity = _parity_evidence(reference_outputs, replayed, rtol=spec.rtol, atol=spec.atol)
    _require_parity_passed(parity, "stablehlo")
    artifact_id = canonical_fingerprint(
        {
            "kind": "finance-compiled-artifact",
            "target": "stablehlo",
            "deployment_id": spec.deployment_id,
            "law_id": spec.law.law_id,
            "evidence_binding_id": spec.evidence.binding_id,
            "artifact_sha256": digest,
        }
    )
    return FinanceCompiledArtifact(
        spec=spec,
        target="stablehlo",
        artifact_path=None,
        artifact_sha256=digest,
        law_id=spec.law.law_id,
        stablehlo_mlir=mlir_text,
        iree_result=None,
        tensorrt_result=None,
        parity=parity,
        artifact_id=artifact_id,
    )


def _export_iree(
    function: Callable[..., Any],
    prepared_inputs: tuple[Array, ...],
    reference_outputs: tuple[Array, ...],
    spec: FinanceDeploymentSpec,
    path: str | Path | None,
    policy: IREEExportPolicy | None,
) -> FinanceCompiledArtifact:
    if path is None:
        raise ValueError("IREE finance export requires an explicit output path.")
    result = save_iree(
        function,
        path,
        inputs=prepared_inputs,
        input_names=spec.input_names,
        output_names=spec.output_names,
        policy=policy,
        validate=True,
        rtol=spec.rtol,
        atol=spec.atol,
        domain_contract={
            "deployment_id": spec.deployment_id,
            "law_id": spec.law.law_id,
            "evidence_binding_id": spec.evidence.binding_id,
            "live_trading": False,
        },
    )
    executable = load_iree(
        result.path,
        trusted_module_sha256=result.manifest.module_sha256,
    )
    replayed = _flatten_outputs(
        executable(*(np.asarray(item) for item in prepared_inputs))
    )
    parity = _parity_evidence(reference_outputs, replayed, rtol=spec.rtol, atol=spec.atol)
    _require_parity_passed(parity, "iree")
    artifact_id = canonical_fingerprint(
        {
            "kind": "finance-compiled-artifact",
            "target": "iree",
            "deployment_id": spec.deployment_id,
            "law_id": spec.law.law_id,
            "evidence_binding_id": spec.evidence.binding_id,
            "artifact_sha256": result.manifest.module_sha256,
        }
    )
    return FinanceCompiledArtifact(
        spec=spec,
        target="iree",
        artifact_path=str(result.path),
        artifact_sha256=result.manifest.module_sha256,
        law_id=spec.law.law_id,
        stablehlo_mlir=None,
        iree_result=result,
        tensorrt_result=None,
        parity=parity,
        artifact_id=artifact_id,
    )


def _export_tensorrt(
    function: Callable[..., Any],
    prepared_inputs: tuple[Array, ...],
    reference_outputs: tuple[Array, ...],
    spec: FinanceDeploymentSpec,
    path: str | Path | None,
    policy: TensorRTExportPolicy | None,
) -> FinanceCompiledArtifact:
    availability = tensorrt_availability()
    if not availability.available:
        raise BackendUnavailableError(
            availability.backend,
            "finance-compiled-export",
            availability.requirement,
            availability.reason,
        )
    if path is None:
        raise ValueError("TensorRT finance export requires an explicit output path.")
    result = save_tensorrt(
        function,
        path,
        inputs=prepared_inputs,
        input_names=spec.input_names,
        output_names=spec.output_names,
        policy=policy,
        validate=True,
        rtol=spec.rtol,
        atol=spec.atol,
        domain_contract={
            "deployment_id": spec.deployment_id,
            "law_id": spec.law.law_id,
            "evidence_binding_id": spec.evidence.binding_id,
            "live_trading": False,
        },
    )
    executable = load_tensorrt(
        result.path,
        trusted_manifest_sha256=result.manifest_sha256,
    )
    replayed = _flatten_outputs(
        executable(*(np.asarray(item) for item in prepared_inputs))
    )
    parity = _parity_evidence(reference_outputs, replayed, rtol=spec.rtol, atol=spec.atol)
    _require_parity_passed(parity, "tensorrt")
    artifact_id = canonical_fingerprint(
        {
            "kind": "finance-compiled-artifact",
            "target": "tensorrt",
            "deployment_id": spec.deployment_id,
            "law_id": spec.law.law_id,
            "evidence_binding_id": spec.evidence.binding_id,
            "artifact_sha256": result.manifest_sha256,
        }
    )
    return FinanceCompiledArtifact(
        spec=spec,
        target="tensorrt",
        artifact_path=str(result.path),
        artifact_sha256=result.manifest_sha256,
        law_id=spec.law.law_id,
        stablehlo_mlir=None,
        iree_result=None,
        tensorrt_result=result,
        parity=parity,
        artifact_id=artifact_id,
    )


@checked
def export_finance_callable(
    function: StrictModule,
    inputs: Sequence[ArrayLike],
    spec: FinanceDeploymentSpec,
    /,
    *,
    path: str | Path | None = None,
    iree_policy: IREEExportPolicy | None = None,
    tensorrt_policy: TensorRTExportPolicy | None = None,
) -> FinanceCompiledArtifact:
    """Export a callable StrictModule finance kernel with parity verification."""

    if not callable(function):
        raise TypeError("function must be a callable StrictModule.")
    prepared_inputs = tuple(jnp.asarray(item) for item in inputs)
    if len(prepared_inputs) != len(spec.input_names):
        raise ValueError(
            f"inputs count ({len(prepared_inputs)}) must match spec.input_names ({len(spec.input_names)})."
        )
    reference_outputs = _flatten_outputs(function(*prepared_inputs))
    if len(reference_outputs) != len(spec.output_names):
        raise ValueError(
            f"callable output count ({len(reference_outputs)}) must match spec.output_names ({len(spec.output_names)})."
        )
    match spec.target:
        case "stablehlo":
            return _export_stablehlo(function, prepared_inputs, reference_outputs, spec)
        case "iree":
            return _export_iree(
                function, prepared_inputs, reference_outputs, spec, path, iree_policy
            )
        case "tensorrt":
            return _export_tensorrt(
                function, prepared_inputs, reference_outputs, spec, path, tensorrt_policy
            )
        case _:
            assert_never(spec.target)


@checked
def load_finance_artifact(
    artifact: FinanceCompiledArtifact,
    /,
) -> IREEExecutable | TensorRTExecutable:
    """Reload a compiled finance artifact verifying its SHA-256 checksum."""

    if not bool(artifact.parity.passed):
        raise ValueError(
            "Refusing to load compiled finance artifact whose parity evidence failed."
        )
    if artifact.target == "stablehlo" or artifact.artifact_path is None:
        raise ValueError(
            "In-memory StableHLO artifacts cannot be loaded as runtime executables."
        )
    match artifact.target:
        case "iree":
            return load_iree(
                artifact.artifact_path,
                trusted_module_sha256=artifact.artifact_sha256,
            )
        case "tensorrt":
            return load_tensorrt(
                artifact.artifact_path,
                trusted_manifest_sha256=artifact.artifact_sha256,
            )
        case _:
            assert_never(artifact.target)


__all__ = [
    "FinanceCompiledArtifact",
    "FinanceDeploymentSpec",
    "FinanceExportParityEvidence",
    "FinanceExportTarget",
    "export_finance_callable",
    "load_finance_artifact",
]
