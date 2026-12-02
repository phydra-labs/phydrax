#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import abc
import math
from pathlib import PurePath
from typing import Any, Literal, TypeAlias

import equinox as eqx
import jax.numpy as jnp
from jax import Array, core as jax_core
from jax.typing import ArrayLike, DTypeLike

from .._dtype_names import precision_dtype_name
from .._execution_resources import ExecutionGroupSpec
from .._model import register_artifact_value
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..backends.cudss import CudssExecutionMode
from ..typing import parse
from ._assembly import SparseAssemblyPolicy
from ._certificates import StabilityLowerBound
from ._materialization import MaterializationPolicy
from ._preconditioning import PreconditioningPolicy
from ._recycling_policy import (
    RecyclingExtraction,
    RecyclingPolicy,
    RecyclingRefresh,
)


FailureMode: TypeAlias = Literal["status", "error"]
DifferentiationMode: TypeAlias = Literal[
    "mathematical",
    "rhs-only",
    "algorithmic",
    "none",
]
DerivativeSolveRoute: TypeAlias = Literal["krylov", "primal-factors"]
KrylovOrthogonalization: TypeAlias = Literal["cgs2", "mgs2"]
ResidualScalingKind: TypeAlias = Literal[
    "rhs-norm",
    "initial-residual",
    "l1-mean-shifted",
]
PrecisionDType: TypeAlias = Literal[
    "float16",
    "bfloat16",
    "float32",
    "float64",
    "complex64",
    "complex128",
]


class AbstractLinearMethod(StrictModule):
    """Explicit numerical method selected by a linear-solve policy."""

    @property
    @abc.abstractmethod
    def name(self) -> str:
        raise NotImplementedError


class AutoLinearMethod(AbstractLinearMethod):
    """Deterministic capability-based method selection."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "auto"


class DenseLU(AbstractLinearMethod):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "dense-lu"


class DenseCholesky(AbstractLinearMethod):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "dense-cholesky"


class DenseQR(AbstractLinearMethod):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "dense-qr"


class DenseSVD(AbstractLinearMethod):
    """Economy SVD with optional scalar Tikhonov damping."""

    damping: float = eqx.field(static=True)

    def __init__(self, *, damping: float = 0.0) -> None:
        damping_ = float(damping)
        if not math.isfinite(damping_) or damping_ < 0.0:
            raise ValueError("damping must be finite and non-negative.")
        self.damping = damping_

    @property
    def name(self) -> str:
        return "dense-svd"


class StructuredDirect(AbstractLinearMethod):
    """Exact native execution for an operator with recognized structure."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "structured-direct"


class SparseLU(AbstractLinearMethod):
    """Sparse LU with an explicit immutable host or JAX-CPU provider."""

    provider: Literal["auto", "jax-cpu", "scipy-superlu", "umfpack"] = eqx.field(
        static=True
    )

    def __init__(
        self,
        *,
        provider: Literal["auto", "jax-cpu", "scipy-superlu", "umfpack"] = "auto",
    ) -> None:
        if provider not in ("auto", "jax-cpu", "scipy-superlu", "umfpack"):
            raise ValueError(f"Unknown sparse LU provider {provider!r}.")
        self.provider = provider

    @property
    def name(self) -> str:
        return "sparse-lu"


class SparseCholesky(AbstractLinearMethod):
    """Sparse Cholesky with an explicit CHOLMOD provider."""

    provider: Literal["cholmod"] = eqx.field(static=True)

    def __init__(self, *, provider: Literal["cholmod"] = "cholmod") -> None:
        if provider != "cholmod":
            raise ValueError(f"Unknown sparse Cholesky provider {provider!r}.")
        self.provider = provider

    @property
    def name(self) -> str:
        return "sparse-cholesky"


class CudssMemoryPolicy(StrictModule):
    """Explicit cuDSS memory admission, separate from ``memory_mode``.

    ``hybrid_device_limit_bytes`` is the vendor's factorization/solve device
    limit, applied after analysis. It is not an analysis or host-memory bound.
    Certified all-phase bounds and host limits are refused: cuDSS 0.8 exposes
    neither a host allocator hook nor a defensible all-phase upper bound.
    """

    hybrid_device_limit_bytes: int | None = eqx.field(static=True)
    host_limit_bytes: int | None = eqx.field(static=True)
    require_certified_bounds: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        hybrid_device_limit_bytes: int | None = None,
        host_limit_bytes: int | None = None,
        require_certified_bounds: bool = False,
    ) -> None:
        for name, value in (
            ("hybrid_device_limit_bytes", hybrid_device_limit_bytes),
            ("host_limit_bytes", host_limit_bytes),
        ):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise TypeError(f"{name} must be a positive integer or None.")
            if value is not None and not 0 < value <= 2**63 - 1:
                raise ValueError(f"{name} must be in [1, 2**63 - 1].")
        if not isinstance(require_certified_bounds, bool):
            raise TypeError("require_certified_bounds must be a bool.")
        self.hybrid_device_limit_bytes = hybrid_device_limit_bytes
        self.host_limit_bytes = host_limit_bytes
        self.require_certified_bounds = require_certified_bounds


class CudssExecutionPolicy(StrictModule):
    """Local, full-input MG, or explicitly owned rank-local MGMN execution.

    MG inputs and outputs reside on the first device. The reservation is for
    vendor-owned allocations; it does not assert exclusive OS/GPU ownership.
    """

    mode: CudssExecutionMode = eqx.field(static=True)
    group: ExecutionGroupSpec | None = eqx.field(static=True)
    communication_library_path: str | None = eqx.field(static=True)
    communication_library_sha256: str | None = eqx.field(static=True)
    communication_build_identity: str | None = eqx.field(static=True)

    def __init__(
        self,
        mode: CudssExecutionMode = "local",
        *,
        group: ExecutionGroupSpec | None = None,
        communication_library_path: str | None = None,
        communication_library_sha256: str | None = None,
        communication_build_identity: str | None = None,
    ) -> None:
        mode = parse(mode, CudssExecutionMode, "mode")
        if group is not None and not isinstance(group, ExecutionGroupSpec):
            raise TypeError("group must be an ExecutionGroupSpec.")
        if mode == "local" and group is not None:
            raise ValueError("Local cuDSS execution does not take an MG reservation.")
        if mode == "mg":
            if group is None:
                raise ValueError("cuDSS MG requires an explicit execution group.")
            if len(group.process_indices) != 1 or group.device_count not in (2, 4, 8):
                raise ValueError(
                    "cuDSS MG requires one process and an ordered 2, 4, or 8 GPU group."
                )
        communication = (
            communication_library_path,
            communication_library_sha256,
            communication_build_identity,
        )
        if mode == "mgmn":
            if group is None or len(group.process_indices) < 2:
                raise ValueError("cuDSS MGMN requires an explicit multi-process group.")
            if tuple(key[0] for key in group.device_keys) != group.process_indices:
                raise ValueError(
                    "cuDSS MGMN requires exactly one GPU per process in rank order."
                )
            if not (
                isinstance(communication_library_path, str)
                and isinstance(communication_library_sha256, str)
                and isinstance(communication_build_identity, str)
            ):
                raise ValueError(
                    "cuDSS MGMN requires exact site communication-library provenance."
                )
            if any(
                not value or "\x00" in value
                for value in (
                    communication_library_path,
                    communication_library_sha256,
                    communication_build_identity,
                )
            ):
                raise ValueError(
                    "cuDSS MGMN requires exact site communication-library provenance."
                )
            if not PurePath(communication_library_path).is_absolute():
                raise ValueError("cuDSS communication library path must be absolute.")
            if len(communication_library_sha256) != 64 or any(
                character not in "0123456789abcdef"
                for character in communication_library_sha256
            ):
                raise ValueError(
                    "cuDSS communication library SHA256 must be lowercase hexadecimal."
                )
        elif any(value is not None for value in communication):
            raise ValueError("A communication library is only valid for cuDSS MGMN.")
        self.mode = mode
        self.group = group
        self.communication_library_path = communication_library_path
        self.communication_library_sha256 = communication_library_sha256
        self.communication_build_identity = communication_build_identity


class SparseLDLT(AbstractLinearMethod):
    """Sparse symmetric-indefinite LDLᵀ through an explicit cuDSS provider."""

    provider: Literal["cudss"] = eqx.field(static=True)
    reordering: Literal["default", "nested_dissection", "amd"] = eqx.field(static=True)
    memory_mode: Literal["device", "hybrid"] = eqx.field(static=True)
    memory_policy: CudssMemoryPolicy
    execution: CudssExecutionPolicy
    refinement_steps: int = eqx.field(static=True)
    factor_cache_capacity: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        provider: Literal["cudss"] = "cudss",
        reordering: Literal["default", "nested_dissection", "amd"] = "default",
        memory_mode: Literal["device", "hybrid"] = "device",
        memory_policy: CudssMemoryPolicy | None = None,
        execution: CudssExecutionPolicy | None = None,
        refinement_steps: int = 1,
        factor_cache_capacity: int = 8,
    ) -> None:
        if provider != "cudss":
            raise ValueError(f"Unknown sparse LDLT provider {provider!r}.")
        if reordering not in ("default", "nested_dissection", "amd"):
            raise ValueError(f"Unknown sparse LDLT reordering {reordering!r}.")
        if memory_mode not in ("device", "hybrid"):
            raise ValueError(f"Unknown sparse LDLT memory mode {memory_mode!r}.")
        memory_policy = CudssMemoryPolicy() if memory_policy is None else memory_policy
        if not isinstance(memory_policy, CudssMemoryPolicy):
            raise TypeError("memory_policy must be CudssMemoryPolicy.")
        if (
            memory_policy.require_certified_bounds
            or memory_policy.host_limit_bytes is not None
        ):
            raise ValueError(
                "cuDSS 0.8 cannot enforce certified all-phase host/device bounds; "
                "its allocator hook is device-only and hybrid limits apply after analysis."
            )
        if (
            memory_mode != "hybrid"
            and memory_policy.hybrid_device_limit_bytes is not None
        ):
            raise ValueError("hybrid_device_limit_bytes requires memory_mode='hybrid'.")
        execution = CudssExecutionPolicy() if execution is None else execution
        if not isinstance(execution, CudssExecutionPolicy):
            raise TypeError("execution must be CudssExecutionPolicy.")
        if execution.mode in ("mg", "mgmn") and memory_mode != "device":
            raise ValueError("cuDSS hybrid-plus-MG/MGMN execution is not qualified.")
        refinement = int(refinement_steps)
        if refinement < 0:
            raise ValueError("refinement_steps must be non-negative.")
        if isinstance(factor_cache_capacity, bool) or not isinstance(
            factor_cache_capacity, int
        ):
            raise TypeError("factor_cache_capacity must be a positive integer.")
        if factor_cache_capacity < 1:
            raise ValueError("factor_cache_capacity must be a positive integer.")
        self.provider = provider
        self.reordering = reordering
        self.memory_mode = memory_mode
        self.memory_policy = memory_policy
        self.execution = execution
        self.refinement_steps = refinement
        self.factor_cache_capacity = factor_cache_capacity

    @property
    def name(self) -> str:
        return "sparse-ldlt"


class SparseQR(AbstractLinearMethod):
    """Sparse QR with an explicit device JAX or host SPQR provider."""

    provider: Literal["jax-cuda", "spqr"] = eqx.field(static=True)
    reorder: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        provider: Literal["jax-cuda", "spqr"] = "jax-cuda",
        reorder: int = 1,
    ) -> None:
        if provider not in ("jax-cuda", "spqr"):
            raise ValueError(f"Unknown sparse QR provider {provider!r}.")
        reorder_ = int(reorder)
        if reorder_ not in (0, 1, 2, 3):
            raise ValueError("SparseQR reorder must be one of 0, 1, 2, or 3.")
        self.provider = provider
        self.reorder = reorder_

    @property
    def name(self) -> str:
        return "sparse-qr"


class ConjugateGradient(AbstractLinearMethod):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "cg"


class PCG(AbstractLinearMethod):
    """Pairing-aware preconditioned conjugate gradients."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "pcg"


class Craig(AbstractLinearMethod):
    """Preconditioned normal-equation (Craig) solve of a minimum-norm problem.

    Conjugate gradients on ``B B* y = b`` in the target pairing, returning
    ``z = B* y``. Every such ``z`` lies in ``range(B*)``, so once the constraint
    converges ``z`` is the exact minimum-norm solution for every symmetric
    positive-definite preconditioner of ``B B*``; preconditioning changes only
    the iteration count, never the objective.

    Preconditioner builders act on ``RowGramLinearOperator(B)``. Builders that
    need an explicit operator (smoothed aggregation, block Jacobi) receive the
    exactly assembled sparse ``B B*`` only under the declared ``assembly``
    policy; without it the setup operator stays matrix-free and exposes its
    exact diagonal (row norms) to Jacobi.
    """

    assembly: SparseAssemblyPolicy | None

    def __init__(self, *, assembly: SparseAssemblyPolicy | None = None) -> None:
        if assembly is not None and not isinstance(assembly, SparseAssemblyPolicy):
            raise TypeError("assembly must be a SparseAssemblyPolicy or None.")
        self.assembly = assembly

    @property
    def name(self) -> str:
        return "craig"


class ProjectedPCG(AbstractLinearMethod):
    """PCG on the certified orthogonal complement of a complete kernel."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "projected-pcg"


class BlockCG(AbstractLinearMethod):
    """True shared-space block conjugate gradients."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "block-cg"


class MINRES(AbstractLinearMethod):
    """Minimum residual iteration for self-adjoint indefinite systems."""

    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "minres"


class GMRES(AbstractLinearMethod):
    restart: int = eqx.field(static=True)
    stagnation_iterations: int = eqx.field(static=True)
    orthogonalization: KrylovOrthogonalization = eqx.field(static=True)

    def __init__(
        self,
        *,
        restart: int = 20,
        stagnation_iterations: int = 20,
        orthogonalization: KrylovOrthogonalization = "cgs2",
    ) -> None:
        restart_ = int(restart)
        stagnation = int(stagnation_iterations)
        if restart_ < 1 or stagnation < 1:
            raise ValueError("GMRES restart and stagnation_iterations must be positive.")
        self.restart = restart_
        self.stagnation_iterations = stagnation
        self.orthogonalization = parse(
            orthogonalization, KrylovOrthogonalization, "orthogonalization"
        )

    @property
    def name(self) -> str:
        return "gmres"


class BlockGMRES(AbstractLinearMethod):
    """Restarted true shared-space block GMRES."""

    restart: int = eqx.field(static=True)

    def __init__(self, *, restart: int = 20) -> None:
        restart_ = int(restart)
        if restart_ < 1:
            raise ValueError("BlockGMRES restart must be positive.")
        self.restart = restart_

    @property
    def name(self) -> str:
        return "block-gmres"


class FGMRES(AbstractLinearMethod):
    """Restarted flexible GMRES with variable-preconditioner semantics."""

    restart: int = eqx.field(static=True)
    stagnation_iterations: int = eqx.field(static=True)
    orthogonalization: KrylovOrthogonalization = eqx.field(static=True)

    def __init__(
        self,
        *,
        restart: int = 30,
        stagnation_iterations: int = 30,
        orthogonalization: KrylovOrthogonalization = "cgs2",
    ) -> None:
        restart_ = int(restart)
        stagnation = int(stagnation_iterations)
        if restart_ < 1 or stagnation < 1:
            raise ValueError("FGMRES restart and stagnation_iterations must be positive.")
        self.restart = restart_
        self.stagnation_iterations = stagnation
        self.orthogonalization = parse(
            orthogonalization, KrylovOrthogonalization, "orthogonalization"
        )

    @property
    def name(self) -> str:
        return "fgmres"


class BiCGStab(AbstractLinearMethod):
    def __init__(self) -> None:
        pass

    @property
    def name(self) -> str:
        return "bicgstab"


class LSMR(AbstractLinearMethod):
    condition_limit: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)

    def __init__(self, *, condition_limit: float = 1e8, damping: float = 0.0) -> None:
        condition = float(condition_limit)
        damping_ = float(damping)
        if not math.isfinite(condition) or condition <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one.")
        if not math.isfinite(damping_) or damping_ < 0.0:
            raise ValueError("damping must be finite and non-negative.")
        self.condition_limit = condition
        self.damping = damping_

    @property
    def name(self) -> str:
        return "lsmr"


class GeneralizedLSMR(AbstractLinearMethod):
    """Pairing-aware generalized LSMR with explicit adjoint action."""

    condition_limit: float = eqx.field(static=True)
    damping: float = eqx.field(static=True)

    def __init__(self, *, condition_limit: float = 1e8, damping: float = 0.0) -> None:
        condition = float(condition_limit)
        damping_ = float(damping)
        if not math.isfinite(condition) or condition <= 1.0:
            raise ValueError("condition_limit must be finite and greater than one.")
        if not math.isfinite(damping_) or damping_ < 0.0:
            raise ValueError("damping must be finite and non-negative.")
        self.condition_limit = condition
        self.damping = damping_

    @property
    def name(self) -> str:
        return "generalized-lsmr"


def _validate_int_bound(
    value: int,
    name: str,
    /,
    *,
    minimum: int,
    kind_description: str,
    bound_description: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a {kind_description} integer.")
    if value < minimum:
        raise ValueError(f"{name} must be {bound_description}.")
    return value


class TolerancePolicy(StrictModule):
    relative: float = eqx.field(static=True)
    absolute: float = eqx.field(static=True)
    max_steps: int | None = eqx.field(static=True)
    residual_scaling: ResidualScalingKind = eqx.field(static=True)
    min_steps: int = eqx.field(static=True)
    check_frequency: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative: float = 1e-8,
        absolute: float = 1e-10,
        max_steps: int | None = None,
        residual_scaling: ResidualScalingKind = "rhs-norm",
        min_steps: int = 0,
        check_frequency: int = 1,
    ) -> None:
        relative_ = float(relative)
        absolute_ = float(absolute)
        steps = None if max_steps is None else int(max_steps)
        if (
            not math.isfinite(relative_)
            or not math.isfinite(absolute_)
            or relative_ < 0.0
            or absolute_ < 0.0
        ):
            raise ValueError("Tolerances must be finite and non-negative.")
        if steps is not None and steps < 1:
            raise ValueError("max_steps must be positive or None.")
        scaling = parse(residual_scaling, ResidualScalingKind, "residual_scaling")
        min_steps_ = _validate_int_bound(
            min_steps,
            "min_steps",
            minimum=0,
            kind_description="non-negative",
            bound_description="non-negative",
        )
        check_frequency_ = _validate_int_bound(
            check_frequency,
            "check_frequency",
            minimum=1,
            kind_description="positive",
            bound_description="positive",
        )
        if steps is not None and min_steps_ > steps:
            raise ValueError("min_steps cannot exceed max_steps.")
        self.relative = relative_
        self.absolute = absolute_
        self.max_steps = steps
        self.residual_scaling = scaling
        self.min_steps = min_steps_
        self.check_frequency = check_frequency_


class LinearSolveControl(StrictModule):
    """Dynamic per-invocation controls for a prepared native Krylov solve."""

    relative_tolerance: Array | None
    absolute_tolerance: Array | None
    maximum_steps: Array | None
    minimum_steps: Array | None

    def __init__(
        self,
        *,
        relative_tolerance: Any | None = None,
        absolute_tolerance: Any | None = None,
        maximum_steps: Any | None = None,
        minimum_steps: ArrayLike | None = None,
    ) -> None:
        self.relative_tolerance = _runtime_tolerance(
            relative_tolerance,
            "relative_tolerance",
        )
        self.absolute_tolerance = _runtime_tolerance(
            absolute_tolerance,
            "absolute_tolerance",
        )
        maximum = _runtime_maximum_steps(maximum_steps)
        minimum = _runtime_minimum_steps(minimum_steps)
        if minimum is not None and maximum is not None:
            invalid = minimum > maximum
            if isinstance(invalid, jax_core.Tracer):
                minimum = eqx.error_if(
                    minimum,
                    invalid,
                    "minimum_steps cannot exceed maximum_steps.",
                )
            elif bool(invalid):
                raise ValueError("minimum_steps cannot exceed maximum_steps.")
        self.maximum_steps = maximum
        self.minimum_steps = minimum


def _runtime_tolerance(value: Any | None, name: str, /) -> Array | None:
    if value is None:
        return None
    scalar = jnp.asarray(value)
    if scalar.ndim != 0:
        raise ValueError(f"{name} must be scalar or None.")
    if not (
        jnp.issubdtype(scalar.dtype, jnp.integer)
        or jnp.issubdtype(scalar.dtype, jnp.floating)
    ):
        raise TypeError(f"{name} must have a real numeric dtype.")
    scalar = scalar.astype(jnp.result_type(scalar, 0.0))
    invalid = ~jnp.isfinite(scalar) | (scalar < 0.0)
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(
            scalar,
            invalid,
            f"{name} must be finite and non-negative.",
        )
    if bool(invalid):
        raise ValueError(f"{name} must be finite and non-negative.")
    return scalar


def _runtime_maximum_steps(value: Any | None, /) -> Array | None:
    if value is None:
        return None
    scalar = jnp.asarray(value)
    if scalar.ndim != 0:
        raise ValueError("maximum_steps must be scalar or None.")
    if not jnp.issubdtype(scalar.dtype, jnp.integer):
        raise TypeError("maximum_steps must have an integer dtype.")
    invalid = scalar < 1
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(scalar, invalid, "maximum_steps must be positive.")
    if bool(invalid):
        raise ValueError("maximum_steps must be positive.")
    return scalar


def _runtime_minimum_steps(value: ArrayLike | None, /) -> Array | None:
    if value is None:
        return None
    scalar = jnp.asarray(value)
    if scalar.ndim != 0:
        raise ValueError("minimum_steps must be scalar or None.")
    if not jnp.issubdtype(scalar.dtype, jnp.integer):
        raise TypeError("minimum_steps must have an integer dtype.")
    invalid = scalar < 0
    if isinstance(invalid, jax_core.Tracer):
        return eqx.error_if(scalar, invalid, "minimum_steps must be non-negative.")
    if bool(invalid):
        raise ValueError("minimum_steps must be non-negative.")
    return scalar


class MixedPrecisionPolicy(StrictModule, NonTrainableState):
    """Explicit arithmetic precision for each linear-solve execution stage."""

    operator_dtype: PrecisionDType | None = eqx.field(static=True)
    factorization_dtype: PrecisionDType | None = eqx.field(static=True)
    preconditioner_dtype: PrecisionDType | None = eqx.field(static=True)
    krylov_dtype: PrecisionDType | None = eqx.field(static=True)
    residual_dtype: PrecisionDType | None = eqx.field(static=True)
    accumulation_dtype: PrecisionDType | None = eqx.field(static=True)
    maximum_refinement_steps: int = eqx.field(static=True)
    condition_limit: float | None = eqx.field(static=True)

    def __init__(
        self,
        *,
        operator_dtype: DTypeLike | None = None,
        factorization_dtype: DTypeLike | None = None,
        preconditioner_dtype: DTypeLike | None = None,
        krylov_dtype: DTypeLike | None = None,
        residual_dtype: DTypeLike | None = None,
        accumulation_dtype: DTypeLike | None = None,
        maximum_refinement_steps: int = 0,
        condition_limit: float | None = None,
    ) -> None:
        self.operator_dtype = _precision_dtype(operator_dtype, "operator_dtype")
        self.factorization_dtype = _precision_dtype(
            factorization_dtype,
            "factorization_dtype",
        )
        self.preconditioner_dtype = _precision_dtype(
            preconditioner_dtype,
            "preconditioner_dtype",
        )
        self.krylov_dtype = _precision_dtype(krylov_dtype, "krylov_dtype")
        self.residual_dtype = _precision_dtype(residual_dtype, "residual_dtype")
        self.accumulation_dtype = _precision_dtype(
            accumulation_dtype,
            "accumulation_dtype",
        )
        steps = int(maximum_refinement_steps)
        if steps < 0:
            raise ValueError("maximum_refinement_steps must be non-negative.")
        limit = None if condition_limit is None else float(condition_limit)
        if limit is not None and (not math.isfinite(limit) or limit <= 1.0):
            raise ValueError("condition_limit must be finite and greater than one.")
        self.maximum_refinement_steps = steps
        self.condition_limit = limit


def _precision_dtype(
    value: DTypeLike | None,
    name: str,
    /,
) -> PrecisionDType | None:
    if value is None:
        return None
    precision = precision_dtype_name(value)
    return parse(precision, PrecisionDType, name)


class RankPolicy(StrictModule):
    relative_cutoff: float | None = eqx.field(static=True)
    absolute_cutoff: float | None = eqx.field(static=True)
    require_full_rank: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_cutoff: float | None = None,
        absolute_cutoff: float | None = None,
        require_full_rank: bool = False,
    ) -> None:
        relative = None if relative_cutoff is None else float(relative_cutoff)
        absolute = None if absolute_cutoff is None else float(absolute_cutoff)
        if relative is not None and (not math.isfinite(relative) or relative < 0.0):
            raise ValueError("relative_cutoff must be non-negative and finite or None.")
        if absolute is not None and (not math.isfinite(absolute) or absolute < 0.0):
            raise ValueError("absolute_cutoff must be non-negative and finite or None.")
        self.relative_cutoff = relative
        self.absolute_cutoff = absolute
        self.require_full_rank = bool(require_full_rank)


class FailurePolicy(StrictModule):
    mode: FailureMode = eqx.field(static=True)

    def __init__(self, mode: FailureMode = "status", /) -> None:
        mode = parse(mode, FailureMode, "mode")
        self.mode = mode


class DifferentiationPolicy(StrictModule):
    """Requested derivative of the mathematical or executed solve map."""

    mode: DifferentiationMode = eqx.field(static=True)

    def __init__(self, mode: DifferentiationMode = "mathematical", /) -> None:
        mode = parse(mode, DifferentiationMode, "mode")
        self.mode = mode


class SolveResourcePolicy(StrictModule):
    """Independent byte budgets for preparation and batched solve execution."""

    factorization_bytes: int = eqx.field(static=True)
    workspace_bytes: int = eqx.field(static=True)
    krylov_basis_bytes: int = eqx.field(static=True)
    preconditioner_bytes: int = eqx.field(static=True)
    recycling_state_bytes: int = eqx.field(static=True)

    def __init__(
        self,
        *,
        factorization_bytes: int = 512 * 1024 * 1024,
        workspace_bytes: int = 512 * 1024 * 1024,
        krylov_basis_bytes: int = 256 * 1024 * 1024,
        preconditioner_bytes: int = 256 * 1024 * 1024,
        recycling_state_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        values = tuple(
            (
                factorization_bytes,
                workspace_bytes,
                krylov_basis_bytes,
                preconditioner_bytes,
                recycling_state_bytes,
            )
        )
        if any(value < 0 for value in values):
            raise ValueError("Resource budgets must be non-negative.")
        (
            self.factorization_bytes,
            self.workspace_bytes,
            self.krylov_basis_bytes,
            self.preconditioner_bytes,
            self.recycling_state_bytes,
        ) = values


def _linear_check_parameters(
    relative_tolerance: float,
    absolute_tolerance: float,
    nullspace_tolerance: float,
    stability_lower_bound: StabilityLowerBound | None,
    /,
) -> tuple[float, float, float, StabilityLowerBound | None]:
    relative = float(relative_tolerance)
    absolute = float(absolute_tolerance)
    nullspace = float(nullspace_tolerance)
    if (
        not math.isfinite(relative)
        or not math.isfinite(absolute)
        or not math.isfinite(nullspace)
        or relative < 0.0
        or absolute < 0.0
        or nullspace < 0.0
    ):
        raise ValueError("Check tolerances must be finite and non-negative.")
    if stability_lower_bound is not None and not isinstance(
        stability_lower_bound, StabilityLowerBound
    ):
        raise TypeError("stability_lower_bound must be a StabilityLowerBound or None.")
    return relative, absolute, nullspace, stability_lower_bound


class LinearSolveCheckPolicy(StrictModule):
    """Independent acceptance requirements for a computed primal solve."""

    relative_tolerance: float = eqx.field(static=True)
    absolute_tolerance: float = eqx.field(static=True)
    nullspace_tolerance: float = eqx.field(static=True)
    stability_lower_bound: StabilityLowerBound | None
    require_nullspace: bool = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_tolerance: float = 1e-8,
        absolute_tolerance: float = 1e-10,
        nullspace_tolerance: float = 1e-10,
        stability_lower_bound: StabilityLowerBound | None = None,
        require_nullspace: bool = False,
    ) -> None:
        (
            self.relative_tolerance,
            self.absolute_tolerance,
            self.nullspace_tolerance,
            self.stability_lower_bound,
        ) = _linear_check_parameters(
            relative_tolerance,
            absolute_tolerance,
            nullspace_tolerance,
            stability_lower_bound,
        )
        self.require_nullspace = bool(require_nullspace)


class LinearDerivativeSolvePolicy(StrictModule):
    """Independent work and acceptance requirements for implicit derivative solves.

    Omitted (``None``) relative tolerance resolves to
    ``max(1e-8, 10 * eps)`` in the derivative coordinate dtype; omitted absolute
    tolerance resolves to ``1e-10``. Explicit tolerances are honored unchanged,
    including values below attainable roundoff. Solve provenance reports the
    effective values. Thus float64 retains the original default accuracy while
    float32 does not demand a sub-roundoff relative residual.

    ``route`` selects how implicit tangent and cotangent linear solves execute:

    - ``"krylov"`` runs an independent preconditioned CG solve for prepared PCG
      systems with Euclidean pairings (certified SPD operator and fixed SPD
      preconditioner), or restarted GMRES for other square systems. Both are
      bounded by ``maximum_steps`` and accepted by the declared tolerances on
      the true residual. The stopped primal preconditioner is reused; GMRES
      applies it as a flexible right preconditioner.
      Neither accelerator changes the accepted derivative. Minimum-norm
      problems instead apply the pseudoinverse through
      zero-start LSMR, accepted by its true residual or normal residual.
    - ``"primal-factors"`` reuses the primal square direct factorization
      (``DenseLU``, ``DenseCholesky``, or native bordered ``StructuredDirect``)
      and its algebraic transpose, then accepts each solve by its true residual
      against the declared tolerances. It is exact
      to roundoff for indefinite operators, performs no iteration, and therefore
      refuses ``maximum_steps``; it serves systems without a declared nullspace and
      therefore refuses ``require_nullspace``.
    """

    relative_tolerance: float | None = eqx.field(static=True)
    absolute_tolerance: float | None = eqx.field(static=True)
    maximum_steps: int | None = eqx.field(static=True)
    nullspace_tolerance: float = eqx.field(static=True)
    stability_lower_bound: StabilityLowerBound | None
    require_nullspace: bool = eqx.field(static=True)
    route: DerivativeSolveRoute = eqx.field(static=True)

    def __init__(
        self,
        *,
        relative_tolerance: float | None = None,
        absolute_tolerance: float | None = None,
        maximum_steps: int | None = None,
        nullspace_tolerance: float = 1e-10,
        stability_lower_bound: StabilityLowerBound | None = None,
        require_nullspace: bool = False,
        route: DerivativeSolveRoute = "krylov",
    ) -> None:
        (
            relative,
            absolute,
            nullspace,
            stability_lower_bound,
        ) = _linear_check_parameters(
            1e-8 if relative_tolerance is None else relative_tolerance,
            1e-10 if absolute_tolerance is None else absolute_tolerance,
            nullspace_tolerance,
            stability_lower_bound,
        )
        steps = None if maximum_steps is None else int(maximum_steps)
        if steps is not None and steps < 1:
            raise ValueError("maximum_steps must be positive or None.")
        route = parse(route, DerivativeSolveRoute, "route")
        match route:
            case "krylov":
                pass
            case "primal-factors":
                if steps is not None:
                    raise ValueError(
                        "route='primal-factors' performs no iteration and refuses "
                        "maximum_steps."
                    )
                if require_nullspace:
                    raise ValueError(
                        "route='primal-factors' serves systems without a declared "
                        "nullspace and refuses require_nullspace."
                    )
            case _:
                raise ValueError(f"Unsupported derivative solve route {route!r}.")
        self.relative_tolerance = None if relative_tolerance is None else relative
        self.absolute_tolerance = None if absolute_tolerance is None else absolute
        self.nullspace_tolerance = nullspace
        self.stability_lower_bound = stability_lower_bound
        self.maximum_steps = steps
        self.require_nullspace = bool(require_nullspace)
        self.route = route


class LinearSolvePolicy(StrictModule):
    """Composable mathematical, differentiation, and resource requirements."""

    method: AbstractLinearMethod
    tolerance: TolerancePolicy
    rank: RankPolicy
    materialization: MaterializationPolicy
    preconditioning: PreconditioningPolicy | None
    recycling: RecyclingPolicy | None
    differentiation: DifferentiationPolicy
    derivative_solve: LinearDerivativeSolvePolicy
    failure: FailurePolicy
    resources: SolveResourcePolicy
    precision: MixedPrecisionPolicy | None
    require_device_binding: bool = eqx.field(static=True)

    def __init__(
        self,
        method: AbstractLinearMethod | None = None,
        /,
        *,
        tolerance: TolerancePolicy | None = None,
        rank: RankPolicy | None = None,
        materialization: MaterializationPolicy | None = None,
        preconditioning: PreconditioningPolicy | None = None,
        recycling: RecyclingPolicy | None = None,
        differentiation: DifferentiationPolicy | None = None,
        derivative_solve: LinearDerivativeSolvePolicy | None = None,
        failure: FailurePolicy | None = None,
        resources: SolveResourcePolicy | None = None,
        precision: MixedPrecisionPolicy | None = None,
        require_device_binding: bool = False,
    ) -> None:
        method_ = AutoLinearMethod() if method is None else method
        tolerance_ = TolerancePolicy() if tolerance is None else tolerance
        rank_ = RankPolicy() if rank is None else rank
        materialization_ = (
            MaterializationPolicy() if materialization is None else materialization
        )
        if preconditioning is not None and not isinstance(
            preconditioning, PreconditioningPolicy
        ):
            raise TypeError("preconditioning must be a PreconditioningPolicy or None.")
        if recycling is not None and not isinstance(recycling, RecyclingPolicy):
            raise TypeError("recycling must be a RecyclingPolicy or None.")
        differentiation_ = (
            DifferentiationPolicy() if differentiation is None else differentiation
        )
        derivative_solve_ = (
            LinearDerivativeSolvePolicy()
            if derivative_solve is None
            else derivative_solve
        )
        failure_ = FailurePolicy() if failure is None else failure
        resources_ = SolveResourcePolicy() if resources is None else resources
        if precision is not None and not isinstance(precision, MixedPrecisionPolicy):
            raise TypeError("precision must be a MixedPrecisionPolicy or None.")
        if not isinstance(method_, AbstractLinearMethod):
            raise TypeError("method must be an AbstractLinearMethod.")
        if not isinstance(tolerance_, TolerancePolicy):
            raise TypeError("tolerance must be a TolerancePolicy.")
        if not isinstance(rank_, RankPolicy):
            raise TypeError("rank must be a RankPolicy.")
        if not isinstance(materialization_, MaterializationPolicy):
            raise TypeError("materialization must be a MaterializationPolicy.")
        if not isinstance(differentiation_, DifferentiationPolicy):
            raise TypeError("differentiation must be a DifferentiationPolicy.")
        if not isinstance(derivative_solve_, LinearDerivativeSolvePolicy):
            raise TypeError(
                "derivative_solve must be a LinearDerivativeSolvePolicy or None."
            )
        if not isinstance(failure_, FailurePolicy):
            raise TypeError("failure must be a FailurePolicy.")
        if not isinstance(resources_, SolveResourcePolicy):
            raise TypeError("resources must be a SolveResourcePolicy.")
        self.method = method_
        self.tolerance = tolerance_
        self.rank = rank_
        self.materialization = materialization_
        self.preconditioning = preconditioning
        self.recycling = recycling
        self.differentiation = differentiation_
        self.derivative_solve = derivative_solve_
        self.failure = failure_
        self.precision = precision
        self.resources = resources_
        self.require_device_binding = bool(require_device_binding)


for _artifact_value in (DifferentiationPolicy, FailurePolicy, MixedPrecisionPolicy):
    register_artifact_value(
        f"phydrax.linalg.policy:{_artifact_value.__name__}",
        _artifact_value,
    )

del _artifact_value


__all__ = [
    "FGMRES",
    "GMRES",
    "LSMR",
    "MINRES",
    "PCG",
    "AbstractLinearMethod",
    "AutoLinearMethod",
    "BiCGStab",
    "BlockCG",
    "BlockGMRES",
    "ConjugateGradient",
    "Craig",
    "CudssExecutionPolicy",
    "CudssMemoryPolicy",
    "DenseCholesky",
    "DenseLU",
    "DenseQR",
    "DenseSVD",
    "DerivativeSolveRoute",
    "DifferentiationMode",
    "DifferentiationPolicy",
    "FailureMode",
    "FailurePolicy",
    "GeneralizedLSMR",
    "KrylovOrthogonalization",
    "LinearDerivativeSolvePolicy",
    "LinearSolveCheckPolicy",
    "LinearSolveControl",
    "LinearSolvePolicy",
    "MixedPrecisionPolicy",
    "PrecisionDType",
    "ProjectedPCG",
    "RankPolicy",
    "RecyclingExtraction",
    "RecyclingPolicy",
    "RecyclingRefresh",
    "ResidualScalingKind",
    "SolveResourcePolicy",
    "SparseCholesky",
    "SparseLDLT",
    "SparseLU",
    "SparseQR",
    "StructuredDirect",
    "TolerancePolicy",
]
