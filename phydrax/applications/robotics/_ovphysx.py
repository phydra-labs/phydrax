#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional capability-gated ``ovphysx`` DLPack qualification oracle.

This module never imports ``ovphysx`` at module load time. Capability probes
and runtime imports stay strictly behind `ovphysx_availability` and
`import_backend_module`, while `OVPHYSX_ORACLE_PROFILE` declares
``differentiability="none"`` and refuses automatic differentiation and JAX
transformations before any external buffer is touched.
"""

from __future__ import annotations

import hashlib
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Any,
    assert_never,
    final,
    get_args,
    Literal,
    Protocol,
    runtime_checkable,
)

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, core as jax_core
from jax.typing import ArrayLike, DTypeLike

from ..._external_runtime import ExternalDerivativeSupport, ExternalTransport
from ..._fingerprint import canonical_fingerprint
from ..._jax_context import inside_jax_transformation
from ..._model._component import ExecutionCapabilities
from ..._strict import StrictModule
from ..._trainable import NonTrainableState
from ...backends._availability import import_backend_module, probe_backend
from ...backends._types import (
    BackendAvailability,
    BackendCapabilities,
    BackendDistributionCapabilities,
    BackendTransferEvidence,
    BackendUnavailableError,
)
from ...typing import checked, parse
from ._backend import (
    ROBOTICS_OPERATIONS,
    RoboticsBackendProfile,
    RoboticsOperation,
    RoboticsOperationCapability,
    RoboticsOperationEvidence,
    RoboticsOperationStatus,
)


type OVPhysXDeviceKind = Literal["cpu", "cuda"]
type OVPhysXComparisonStatus = Literal["matched", "diverged", "refused"]
type OVPhysXDivergenceReason = Literal["tolerance-exceeded", "nonfinite-value"]

_OVPHYSX_DTYPES: tuple[str, ...] = ("float32",)
_OVPHYSX_PROFILE_DEVICES: tuple[str, ...] = ("cpu", "gpu")
_OVPHYSX_SOLVERS: tuple[str, ...] = ("tgs", "pgs")
_OVPHYSX_CONTACT_FEATURES: tuple[str, ...] = (
    "box-box",
    "box-capsule",
    "capsule-capsule",
    "mesh-sdf",
    "plane-box",
    "plane-capsule",
    "plane-sphere",
    "sphere-box",
    "sphere-capsule",
    "sphere-sphere",
)
_OVPHYSX_DERIVATIVE_FREE_ALTERNATIVES: tuple[str, ...] = (
    "phydrax.optim.OpenEvolutionStrategy",
    "phydrax.optim.POUNDERS",
    "phydrax.optim.search_differential_evolution",
    "phydrax.uq.fit_eki",
)
_DLPACK_CPU_DEVICE_TYPE = 1
_DLPACK_CUDA_DEVICE_TYPE = 2
_NON_COMPARED_DIFFERENT_LAW_ITEMS: tuple[str, ...] = (
    "trajectories",
    "contact-forces",
    "impulses",
)


@runtime_checkable
class _SupportsDLPack(Protocol):
    def __dlpack__(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class _SupportsDLPackDevice(Protocol):
    def __dlpack_device__(self) -> tuple[int, int]: ...


@runtime_checkable
class _HasDType(Protocol):
    @property
    def dtype(self) -> Any: ...


def _non_empty_identifier(value: str, name: str, /) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str.")
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{name} must be non-empty.")
    return normalized


def _nonnegative_int(value: int, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    parsed = int(value)
    if parsed < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return parsed


def _positive_finite_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be positive and finite.")
    return parsed


def _nonnegative_finite_float(value: float, name: str, /) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a real number.")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0.0:
        raise ValueError(f"{name} must be nonnegative and finite.")
    return parsed


def _canonical_shape(shape: Sequence[int], name: str, /) -> tuple[int, ...]:
    if isinstance(shape, (str, bytes)) or not isinstance(shape, Sequence):
        raise TypeError(f"{name} must be a sequence of nonnegative integers.")
    return tuple(_nonnegative_int(extent, f"{name} dimension") for extent in shape)


def _unique_identifiers(values: Sequence[str], name: str, /) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{name} must be a sequence of non-empty strings.")
    normalized = tuple(_non_empty_identifier(item, name) for item in values)
    if not normalized:
        raise ValueError(f"{name} must be non-empty.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must contain unique names.")
    return normalized


def _require_eager_execution(operation: str, /, *values: Any) -> None:
    """Refuse JAX transformations and traced values before any external call."""
    if inside_jax_transformation():
        raise TypeError(
            f"OVPhysX {operation} cannot execute inside JAX transformations "
            "(jit, vmap, grad, jvp, vjp); ovphysx declares differentiability='none' "
            "and requires eager execution with concrete arrays."
        )
    for leaf in jax.tree_util.tree_leaves(values):
        if isinstance(leaf, jax_core.Tracer):
            raise TypeError(
                f"OVPhysX {operation} requires concrete arrays and refuses JAX tracers "
                "(differentiability='none')."
            )


def _supported_operation(
    operation: RoboticsOperation,
    implementation: str,
    devices: Sequence[str],
    dtypes: Sequence[str],
    /,
    *,
    solvers: Sequence[str] = (),
    contact_features: Sequence[str] = (),
) -> RoboticsOperationCapability:
    return RoboticsOperationCapability(
        operation,
        supported=True,
        implementation=implementation,
        devices=devices,
        dtypes=dtypes,
        differentiability="none",
        solvers=solvers,
        contact_features=contact_features,
    )


def _unsupported_operation(
    operation: RoboticsOperation,
    implementation: str,
    reason: str,
    /,
) -> RoboticsOperationCapability:
    return RoboticsOperationCapability(
        operation,
        supported=False,
        implementation=implementation,
        differentiability="none",
        reason=reason,
    )


def _oracle_profile(
    devices: Sequence[str],
    dtypes: Sequence[str],
    /,
) -> RoboticsBackendProfile:
    ad_reason = "ovphysx does not support automatic differentiation"
    transform_reason = (
        "OVPhysXOracleAdapter is an eager external oracle and refuses JAX transformations"
    )
    operations: list[RoboticsOperationCapability] = []
    for operation in ROBOTICS_OPERATIONS:
        match operation:
            case "step":
                operations.append(
                    _supported_operation(
                        "step",
                        "OVPhysXOracleAdapter.step",
                        devices,
                        dtypes,
                        solvers=_OVPHYSX_SOLVERS,
                        contact_features=_OVPHYSX_CONTACT_FEATURES,
                    )
                )
            case "sensors":
                operations.append(
                    _supported_operation(
                        "sensors",
                        "OVPhysXOracleAdapter.read_state",
                        devices,
                        dtypes,
                    )
                )
            case "jvp" | "vjp":
                operations.append(
                    _unsupported_operation(operation, "OVPhysXOracleAdapter", ad_reason)
                )
            case "jit" | "vmap":
                operations.append(
                    _unsupported_operation(
                        operation, "OVPhysXOracleAdapter", transform_reason
                    )
                )
            case "forward-kinematics":
                operations.append(
                    _unsupported_operation(
                        operation,
                        "OVPhysXOracleAdapter",
                        "OVPhysXOracleAdapter exposes stepping and tensor readbacks, not standalone forward kinematics",
                    )
                )
            case "smooth-dynamics":
                operations.append(
                    _unsupported_operation(
                        operation,
                        "OVPhysXOracleAdapter",
                        "OVPhysXOracleAdapter exposes stepping and tensor readbacks, not standalone smooth dynamics",
                    )
                )
            case "contact":
                operations.append(
                    _unsupported_operation(
                        operation,
                        "OVPhysXOracleAdapter",
                        "OVPhysXOracleAdapter exposes stepping under PhysX contact laws, not standalone contact evaluation",
                    )
                )
            case "model-batching":
                operations.append(
                    _unsupported_operation(
                        operation,
                        "OVPhysXOracleAdapter",
                        "OVPhysXOracleAdapter operates on explicit external stage instances without JAX model-batching",
                    )
                )
            case _:
                assert_never(operation)
    return RoboticsBackendProfile(
        backend="ovphysx",
        implementation="OVPhysXOracleAdapter",
        operations=tuple(operations),
    )


OVPHYSX_BACKEND_CAPABILITIES = BackendCapabilities(
    backend="ovphysx",
    problem_kinds=("robotics.step", "robotics.sensors", "robotics.qualification-oracle"),
    execution="device",
    host_only=False,
    supports_matrix_free=False,
    supports_assembled=False,
    coordinate_dtypes=_OVPHYSX_DTYPES,
    supports_plan_prepare_solve_refresh=False,
    requires_explicit_release=True,
    distribution=BackendDistributionCapabilities(
        array_model="global",
        scopes=("single_device",),
        platforms=get_args(OVPhysXDeviceKind.__value__),
        transformations=(),
    ),
)

OVPHYSX_ORACLE_PROFILE: RoboticsBackendProfile = _oracle_profile(
    _OVPHYSX_PROFILE_DEVICES,
    _OVPHYSX_DTYPES,
)

_OVPHYSX_EXECUTION_CAPABILITIES = ExecutionCapabilities(
    "host-inference",
    host_only=True,
    stateful=True,
)


def ovphysx_availability() -> BackendAvailability:
    """Probe the optional ``ovphysx`` qualification provider without eager import."""
    return probe_backend(
        OVPHYSX_BACKEND_CAPABILITIES,
        module="ovphysx",
        requirement="install the optional ovphysx qualification provider (ovphysx)",
        distributions=("ovphysx",),
    )


def _profile_device_name(device: OVPhysXDeviceKind, /) -> str:
    match device:
        case "cpu":
            return "cpu"
        case "cuda":
            return "gpu"
        case _:
            assert_never(device)


@final
class OVPhysXDLPackTransferPolicy(StrictModule, NonTrainableState):
    """Zero-copy DLPack transfer contract for ``ovphysx`` qualification buffers."""

    transport: ExternalTransport = eqx.field(static=True)
    dtype: str = eqx.field(static=True)
    device: OVPhysXDeviceKind = eqx.field(static=True)
    require_finite: bool = eqx.field(static=True)
    allow_copy: bool = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        transport: ExternalTransport = "dlpack",
        dtype: DTypeLike = np.float32,
        device: OVPhysXDeviceKind = "cpu",
        require_finite: bool = True,
        allow_copy: bool = False,
    ) -> None:
        parsed_transport = parse(transport, ExternalTransport, "transport")
        match parsed_transport:
            case "dlpack":
                pass
            case "copy" | "cuda-ipc" | "ucx" | "chunked-stream":
                raise ValueError(
                    "OVPhysXDLPackTransferPolicy requires zero-copy transport='dlpack'."
                )
            case _:
                assert_never(parsed_transport)
        if not isinstance(require_finite, bool):
            raise TypeError("require_finite must be a bool.")
        if not isinstance(allow_copy, bool):
            raise TypeError("allow_copy must be a bool.")
        if allow_copy:
            raise ValueError(
                "OVPhysXDLPackTransferPolicy enforces zero-copy DLPack transfer (allow_copy=False)."
            )
        parsed_device = parse(device, OVPhysXDeviceKind, "device")
        parsed_dtype = np.dtype(dtype).name
        if parsed_dtype not in OVPHYSX_BACKEND_CAPABILITIES.coordinate_dtypes:
            allowed = ", ".join(OVPHYSX_BACKEND_CAPABILITIES.coordinate_dtypes)
            raise ValueError(
                f"ovphysx supports coordinate dtypes ({allowed}); got {parsed_dtype!r}."
            )
        self.transport = parsed_transport
        self.dtype = parsed_dtype
        self.device = parsed_device
        self.require_finite = require_finite
        self.allow_copy = allow_copy
        self.policy_id = canonical_fingerprint(
            {
                "kind": "ovphysx-dlpack-transfer-policy",
                "transport": parsed_transport,
                "dtype": parsed_dtype,
                "device": parsed_device,
                "require_finite": require_finite,
                "allow_copy": allow_copy,
            }
        )

    def _import_cpu(
        self,
        producer: _SupportsDLPack,
        name: str,
        expected_shape: tuple[int, ...] | None,
        /,
    ) -> tuple[Array, BackendTransferEvidence]:
        if isinstance(producer, _SupportsDLPackDevice):
            device_type, _ = producer.__dlpack_device__()
            if device_type != _DLPACK_CPU_DEVICE_TYPE:
                raise ValueError(
                    f"Zero-copy CPU DLPack transfer refuses non-CPU buffer {name!r} "
                    f"(DLDeviceType={device_type})."
                )
        host = np.from_dlpack(producer, copy=False)
        expected_dtype = np.dtype(self.dtype)
        if host.dtype != expected_dtype:
            raise TypeError(
                f"DLPack tensor {name!r} must have dtype {self.dtype}; "
                f"got {host.dtype.name}."
            )
        if expected_shape is not None and tuple(host.shape) != expected_shape:
            raise ValueError(
                f"DLPack tensor {name!r} must have shape {expected_shape}; "
                f"got {tuple(host.shape)}."
            )
        if self.require_finite and not bool(np.all(np.isfinite(host))):
            raise ValueError(f"DLPack tensor {name!r} contains non-finite values.")
        adopted = jnp.from_dlpack(host, copy=False)
        if np.dtype(adopted.dtype) != expected_dtype:
            raise TypeError(
                f"Adopted JAX tensor {name!r} must have dtype {self.dtype}; "
                f"got {np.dtype(adopted.dtype).name}."
            )
        evidence = BackendTransferEvidence(
            host_to_device_bytes=0,
            device_to_host_bytes=0,
            synchronization_count=0,
        )
        return adopted, evidence

    def _import_cuda(
        self,
        producer: _SupportsDLPack,
        name: str,
        expected_shape: tuple[int, ...] | None,
        /,
    ) -> tuple[Array, BackendTransferEvidence]:
        if isinstance(producer, _SupportsDLPackDevice):
            device_type, _ = producer.__dlpack_device__()
            if device_type != _DLPACK_CUDA_DEVICE_TYPE:
                raise ValueError(
                    f"Zero-copy CUDA DLPack transfer refuses non-CUDA buffer {name!r} "
                    f"(DLDeviceType={device_type})."
                )
        expected_dtype = np.dtype(self.dtype)
        if isinstance(producer, _HasDType):
            observed_dtype = np.dtype(producer.dtype)
            if observed_dtype != expected_dtype:
                raise TypeError(
                    f"DLPack tensor {name!r} must have dtype {self.dtype}; "
                    f"got {observed_dtype.name}."
                )
        adopted = jnp.from_dlpack(producer, copy=False)
        if np.dtype(adopted.dtype) != expected_dtype:
            raise TypeError(
                f"DLPack tensor {name!r} must have dtype {self.dtype}; "
                f"got {np.dtype(adopted.dtype).name}."
            )
        if expected_shape is not None and tuple(adopted.shape) != expected_shape:
            raise ValueError(
                f"DLPack tensor {name!r} must have shape {expected_shape}; "
                f"got {tuple(adopted.shape)}."
            )
        if self.require_finite:
            if not bool(jnp.all(jnp.isfinite(adopted))):
                raise ValueError(f"DLPack tensor {name!r} contains non-finite values.")
            evidence = BackendTransferEvidence(
                host_to_device_bytes=0,
                device_to_host_bytes=1,
                synchronization_count=1,
            )
        else:
            evidence = BackendTransferEvidence(
                host_to_device_bytes=0,
                device_to_host_bytes=0,
                synchronization_count=0,
            )
        return adopted, evidence

    def import_array(
        self,
        producer: Any,
        /,
        *,
        name: str = "tensor",
        expected_shape: Sequence[int] | None = None,
    ) -> tuple[Array, BackendTransferEvidence]:
        """Borrow one DLPack producer buffer zero-copy into JAX with strict validation."""
        _require_eager_execution("dlpack-import", producer)
        name_ = _non_empty_identifier(name, "name")
        shape_ = (
            None
            if expected_shape is None
            else _canonical_shape(expected_shape, "expected_shape")
        )
        if not isinstance(producer, _SupportsDLPack):
            raise TypeError(
                f"Zero-copy DLPack transfer requires {name_!r} to implement __dlpack__."
            )
        match self.device:
            case "cpu":
                return self._import_cpu(producer, name_, shape_)
            case "cuda":
                return self._import_cuda(producer, name_, shape_)
            case _:
                assert_never(self.device)

    def export_dlpack_host(
        self,
        value: Any,
        /,
        *,
        name: str = "tensor",
        expected_shape: Sequence[int] | None = None,
    ) -> tuple[np.ndarray, BackendTransferEvidence]:
        """Borrow one concrete CPU DLPack buffer as a zero-copy NumPy view."""
        _require_eager_execution("dlpack-export", value)
        name_ = _non_empty_identifier(name, "name")
        shape_ = (
            None
            if expected_shape is None
            else _canonical_shape(expected_shape, "expected_shape")
        )
        if self.device != "cpu":
            raise ValueError(
                "export_dlpack_host is valid only for device='cpu' transfer policies."
            )
        if not isinstance(value, _SupportsDLPack):
            raise TypeError(
                f"Zero-copy DLPack export requires {name_!r} to implement __dlpack__."
            )
        if isinstance(value, _SupportsDLPackDevice):
            device_type, _ = value.__dlpack_device__()
            if device_type != _DLPACK_CPU_DEVICE_TYPE:
                raise ValueError(
                    f"Zero-copy CPU DLPack export refuses non-CPU buffer {name_!r} "
                    f"(DLDeviceType={device_type})."
                )
        host = np.from_dlpack(value, copy=False)
        expected_dtype = np.dtype(self.dtype)
        if host.dtype != expected_dtype:
            raise TypeError(
                f"DLPack tensor {name_!r} must have dtype {self.dtype}; "
                f"got {host.dtype.name}."
            )
        if shape_ is not None and tuple(host.shape) != shape_:
            raise ValueError(
                f"DLPack tensor {name_!r} must have shape {shape_}; "
                f"got {tuple(host.shape)}."
            )
        if self.require_finite and not bool(np.all(np.isfinite(host))):
            raise ValueError(f"DLPack tensor {name_!r} contains non-finite values.")
        evidence = BackendTransferEvidence(
            host_to_device_bytes=0,
            device_to_host_bytes=0,
            synchronization_count=0,
        )
        return host, evidence


@final
class OVPhysXStepEvidence(StrictModule, NonTrainableState):
    """Typed step, numerical validity, and zero-copy DLPack transfer evidence."""

    step_index: int = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    time_s: float = eqx.field(static=True)
    operation_evidence: RoboticsOperationEvidence
    transfer_evidence: BackendTransferEvidence
    transport: ExternalTransport = eqx.field(static=True)
    provider_version: str = eqx.field(static=True)
    stage_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        step_index: int,
        dt: float,
        time_s: float,
        operation_evidence: RoboticsOperationEvidence,
        transfer_evidence: BackendTransferEvidence,
        transport: ExternalTransport = "dlpack",
        provider_version: str,
        stage_id: str,
    ) -> None:
        parsed_transport = parse(transport, ExternalTransport, "transport")
        match parsed_transport:
            case "dlpack":
                pass
            case "copy" | "cuda-ipc" | "ucx" | "chunked-stream":
                raise ValueError("OVPhysXStepEvidence requires transport='dlpack'.")
            case _:
                assert_never(parsed_transport)
        self.step_index = _nonnegative_int(step_index, "step_index")
        self.dt = _positive_finite_float(dt, "dt")
        self.time_s = _nonnegative_finite_float(time_s, "time_s")
        self.operation_evidence = operation_evidence
        self.transfer_evidence = transfer_evidence
        self.transport = parsed_transport
        self.provider_version = _non_empty_identifier(
            provider_version, "provider_version"
        )
        self.stage_id = _non_empty_identifier(stage_id, "stage_id")

    @property
    def status(self) -> Array:
        return self.operation_evidence.status

    @property
    def finite(self) -> Array:
        return self.operation_evidence.finite

    @property
    def successful(self) -> Array:
        return self.operation_evidence.successful


@final
class OVPhysXFirstDivergence(StrictModule, NonTrainableState):
    """Exact first step, object, field, and component where aligned trajectories diverge."""

    step_index: int = eqx.field(static=True)
    object_name: str = eqx.field(static=True)
    field_name: str = eqx.field(static=True)
    component_index: tuple[int, ...] = eqx.field(static=True)
    native_value: float = eqx.field(static=True)
    oracle_value: float = eqx.field(static=True)
    absolute_error: float = eqx.field(static=True)
    relative_error: float = eqx.field(static=True)
    threshold: float = eqx.field(static=True)
    reason: OVPhysXDivergenceReason = eqx.field(static=True)

    def __init__(
        self,
        *,
        step_index: int,
        object_name: str,
        field_name: str,
        component_index: Sequence[int],
        native_value: float,
        oracle_value: float,
        absolute_error: float,
        relative_error: float,
        threshold: float,
        reason: OVPhysXDivergenceReason,
    ) -> None:
        self.step_index = _nonnegative_int(step_index, "step_index")
        self.object_name = _non_empty_identifier(object_name, "object_name")
        self.field_name = _non_empty_identifier(field_name, "field_name")
        self.component_index = _canonical_shape(component_index, "component_index")
        self.native_value = float(native_value)
        self.oracle_value = float(oracle_value)
        self.absolute_error = float(absolute_error)
        self.relative_error = float(relative_error)
        self.threshold = _nonnegative_finite_float(threshold, "threshold")
        self.reason = parse(reason, OVPhysXDivergenceReason, "reason")

    def to_record(self) -> dict[str, object]:
        def _json_number(value: float, /) -> float | None:
            return value if math.isfinite(value) else None

        return {
            "step_index": self.step_index,
            "object_name": self.object_name,
            "field_name": self.field_name,
            "component_index": list(self.component_index),
            "native_value": _json_number(self.native_value),
            "oracle_value": _json_number(self.oracle_value),
            "absolute_error": _json_number(self.absolute_error),
            "relative_error": _json_number(self.relative_error),
            "threshold": self.threshold,
            "reason": self.reason,
        }


@final
class OVPhysXTrajectoryComparison(StrictModule, NonTrainableState):
    """Aligned trajectory comparison result with explicit law-equivalence gating."""

    status: OVPhysXComparisonStatus = eqx.field(static=True)
    law_equivalent: bool = eqx.field(static=True)
    compared_steps: int = eqx.field(static=True)
    object_names: tuple[str, ...] = eqx.field(static=True)
    field_names: tuple[str, ...] = eqx.field(static=True)
    abs_tol: float = eqx.field(static=True)
    rel_tol: float = eqx.field(static=True)
    max_absolute_error: float | None = eqx.field(static=True)
    max_relative_error: float | None = eqx.field(static=True)
    first_divergence: OVPhysXFirstDivergence | None
    not_compared: tuple[str, ...] = eqx.field(static=True)
    reason: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        status: OVPhysXComparisonStatus,
        law_equivalent: bool,
        compared_steps: int,
        object_names: Sequence[str],
        field_names: Sequence[str],
        abs_tol: float,
        rel_tol: float,
        max_absolute_error: float | None,
        max_relative_error: float | None,
        first_divergence: OVPhysXFirstDivergence | None,
        not_compared: Sequence[str],
        reason: str,
    ) -> None:
        parsed_status = parse(status, OVPhysXComparisonStatus, "status")
        if not isinstance(law_equivalent, bool):
            raise TypeError("law_equivalent must be a bool.")
        if first_divergence is not None and not isinstance(
            first_divergence, OVPhysXFirstDivergence
        ):
            raise TypeError("first_divergence must be OVPhysXFirstDivergence or None.")
        steps_ = _nonnegative_int(compared_steps, "compared_steps")
        objects_ = _unique_identifiers(object_names, "object_names")
        fields_ = _unique_identifiers(field_names, "field_names")
        abs_tol_ = _nonnegative_finite_float(abs_tol, "abs_tol")
        rel_tol_ = _nonnegative_finite_float(rel_tol, "rel_tol")
        not_compared_ = tuple(
            _non_empty_identifier(item, "not_compared") for item in not_compared
        )
        reason_ = _non_empty_identifier(reason, "reason")
        match parsed_status:
            case "matched":
                if not law_equivalent:
                    raise ValueError(
                        "Cannot declare status='matched' when law_equivalent=False."
                    )
                if first_divergence is not None:
                    raise ValueError("A matched comparison cannot carry a divergence.")
            case "diverged":
                if not law_equivalent:
                    raise ValueError(
                        "Cannot declare status='diverged' when law_equivalent=False."
                    )
                if first_divergence is None:
                    raise ValueError(
                        "A diverged comparison must record first_divergence."
                    )
            case "refused":
                if law_equivalent:
                    raise ValueError(
                        "Refused trajectory parity expects law_equivalent=False."
                    )
                if steps_ != 0 or first_divergence is not None or not not_compared_:
                    raise ValueError(
                        "A refused comparison must record compared_steps=0, "
                        "first_divergence=None, and non-empty not_compared."
                    )
            case _:
                assert_never(parsed_status)
        self.status = parsed_status
        self.law_equivalent = law_equivalent
        self.compared_steps = steps_
        self.object_names = objects_
        self.field_names = fields_
        self.abs_tol = abs_tol_
        self.rel_tol = rel_tol_
        self.max_absolute_error = (
            None if max_absolute_error is None else float(max_absolute_error)
        )
        self.max_relative_error = (
            None if max_relative_error is None else float(max_relative_error)
        )
        self.first_divergence = first_divergence
        self.not_compared = not_compared_
        self.reason = reason_

    @property
    def matched(self) -> bool:
        return self.status == "matched"

    @property
    def refused(self) -> bool:
        return self.status == "refused"

    def to_record(self) -> dict[str, object]:
        def _json_number(value: float | None, /) -> float | None:
            if value is None or not math.isfinite(value):
                return None
            return value

        return {
            "status": self.status,
            "law_equivalent": self.law_equivalent,
            "compared_steps": self.compared_steps,
            "object_names": list(self.object_names),
            "field_names": list(self.field_names),
            "abs_tol": self.abs_tol,
            "rel_tol": self.rel_tol,
            "max_absolute_error": _json_number(self.max_absolute_error),
            "max_relative_error": _json_number(self.max_relative_error),
            "first_divergence": None
            if self.first_divergence is None
            else self.first_divergence.to_record(),
            "not_compared": list(self.not_compared),
            "reason": self.reason,
        }


def _to_float64_host(value: Any, name: str, /) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim < 1 or array.shape[0] < 1:
        raise ValueError(
            f"Trajectory array {name!r} must have at least one step along axis 0."
        )
    return array


def _extract_nested_trajectory(
    native_map: Mapping[str, Any],
    oracle_map: Mapping[str, Any],
    object_names: tuple[str, ...] | None,
    /,
    *,
    require_equal_steps: bool,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray],
]:
    native_keys = tuple(
        sorted(_non_empty_identifier(k, "object_name") for k in native_map)
    )
    oracle_keys = tuple(
        sorted(_non_empty_identifier(k, "object_name") for k in oracle_map)
    )
    if native_keys != oracle_keys:
        raise ValueError("native_traj and oracle_traj must have identical object keys.")
    objects = native_keys if object_names is None else object_names
    if set(objects) != set(native_keys):
        raise ValueError("object_names must match the trajectory object keys.")
    field_set: set[str] | None = None
    native_grid: dict[tuple[str, str], np.ndarray] = {}
    oracle_grid: dict[tuple[str, str], np.ndarray] = {}
    step_count: int | None = None
    for obj in objects:
        native_fields = native_map[obj]
        oracle_fields = oracle_map[obj]
        if not isinstance(native_fields, Mapping) or not isinstance(
            oracle_fields, Mapping
        ):
            raise TypeError(
                "Nested trajectories must map object names to field mappings."
            )
        n_keys = tuple(
            sorted(_non_empty_identifier(k, "field_name") for k in native_fields)
        )
        o_keys = tuple(
            sorted(_non_empty_identifier(k, "field_name") for k in oracle_fields)
        )
        if not n_keys or n_keys != o_keys:
            raise ValueError(
                f"Object {obj!r} must declare identical non-empty field keys in native and oracle."
            )
        if field_set is None:
            field_set = set(n_keys)
        elif set(n_keys) != field_set:
            raise ValueError("All objects must declare identical trajectory fields.")
        for field_name in n_keys:
            n_arr = _to_float64_host(native_fields[field_name], f"{obj}.{field_name}")
            o_arr = _to_float64_host(oracle_fields[field_name], f"{obj}.{field_name}")
            if require_equal_steps:
                if n_arr.shape != o_arr.shape:
                    raise ValueError(
                        f"Shape mismatch for {obj!r}.{field_name}: {n_arr.shape} != {o_arr.shape}."
                    )
                if step_count is None:
                    step_count = n_arr.shape[0]
                elif n_arr.shape[0] != step_count:
                    raise ValueError("All trajectory arrays must share one step count.")
            native_grid[(obj, field_name)] = n_arr
            oracle_grid[(obj, field_name)] = o_arr
    return objects, tuple(sorted(field_set or ())), native_grid, oracle_grid


def _split_object_axis(
    array: np.ndarray,
    field_name: str,
    object_names: tuple[str, ...] | None,
    /,
) -> tuple[tuple[str, ...], list[np.ndarray]]:
    if object_names is not None:
        count = len(object_names)
        if count == 1:
            if array.ndim >= 2 and array.shape[1] == 1:
                return object_names, [array[:, 0, ...]]
            return object_names, [array]
        if array.ndim < 2 or array.shape[1] != count:
            raise ValueError(
                f"Field {field_name!r} with shape {array.shape} does not match "
                f"{count} object_names along axis 1."
            )
        return object_names, [array[:, index, ...] for index in range(count)]
    if array.ndim >= 3:
        count = array.shape[1]
        inferred = tuple(f"object_{index}" for index in range(count))
        return inferred, [array[:, index, ...] for index in range(count)]
    return ("object_0",), [array]


def _extract_flat_trajectory(
    native_map: Mapping[str, Any],
    oracle_map: Mapping[str, Any],
    object_names: tuple[str, ...] | None,
    /,
    *,
    require_equal_steps: bool,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray],
]:
    native_fields = tuple(
        sorted(_non_empty_identifier(k, "field_name") for k in native_map)
    )
    oracle_fields = tuple(
        sorted(_non_empty_identifier(k, "field_name") for k in oracle_map)
    )
    if not native_fields or native_fields != oracle_fields:
        raise ValueError(
            "native_traj and oracle_traj must have identical non-empty field keys."
        )
    resolved_objects: tuple[str, ...] | None = object_names
    native_grid: dict[tuple[str, str], np.ndarray] = {}
    oracle_grid: dict[tuple[str, str], np.ndarray] = {}
    step_count: int | None = None
    for field_name in native_fields:
        n_arr = _to_float64_host(native_map[field_name], field_name)
        o_arr = _to_float64_host(oracle_map[field_name], field_name)
        if require_equal_steps:
            if n_arr.shape != o_arr.shape:
                raise ValueError(
                    f"Shape mismatch for field {field_name!r}: {n_arr.shape} != {o_arr.shape}."
                )
            if step_count is None:
                step_count = n_arr.shape[0]
            elif n_arr.shape[0] != step_count:
                raise ValueError("All trajectory fields must share one step count.")
        n_objects, n_slices = _split_object_axis(n_arr, field_name, resolved_objects)
        o_objects, o_slices = _split_object_axis(o_arr, field_name, n_objects)
        if resolved_objects is None:
            resolved_objects = n_objects
        elif n_objects != resolved_objects or o_objects != resolved_objects:
            raise ValueError("All trajectory fields must agree on object count.")
        for obj, n_slice, o_slice in zip(
            resolved_objects, n_slices, o_slices, strict=True
        ):
            native_grid[(obj, field_name)] = n_slice
            oracle_grid[(obj, field_name)] = o_slice
    if resolved_objects is None:
        raise ValueError("Trajectory must contain at least one object.")
    return resolved_objects, native_fields, native_grid, oracle_grid


def _normalize_trajectories(
    native_traj: Mapping[str, Any] | ArrayLike,
    oracle_traj: Mapping[str, Any] | ArrayLike,
    object_names: tuple[str, ...] | None,
    /,
    *,
    require_equal_steps: bool,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray],
]:
    native_is_map = isinstance(native_traj, Mapping)
    oracle_is_map = isinstance(oracle_traj, Mapping)
    if native_is_map != oracle_is_map:
        raise TypeError(
            "native_traj and oracle_traj must both be mappings or both be arrays."
        )
    if not native_is_map:
        return _extract_flat_trajectory(
            {"state": native_traj},
            {"state": oracle_traj},
            object_names,
            require_equal_steps=require_equal_steps,
        )
    if not isinstance(native_traj, Mapping) or not isinstance(oracle_traj, Mapping):
        raise TypeError("Expected mapping trajectories.")
    if not native_traj or not oracle_traj:
        raise ValueError("Trajectory mappings must be non-empty.")
    first_native = next(iter(native_traj.values()))
    first_oracle = next(iter(oracle_traj.values()))
    if isinstance(first_native, Mapping) or isinstance(first_oracle, Mapping):
        return _extract_nested_trajectory(
            native_traj,
            oracle_traj,
            object_names,
            require_equal_steps=require_equal_steps,
        )
    return _extract_flat_trajectory(
        native_traj,
        oracle_traj,
        object_names,
        require_equal_steps=require_equal_steps,
    )


def _scan_aligned_step(
    step_index: int,
    object_names: tuple[str, ...],
    field_names: tuple[str, ...],
    native_grid: Mapping[tuple[str, str], np.ndarray],
    oracle_grid: Mapping[tuple[str, str], np.ndarray],
    abs_tol: float,
    rel_tol: float,
    /,
) -> tuple[OVPhysXFirstDivergence | None, float, float]:
    first_div: OVPhysXFirstDivergence | None = None
    max_abs = 0.0
    max_rel = 0.0
    for obj in object_names:
        for field_name in field_names:
            n_slice = native_grid[(obj, field_name)][step_index]
            o_slice = oracle_grid[(obj, field_name)][step_index]
            for comp_index in np.ndindex(n_slice.shape):
                nv = float(n_slice[comp_index])
                ov = float(o_slice[comp_index])
                if not (math.isfinite(nv) and math.isfinite(ov)):
                    max_abs = math.inf
                    max_rel = math.inf
                    if first_div is None:
                        first_div = OVPhysXFirstDivergence(
                            step_index=step_index,
                            object_name=obj,
                            field_name=field_name,
                            component_index=comp_index,
                            native_value=nv,
                            oracle_value=ov,
                            absolute_error=math.inf,
                            relative_error=math.inf,
                            threshold=abs_tol,
                            reason="nonfinite-value",
                        )
                    continue
                abs_err = abs(nv - ov)
                scale = max(abs(nv), abs(ov))
                rel_err = abs_err / scale if scale > 0.0 else 0.0
                threshold = abs_tol + rel_tol * scale
                if abs_err > max_abs:
                    max_abs = abs_err
                if rel_err > max_rel:
                    max_rel = rel_err
                if abs_err > threshold and first_div is None:
                    first_div = OVPhysXFirstDivergence(
                        step_index=step_index,
                        object_name=obj,
                        field_name=field_name,
                        component_index=comp_index,
                        native_value=nv,
                        oracle_value=ov,
                        absolute_error=abs_err,
                        relative_error=rel_err,
                        threshold=threshold,
                        reason="tolerance-exceeded",
                    )
    return first_div, max_abs, max_rel


def compare_aligned_trajectories(
    native_traj: Mapping[str, Any] | ArrayLike,
    oracle_traj: Mapping[str, Any] | ArrayLike,
    *,
    law_equivalent: bool,
    abs_tol: float,
    rel_tol: float,
    object_names: Sequence[str] | None = None,
) -> OVPhysXTrajectoryComparison:
    """Compare aligned trajectories with exact first-divergence detection.

    Explicitly refuses trajectory-parity claims when ``law_equivalent=False``,
    returning ``status="refused"`` with a populated ``not_compared`` list.
    """
    _require_eager_execution("trajectory-comparison", native_traj, oracle_traj)
    if not isinstance(law_equivalent, bool):
        raise TypeError("law_equivalent must be a bool.")
    abs_tol_ = _nonnegative_finite_float(abs_tol, "abs_tol")
    rel_tol_ = _nonnegative_finite_float(rel_tol, "rel_tol")
    names_ = (
        None
        if object_names is None
        else _unique_identifiers(object_names, "object_names")
    )
    objects, fields, native_grid, oracle_grid = _normalize_trajectories(
        native_traj,
        oracle_traj,
        names_,
        require_equal_steps=law_equivalent,
    )
    if not law_equivalent:
        not_compared = tuple(dict.fromkeys((*_NON_COMPARED_DIFFERENT_LAW_ITEMS, *fields)))
        return OVPhysXTrajectoryComparison(
            status="refused",
            law_equivalent=False,
            compared_steps=0,
            object_names=objects,
            field_names=fields,
            abs_tol=abs_tol_,
            rel_tol=rel_tol_,
            max_absolute_error=None,
            max_relative_error=None,
            first_divergence=None,
            not_compared=not_compared,
            reason=(
                "Trajectory parity is refused when law_equivalent=False; "
                "compare physical invariants only under non-equivalent solver or contact laws."
            ),
        )
    step_count = native_grid[(objects[0], fields[0])].shape[0]
    first_divergence: OVPhysXFirstDivergence | None = None
    max_abs = 0.0
    max_rel = 0.0
    for step_index in range(step_count):
        step_div, step_abs, step_rel = _scan_aligned_step(
            step_index,
            objects,
            fields,
            native_grid,
            oracle_grid,
            abs_tol_,
            rel_tol_,
        )
        if step_abs > max_abs:
            max_abs = step_abs
        if step_rel > max_rel:
            max_rel = step_rel
        if first_divergence is None and step_div is not None:
            first_divergence = step_div
    if first_divergence is None:
        return OVPhysXTrajectoryComparison(
            status="matched",
            law_equivalent=True,
            compared_steps=step_count,
            object_names=objects,
            field_names=fields,
            abs_tol=abs_tol_,
            rel_tol=rel_tol_,
            max_absolute_error=max_abs,
            max_relative_error=max_rel,
            first_divergence=None,
            not_compared=(),
            reason="all aligned trajectory steps matched within tolerance",
        )
    return OVPhysXTrajectoryComparison(
        status="diverged",
        law_equivalent=True,
        compared_steps=step_count,
        object_names=objects,
        field_names=fields,
        abs_tol=abs_tol_,
        rel_tol=rel_tol_,
        max_absolute_error=max_abs,
        max_relative_error=max_rel,
        first_divergence=first_divergence,
        not_compared=(),
        reason=(
            f"first divergence at step {first_divergence.step_index}, "
            f"object {first_divergence.object_name!r}, "
            f"field {first_divergence.field_name!r}"
        ),
    )


def _validate_field_shapes(
    field_shapes: Mapping[str, Sequence[int]], /
) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if not isinstance(field_shapes, Mapping) or not field_shapes:
        raise TypeError(
            "field_shapes must be a non-empty mapping of field names to shapes."
        )
    pairs: list[tuple[str, tuple[int, ...]]] = []
    for key in sorted(field_shapes):
        name = _non_empty_identifier(key, "field_name")
        shape = _canonical_shape(field_shapes[key], f"field_shapes[{name!r}]")
        pairs.append((name, shape))
    return tuple(pairs)


def _aggregate_transfer_evidence(
    items: Sequence[BackendTransferEvidence], /
) -> BackendTransferEvidence:
    h2d = jnp.asarray(0, dtype=jnp.int64)
    d2h = jnp.asarray(0, dtype=jnp.int64)
    syncs = jnp.asarray(0, dtype=jnp.int32)
    for item in items:
        h2d = h2d + item.host_to_device_bytes
        d2h = d2h + item.device_to_host_bytes
        syncs = syncs + item.synchronization_count
    return BackendTransferEvidence(
        host_to_device_bytes=h2d,
        device_to_host_bytes=d2h,
        synchronization_count=syncs,
    )


def _import_stage_runner_modules(
    availability: BackendAvailability, /
) -> tuple[Any, Any, Any, Any]:
    ovphysx = import_backend_module(availability, "robotics.step", "ovphysx")
    try:
        ovstage = importlib.import_module("ovstage")
        population = importlib.import_module("ovphysx.population")
        types_mod = importlib.import_module("ovphysx.types")
    except (ModuleNotFoundError, ImportError, OSError) as error:
        raise BackendUnavailableError(
            "ovphysx",
            "robotics.step",
            availability.requirement,
            f"missing ovphysx runtime companion module: {type(error).__name__}: {error}",
        ) from error
    return ovphysx, ovstage, population, types_mod


@dataclass(frozen=True, slots=True)
class _StagedDLPackBuffer:
    """Internal pairing of an extracted DLPack buffer and its staging transfer evidence."""

    buffer: Any
    transfer_evidence: BackendTransferEvidence


_OVPHYSX_ATTRIBUTE_TRAILING_SHAPES: Mapping[str, tuple[int, ...]] = {
    # Scalar per-object attributes -> (N,)
    "mass": (),
    "invMass": (),
    "density": (),
    "linearDamping": (),
    "angularDamping": (),
    "sleepThreshold": (),
    "contactOffset": (),
    "restOffset": (),
    "maxLinearVelocity": (),
    "maxAngularVelocity": (),
    "maxDepenetrationVelocity": (),
    "isSleeping": (),
    "enabled": (),
    "kinematic": (),
    "staticFriction": (),
    "dynamicFriction": (),
    "restitution": (),
    "jointPosition": (),
    "jointVelocity": (),
    "jointForce": (),
    "jointAcceleration": (),
    "dofPosition": (),
    "dofVelocity": (),
    "dofForce": (),
    # 3-vector per-object attributes -> (N, 3)
    "position": (3,),
    "linearVelocity": (3,),
    "angularVelocity": (3,),
    "linearAcceleration": (3,),
    "angularAcceleration": (3,),
    "force": (3,),
    "torque": (3,),
    "centerOfMass": (3,),
    "diagonalInertia": (3,),
    "scale": (3,),
    "translate": (3,),
    "gravity": (3,),
    # Quaternion / 4-vector per-object attributes -> (N, 4)
    "orientation": (4,),
    "orient": (4,),
    "quaternion": (4,),
    "quat": (4,),
    "rotation": (4,),
    "localRot0": (4,),
    "localRot1": (4,),
    "principalAxes": (4,),
    # 6-vector / 7-vector / matrix attributes
    "velocity": (6,),
    "spatialVelocity": (6,),
    "wrench": (6,),
    "forceTorque": (6,),
    "spatialForce": (6,),
    "pose": (7,),
    "rootPose": (7,),
    "transform7": (7,),
    "inertiaTensor": (3, 3),
    "transform": (4, 4),
    "worldMatrix": (4, 4),
}


def _infer_ovphysx_attribute_shape(
    attribute: str, object_count: int, /
) -> tuple[int, ...]:
    """Derive canonical ``(object_count, *trailing)`` shape for an ``ovphysx`` attribute."""
    clean = _non_empty_identifier(attribute, "attribute")
    leaf = clean.rsplit(":", 1)[-1].strip()
    trailing = _OVPHYSX_ATTRIBUTE_TRAILING_SHAPES.get(leaf)
    if trailing is None:
        raise ValueError(
            f"Unknown ovphysx attribute width for {attribute!r}; "
            "pass explicit field_shapes={attribute: shape}."
        )
    return (object_count, *trailing)


def _resolve_usd_field_shapes(
    attributes: tuple[str, ...],
    object_count: int,
    field_shapes: Mapping[str, tuple[int, ...]] | None,
    /,
) -> dict[str, tuple[int, ...]]:
    overrides: dict[str, tuple[int, ...]] = {}
    if field_shapes is not None:
        if not isinstance(field_shapes, Mapping):
            raise TypeError(
                "field_shapes must be a mapping of attribute names to shapes or None."
            )
        for key, shape in field_shapes.items():
            name = _non_empty_identifier(key, "field_name")
            if name not in attributes:
                raise ValueError(
                    f"field_shapes override {name!r} is not present in attributes {attributes!r}."
                )
            overrides[name] = _canonical_shape(shape, f"field_shapes[{name!r}]")
    return {
        attr: (
            overrides[attr]
            if attr in overrides
            else _infer_ovphysx_attribute_shape(attr, object_count)
        )
        for attr in attributes
    }


def _collect_live_attribute_rows(
    result: Any,
    stage: Any,
    ovstage: Any,
    object_names: tuple[str, ...],
    /,
) -> tuple[Any | None, dict[str, Any]]:
    row_by_name: dict[str, Any] = {}
    target_set = frozenset(object_names)
    with ovstage.PathDictionary(stage) as paths:
        for group in result.groups:
            if group.is_delete or group.is_array or not group.tensors:
                continue
            group_names = tuple(paths.get_path_strings(group.prim_list))
            tensor = group.tensors[0]
            if group_names == object_names:
                return tensor, row_by_name
            for row, prim_name in enumerate(group_names):
                if prim_name in target_set:
                    row_by_name[prim_name] = tensor[row]
    return None, row_by_name


def _extract_live_attribute_buffer(
    physx: Any,
    stage: Any,
    ovstage: Any,
    types_mod: Any,
    object_names: tuple[str, ...],
    attribute: str,
    open_results: list[Any],
    /,
    *,
    allow_copy: bool = False,
    target_device: OVPhysXDeviceKind = "cpu",
) -> tuple[Any, BackendTransferEvidence]:
    read_ctx = physx.read_sync(
        types_mod.SimObjectType.RIGID_BODY,
        [attribute],
        scope=types_mod.ObjectScope.ALL,
    )
    result = read_ctx.__enter__()
    open_results.append(read_ctx)
    full_tensor, row_by_name = _collect_live_attribute_rows(
        result, stage, ovstage, object_names
    )
    if full_tensor is not None:
        return full_tensor, BackendTransferEvidence(
            host_to_device_bytes=0,
            device_to_host_bytes=0,
            synchronization_count=0,
        )
    missing = [name for name in object_names if name not in row_by_name]
    if missing:
        raise RuntimeError(
            f"ovphysx read for attribute {attribute!r} is missing objects: {missing}."
        )
    if not allow_copy:
        raise ValueError(
            f"Zero-copy DLPack read for attribute {attribute!r} refused: ovphysx "
            "returned out-of-order or multi-group prim buffers requiring host "
            "copy (allow_copy=False)."
        )
    stacked = np.stack(
        [
            np.asarray(row_by_name[name].numpy(), dtype=np.float32)
            for name in object_names
        ],
        axis=0,
    )
    raw = np.empty(stacked.nbytes + 128, dtype=np.uint8)
    start = (-raw.ctypes.data) % 64
    aligned = raw[start : start + stacked.nbytes].view(np.float32).reshape(stacked.shape)
    aligned[...] = stacked
    aligned.setflags(write=False)
    copied_bytes = aligned.nbytes
    transfer = BackendTransferEvidence(
        host_to_device_bytes=copied_bytes if target_device == "cuda" else 0,
        device_to_host_bytes=copied_bytes,
        synchronization_count=len(object_names),
    )
    return aligned, transfer


def _build_live_ovphysx_runners(
    usd_path: Path,
    object_names: tuple[str, ...],
    attributes: tuple[str, ...],
    availability: BackendAvailability,
    /,
    *,
    allow_copy: bool = False,
    device: OVPhysXDeviceKind = "cpu",
) -> tuple[
    Callable[[float, Mapping[str, Array] | None], Mapping[str, Any]],
    Callable[[], Mapping[str, Any]],
    Callable[[], None],
    str,
]:
    ovphysx, ovstage, population, types_mod = _import_stage_runner_modules(availability)
    open_results: list[Any] = []
    released = False

    def close_reads() -> None:
        while open_results:
            ctx = open_results.pop()
            ctx.__exit__(None, None, None)

    with ExitStack() as stack:
        physx = ovphysx.PhysX()
        stack.callback(physx.destroy)
        stage = ovstage.Stage(f"phydrax-ovphysx-{usd_path.stem}")
        stack.callback(stage.destroy)

        def detach_if_attached() -> None:
            close_reads()
            if physx.is_stage_attached(stage):
                physx.wait_task(physx.detach_ovstage())

        stack.callback(detach_if_attached)
        ovstage.population.open_usd_with_desc(
            stage,
            str(usd_path),
            ordinal=1,
            time=ovstage.population.DEFAULT_TIME,
            descs=population.physics_population_descs(rendering=False),
        )
        stage.advance_write_floor(ordinal=1).wait()
        physx.wait_task(physx.attach_ovstage(stage, read_ordinal=1))
        stack.pop_all()

    def read_runner() -> Mapping[str, Any]:
        if released:
            raise RuntimeError("OVPhysXOracleAdapter session has already been released.")
        close_reads()
        outputs: dict[str, Any] = {}
        for attribute in attributes:
            buf, transfer = _extract_live_attribute_buffer(
                physx,
                stage,
                ovstage,
                types_mod,
                object_names,
                attribute,
                open_results,
                allow_copy=allow_copy,
                target_device=device,
            )
            outputs[attribute] = _StagedDLPackBuffer(buf, transfer)
        return outputs

    def step_runner(
        step_dt: float, inputs: Mapping[str, Array] | None
    ) -> Mapping[str, Any]:
        if released:
            raise RuntimeError("OVPhysXOracleAdapter session has already been released.")
        if inputs:
            raise ValueError(
                "Live USD ovphysx qualification rollout does not admit override inputs."
            )
        close_reads()
        physx.step_sync(step_dt)
        return read_runner()

    def release_runner() -> None:
        nonlocal released
        if released:
            return
        released = True
        close_reads()
        if physx.is_stage_attached(stage):
            physx.wait_task(physx.detach_ovstage())
        stage.destroy()
        physx.destroy()

    version = str(ovphysx.__version__)
    return step_runner, read_runner, release_runner, version


@final
class OVPhysXOracleAdapter(StrictModule, NonTrainableState):
    """Eager zero-copy DLPack adapter for the optional ``ovphysx`` oracle."""

    transfer_policy: OVPhysXDLPackTransferPolicy
    profile: RoboticsBackendProfile
    backend_capabilities: BackendCapabilities
    execution_capabilities: ExecutionCapabilities
    stage_id: str = eqx.field(static=True)
    provider_version: str = eqx.field(static=True)
    object_names: tuple[str, ...] = eqx.field(static=True)
    field_shapes: tuple[tuple[str, tuple[int, ...]], ...] = eqx.field(static=True)
    dt: float = eqx.field(static=True)
    _step_runner: Callable[[float, Mapping[str, Array] | None], Mapping[str, Any]] = (
        eqx.field(static=True)
    )
    _read_runner: Callable[[], Mapping[str, Any]] = eqx.field(static=True)
    _release_runner: Callable[[], None] | None = eqx.field(static=True)
    adapter_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        step_runner: Callable[[float, Mapping[str, Array] | None], Mapping[str, Any]],
        read_runner: Callable[[], Mapping[str, Any]],
        field_shapes: Mapping[str, Sequence[int]],
        object_names: Sequence[str],
        stage_id: str,
        provider_version: str,
        dt: float = 1.0 / 60.0,
        transfer_policy: OVPhysXDLPackTransferPolicy | None = None,
        release_runner: Callable[[], None] | None = None,
    ) -> None:
        for runner_name, runner in (
            ("step_runner", step_runner),
            ("read_runner", read_runner),
            ("release_runner", release_runner),
        ):
            if any(
                isinstance(leaf, jax.Array) for leaf in jax.tree_util.tree_leaves(runner)
            ):
                raise TypeError(
                    f"{runner_name} must not capture JAX array leaves in static storage."
                )
        policy = (
            OVPhysXDLPackTransferPolicy() if transfer_policy is None else transfer_policy
        )
        shapes_ = _validate_field_shapes(field_shapes)
        objects_ = _unique_identifiers(object_names, "object_names")
        stage_id_ = _non_empty_identifier(stage_id, "stage_id")
        version_ = _non_empty_identifier(provider_version, "provider_version")
        dt_ = _positive_finite_float(dt, "dt")
        profile_device = _profile_device_name(policy.device)
        self.transfer_policy = policy
        self.profile = _oracle_profile((profile_device,), (policy.dtype,))
        self.backend_capabilities = OVPHYSX_BACKEND_CAPABILITIES
        self.execution_capabilities = _OVPHYSX_EXECUTION_CAPABILITIES
        self.stage_id = stage_id_
        self.provider_version = version_
        self.object_names = objects_
        self.field_shapes = shapes_
        self.dt = dt_
        self._step_runner = step_runner
        self._read_runner = read_runner
        self._release_runner = release_runner
        self.adapter_id = canonical_fingerprint(
            {
                "kind": "ovphysx-oracle-adapter",
                "policy_id": policy.policy_id,
                "stage_id": stage_id_,
                "provider_version": version_,
                "object_names": list(objects_),
                "field_shapes": [[name, list(shape)] for name, shape in shapes_],
                "dt": dt_,
            }
        )

    @property
    def derivative_support(self) -> ExternalDerivativeSupport:
        """No automatic differentiation; derivative-free alternatives are never auto-selected."""
        return ExternalDerivativeSupport("none", _OVPHYSX_DERIVATIVE_FREE_ALTERNATIVES)

    @classmethod
    def from_usd_file(
        cls,
        usd_path: str | Path,
        /,
        *,
        object_names: Sequence[str],
        dt: float = 1.0 / 60.0,
        transfer_policy: OVPhysXDLPackTransferPolicy | None = None,
        attributes: Sequence[str] = ("position", "linearVelocity"),
        field_shapes: Mapping[str, tuple[int, ...]] | None = None,
        expected_sha256: str | None = None,
    ) -> OVPhysXOracleAdapter:
        """Open a pinned USD Physics stage through the live optional ``ovphysx`` provider."""
        _require_eager_execution("from_usd_file")
        path = Path(usd_path).expanduser().resolve(strict=True)
        if not path.is_file():
            raise ValueError(f"USD fixture path is not a regular file: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256:
            raise ValueError(
                f"USD fixture SHA-256 mismatch for {path.name}: "
                f"expected {expected_sha256}, observed {digest}."
            )
        objects_ = _unique_identifiers(object_names, "object_names")
        attrs_ = _unique_identifiers(attributes, "attributes")
        policy = (
            OVPhysXDLPackTransferPolicy() if transfer_policy is None else transfer_policy
        )
        resolved_shapes = _resolve_usd_field_shapes(attrs_, len(objects_), field_shapes)
        availability = ovphysx_availability()
        step_runner, read_runner, release_runner, version = _build_live_ovphysx_runners(
            path,
            objects_,
            attrs_,
            availability,
            allow_copy=policy.allow_copy,
            device=policy.device,
        )
        return cls(
            step_runner=step_runner,
            read_runner=read_runner,
            field_shapes=resolved_shapes,
            object_names=objects_,
            stage_id=f"usd-sha256:{digest}",
            provider_version=version,
            dt=dt,
            transfer_policy=policy,
            release_runner=release_runner,
        )

    def _import_outputs(
        self, raw_outputs: Any, /
    ) -> tuple[dict[str, Array], BackendTransferEvidence]:
        if not isinstance(raw_outputs, Mapping):
            raise TypeError(
                "OVPhysX oracle runner must return a mapping of field names to DLPack buffers."
            )
        expected_map = dict(self.field_shapes)
        missing = [name for name in expected_map if name not in raw_outputs]
        if missing:
            raise ValueError(
                f"OVPhysX oracle output is missing required fields: {', '.join(missing)}."
            )
        imported: dict[str, Array] = {}
        transfers: list[BackendTransferEvidence] = []
        for field_name, expected_shape in self.field_shapes:
            raw_item = raw_outputs[field_name]
            if isinstance(raw_item, _StagedDLPackBuffer):
                producer = raw_item.buffer
                transfers.append(raw_item.transfer_evidence)
            else:
                producer = raw_item
            array, transfer = self.transfer_policy.import_array(
                producer,
                name=field_name,
                expected_shape=expected_shape,
            )
            imported[field_name] = array
            transfers.append(transfer)
        return imported, _aggregate_transfer_evidence(transfers)

    def _validate_inputs(
        self, inputs: Mapping[str, Any] | None, /
    ) -> tuple[dict[str, Array] | None, list[BackendTransferEvidence]]:
        if inputs is None:
            return None, []
        if not isinstance(inputs, Mapping):
            raise TypeError("inputs must be a mapping of field names to DLPack buffers.")
        expected_map = dict(self.field_shapes)
        validated: dict[str, Array] = {}
        transfers: list[BackendTransferEvidence] = []
        for key in sorted(inputs):
            name = _non_empty_identifier(key, "input_name")
            array, transfer = self.transfer_policy.import_array(
                inputs[key],
                name=name,
                expected_shape=expected_map.get(name),
            )
            validated[name] = array
            transfers.append(transfer)
        return validated, transfers

    def read_state(
        self,
    ) -> tuple[dict[str, Array], RoboticsOperationEvidence, BackendTransferEvidence]:
        """Read current oracle state buffers strictly via zero-copy DLPack."""
        _require_eager_execution("read_state")
        raw_outputs = self._read_runner()
        imported, transfer = self._import_outputs(raw_outputs)
        op_evidence = RoboticsOperationEvidence(
            status=int(RoboticsOperationStatus.SUCCESS),
            finite=jnp.asarray(True, dtype=jnp.bool_),
            backend="ovphysx",
            operation="sensors",
            implementation="OVPhysXOracleAdapter.read_state",
            device=_profile_device_name(self.transfer_policy.device),
            dtype=self.transfer_policy.dtype,
            detail="zero-copy DLPack readback validated for shape, dtype, and finiteness",
        )
        return imported, op_evidence, transfer

    def step(
        self,
        *,
        dt: float | None = None,
        step_index: int = 0,
        time_s: float | None = None,
        inputs: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Array], OVPhysXStepEvidence]:
        """Advance the oracle by one eager step and validate outputs via DLPack."""
        _require_eager_execution("step", dt, time_s, inputs)
        step_dt = self.dt if dt is None else _positive_finite_float(dt, "dt")
        index_ = _nonnegative_int(step_index, "step_index")
        elapsed = (
            float(index_ + 1) * step_dt
            if time_s is None
            else _nonnegative_finite_float(time_s, "time_s")
        )
        validated_inputs, input_transfers = self._validate_inputs(inputs)
        raw_outputs = self._step_runner(step_dt, validated_inputs)
        imported, output_transfer = self._import_outputs(raw_outputs)
        total_transfer = _aggregate_transfer_evidence((*input_transfers, output_transfer))
        op_evidence = RoboticsOperationEvidence(
            status=int(RoboticsOperationStatus.SUCCESS),
            finite=jnp.asarray(True, dtype=jnp.bool_),
            backend="ovphysx",
            operation="step",
            implementation="OVPhysXOracleAdapter.step",
            device=_profile_device_name(self.transfer_policy.device),
            dtype=self.transfer_policy.dtype,
            detail="zero-copy DLPack step output validated with differentiability='none'",
        )
        step_evidence = OVPhysXStepEvidence(
            step_index=index_,
            dt=step_dt,
            time_s=elapsed,
            operation_evidence=op_evidence,
            transfer_evidence=total_transfer,
            transport=self.transfer_policy.transport,
            provider_version=self.provider_version,
            stage_id=self.stage_id,
        )
        return imported, step_evidence

    def rollout(
        self,
        steps: int,
        *,
        dt: float | None = None,
        initial_time_s: float = 0.0,
        include_initial: bool = False,
    ) -> tuple[dict[str, Array], tuple[OVPhysXStepEvidence, ...]]:
        """Execute an eager rollout and stack zero-copy DLPack outputs per field."""
        _require_eager_execution("rollout", dt, initial_time_s)
        step_count = _nonnegative_int(steps, "steps")
        if step_count == 0:
            raise ValueError("steps must be a positive integer.")
        step_dt = self.dt if dt is None else _positive_finite_float(dt, "dt")
        t0 = _nonnegative_finite_float(initial_time_s, "initial_time_s")
        if not isinstance(include_initial, bool):
            raise TypeError("include_initial must be a bool.")
        history: dict[str, list[Array]] = {name: [] for name, _ in self.field_shapes}
        if include_initial:
            initial_state, _, _ = self.read_state()
            for name, _ in self.field_shapes:
                history[name].append(initial_state[name])
        evidences: list[OVPhysXStepEvidence] = []
        for idx in range(step_count):
            state, evidence = self.step(
                dt=step_dt,
                step_index=idx,
                time_s=t0 + float(idx + 1) * step_dt,
            )
            evidences.append(evidence)
            for name, _ in self.field_shapes:
                history[name].append(state[name])
        stacked = {
            name: jnp.stack(history[name], axis=0) for name, _ in self.field_shapes
        }
        return stacked, tuple(evidences)

    def release(self) -> None:
        """Explicitly release any attached external ``ovphysx`` stage and instance."""
        _require_eager_execution("release")
        if self._release_runner is not None:
            self._release_runner()


__all__ = [
    "OVPHYSX_BACKEND_CAPABILITIES",
    "OVPHYSX_ORACLE_PROFILE",
    "OVPhysXComparisonStatus",
    "OVPhysXDeviceKind",
    "OVPhysXDivergenceReason",
    "OVPhysXDLPackTransferPolicy",
    "OVPhysXFirstDivergence",
    "OVPhysXOracleAdapter",
    "OVPhysXStepEvidence",
    "OVPhysXTrajectoryComparison",
    "compare_aligned_trajectories",
    "ovphysx_availability",
]
