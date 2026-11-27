#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Persistent native provider workers and their meshing failure semantics."""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import numpy as np

from ..._config_state import worker_input
from ..._config_types import WorkerSetting
from ..._external_runtime import (
    NativeWorker,
    NativeWorkerCall,
    NativeWorkerError,
    NativeWorkerIdentity,
    NativeWorkerPolicy,
)
from ...logging import emit
from .._contracts import MeshingFailure, MeshingFailureCategory


_REJECTION_CATEGORIES = {
    "invalid_request": MeshingFailureCategory.INVALID_SPECIFICATION,
    "unsupported": MeshingFailureCategory.UNSUPPORTED_CAPABILITY,
    "resource_exhausted": MeshingFailureCategory.RESOURCE_EXHAUSTED,
    "library_failure": MeshingFailureCategory.PROVIDER_EXECUTION_FAILED,
}


def _category(error: NativeWorkerError, /) -> MeshingFailureCategory:
    match error.kind:
        case "unavailable":
            return MeshingFailureCategory.PROVIDER_UNAVAILABLE
        case "timeout":
            return MeshingFailureCategory.TIMED_OUT
        case "resource":
            return MeshingFailureCategory.RESOURCE_EXHAUSTED
        case "startup" | "exited" | "protocol":
            return MeshingFailureCategory.PROVIDER_EXECUTION_FAILED
        case "rejected":
            return _REJECTION_CATEGORIES[error.evidence["worker_kind"]]
        case _:
            raise ValueError(f"Unknown native worker failure kind {error.kind!r}.")


def _failure(provider: str, stage: str, error: NativeWorkerError, /) -> MeshingFailure:
    """Translate a worker failure; its evidence stays on ``__cause__``."""
    code = error.evidence.get("worker_kind", error.kind)
    returncode = error.evidence.get("returncode")
    log = str(error.evidence.get("log", "")).strip()
    message = f"{provider} {stage} failed ({code}): {error}"
    if returncode is not None:
        message += f" [exit status {returncode}]"
    if log:
        message += f"\n{log[-4000:]}"
    emit(
        "ERROR",
        "provider.worker.failed",
        "Native provider worker failed",
        provider=provider,
        stage=stage,
        failure_category=code,
        return_code=returncode,
    )
    return MeshingFailure(_category(error), message, provider_code=code, stage=stage)


class ProviderWorker:
    """One lazily launched native worker session reused by a provider.

    The executable is the explicit path, else the configured or ambient worker
    ``setting``, else ``default_executable`` on PATH. Selection is resolved only
    when starting a session. Runtime identity is probed once per session;
    a failed, closed, or call-exhausted session is replaced by a fresh launch at
    the next call and ``launches`` counts every session ever started. One
    reentrant lock serializes session creation, replacement, calls, and close
    across threads; it is always taken before the session's own lock.
    """

    def __init__(
        self,
        provider: str,
        /,
        *,
        executable: str | os.PathLike[str] | None,
        setting: WorkerSetting,
        default_executable: str,
        build_hint: str,
        launcher: Sequence[str] = (),
        arguments: Sequence[str] = (),
        policy: NativeWorkerPolicy | None = None,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self.provider = str(provider)
        self.executable = None if executable is None else str(executable)
        self.setting = setting
        self.default_executable = str(default_executable)
        self.build_hint = str(build_hint)
        self.launcher = tuple(str(value) for value in launcher)
        self.arguments = tuple(str(value) for value in arguments)
        self.policy = NativeWorkerPolicy() if policy is None else policy
        if not isinstance(self.policy, NativeWorkerPolicy):
            raise TypeError("policy must be NativeWorkerPolicy or None.")
        self.environment = dict(environment or {})
        self.launches = 0
        self._lock = threading.RLock()
        self._worker: NativeWorker | None = None

    def _resolve(self) -> str:
        requested = self.executable or (
            self.default_executable
            if (configured := worker_input(self.setting)) is None
            else configured
        )
        located = shutil.which(requested)
        if located is None:
            raise MeshingFailure(
                MeshingFailureCategory.PROVIDER_UNAVAILABLE,
                f"Cannot locate the {self.provider} worker {requested!r}. {self.build_hint}",
                stage="startup",
            )
        return located

    def session(self) -> NativeWorker:
        with self._lock:
            worker = self._worker
            if worker is not None and not worker.closed and not worker.exhausted:
                return worker
            if worker is not None:
                worker.close()
            executable = self._resolve()
            self.launches += 1
            try:
                self._worker = NativeWorker(
                    executable,
                    launcher=self.launcher,
                    arguments=self.arguments,
                    policy=self.policy,
                    environment=self.environment,
                )
            except NativeWorkerError as error:
                raise _failure(self.provider, "startup", error) from error
            return self._worker

    @contextmanager
    def session_lock(self) -> Iterator[None]:
        """Serialize compound operations against the active worker session."""
        with self._lock:
            yield

    def active_identity(self) -> NativeWorkerIdentity | None:
        """Return the identity of a live session without launching a new worker."""
        with self._lock:
            worker = self._worker
            if worker is None or worker.closed or worker.exhausted:
                return None
            return worker.identity

    @property
    def identity(self) -> NativeWorkerIdentity:
        return self.session().identity

    def call_with_identity(
        self,
        operation: str,
        parameters: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        /,
    ) -> tuple[NativeWorkerCall, NativeWorkerIdentity]:
        """Invoke one operation and return its result with the owning session identity."""
        # Holding the provider lock across the call keeps a concurrent caller from
        # replacing or closing this session between its selection and its use.
        with self._lock:
            worker = self.session()
            try:
                call = worker.call(
                    operation,
                    parameters,
                    arrays,
                    timeout=self.policy.operation_timeout_seconds,
                    maximum_input_bytes=self.policy.maximum_input_exchange_bytes,
                    maximum_output_bytes=self.policy.maximum_output_exchange_bytes,
                )
            except NativeWorkerError as error:
                raise _failure(self.provider, operation, error) from error
            return call, worker.identity

    def call(
        self,
        operation: str,
        parameters: Mapping[str, Any],
        arrays: Mapping[str, np.ndarray],
        /,
    ) -> NativeWorkerCall:
        return self.call_with_identity(operation, parameters, arrays)[0]

    def close(self) -> None:
        with self._lock:
            if self._worker is not None:
                self._worker.close()
                self._worker = None


__all__ = ["ProviderWorker"]
