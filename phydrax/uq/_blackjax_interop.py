#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Optional BlackJAX transition-kernel interop adapter (`pip install phydrax[uq]`)."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import inspect
from collections.abc import Callable
from typing import Any, final

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array

from phydrax.typing import PRNGKey, PyTree

from .._frozendict import frozendict
from ._transition_kernel import AbstractMCMCTransitionKernel, MCMCTransitionEvidence


_MISSING_BLACKJAX_MESSAGE = (
    "BlackJAXKernel requires the optional 'uq' dependency extra "
    "(`pip install phydrax[uq]`)."
)


def _require_blackjax() -> Any:
    """Lazily verify and import the optional ``blackjax`` provider."""
    if importlib.util.find_spec("blackjax") is None:
        raise ImportError(_MISSING_BLACKJAX_MESSAGE)
    return importlib.import_module("blackjax")


def _contains_array(value: Any, /) -> bool:
    """Return True when ``value`` is or holds a JAX/NumPy numerical array leaf."""
    if eqx.is_array(value):
        return True
    leaves = jax.tree_util.tree_leaves(value)
    return any(eqx.is_array(leaf) for leaf in leaves)


def _record_field(record: Any, field: str, default: Any) -> Any:
    """Read a named field from a NamedTuple or dataclass without speculative fallbacks."""
    fields = getattr(type(record), "_fields", None)
    if isinstance(fields, tuple) and field in fields:
        return record[fields.index(field)]
    if dataclasses.is_dataclass(record):
        names = {item.name for item in dataclasses.fields(record)}
        if field in names:
            return getattr(record, field)
    return default


def _derive_kernel_id(algorithm: Callable[..., Any], name: str | None) -> str:
    if name is not None:
        label = str(name).strip()
        if not label:
            raise ValueError("name must be a non-empty string when provided.")
        return f"blackjax:{label}"
    differentiable = getattr(algorithm, "differentiable", None)
    if callable(differentiable):
        module_name = getattr(differentiable, "__module__", "")
        if isinstance(module_name, str) and module_name:
            leaf = module_name.rsplit(".", maxsplit=1)[-1]
            if leaf:
                return f"blackjax:{leaf}"
    algo_name = getattr(algorithm, "__name__", None)
    if isinstance(algo_name, str) and algo_name:
        return f"blackjax:{algo_name}"
    return f"blackjax:{type(algorithm).__name__}"


def _detect_requires_init_key(algorithm: Callable[..., Any]) -> bool:
    init_fn = getattr(algorithm, "init", None)
    if not callable(init_fn):
        return False
    parameters = inspect.signature(init_fn).parameters
    for candidate in ("rng_key", "key"):
        param = parameters.get(candidate)
        if param is not None and param.default is inspect.Parameter.empty:
            return True
    return False


@final
class BlackJAXKernel(AbstractMCMCTransitionKernel):
    """Wrap a BlackJAX transition factory with a compatible state/step protocol.

    Array-valued keyword arguments are placed in ``dynamic_parameters`` so they
    remain JAX PyTree leaves (updatable via ``eqx.tree_at`` without recompilation),
    while scalar hyperparameters and callables are stored in static ``parameters``.
    """

    algorithm: Callable[..., Any] = eqx.field(static=True)
    dynamic_parameters: frozendict[str, Any]
    parameters: frozendict[str, Any] = eqx.field(static=True)
    info_adapter: Callable[[Any, Any], MCMCTransitionEvidence] | None = eqx.field(
        static=True
    )
    position_extractor: Callable[[Any], PyTree[Array]] | None = eqx.field(static=True)
    _kernel_id: str = eqx.field(static=True)
    _requires_init_key: bool = eqx.field(static=True)

    def __init__(
        self,
        algorithm: Callable[..., Any],
        /,
        *,
        name: str | None = None,
        info_adapter: Callable[[Any, Any], MCMCTransitionEvidence] | None = None,
        position_extractor: Callable[[Any], PyTree[Array]] | None = None,
        requires_init_key: bool | None = None,
        **kwargs: Any,
    ) -> None:
        _require_blackjax()
        if not callable(algorithm):
            raise TypeError("algorithm must be a callable BlackJAX sampling factory.")
        if info_adapter is not None and not callable(info_adapter):
            raise TypeError("info_adapter must be callable or None.")
        if position_extractor is not None and not callable(position_extractor):
            raise TypeError("position_extractor must be callable or None.")
        if requires_init_key is not None and not isinstance(requires_init_key, bool):
            raise TypeError("requires_init_key must be a bool or None.")

        dynamic_items: dict[str, Any] = {}
        static_items: dict[str, Any] = {}
        for param_name, param_value in kwargs.items():
            if _contains_array(param_value):
                dynamic_items[param_name] = param_value
            else:
                static_items[param_name] = param_value

        self.algorithm = algorithm
        self.dynamic_parameters = frozendict(dynamic_items)
        self.parameters = frozendict(static_items)
        self.info_adapter = info_adapter
        self.position_extractor = position_extractor
        self._kernel_id = _derive_kernel_id(algorithm, name)
        self._requires_init_key = (
            _detect_requires_init_key(algorithm)
            if requires_init_key is None
            else requires_init_key
        )

    @property
    def kernel_id(self) -> str:
        return self._kernel_id

    @property
    def requires_init_key(self) -> bool:
        return self._requires_init_key

    def _bind_algorithm(self, log_density: Callable[[PyTree[Any]], Array]) -> Any:
        merged = {**self.parameters, **self.dynamic_parameters}
        return self.algorithm(log_density, **merged)

    def init(
        self,
        position: PyTree[Array],
        log_density: Callable[[PyTree[Any]], Array],
        /,
        *,
        key: PRNGKey | None = None,
    ) -> PyTree[Any]:
        bound = self._bind_algorithm(log_density)
        if self._requires_init_key:
            if key is None:
                raise ValueError(
                    f"Kernel {self._kernel_id!r} requires a PRNG key for initialization."
                )
            return bound.init(position, key)
        return bound.init(position)

    def step(
        self,
        key: PRNGKey,
        state: PyTree[Any],
        log_density: Callable[[PyTree[Any]], Array],
        /,
    ) -> tuple[PyTree[Any], MCMCTransitionEvidence]:
        bound = self._bind_algorithm(log_density)
        next_state, info = bound.step(key, state)
        if self.info_adapter is not None:
            evidence = self.info_adapter(next_state, info)
            if not isinstance(evidence, MCMCTransitionEvidence):
                raise TypeError(
                    "info_adapter must return an MCMCTransitionEvidence instance."
                )
            return next_state, evidence
        evidence = MCMCTransitionEvidence(
            acceptance_rate=_record_field(info, "acceptance_rate", jnp.nan),
            divergent=_record_field(info, "is_divergent", False)
            | ~jnp.asarray(_record_field(info, "nonans", True), dtype=jnp.bool_),
            energy=_record_field(info, "energy", jnp.nan),
            num_integration_steps=_record_field(info, "num_integration_steps", 1),
            num_trajectory_expansions=_record_field(info, "num_trajectory_expansions", 0),
            log_density=_record_field(next_state, "logdensity", jnp.nan),
        )
        return next_state, evidence

    def position(self, state: PyTree[Any], /) -> PyTree[Array]:
        if self.position_extractor is not None:
            return self.position_extractor(state)
        sentinel = object()
        extracted = _record_field(state, "position", sentinel)
        if extracted is sentinel:
            raise TypeError(
                "BlackJAX state does not expose a 'position' field; "
                "supply position_extractor to BlackJAXKernel."
            )
        return extracted


__all__ = ["BlackJAXKernel"]
