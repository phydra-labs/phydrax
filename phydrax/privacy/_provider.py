#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpy.typing as npt

from .._fingerprint import canonical_fingerprint
from .._jax_config import x64_enabled
from ..typing import parse, PRNGKey, PyTree
from ._accounting import (
    _dp_accounting,
    account_mechanism_trace,
    AccountingMethod,
    MechanismTrace,
    PrivacyGuarantee,
)
from ._definition import RandomnessAssurance
from ._release import certify_private_release, PrivacyCertificate
from ._training import (
    _NATIVE_PROVIDER_ID,
    _NATIVE_PROVIDER_VERSION,
    PrivateTrainingPlan,
)


def _fresh_accountant(method: AccountingMethod, dp: Any, /) -> object:
    neighboring = dp.NeighboringRelation.ADD_OR_REMOVE_ONE
    if method is AccountingMethod.PLD:
        return dp.pld.PLDAccountant(neighboring)
    if method is AccountingMethod.RDP:
        return dp.rdp.RdpAccountant(neighboring_relation=neighboring)
    raise ValueError(f"Unsupported accounting method {method!r}.")


def _dpsgd_event(
    dp: Any,
    noise_multiplier: float,
    iterations: int,
    /,
    *,
    sampling_prob: float,
) -> object:
    return dp.SelfComposedDpEvent(
        dp.PoissonSampledDpEvent(
            sampling_prob,
            dp.GaussianDpEvent(noise_multiplier),
        ),
        iterations,
    )


def _poisson_batches(
    num_examples: int,
    /,
    *,
    sampling_probability: float,
    iterations: int,
    seed: int,
    start_step: int = 0,
) -> Iterator[npt.NDArray[np.intp]]:
    if type(num_examples) is not int or num_examples < 1:
        raise ValueError("num_examples must be a positive integer.")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if type(start_step) is not int:
        raise TypeError("start_step must be an integer.")
    if not 0 <= start_step <= iterations:
        raise ValueError("start_step lies outside the prepared training schedule.")
    # PCG64 consumes exactly one 64-bit word per float64 uniform draw.
    # Jump to the same batch a continuous execution would have produced.
    generator = np.random.PCG64(seed)
    generator.advance(start_step * num_examples)
    rng = np.random.Generator(generator)

    def _stream() -> Iterator[npt.NDArray[np.intp]]:
        for _ in range(start_step, iterations):
            yield np.flatnonzero(rng.random(num_examples) < sampling_probability)

    return _stream()


def _clip_single_gradient(
    raw_grad: PyTree,
    is_padding: jax.Array,
    /,
    *,
    l2_clip_norm: float,
    nan_safe: bool,
    out_dtype: np.dtype[Any],
) -> PyTree:
    leaves, treedef = jax.tree_util.tree_flatten(raw_grad)
    if not leaves:
        return raw_grad
    all_finite = jnp.asarray(True, dtype=jnp.bool_)
    for leaf in leaves:
        if jnp.issubdtype(leaf.dtype, jnp.complexfloating):
            raise TypeError(
                "The private gradient mechanism requires real-valued parameters."
            )
        all_finite = all_finite & jnp.all(jnp.isfinite(leaf))
    keep = (~is_padding) & (
        all_finite if nan_safe else jnp.asarray(True, dtype=jnp.bool_)
    )
    safe_leaves = [jnp.where(keep, leaf, jnp.zeros_like(leaf)) for leaf in leaves]
    combined_dtype = np.dtype(jnp.result_type(out_dtype, *(g.dtype for g in safe_leaves)))
    norm_dtype = np.dtype(np.finfo(combined_dtype).dtype)
    zero = jnp.asarray(0.0, dtype=norm_dtype)
    one = jnp.asarray(1.0, dtype=norm_dtype)
    max_abs = zero
    for leaf in safe_leaves:
        if leaf.size > 0:
            max_abs = jnp.maximum(max_abs, jnp.max(jnp.abs(leaf)).astype(norm_dtype))
    # A reciprocal of a large finite gradient can flush to zero. Normalize
    # with two normal powers of two; never form the full norm or its reciprocal.
    mantissa, exponent = jnp.frexp(max_abs)
    first = exponent // 2
    scale1 = jnp.ldexp(one, -first)
    scale2 = jnp.ldexp(one, first - exponent)
    scaled_leaves = [
        jax.lax.optimization_barrier(leaf.astype(combined_dtype) * scale1) * scale2
        for leaf in safe_leaves
    ]
    scaled_sq = zero
    for scaled in scaled_leaves:
        scaled_sq += jnp.sum(jnp.abs(scaled) ** 2, dtype=norm_dtype)
    norm = jnp.sqrt(jnp.where(max_abs > zero, scaled_sq, one))
    clip_norm = jnp.asarray(l2_clip_norm, dtype=norm_dtype)
    needs_clip = max_abs > clip_norm * (mantissa / norm)
    clipped = [
        jnp.where(needs_clip, (scaled / norm) * clip_norm, leaf).astype(out_dtype)
        for scaled, leaf in zip(scaled_leaves, safe_leaves, strict=True)
    ]
    return jax.tree_util.tree_unflatten(treedef, clipped)


def _accumulate_clipped(
    single_example: Callable[[tuple[PyTree, ...], jax.Array | None, jax.Array], PyTree],
    batch_args: tuple[PyTree, ...],
    case_keys: jax.Array | None,
    padding_mask: jax.Array,
    batch_size: int,
    /,
    *,
    microbatch_size: int | None,
    out_dtype: np.dtype[Any],
) -> PyTree:
    key_axis = None if case_keys is None else 0
    if microbatch_size is None:
        per_example = jax.vmap(single_example, in_axes=(0, key_axis, 0))(
            batch_args, case_keys, padding_mask
        )
        return jax.tree_util.tree_map(
            lambda leaf: jnp.sum(leaf, axis=0, dtype=out_dtype), per_example
        )

    first_batch = jax.tree_util.tree_map(lambda leaf: leaf[0], batch_args)
    first_key = None if case_keys is None else case_keys[0]
    shape_spec = jax.eval_shape(single_example, first_batch, first_key, padding_mask[0])
    init_acc = jax.tree_util.tree_map(
        lambda leaf: jnp.zeros(leaf.shape, dtype=out_dtype), shape_spec
    )
    if microbatch_size == 1:

        def scan_step(
            acc: PyTree,
            item: tuple[tuple[PyTree, ...], jax.Array | None, jax.Array],
        ) -> tuple[PyTree, None]:
            b_slice, c_key, pad = item
            grad_i = single_example(b_slice, c_key, pad)
            return jax.tree_util.tree_map(lambda a, g: a + g, acc, grad_i), None

        summed, _ = jax.lax.scan(
            scan_step, init_acc, (batch_args, case_keys, padding_mask)
        )
        return summed

    rem = (-batch_size) % microbatch_size
    if rem > 0:
        padded_batch = jax.tree_util.tree_map(
            lambda leaf: jnp.concatenate(
                (leaf, jnp.broadcast_to(leaf[:1], (rem, *leaf.shape[1:]))), axis=0
            ),
            batch_args,
        )
        padded_keys = (
            None
            if case_keys is None
            else jnp.concatenate(
                (case_keys, jnp.broadcast_to(case_keys[:1], (rem, *case_keys.shape[1:]))),
                axis=0,
            )
        )
        padded_mask = jnp.concatenate(
            (padding_mask, jnp.ones((rem,), dtype=jnp.bool_)), axis=0
        )
    else:
        padded_batch, padded_keys, padded_mask = batch_args, case_keys, padding_mask
    num_chunks = (batch_size + rem) // microbatch_size
    chunked_batch = jax.tree_util.tree_map(
        lambda leaf: leaf.reshape((num_chunks, microbatch_size, *leaf.shape[1:])),
        padded_batch,
    )
    chunked_keys = (
        None
        if padded_keys is None
        else padded_keys.reshape((num_chunks, microbatch_size, *padded_keys.shape[1:]))
    )
    chunked_mask = padded_mask.reshape((num_chunks, microbatch_size))
    chunk_vmap = jax.vmap(single_example, in_axes=(0, key_axis, 0))

    def chunk_step(
        acc: PyTree,
        item: tuple[tuple[PyTree, ...], jax.Array | None, jax.Array],
    ) -> tuple[PyTree, None]:
        c_batch, c_keys, c_mask = item
        chunk_grads = chunk_vmap(c_batch, c_keys, c_mask)
        chunk_sum = jax.tree_util.tree_map(
            lambda leaf: jnp.sum(leaf, axis=0, dtype=out_dtype), chunk_grads
        )
        return jax.tree_util.tree_map(lambda a, g: a + g, acc, chunk_sum), None

    summed, _ = jax.lax.scan(
        chunk_step, init_acc, (chunked_batch, chunked_keys, chunked_mask)
    )
    return summed


def _clipped_grad(
    loss_function: Callable[..., Any],
    /,
    *,
    l2_clip_norm: float,
    normalize_by: float = 1.0,
    microbatch_size: int | None = None,
    nan_safe: bool = True,
    dtype: np.dtype[Any] | type[np.floating[Any]] = np.float32,
    argnums: int = 0,
    batch_argnums: int | tuple[int, ...] = 1,
    keep_batch_dim: bool = True,
    prng_argnum: int | None = None,
) -> Callable[..., PyTree]:
    if not math.isfinite(l2_clip_norm) or l2_clip_norm <= 0.0:
        raise ValueError("l2_clip_norm must be finite and positive.")
    if not math.isfinite(normalize_by) or normalize_by <= 0.0:
        raise ValueError("normalize_by must be finite and positive.")
    if microbatch_size is not None and (
        type(microbatch_size) is not int or microbatch_size < 1
    ):
        raise ValueError("microbatch_size must be a positive integer or None.")
    if type(argnums) is not int or argnums < 0:
        raise ValueError("argnums must be a non-negative integer.")
    if isinstance(batch_argnums, int):
        if isinstance(batch_argnums, bool):
            raise TypeError("batch_argnums must be an integer or tuple of integers.")
        batch_indices: tuple[int, ...] = (batch_argnums,)
    else:
        batch_indices = tuple(batch_argnums)
    if (
        not batch_indices
        or any(type(idx) is not int or idx < 0 for idx in batch_indices)
        or len(set(batch_indices)) != len(batch_indices)
    ):
        raise ValueError("batch_argnums must contain unique non-negative integers.")
    if argnums in batch_indices:
        raise ValueError("argnums cannot overlap with batch_argnums.")
    if prng_argnum is not None:
        if type(prng_argnum) is not int or prng_argnum < 0:
            raise ValueError("prng_argnum must be a non-negative integer or None.")
        if prng_argnum == argnums or prng_argnum in batch_indices:
            raise ValueError("prng_argnum cannot overlap with argnums or batch_argnums.")

    out_dtype = np.dtype(dtype)
    grad_fn = jax.grad(loss_function, argnums=argnums)

    def clipped_gradient_fn(
        *args: Any,
        is_padding_example: Any = None,
        **kwargs: Any,
    ) -> PyTree:
        batch_args = tuple(args[index] for index in batch_indices)
        batch_leaves = jax.tree_util.tree_leaves(batch_args)
        if not batch_leaves:
            raise ValueError("Batch arguments must contain at least one array leaf.")
        if batch_leaves[0].ndim < 1:
            raise ValueError("All batch argument leaves must have a leading case axis.")
        batch_size = batch_leaves[0].shape[0]
        for leaf in batch_leaves[1:]:
            if leaf.ndim < 1 or leaf.shape[0] != batch_size:
                raise ValueError(
                    "All batch argument leaves must share leading axis size."
                )
        if is_padding_example is None:
            padding_mask = jnp.zeros((batch_size,), dtype=jnp.bool_)
        else:
            padding_mask = jnp.asarray(is_padding_example, dtype=jnp.bool_)
            if padding_mask.shape != (batch_size,):
                raise ValueError(
                    f"is_padding_example must have shape ({batch_size},), "
                    f"got {padding_mask.shape}."
                )
        if batch_size == 0:
            return jax.tree_util.tree_map(
                lambda leaf: jnp.zeros(leaf.shape, dtype=out_dtype), args[argnums]
            )
        case_keys = (
            None
            if prng_argnum is None
            else jr.split(parse(args[prng_argnum], PRNGKey, "case key"), batch_size)
        )

        def single_example(
            batch_slices: tuple[PyTree, ...],
            case_key: jax.Array | None,
            is_pad: jax.Array,
        ) -> PyTree:
            call_args = list(args)
            for index, sliced in zip(batch_indices, batch_slices, strict=True):
                call_args[index] = (
                    jax.tree_util.tree_map(
                        lambda leaf: jnp.expand_dims(leaf, axis=0), sliced
                    )
                    if keep_batch_dim
                    else sliced
                )
            if prng_argnum is not None:
                call_args[prng_argnum] = case_key
            raw_grad = grad_fn(*call_args, **kwargs)
            return _clip_single_gradient(
                raw_grad,
                is_pad,
                l2_clip_norm=l2_clip_norm,
                nan_safe=nan_safe,
                out_dtype=out_dtype,
            )

        summed = _accumulate_clipped(
            single_example,
            batch_args,
            case_keys,
            padding_mask,
            batch_size,
            microbatch_size=microbatch_size,
            out_dtype=out_dtype,
        )
        denom = jnp.asarray(normalize_by, dtype=out_dtype)
        return jax.tree_util.tree_map(
            lambda leaf: jnp.asarray(leaf, dtype=out_dtype) / denom, summed
        )

    return clipped_gradient_fn


def _add_gaussian_noise(
    clipped_gradient: PyTree,
    key: jax.Array,
    /,
    *,
    stddev: float,
    dtype: np.dtype[Any],
) -> PyTree:
    leaves, treedef = jax.tree_util.tree_flatten(clipped_gradient)
    if not leaves:
        return clipped_gradient
    leaf_keys = jr.split(parse(key, PRNGKey, "key"), len(leaves))
    scale = jnp.asarray(stddev, dtype=dtype)
    noisy = [
        jnp.asarray(leaf, dtype=dtype)
        + scale * jr.normal(leaf_key, leaf.shape, dtype=dtype)
        for leaf, leaf_key in zip(leaves, leaf_keys, strict=True)
    ]
    return jax.tree_util.tree_unflatten(treedef, noisy)


@dataclass(frozen=True, slots=True)
class _PreparedPrivateGradient:
    """One inseparable sampler, clipping query, noiser, and accountant event."""

    training_plan: PrivateTrainingPlan
    noise_multiplier: float
    per_step_trace: MechanismTrace
    planned_guarantee: PrivacyGuarantee
    sampler_seed: int = field(repr=False, compare=False)
    prepared_id: str = field(init=False)
    provider_id: str = _NATIVE_PROVIDER_ID
    provider_version: str = _NATIVE_PROVIDER_VERSION
    mechanism_id: str = "poisson-gaussian-dp-sgd"
    randomness: RandomnessAssurance = RandomnessAssurance.RESEARCH_PRNG

    def __post_init__(self) -> None:
        if not isinstance(self.training_plan, PrivateTrainingPlan):
            raise TypeError("training_plan must be a PrivateTrainingPlan.")
        if not math.isfinite(self.noise_multiplier) or self.noise_multiplier <= 0.0:
            raise ValueError("noise_multiplier must be finite and positive.")
        if not isinstance(self.per_step_trace, MechanismTrace):
            raise TypeError("per_step_trace must be a MechanismTrace.")
        if not isinstance(self.planned_guarantee, PrivacyGuarantee):
            raise TypeError("planned_guarantee must be a PrivacyGuarantee.")
        if type(self.sampler_seed) is not int or self.sampler_seed < 0:
            raise ValueError("sampler_seed must be a non-negative integer.")
        object.__setattr__(
            self,
            "prepared_id",
            canonical_fingerprint(
                {
                    "kind": "prepared-private-gradient",
                    "training_plan_id": self.training_plan.plan_id,
                    "noise_multiplier": self.noise_multiplier,
                    "per_step_trace_id": self.per_step_trace.trace_id,
                    "planned_guarantee_id": self.planned_guarantee.guarantee_id,
                    "provider_id": self.provider_id,
                    "provider_version": self.provider_version,
                    "mechanism_id": self.mechanism_id,
                    "randomness": self.randomness.value,
                }
            ),
        )

    @property
    def _dtype(self) -> np.dtype[Any]:
        return np.dtype(self.training_plan.mechanism.dtype)

    def batch_iterator(
        self, num_examples: int, /, *, start_step: int = 0
    ) -> Iterator[npt.NDArray[np.intp]]:
        mechanism = self.training_plan.mechanism
        batches = _poisson_batches(
            num_examples,
            sampling_probability=mechanism.sampling_probability,
            iterations=mechanism.iterations,
            seed=self.sampler_seed,
            start_step=start_step,
        )
        # Every case can be included. Refuse an unrepresentable worst-case sum
        # before sampling, rather than condition failure on private gradients.
        per_case_limit = float(np.finfo(self._dtype).max) / num_examples
        if (
            max(mechanism.clipping_norm, mechanism.clipping_norm / mechanism.normalize_by)
            > per_case_limit
        ):
            raise ValueError(
                "The private gradient sum exceeds the mechanism dtype capacity."
            )
        return batches

    def clipped_grad(
        self,
        loss_function: Callable[..., Any],
        /,
        *,
        argnums: int = 0,
        batch_argnums: int | tuple[int, ...] = 1,
        keep_batch_dim: bool = True,
        prng_argnum: int | None = None,
    ) -> Callable[..., PyTree]:
        mechanism = self.training_plan.mechanism
        return _clipped_grad(
            loss_function,
            l2_clip_norm=mechanism.clipping_norm,
            normalize_by=mechanism.normalize_by,
            microbatch_size=mechanism.microbatch_size,
            nan_safe=True,
            dtype=self._dtype,
            argnums=argnums,
            batch_argnums=batch_argnums,
            keep_batch_dim=keep_batch_dim,
            prng_argnum=prng_argnum,
        )

    def privatize(self, clipped_gradient: PyTree, key: jax.Array, /) -> PyTree:
        """Add this release's isotropic Gaussian noise, drawn from `key`.

        The mechanism's noise is stateless: every release draws from its own
        semantically addressed key, so no noise state is carried or persisted.
        """
        mechanism = self.training_plan.mechanism
        sensitivity = mechanism.clipping_norm / mechanism.normalize_by
        return _add_gaussian_noise(
            clipped_gradient,
            key,
            stddev=self.noise_multiplier * sensitivity,
            dtype=self._dtype,
        )

    def trace(self, completed_steps: int, /) -> MechanismTrace:
        if type(completed_steps) is not int:
            raise TypeError("completed_steps must be an integer.")
        if not 1 <= completed_steps <= self.training_plan.mechanism.iterations:
            raise ValueError("completed_steps lies outside the prepared mechanism.")
        return MechanismTrace(self.per_step_trace.event_json, completed_steps)

    def qualification_profile_id(self) -> str:
        from ..qualification import builtin_capability_catalog

        mechanism = self.training_plan.mechanism
        support = {
            "unit": "operator-case",
            "adjacency": "add-or-remove-one",
            "trust-model": "central",
            "sampling": "poisson",
            "mechanism": "gaussian-dp-sgd",
            "accounting-provider-version": "0.6.0",
            "accountant": mechanism.accounting_method.value,
            "accountant-configuration": (
                "pld-discretization-1e-4"
                if mechanism.accounting_method is AccountingMethod.PLD
                else "rdp-default-orders"
            ),
            "microbatch-size": (
                "none" if mechanism.microbatch_size is None else mechanism.microbatch_size
            ),
            "dtype": mechanism.dtype,
            "process-count": 1,
            "device-count": 1,
            "randomness": "research-prng",
            "prng-implementation": "threefry2x32",
            "provider-version": self.provider_version,
            "static-case-schema": "fixed",
            "data-source": "in-memory-case-source",
        }
        declaration = builtin_capability_catalog().declaration("privacy.control-plane")
        matches = tuple(
            profile
            for profile in declaration.profiles
            if any(dict(item.attributes) == support for item in profile.support_tuples)
        )
        if len(matches) != 1:
            raise RuntimeError(
                "Prepared private mechanism has no unique qualification profile."
            )
        return matches[0].profile_id

    def certificate(self, completed_steps: int, /) -> PrivacyCertificate:
        return certify_private_release(
            self.training_plan.scope,
            self.trace(completed_steps),
            self.training_plan.budget,
            provider_id=self.provider_id,
            provider_version=self.provider_version,
            mechanism_id=self.mechanism_id,
            mechanism_plan_id=self.prepared_id,
            query_l2_sensitivity=(
                self.training_plan.mechanism.clipping_norm
                / self.training_plan.mechanism.normalize_by
            ),
            planned_iterations=self.training_plan.mechanism.iterations,
            randomness=self.randomness,
            accounting_method=self.training_plan.mechanism.accounting_method,
            qualification_profile_id=self.qualification_profile_id(),
        )


def _prepare_private_gradient(
    training_plan: PrivateTrainingPlan,
    /,
    *,
    noise_key: PRNGKey,
    sampler_seed: int,
) -> _PreparedPrivateGradient:
    """Prepare native Poisson Gaussian DP-SGD with calibrated DP accounting."""
    if not isinstance(training_plan, PrivateTrainingPlan):
        raise TypeError("training_plan must be a PrivateTrainingPlan.")
    mechanism = training_plan.mechanism
    if mechanism.dtype == "float64" and not x64_enabled():
        raise ValueError("The float64 private gradient mechanism requires JAX x64.")
    if mechanism.budget.epsilon <= 0.0:
        raise ValueError("Finite-noise DP-SGD requires a positive epsilon budget.")
    noise_key = parse(noise_key, PRNGKey, "noise_key")
    if str(jr.key_impl(noise_key)) != "threefry2x32":
        raise ValueError(
            "The initial private provider supports only JAX threefry2x32 keys."
        )
    if type(sampler_seed) is not int or sampler_seed < 0:
        raise ValueError("sampler_seed must be a non-negative integer.")

    dp = _dp_accounting()

    def event_for_noise(noise_multiplier: float) -> object:
        return _dpsgd_event(
            dp,
            noise_multiplier,
            mechanism.iterations,
            sampling_prob=mechanism.sampling_probability,
        )

    def make_accountant() -> object:
        return _fresh_accountant(mechanism.accounting_method, dp)

    noise_multiplier = float(
        dp.calibrate_dp_mechanism(
            make_fresh_accountant=make_accountant,
            make_event_from_param=event_for_noise,
            target_epsilon=mechanism.budget.epsilon,
            target_delta=mechanism.budget.delta,
        )
    )
    if not math.isfinite(noise_multiplier) or noise_multiplier <= 0.0:
        raise ValueError(
            "DP accountant did not produce a finite positive noise multiplier."
        )
    # The accounted Gaussian mechanism must be executable in its declared dtype.
    info = np.finfo(np.dtype(mechanism.dtype))
    sensitivity = mechanism.clipping_norm / mechanism.normalize_by
    for name, value in (
        ("clipping_norm", mechanism.clipping_norm),
        ("normalize_by", mechanism.normalize_by),
        ("query_l2_sensitivity", sensitivity),
        ("noise_stddev", sensitivity * noise_multiplier),
    ):
        if not float(info.tiny) <= value <= float(info.max):
            raise ValueError(
                f"{name} must be a positive normal finite {mechanism.dtype} value."
            )

    per_step_event = dp.PoissonSampledDpEvent(
        mechanism.sampling_probability,
        dp.GaussianDpEvent(noise_multiplier),
    )
    per_step_trace = MechanismTrace.from_event(per_step_event)
    full_trace = MechanismTrace(per_step_trace.event_json, mechanism.iterations)
    planned_guarantee = account_mechanism_trace(
        full_trace,
        mechanism.scope.definition,
        mechanism.budget,
        method=mechanism.accounting_method,
    )
    return _PreparedPrivateGradient(
        training_plan,
        noise_multiplier,
        per_step_trace,
        planned_guarantee,
        sampler_seed,
    )
