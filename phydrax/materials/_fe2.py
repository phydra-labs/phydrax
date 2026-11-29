#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import types
from collections.abc import Callable
from typing import final, Self

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..ein import contract


def _solver_identity(micro_solver: Callable[[Array], FE2Result], /) -> str:
    if isinstance(micro_solver, (types.FunctionType, types.MethodType)):
        return f"{micro_solver.__module__}.{micro_solver.__qualname__}"
    solver_type = type(micro_solver)
    return f"{solver_type.__module__}.{solver_type.__qualname__}"


@final
class FE2Result(StrictModule):
    """Homogenized stress, consistent tangent, and Hill–Mandel micro residual."""

    average_stress: Array
    consistent_tangent: Array
    micro_residual_norm: Array


@final
class FE2Plan(StrictModule, NonTrainableState):
    """General FE2 micro-solver plan wrapping a callable RVE homogenization map."""

    micro_solver: Callable[[Array], FE2Result]
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        micro_solver: Callable[[Array], FE2Result],
        *,
        plan_id: str | None = None,
    ) -> None:
        if not callable(micro_solver):
            raise TypeError("micro_solver must be callable.")
        if plan_id is None:
            identifier = canonical_fingerprint(
                {
                    "kind": "fe2-plan",
                    "micro_solver": _solver_identity(micro_solver),
                }
            )
        else:
            identifier = str(plan_id)
            if not identifier:
                raise ValueError("plan_id must be nonempty.")
        self.micro_solver = micro_solver
        self.plan_id = identifier

    def evaluate(self, macro_strain: ArrayLike, /) -> FE2Result:
        result = self.micro_solver(jnp.asarray(macro_strain))
        if not isinstance(result, FE2Result):
            raise TypeError("FE2 micro solver returned invalid result.")
        return result


@final
class LinearFE2Plan(StrictModule, NonTrainableState):
    """Linear RVE localization with Hill–Mandel energy diagnostics."""

    strain_localization: Array
    stiffness: Array
    measure_weights: Array
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        strain_localization: ArrayLike,
        stiffness: ArrayLike,
        measure_weights: ArrayLike,
        *,
        plan_id: str | None = None,
    ) -> None:
        localization = jnp.asarray(strain_localization)
        moduli = jnp.asarray(stiffness)
        weights = jnp.asarray(measure_weights)
        if localization.ndim != 3 or localization.shape[-1] != localization.shape[-2]:
            raise ValueError("FE2 localization requires shape (point, strain, strain).")
        if moduli.shape != localization.shape:
            raise ValueError("FE2 stiffness and localization arrays must align.")
        if weights.shape != (localization.shape[0],):
            raise ValueError("FE2 measure weights must align and be positive.")
        if plan_id is None:
            weights_host = np.asarray(weights)
            if not bool(np.all(np.isfinite(weights_host) & (weights_host > 0.0))):
                raise ValueError("FE2 measure weights must align and be positive.")
            identifier = canonical_fingerprint(
                {
                    "kind": "linear-fe2-plan",
                    "strain_localization": array_tree_fingerprint(
                        np.asarray(localization)
                    ),
                    "stiffness": array_tree_fingerprint(np.asarray(moduli)),
                    "measure_weights": array_tree_fingerprint(weights_host),
                }
            )
        else:
            identifier = str(plan_id)
            if not identifier:
                raise ValueError("plan_id must be nonempty.")
            weights = eqx.error_if(
                weights,
                jnp.any(~jnp.isfinite(weights) | (weights <= 0.0)),
                "FE2 measure weights must align and be positive.",
            )
        self.strain_localization = localization
        self.stiffness = moduli
        self.measure_weights = weights
        self.plan_id = identifier

    @classmethod
    def create(
        cls,
        strain_localization: ArrayLike,
        stiffness: ArrayLike,
        measure_weights: ArrayLike,
        /,
        *,
        plan_id: str | None = None,
    ) -> Self:
        localization = jnp.asarray(strain_localization)
        moduli = jnp.asarray(stiffness)
        weights = jnp.asarray(measure_weights)
        if localization.ndim != 3 or localization.shape[-1] != localization.shape[-2]:
            raise ValueError("FE2 localization requires shape (point, strain, strain).")
        if moduli.shape != localization.shape:
            raise ValueError("FE2 stiffness and localization arrays must align.")
        if weights.shape != (localization.shape[0],) or not bool(
            jnp.all(jnp.isfinite(weights) & (weights > 0.0))
        ):
            raise ValueError("FE2 measure weights must align and be positive.")
        return cls(localization, moduli, weights, plan_id=plan_id)

    def evaluate(self, macro_strain: ArrayLike, /) -> FE2Result:
        strain = jnp.asarray(macro_strain)
        if strain.shape != (self.strain_localization.shape[-1],):
            raise ValueError("Macro strain does not match the FE2 strain basis.")
        weights = self.measure_weights / jnp.sum(self.measure_weights)
        micro_strain = contract("qij,j->qi", self.strain_localization, strain)
        micro_stress = contract("qij,qj->qi", self.stiffness, micro_strain)
        average_stress = contract("q,qi->i", weights, micro_stress)
        consistent_tangent = contract(
            "q,qij,qjk->ik", weights, self.stiffness, self.strain_localization
        )
        micro_work = contract("q,qi,qi->", weights, micro_stress, micro_strain)
        macro_work = contract("i,i->", average_stress, strain)
        residual = jnp.abs(micro_work - macro_work)
        return FE2Result(average_stress, consistent_tangent, residual)


__all__ = ["FE2Plan", "FE2Result", "LinearFE2Plan"]
