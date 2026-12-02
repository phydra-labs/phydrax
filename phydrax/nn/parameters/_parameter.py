#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
from jax import Array

from phydrax.typing import PyTree

from ..._strict import StrictModule
from ..._trainable import ParameterOwner
from ...typing import checked
from ._transforms import AbstractParameterTransform


class TransformedParameter(StrictModule, ParameterOwner):
    """Trainable unconstrained coordinates with a physical-value transformation."""

    raw: PyTree[Array]
    transform: AbstractParameterTransform

    @checked
    def __init__(self, raw: PyTree[Array], transform: AbstractParameterTransform) -> None:
        leaves = jax.tree_util.tree_leaves(raw)
        if not leaves:
            raise ValueError("raw must contain at least one array leaf.")
        if any(not eqx.is_inexact_array(leaf) for leaf in leaves):
            raise TypeError("Every raw parameter leaf must be an inexact JAX array.")
        self.raw = raw
        self.transform = transform

    def value(self) -> Array:
        """Return the physical parameter represented by the raw coordinates."""
        return self.transform(self.raw)

    def __call__(self) -> Array:
        return self.value()


__all__ = ["TransformedParameter"]
