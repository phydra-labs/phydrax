#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

from abc import abstractmethod

import equinox as eqx
from jax import Array

from phydrax.typing import PyTree

from .._strict import StrictModule


class AbstractChainSampleResult(StrictModule):
    """Correlated chain-by-draw samples with stable provenance semantics."""

    samples: eqx.AbstractVar[PyTree[Array]]

    @property
    @abstractmethod
    def num_chains(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def num_draws(self) -> int:
        raise NotImplementedError

    @property
    @abstractmethod
    def chain_provenance(self) -> str:
        raise NotImplementedError


__all__ = ["AbstractChainSampleResult"]
