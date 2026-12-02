#
#  Copyright 2026 PHYDRA, Inc. All rights reserved.
#


import abc
from typing import TYPE_CHECKING

import equinox as eqx
from jax import Array
from jax.typing import ArrayLike

from ..._strict import StrictModule
from ..._trainable import NonTrainableState


class _AbstractScaler(StrictModule, NonTrainableState):
    """Abstract base class for data scalers; fitted scaler statistics are FIXED."""

    @abc.abstractmethod
    def transform(self, x: ArrayLike) -> Array:
        """Transform input data."""
        raise NotImplementedError

    @abc.abstractmethod
    def inverse_transform(self, x: ArrayLike) -> Array:
        """Map transformed data back to the original scale."""
        raise NotImplementedError


class _AbstractScalerSpecifier(_AbstractScaler):
    """Wrapper base class for specific scalers backed by an affine scaler."""

    if TYPE_CHECKING:

        @property
        def scaler(self) -> _AbstractScaler: ...
    else:
        scaler: eqx.AbstractVar[_AbstractScaler]

    def transform(self, x: ArrayLike) -> Array:
        return self.scaler.transform(x)

    transform.__doc__ = _AbstractScaler.transform.__doc__

    def inverse_transform(self, x: ArrayLike) -> Array:
        return self.scaler.inverse_transform(x)

    inverse_transform.__doc__ = _AbstractScaler.inverse_transform.__doc__
