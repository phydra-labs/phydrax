#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""One-dimensional tabulated material properties with explicit units and validity."""

from __future__ import annotations

from typing import final

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._dtype_names import inexact_result_type
from .._interpolation import BoundsMode, linear_interpolate
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked, ConvertibleToArray
from ..units import UnitDefinition
from ._validity import PropertyValidityRange


@final
class TabulatedProperty(StrictModule, NonTrainableState):
    """Piecewise-linear 1D tabulated material property with explicit units."""

    argument: Array
    values: Array
    unit: UnitDefinition = eqx.field(static=True)
    argument_unit: UnitDefinition | None = eqx.field(static=True, default=None)
    validity: PropertyValidityRange | None = eqx.field(static=True, default=None)

    @checked
    def __init__(
        self,
        argument: ConvertibleToArray,
        values: ConvertibleToArray,
        unit: UnitDefinition,
        *,
        argument_unit: UnitDefinition | None = None,
        validity: PropertyValidityRange | None = None,
    ) -> None:
        raw_x = jnp.asarray(argument)
        raw_y = jnp.asarray(values)
        if jnp.issubdtype(raw_x.dtype, jnp.complexfloating):
            raise TypeError("Tabulated property arguments must be real-valued.")
        x_device = raw_x.astype(inexact_result_type(raw_x))
        y_device = raw_y.astype(inexact_result_type(raw_y))
        x_host = np.asarray(x_device, dtype=np.float64)
        if (
            x_host.ndim != 1
            or x_host.size < 2
            or y_device.ndim < 1
            or y_device.shape[0] != x_host.size
            or not np.all(np.isfinite(x_host))
            or np.any(np.diff(x_host) <= 0.0)
        ):
            raise ValueError("Tabulated property arguments must be ordered and aligned.")
        if not np.all(np.isfinite(np.asarray(y_device))):
            raise ValueError("Tabulated property values must be finite.")
        if validity is not None:
            if len(validity.variables) != 1:
                raise ValueError(
                    "TabulatedProperty validity must declare exactly one variable."
                )
            if argument_unit is not None and validity.units[0] != argument_unit:
                raise ValueError(
                    "TabulatedProperty validity unit must match argument_unit."
                )
        self.argument = x_device
        self.values = y_device
        self.unit = unit
        self.argument_unit = argument_unit
        self.validity = validity

    def _interpolate(self, query: Array, /, *, bounds: BoundsMode) -> Array:
        if self.values.ndim == 1:
            return linear_interpolate(
                self.argument, self.values, query, bounds=bounds
            ).values
        flat = self.values.reshape((self.values.shape[0], -1))
        out = jnp.stack(
            tuple(
                linear_interpolate(self.argument, flat[:, i], query, bounds=bounds).values
                for i in range(flat.shape[1])
            ),
            axis=-1,
        )
        return out.reshape((*query.shape, *self.values.shape[1:]))

    def evaluate(self, argument: ArrayLike) -> Array:
        """Interpolate property values, raising an error outside the table interval."""

        q = jnp.asarray(argument)
        return self._interpolate(q, bounds="error")

    def evaluate_with_validity(self, argument: ArrayLike, /) -> tuple[Array, Array]:
        """Interpolate property values and report elementwise domain validity.

        Queries outside the table or declared ``validity`` range return clipped
        boundary values with ``in_range=False`` so JIT-compiled workflows can
        inspect validity without failing mid-trace.
        """

        q_raw = jnp.asarray(argument)
        if jnp.issubdtype(q_raw.dtype, jnp.complexfloating):
            raise TypeError("Tabulated property queries must be real-valued.")
        q_dtype = inexact_result_type(q_raw, self.argument)
        q = q_raw.astype(q_dtype)
        lower = self.argument[0].astype(q_dtype)
        upper = self.argument[-1].astype(q_dtype)
        finite = jnp.isfinite(q)
        table_in_range = finite & (q >= lower) & (q <= upper)
        if self.validity is not None:
            in_range = table_in_range & self.validity.contains(
                **{self.validity.variables[0]: q}
            )
        else:
            in_range = table_in_range
        safe_q = jnp.where(finite, q, lower)
        values = self._interpolate(safe_q, bounds="clip")
        return values, in_range


__all__ = ["TabulatedProperty"]
