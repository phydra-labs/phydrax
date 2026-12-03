#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Verified Butcher and additive IMEX tableaux for native Runge-Kutta solvers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, final

import equinox as eqx
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .._fingerprint import canonical_fingerprint
from .._strict import StaticRows, StrictModule
from .._trainable import NonTrainableState
from .._validation import nonnegative_integer, positive_integer, real_number_array


_TABLEAU_TOL = 1e-10
_FLAG_ATOL = 1e-13
_FLAG_RTOL = 1e-12


def _readonly_vector(values: tuple[float, ...], /) -> NDArray[np.float64]:
    array = np.array(values, dtype=np.float64)
    array.setflags(write=False)
    return array


def _readonly_matrix(rows: StaticRows[tuple[float, ...]], /) -> NDArray[np.float64]:
    array = np.array(rows, dtype=np.float64)
    array.setflags(write=False)
    return array


def _freeze_vector(array: NDArray[np.float64], /) -> tuple[float, ...]:
    return tuple(float(value) for value in array.tolist())


def _freeze_matrix(array: NDArray[np.float64], /) -> StaticRows[tuple[float, ...]]:
    return StaticRows(tuple(float(value) for value in row) for row in array.tolist())


def _validate_vector(values: ArrayLike, size: int, name: str, /) -> NDArray[np.float64]:
    array = real_number_array(values, name)
    if array.ndim != 1 or array.shape[0] != size:
        raise ValueError(f"{name} must be a 1D array of length {size}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite entries.")
    return array


def _validate_strictly_lower_matrix(
    values: ArrayLike, size: int, name: str, /
) -> NDArray[np.float64]:
    array = real_number_array(values, name)
    if array.ndim != 2 or array.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size}).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite entries.")
    if np.any(np.triu(array, k=0) != 0.0):
        raise ValueError(f"{name} must be strictly lower triangular.")
    return array


def _validate_dense_matrix(
    values: ArrayLike,
    num_stages: int,
    b_sol: NDArray[np.float64],
    /,
) -> NDArray[np.float64]:
    array = real_number_array(values, "b_dense")
    if array.ndim != 2 or array.shape[0] != num_stages or array.shape[1] < 1:
        raise ValueError(
            f"b_dense must have shape ({num_stages}, degree) with degree >= 1."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("b_dense must contain only finite entries.")
    if not np.allclose(array.sum(axis=1), b_sol, atol=_TABLEAU_TOL, rtol=1e-10):
        raise ValueError("b_dense row sums at theta=1 must agree with b_sol.")
    return array


def _validate_butcher_invariants(
    a_lower: NDArray[np.float64],
    a_diag: NDArray[np.float64] | None,
    a_pred: NDArray[np.float64] | None,
    c: NDArray[np.float64],
    b_sol: NDArray[np.float64],
    b_err: NDArray[np.float64] | None,
    b_err_secondary: NDArray[np.float64] | None,
    num_extra_dense: int,
    /,
) -> None:
    num_stages = c.shape[0]
    row_sums = a_lower.sum(axis=1) + (
        a_diag if a_diag is not None else np.zeros(num_stages, dtype=np.float64)
    )
    if not np.allclose(row_sums, c, atol=_TABLEAU_TOL, rtol=1e-10):
        raise ValueError("Butcher row sums sum(a_ij) + a_ii must equal c_i.")
    if not np.isclose(b_sol.sum(), 1.0, atol=_TABLEAU_TOL, rtol=0.0):
        raise ValueError("Butcher b_sol weights must sum to one.")
    if b_err is not None and not np.isclose(
        b_err.sum(), 0.0, atol=_TABLEAU_TOL, rtol=0.0
    ):
        raise ValueError("Butcher b_error weights must sum to zero.")
    if b_err_secondary is not None:
        if b_err is None:
            raise ValueError("b_error_secondary requires b_error.")
        if not np.isclose(b_err_secondary.sum(), 0.0, atol=_TABLEAU_TOL, rtol=0.0):
            raise ValueError("Butcher b_error_secondary weights must sum to zero.")
    if a_pred is not None and num_stages > 1:
        pred_sums = a_pred[1:].sum(axis=1)
        if not np.allclose(pred_sums, 1.0, atol=_TABLEAU_TOL, rtol=0.0):
            raise ValueError("Predictor row sums for rows >= 1 must equal one.")
    if num_extra_dense > 0:
        step_stages = num_stages - num_extra_dense
        if np.any(b_sol[step_stages:] != 0.0):
            raise ValueError("Extra dense stages must have zero b_sol weights.")
        if b_err is not None and np.any(b_err[step_stages:] != 0.0):
            raise ValueError("Extra dense stages must have zero b_error weights.")


def _derive_butcher_flags(
    a_lower: NDArray[np.float64],
    a_diag: NDArray[np.float64] | None,
    c: NDArray[np.float64],
    b_sol: NDArray[np.float64],
    num_extra_dense: int,
    /,
) -> tuple[bool, bool, bool, bool, bool, int | None, bool]:
    num_stages = c.shape[0]
    implicit = a_diag is not None
    explicit_first_stage = (not implicit) or bool(a_diag is not None and a_diag[0] == 0.0)
    if not implicit or a_diag is None:
        varying_diagonal = False
    else:
        implicit_diags = a_diag[1:] if explicit_first_stage else a_diag
        varying_diagonal = implicit_diags.size > 1 and not bool(
            np.allclose(
                implicit_diags,
                implicit_diags[0],
                atol=_FLAG_ATOL,
                rtol=_FLAG_RTOL,
            )
        )
    last_step = num_stages - 1 - num_extra_dense
    last_row = a_lower[last_step].copy()
    if a_diag is not None:
        last_row[last_step] += a_diag[last_step]
    ssal = bool(
        np.allclose(last_row, b_sol, atol=_FLAG_ATOL, rtol=_FLAG_RTOL)
        and np.isclose(c[last_step], 1.0, atol=_FLAG_ATOL, rtol=0.0)
    )
    fsal = bool(
        ssal and explicit_first_stage and np.isclose(c[0], 0.0, atol=_FLAG_ATOL, rtol=0.0)
    )
    fsal_stage = last_step if fsal else None
    stiffly_accurate = bool(implicit and ssal)
    return (
        implicit,
        explicit_first_stage,
        varying_diagonal,
        ssal,
        fsal,
        fsal_stage,
        stiffly_accurate,
    )


def _pad_lower(
    rows: Sequence[Sequence[float]], num_stages: int, /
) -> NDArray[np.float64]:
    matrix = np.zeros((num_stages, num_stages), dtype=np.float64)
    for idx, row in enumerate(rows):
        row_arr = np.asarray(row, dtype=np.float64)
        matrix[idx + 1, : row_arr.shape[0]] = row_arr
    return matrix


def _pad_sparse_matrix(
    num_stages: int,
    rows: dict[int, Sequence[tuple[int, float]]],
    /,
) -> NDArray[np.float64]:
    matrix = np.zeros((num_stages, num_stages), dtype=np.float64)
    for row_idx, entries in rows.items():
        for col_idx, value in entries:
            matrix[row_idx, col_idx] = value
    return matrix


def _pad_sparse_vector(
    num_stages: int, entries: Sequence[tuple[int, float]], /
) -> NDArray[np.float64]:
    vector = np.zeros(num_stages, dtype=np.float64)
    for idx, value in entries:
        vector[idx] = value
    return vector


def _validate_butcher_arrays(
    *,
    a_lower: ArrayLike,
    c: ArrayLike,
    b_sol: ArrayLike,
    a_diagonal: ArrayLike | None,
    a_predictor: ArrayLike | None,
    b_error: ArrayLike | None,
    b_error_secondary: ArrayLike | None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
    NDArray[np.float64] | None,
]:
    c_arr = real_number_array(c, "c")
    if c_arr.ndim != 1 or c_arr.shape[0] < 1 or not np.all(np.isfinite(c_arr)):
        raise ValueError("c must be a non-empty 1D array of finite values.")
    num_stages = c_arr.shape[0]
    a_lower_arr = _validate_strictly_lower_matrix(a_lower, num_stages, "a_lower")
    b_sol_arr = _validate_vector(b_sol, num_stages, "b_sol")
    a_diag_arr = (
        None
        if a_diagonal is None
        else _validate_vector(a_diagonal, num_stages, "a_diagonal")
    )
    if a_diag_arr is not None and not np.any(a_diag_arr != 0.0):
        raise ValueError(
            "a_diagonal must contain at least one nonzero entry; use None for explicit tableaux."
        )
    a_pred_arr = (
        None
        if a_predictor is None
        else _validate_strictly_lower_matrix(a_predictor, num_stages, "a_predictor")
    )
    b_err_arr = (
        None if b_error is None else _validate_vector(b_error, num_stages, "b_error")
    )
    b_err_sec_arr = (
        None
        if b_error_secondary is None
        else _validate_vector(b_error_secondary, num_stages, "b_error_secondary")
    )
    return (
        c_arr,
        a_lower_arr,
        b_sol_arr,
        a_diag_arr,
        a_pred_arr,
        b_err_arr,
        b_err_sec_arr,
    )


def _validate_butcher_metadata(
    *,
    num_stages: int,
    b_sol_arr: NDArray[np.float64],
    b_err_arr: NDArray[np.float64] | None,
    order: int,
    dense_order: int,
    embedded_order: int | None,
    b_dense: ArrayLike | None,
    num_extra_dense_stages: int,
    a_stable: bool,
    l_stable: bool,
    name: str | None,
) -> tuple[int, int, int | None, int, NDArray[np.float64] | None]:
    order_val = positive_integer(order, "order")
    dense_order_val = positive_integer(dense_order, "dense_order")
    embedded_val = (
        None
        if embedded_order is None
        else positive_integer(embedded_order, "embedded_order")
    )
    if (b_err_arr is None) != (embedded_val is None):
        raise ValueError(
            "b_error and embedded_order must either both be provided or both be None."
        )
    extra_dense = nonnegative_integer(num_extra_dense_stages, "num_extra_dense_stages")
    if extra_dense >= num_stages:
        raise ValueError("num_extra_dense_stages must be smaller than num_stages.")
    b_dense_arr = (
        None
        if b_dense is None
        else _validate_dense_matrix(b_dense, num_stages, b_sol_arr)
    )
    if extra_dense > 0 and b_dense_arr is None:
        raise ValueError("num_extra_dense_stages > 0 requires b_dense.")
    if not isinstance(a_stable, bool) or not isinstance(l_stable, bool):
        raise TypeError("a_stable and l_stable must be booleans.")
    if l_stable and not a_stable:
        raise ValueError("An L-stable tableau must also be A-stable.")
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string or None.")
    return order_val, dense_order_val, embedded_val, extra_dense, b_dense_arr


def _validate_imex_pair(
    *,
    explicit: ButcherTableau,
    implicit: ButcherTableau,
    order: int,
    dense_order: int,
    embedded_order: int | None,
    b_dense: ArrayLike | None,
    name: str | None,
) -> tuple[int, int, int | None, bool, NDArray[np.float64] | None]:
    if not isinstance(explicit, ButcherTableau) or not isinstance(
        implicit, ButcherTableau
    ):
        raise TypeError("explicit and implicit must be ButcherTableau instances.")
    if explicit.implicit:
        raise ValueError("IMEX explicit tableau cannot have implicit diagonals.")
    if not implicit.implicit:
        raise ValueError("IMEX implicit tableau must have implicit diagonals.")
    if explicit.num_stages != implicit.num_stages:
        raise ValueError("IMEX explicit and implicit tableaux must share num_stages.")
    if not np.allclose(explicit.c, implicit.c, atol=_TABLEAU_TOL, rtol=1e-10):
        raise ValueError("IMEX explicit and implicit tableaux must share abscissae c.")
    if (explicit.b_error is None) != (implicit.b_error is None):
        raise ValueError(
            "IMEX explicit and implicit tableaux must agree on embedded error availability."
        )
    order_val = positive_integer(order, "order")
    dense_order_val = positive_integer(dense_order, "dense_order")
    embedded_val = (
        None
        if embedded_order is None
        else positive_integer(embedded_order, "embedded_order")
    )
    if (explicit.b_error is None) != (embedded_val is None):
        raise ValueError("embedded_order must match embedded error availability.")
    shared_sol = bool(
        np.allclose(explicit.b_sol, implicit.b_sol, atol=_FLAG_ATOL, rtol=_FLAG_RTOL)
    )
    shared_err = explicit.b_error is None or (
        implicit.b_error is not None
        and bool(
            np.allclose(
                explicit.b_error,
                implicit.b_error,
                atol=_FLAG_ATOL,
                rtol=_FLAG_RTOL,
            )
        )
    )
    b_dense_arr: NDArray[np.float64] | None = None
    if b_dense is not None:
        if not shared_sol:
            raise ValueError(
                "Shared b_dense requires matching explicit and implicit b_sol weights."
            )
        b_dense_arr = _validate_dense_matrix(b_dense, explicit.num_stages, explicit.b_sol)
    if name is not None and (not isinstance(name, str) or not name.strip()):
        raise ValueError("name must be a non-empty string or None.")
    return (
        order_val,
        dense_order_val,
        embedded_val,
        shared_sol and shared_err,
        b_dense_arr,
    )


@final
class ButcherTableau(StrictModule, NonTrainableState):
    """Immutable, host-validated Butcher tableau for explicit or (E)SDIRK methods.

    Coefficients are stored as static host tuples so tableaux remain hashable,
    carry no device leaves under ``eqx.filter_jit``, and materialize into any
    requested precision dtype cleanly at trace time.
    """

    _a_lower: StaticRows[tuple[float, ...]] = eqx.field(static=True)
    _a_diagonal: tuple[float, ...] | None = eqx.field(static=True)
    _a_predictor: StaticRows[tuple[float, ...]] | None = eqx.field(static=True)
    _c: tuple[float, ...] = eqx.field(static=True)
    _b_sol: tuple[float, ...] = eqx.field(static=True)
    _b_error: tuple[float, ...] | None = eqx.field(static=True)
    _b_dense: StaticRows[tuple[float, ...]] | None = eqx.field(static=True)
    _b_error_secondary: tuple[float, ...] | None = eqx.field(static=True)
    num_stages: int = eqx.field(static=True)
    num_extra_dense_stages: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    embedded_order: int | None = eqx.field(static=True)
    dense_order: int = eqx.field(static=True)
    fsal: bool = eqx.field(static=True)
    fsal_stage: int | None = eqx.field(static=True)
    ssal: bool = eqx.field(static=True)
    implicit: bool = eqx.field(static=True)
    explicit_first_stage: bool = eqx.field(static=True)
    varying_diagonal: bool = eqx.field(static=True)
    a_stable: bool = eqx.field(static=True)
    l_stable: bool = eqx.field(static=True)
    stiffly_accurate: bool = eqx.field(static=True)
    tableau_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        a_lower: ArrayLike,
        c: ArrayLike,
        b_sol: ArrayLike,
        order: int,
        dense_order: int,
        a_diagonal: ArrayLike | None = None,
        a_predictor: ArrayLike | None = None,
        b_error: ArrayLike | None = None,
        embedded_order: int | None = None,
        b_dense: ArrayLike | None = None,
        b_error_secondary: ArrayLike | None = None,
        num_extra_dense_stages: int = 0,
        a_stable: bool = False,
        l_stable: bool = False,
        stiffly_accurate: bool | None = None,
        name: str | None = None,
    ) -> None:
        (
            c_arr,
            a_lower_arr,
            b_sol_arr,
            a_diag_arr,
            a_pred_arr,
            b_err_arr,
            b_err_sec_arr,
        ) = _validate_butcher_arrays(
            a_lower=a_lower,
            c=c,
            b_sol=b_sol,
            a_diagonal=a_diagonal,
            a_predictor=a_predictor,
            b_error=b_error,
            b_error_secondary=b_error_secondary,
        )
        num_stages = c_arr.shape[0]
        order_val, dense_order_val, embedded_val, extra_dense, b_dense_arr = (
            _validate_butcher_metadata(
                num_stages=num_stages,
                b_sol_arr=b_sol_arr,
                b_err_arr=b_err_arr,
                order=order,
                dense_order=dense_order,
                embedded_order=embedded_order,
                b_dense=b_dense,
                num_extra_dense_stages=num_extra_dense_stages,
                a_stable=a_stable,
                l_stable=l_stable,
                name=name,
            )
        )
        _validate_butcher_invariants(
            a_lower_arr,
            a_diag_arr,
            a_pred_arr,
            c_arr,
            b_sol_arr,
            b_err_arr,
            b_err_sec_arr,
            extra_dense,
        )
        (
            implicit,
            explicit_first,
            varying_diag,
            ssal,
            fsal,
            fsal_stage,
            derived_sa,
        ) = _derive_butcher_flags(a_lower_arr, a_diag_arr, c_arr, b_sol_arr, extra_dense)
        if stiffly_accurate is not None and bool(stiffly_accurate) != derived_sa:
            raise ValueError(
                "Declared stiffly_accurate flag disagrees with tableau structure."
            )

        payload: dict[str, Any] = {
            "kind": "butcher-tableau",
            "name": name,
            "a_lower": a_lower_arr,
            "a_diagonal": a_diag_arr,
            "a_predictor": a_pred_arr,
            "c": c_arr,
            "b_sol": b_sol_arr,
            "b_error": b_err_arr,
            "b_dense": b_dense_arr,
            "b_error_secondary": b_err_sec_arr,
            "num_extra_dense_stages": extra_dense,
            "order": order_val,
            "embedded_order": embedded_val,
            "dense_order": dense_order_val,
            "a_stable": a_stable,
            "l_stable": l_stable,
            "stiffly_accurate": derived_sa,
        }
        self._a_lower = _freeze_matrix(a_lower_arr)
        self._a_diagonal = None if a_diag_arr is None else _freeze_vector(a_diag_arr)
        self._a_predictor = None if a_pred_arr is None else _freeze_matrix(a_pred_arr)
        self._c = _freeze_vector(c_arr)
        self._b_sol = _freeze_vector(b_sol_arr)
        self._b_error = None if b_err_arr is None else _freeze_vector(b_err_arr)
        self._b_dense = None if b_dense_arr is None else _freeze_matrix(b_dense_arr)
        self._b_error_secondary = (
            None if b_err_sec_arr is None else _freeze_vector(b_err_sec_arr)
        )
        self.num_stages = num_stages
        self.num_extra_dense_stages = extra_dense
        self.order = order_val
        self.embedded_order = embedded_val
        self.dense_order = dense_order_val
        self.fsal = fsal
        self.fsal_stage = fsal_stage
        self.ssal = ssal
        self.implicit = implicit
        self.explicit_first_stage = explicit_first
        self.varying_diagonal = varying_diag
        self.a_stable = a_stable
        self.l_stable = l_stable
        self.stiffly_accurate = derived_sa
        self.tableau_id = canonical_fingerprint(payload)

    @property
    def step_stages(self) -> int:
        """Number of stages evaluated during a single non-dense step."""
        return self.num_stages - self.num_extra_dense_stages

    @property
    def a_lower(self) -> NDArray[np.float64]:
        """Read-only padded strictly lower-triangular ``(s, s)`` coefficient matrix."""
        return _readonly_matrix(self._a_lower)

    @property
    def a_diagonal(self) -> NDArray[np.float64] | None:
        """Read-only diagonal ``(s,)`` vector for implicit methods, else ``None``."""
        return None if self._a_diagonal is None else _readonly_vector(self._a_diagonal)

    @property
    def a_predictor(self) -> NDArray[np.float64] | None:
        """Read-only strictly lower-triangular ``(s, s)`` stage predictor matrix."""
        return None if self._a_predictor is None else _readonly_matrix(self._a_predictor)

    @property
    def c(self) -> NDArray[np.float64]:
        """Read-only stage abscissae ``(s,)``."""
        return _readonly_vector(self._c)

    @property
    def b_sol(self) -> NDArray[np.float64]:
        """Read-only solution quadrature weights ``(s,)``."""
        return _readonly_vector(self._b_sol)

    @property
    def b_error(self) -> NDArray[np.float64] | None:
        """Read-only embedded error weights ``b_sol - b_embedded`` ``(s,)``."""
        return None if self._b_error is None else _readonly_vector(self._b_error)

    @property
    def b_error_secondary(self) -> NDArray[np.float64] | None:
        """Optional secondary error weights (e.g. DOP853 3rd-order estimator)."""
        return (
            None
            if self._b_error_secondary is None
            else _readonly_vector(self._b_error_secondary)
        )

    @property
    def b_dense(self) -> NDArray[np.float64] | None:
        """Read-only dense polynomial weight matrix ``(s, degree)`` in ``theta^1..theta^d``."""
        return None if self._b_dense is None else _readonly_matrix(self._b_dense)

    @property
    def a_full(self) -> NDArray[np.float64]:
        """Read-only full Butcher matrix ``a_lower + diag(a_diagonal)``."""
        matrix = np.array(self._a_lower, dtype=np.float64)
        if self._a_diagonal is not None:
            matrix[np.diag_indices(self.num_stages)] += np.asarray(
                self._a_diagonal, dtype=np.float64
            )
        matrix.setflags(write=False)
        return matrix


@final
class IMEXTableau(StrictModule, NonTrainableState):
    """Paired explicit/implicit additive Runge-Kutta (ARK / IMEX) tableau."""

    explicit: ButcherTableau
    implicit: ButcherTableau
    _b_dense: StaticRows[tuple[float, ...]] | None = eqx.field(static=True)
    num_stages: int = eqx.field(static=True)
    order: int = eqx.field(static=True)
    embedded_order: int | None = eqx.field(static=True)
    dense_order: int = eqx.field(static=True)
    shared_weights: bool = eqx.field(static=True)
    fsal: bool = eqx.field(static=True)
    ssal: bool = eqx.field(static=True)
    tableau_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        explicit: ButcherTableau,
        implicit: ButcherTableau,
        order: int,
        dense_order: int,
        embedded_order: int | None = None,
        b_dense: ArrayLike | None = None,
        name: str | None = None,
    ) -> None:
        order_val, dense_order_val, embedded_val, shared_weights, b_dense_arr = (
            _validate_imex_pair(
                explicit=explicit,
                implicit=implicit,
                order=order,
                dense_order=dense_order,
                embedded_order=embedded_order,
                b_dense=b_dense,
                name=name,
            )
        )
        self.explicit = explicit
        self.implicit = implicit
        self._b_dense = None if b_dense_arr is None else _freeze_matrix(b_dense_arr)
        self.num_stages = explicit.num_stages
        self.order = order_val
        self.embedded_order = embedded_val
        self.dense_order = dense_order_val
        self.shared_weights = shared_weights
        self.fsal = explicit.fsal and implicit.fsal
        self.ssal = explicit.ssal and implicit.ssal
        self.tableau_id = canonical_fingerprint(
            {
                "kind": "imex-tableau",
                "name": name,
                "explicit": explicit.tableau_id,
                "implicit": implicit.tableau_id,
                "b_dense": b_dense_arr,
                "order": order_val,
                "embedded_order": embedded_val,
                "dense_order": dense_order_val,
            }
        )

    @property
    def c(self) -> NDArray[np.float64]:
        """Shared stage abscissae ``(s,)``."""
        return self.explicit.c

    @property
    def b_sol(self) -> NDArray[np.float64] | None:
        """Shared solution weights when identical across partitions, else ``None``."""
        return self.explicit.b_sol if self.shared_weights else None

    @property
    def b_error(self) -> NDArray[np.float64] | None:
        """Shared error weights when identical across partitions, else ``None``."""
        return self.explicit.b_error if self.shared_weights else None

    @property
    def b_dense(self) -> NDArray[np.float64] | None:
        """Shared dense polynomial weight matrix ``(s, degree)``, else ``None``."""
        return None if self._b_dense is None else _readonly_matrix(self._b_dense)


def _two_stage_erk(c2: float, b1: float, b2: float, name: str, /) -> ButcherTableau:
    b_sol = np.array([b1, b2], dtype=np.float64)
    b_err = np.array([b1 - 1.0, b2], dtype=np.float64)
    # Exact 2nd-order continuous extension: y(theta) = y0 + theta*k0 + theta^2*(dy - k0).
    b_dense = np.array([[1.0, b1 - 1.0], [0.0, b2]], dtype=np.float64)
    return ButcherTableau(
        a_lower=_pad_lower([[c2]], 2),
        c=np.array([0.0, c2], dtype=np.float64),
        b_sol=b_sol,
        b_error=b_err,
        b_dense=b_dense,
        order=2,
        embedded_order=1,
        dense_order=2,
        name=name,
    )


def _build_tsit5_tableau() -> ButcherTableau:
    # Tsitouras (2011), Comput. Math. Appl. 62(2), 770-775.
    a_lower = _pad_lower(
        [
            [0.161],
            [-0.008480655492356989, 0.335480655492357],
            [2.8971530571054935, -6.359448489975075, 4.362295432869581],
            [
                5.325864828439257,
                -11.748883564062828,
                7.4955393428898365,
                -0.09249506636175525,
            ],
            [
                5.86145544294642,
                -12.92096931784711,
                8.159367898576159,
                -0.071584973281401,
                -0.028269050394068383,
            ],
            [
                0.09646076681806523,
                0.01,
                0.4798896504144996,
                1.379008574103742,
                -3.290069515436081,
                2.324710524099774,
            ],
        ],
        7,
    )
    b_sol = np.array(
        [
            0.09646076681806523,
            0.01,
            0.4798896504144996,
            1.379008574103742,
            -3.290069515436081,
            2.324710524099774,
            0.0,
        ],
        dtype=np.float64,
    )
    b_hat = np.array(
        [
            0.09468075576583946,
            0.009183565540343253,
            0.4877705284247616,
            1.234297566930479,
            -2.7077123499835255,
            1.866628418170587,
            1.0 / 66.0,
        ],
        dtype=np.float64,
    )
    c = np.array(
        [0.0, 0.161, 0.327, 0.9, 0.9800255409045097, 1.0, 1.0],
        dtype=np.float64,
    )
    # Expanded monomial coefficients (theta^1..theta^4) of Tsitouras's 4th-order dense weights.
    b_dense = np.array(
        [
            [
                1.0,
                -1.0530884977290216
                * (1.3299890189751412 * 1.4364028541716351 + 0.7139816917074209),
                1.0530884977290216 * (1.3299890189751412 + 1.4364028541716351),
                -1.0530884977290216,
            ],
            [0.0, 0.1017 * 1.2949852507374631, -0.1017 * 2.1966568338249754, 0.1017],
            [
                0.0,
                2.490627285651252793 * 1.57803468208092486,
                -2.490627285651252793 * 2.38535645472061657,
                2.490627285651252793,
            ],
            [
                0.0,
                -16.54810288924490272 * 1.21712927295533244 * 0.61620406037800089,
                16.54810288924490272 * (1.21712927295533244 + 0.61620406037800089),
                -16.54810288924490272,
            ],
            [
                0.0,
                47.37952196281928122 * 1.203071208372362603 * 0.658047292653547382,
                -47.37952196281928122 * (1.203071208372362603 + 0.658047292653547382),
                47.37952196281928122,
            ],
            [
                0.0,
                -34.87065786149660974 * 1.2 * (2.0 / 3.0),
                34.87065786149660974 * (1.2 + 2.0 / 3.0),
                -34.87065786149660974,
            ],
            [0.0, 1.5, -4.0, 2.5],
        ],
        dtype=np.float64,
    )
    return ButcherTableau(
        a_lower=a_lower,
        c=c,
        b_sol=b_sol,
        b_error=b_sol - b_hat,
        b_dense=b_dense,
        order=5,
        embedded_order=4,
        dense_order=4,
        name="Tsit5",
    )


def _build_dopri5_tableau() -> ButcherTableau:
    # Dormand & Prince (1980), J. Comput. Appl. Math. 6, 19-26; Shampine (1986) dense output.
    a_lower = _pad_lower(
        [
            [1.0 / 5.0],
            [3.0 / 40.0, 9.0 / 40.0],
            [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0],
            [19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0],
            [
                9017.0 / 3168.0,
                -355.0 / 33.0,
                46732.0 / 5247.0,
                49.0 / 176.0,
                -5103.0 / 18656.0,
            ],
            [
                35.0 / 384.0,
                0.0,
                500.0 / 1113.0,
                125.0 / 192.0,
                -2187.0 / 6784.0,
                11.0 / 84.0,
            ],
        ],
        7,
    )
    b_sol = np.array(
        [
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
            0.0,
        ],
        dtype=np.float64,
    )
    b_hat = np.array(
        [
            5179.0 / 57600.0,
            0.0,
            7571.0 / 16695.0,
            393.0 / 640.0,
            -92097.0 / 339200.0,
            187.0 / 2100.0,
            1.0 / 40.0,
        ],
        dtype=np.float64,
    )
    c = np.array(
        [0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0], dtype=np.float64
    )
    c_mid = np.array(
        [
            6025192743.0 / 60171106304.0,
            0.0,
            51252292925.0 / 130801643196.0,
            -2691868925.0 / 90256659456.0,
            187940372067.0 / 3189068634112.0,
            -1776094331.0 / 39487288512.0,
            11237099.0 / 470086768.0,
        ],
        dtype=np.float64,
    )
    # Unique quartic interpolating y(0), y'(0)=k0, y(1/2)=y0+c_mid@k, y(1)=y0+b_sol@k, y'(1)=k6.
    vandermonde = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
            [1.0, 2.0, 3.0, 4.0],
            [0.5, 0.25, 0.125, 0.0625],
        ],
        dtype=np.float64,
    )
    e0 = np.eye(7, dtype=np.float64)[0]
    e6 = np.eye(7, dtype=np.float64)[6]
    b_dense = np.linalg.solve(vandermonde, np.stack((e0, b_sol, e6, c_mid), axis=0)).T
    return ButcherTableau(
        a_lower=a_lower,
        c=c,
        b_sol=b_sol,
        b_error=b_sol - b_hat,
        b_dense=b_dense,
        order=5,
        embedded_order=4,
        dense_order=4,
        name="Dopri5",
    )


def _build_dopri8_tableau() -> ButcherTableau:
    # Hairer, Norsett & Wanner (1993), Solving ODEs I, DOP853 (12 step + 1 FSAL + 3 dense stages).
    a_rows: dict[int, Sequence[tuple[int, float]]] = {
        1: ((0, 0.05260015195876773),),
        2: ((0, 0.0197250569845379), (1, 0.0591751709536137)),
        3: ((0, 0.02958758547680685), (2, 0.08876275643042054)),
        4: (
            (0, 0.2413651341592667),
            (2, -0.8845494793282861),
            (3, 0.924834003261792),
        ),
        5: (
            (0, 0.037037037037037035),
            (3, 0.17082860872947386),
            (4, 0.12546768756682242),
        ),
        6: (
            (0, 0.037109375),
            (3, 0.17025221101954405),
            (4, 0.06021653898045596),
            (5, -0.017578125),
        ),
        7: (
            (0, 0.03709200011850479),
            (3, 0.17038392571223998),
            (4, 0.10726203044637328),
            (5, -0.015319437748624402),
            (6, 0.008273789163814023),
        ),
        8: (
            (0, 0.6241109587160757),
            (3, -3.3608926294469414),
            (4, -0.868219346841726),
            (5, 27.59209969944671),
            (6, 20.154067550477894),
            (7, -43.48988418106996),
        ),
        9: (
            (0, 0.47766253643826434),
            (3, -2.4881146199716677),
            (4, -0.590290826836843),
            (5, 21.230051448181193),
            (6, 15.279233632882423),
            (7, -33.28821096898486),
            (8, -0.020331201708508627),
        ),
        10: (
            (0, -0.9371424300859873),
            (3, 5.186372428844064),
            (4, 1.0914373489967295),
            (5, -8.149787010746927),
            (6, -18.52006565999696),
            (7, 22.739487099350505),
            (8, 2.4936055526796523),
            (9, -3.0467644718982196),
        ),
        11: (
            (0, 2.273310147516538),
            (3, -10.53449546673725),
            (4, -2.0008720582248625),
            (5, -17.9589318631188),
            (6, 27.94888452941996),
            (7, -2.8589982771350235),
            (8, -8.87285693353063),
            (9, 12.360567175794303),
            (10, 0.6433927460157636),
        ),
        12: (
            (0, 0.054293734116568765),
            (5, 4.450312892752409),
            (6, 1.8915178993145003),
            (7, -5.801203960010585),
            (8, 0.3111643669578199),
            (9, -0.1521609496625161),
            (10, 0.20136540080403034),
            (11, 0.04471061572777259),
        ),
        13: (
            (0, 0.056167502283047954),
            (6, 0.25350021021662483),
            (7, -0.2462390374708025),
            (8, -0.12419142326381637),
            (9, 0.15329179827876568),
            (10, 0.00820105229563469),
            (11, 0.007567897660545699),
            (12, -0.008298),
        ),
        14: (
            (0, 0.03183464816350214),
            (5, 0.028300909672366776),
            (6, 0.053541988307438566),
            (7, -0.05492374857139099),
            (10, -0.00010834732869724932),
            (11, 0.0003825710908356584),
            (12, -0.00034046500868740456),
            (13, 0.1413124436746325),
        ),
        15: (
            (0, -0.42889630158379194),
            (5, -4.697621415361164),
            (6, 7.683421196062599),
            (7, 4.06898981839711),
            (8, 0.3567271874552811),
            (12, -0.0013990241651590145),
            (13, 2.9475147891527724),
            (14, -9.15095847217987),
        ),
    }
    a_lower = _pad_sparse_matrix(16, a_rows)
    b_sol = a_lower[12].copy()
    c = np.array(
        [
            0.0,
            0.05260015195876773,
            0.0789002279381516,
            0.1183503419072274,
            0.2816496580927726,
            1.0 / 3.0,
            0.25,
            4.0 / 13.0,
            127.0 / 195.0,
            0.6,
            6.0 / 7.0,
            1.0,
            1.0,
            0.1,
            0.2,
            7.0 / 9.0,
        ],
        dtype=np.float64,
    )
    b_error = _pad_sparse_vector(
        16,
        (
            (0, 0.01312004499419488),
            (5, -1.2251564463762044),
            (6, -0.4957589496572502),
            (7, 1.6643771824549864),
            (8, -0.35032884874997366),
            (9, 0.3341791187130175),
            (10, 0.08192320648511571),
            (11, -0.022355307863886294),
        ),
    )
    b_error_secondary = _pad_sparse_vector(
        16,
        (
            (0, -0.18980075407240762),
            (5, 4.450312892752409),
            (6, 1.8915178993145003),
            (7, -5.801203960010585),
            (8, -0.4226823213237919),
            (9, -0.1521609496625161),
            (10, 0.20136540080403034),
            (11, 0.02265179219836082),
        ),
    )
    d_rows = (
        (
            (0, -8.428938276109013),
            (5, 0.5667149535193777),
            (6, -3.0689499459498917),
            (7, 2.38466765651207),
            (8, 2.117034582445028),
            (9, -0.871391583777973),
            (10, 2.2404374302607883),
            (11, 0.6315787787694688),
            (12, -0.08899033645133331),
            (13, 18.148505520854727),
            (14, -9.194632392478356),
            (15, -4.436036387594894),
        ),
        (
            (0, 10.427508642579134),
            (5, 242.28349177525817),
            (6, 165.20045171727028),
            (7, -374.5467547226902),
            (8, -22.113666853125306),
            (9, 7.733432668472264),
            (10, -30.674084731089398),
            (11, -9.332130526430229),
            (12, 15.697238121770845),
            (13, -31.139403219565178),
            (14, -9.35292435884448),
            (15, 35.81684148639408),
        ),
        (
            (0, 19.985053242002433),
            (5, -387.0373087493518),
            (6, -189.17813819516758),
            (7, 527.8081592054236),
            (8, -11.57390253995963),
            (9, 6.8812326946963),
            (10, -1.0006050966910838),
            (11, 0.7777137798053443),
            (12, -2.778205752353508),
            (13, -60.19669523126412),
            (14, 84.32040550667716),
            (15, 11.99229113618279),
        ),
        (
            (0, -25.69393346270375),
            (5, -154.18974869023643),
            (6, -231.5293791760455),
            (7, 357.6391179106141),
            (8, 93.40532418362432),
            (9, -37.45832313645163),
            (10, 104.0996495089623),
            (11, 29.8402934266605),
            (12, -43.53345659001114),
            (13, 96.32455395918828),
            (14, -39.17726167561544),
            (15, -149.72683625798564),
        ),
    )
    e0 = np.eye(16, dtype=np.float64)[0]
    e12 = np.eye(16, dtype=np.float64)[12]
    f_mat = np.zeros((7, 16), dtype=np.float64)
    f_mat[0] = b_sol
    f_mat[1] = e0 - b_sol
    f_mat[2] = 2.0 * b_sol - e12 - e0
    for row_offset, entries in enumerate(d_rows):
        f_mat[3 + row_offset] = _pad_sparse_vector(16, entries)
    # Exact binomial expansion of Hairer's nested theta / (1 - theta) 7th-order basis.
    basis = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, -2.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -2.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, -3.0, 3.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, -3.0, 3.0, -1.0],
        ],
        dtype=np.float64,
    )
    b_dense = f_mat.T @ basis
    return ButcherTableau(
        a_lower=a_lower,
        c=c,
        b_sol=b_sol,
        b_error=b_error,
        b_error_secondary=b_error_secondary,
        b_dense=b_dense,
        num_extra_dense_stages=3,
        order=8,
        embedded_order=5,
        dense_order=7,
        name="Dopri8",
    )


def _build_kvaerno3_tableau() -> ButcherTableau:
    # Kvaerno (2004), BIT 44(3), 489-502, ESDIRK32a with exact float64 root of L_3(1/gamma)=0.
    g = 0.435866521508459
    a21 = g
    a31 = (-4.0 * g**2 + 6.0 * g - 1.0) / (4.0 * g)
    a32 = (-2.0 * g + 1.0) / (4.0 * g)
    a41 = (6.0 * g - 1.0) / (12.0 * g)
    a42 = -1.0 / ((24.0 * g - 12.0) * g)
    a43 = (-6.0 * g**2 + 6.0 * g - 1.0) / (6.0 * g - 3.0)
    theta = 1.0 / (2.0 * g)
    a_lower = _pad_lower([[a21], [a31, a32], [a41, a42, a43]], 4)
    a_pred = _pad_lower([[1.0], [1.0 - theta, theta], [a31, a32, g]], 4)
    b_sol = np.array([a41, a42, a43, g], dtype=np.float64)
    b_hat = np.array([a31, a32, g, 0.0], dtype=np.float64)
    return ButcherTableau(
        a_lower=a_lower,
        a_diagonal=np.array([0.0, g, g, g], dtype=np.float64),
        a_predictor=a_pred,
        c=np.array([0.0, 2.0 * g, 1.0, 1.0], dtype=np.float64),
        b_sol=b_sol,
        b_error=b_sol - b_hat,
        order=3,
        embedded_order=2,
        dense_order=3,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="Kvaerno3",
    )


def _build_kvaerno4_tableau() -> ButcherTableau:
    # Kvaerno (2004), BIT 44(3), 489-502, ESDIRK43a with exact float64 root of L_4(1/gamma)=0.
    g = 0.5728160624821349

    def poly(*coeffs: float) -> float:
        return float(np.polyval(coeffs, g))

    a21 = g
    a31 = poly(144.0, -180.0, 81.0, -15.0, 1.0) * g / (poly(12.0, -6.0, 1.0) ** 2)
    a32 = poly(-36.0, 39.0, -15.0, 2.0) * g / (poly(12.0, -6.0, 1.0) ** 2)
    a41 = poly(-144.0, 396.0, -330.0, 117.0, -18.0, 1.0) / (
        12.0 * g**2 * poly(12.0, -9.0, 2.0)
    )
    a42 = poly(72.0, -126.0, 69.0, -15.0, 1.0) / (12.0 * g**2 * poly(3.0, -1.0))
    a43 = (poly(-6.0, 6.0, -1.0) * poly(12.0, -6.0, 1.0) ** 2) / (
        12.0 * g**2 * poly(12.0, -9.0, 2.0) * poly(3.0, -1.0)
    )
    a51 = poly(288.0, -312.0, 120.0, -18.0, 1.0) / (48.0 * g**2 * poly(12.0, -9.0, 2.0))
    a52 = poly(24.0, -12.0, 1.0) / (48.0 * g**2 * poly(3.0, -1.0))
    a53 = -(poly(12.0, -6.0, 1.0) ** 3) / (
        48.0 * g**2 * poly(3.0, -1.0) * poly(12.0, -9.0, 2.0) * poly(6.0, -6.0, 1.0)
    )
    a54 = poly(-24.0, 36.0, -12.0, 1.0) / poly(24.0, -24.0, 4.0)
    c2 = 2.0 * g
    c3 = g + a31 + a32
    t1 = c3 / c2
    t2 = (1.0 - c2) / (c3 - c2)
    a_lower = _pad_lower([[a21], [a31, a32], [a41, a42, a43], [a51, a52, a53, a54]], 5)
    a_pred = _pad_lower(
        [[1.0], [1.0 - t1, t1], [0.0, 1.0 - t2, t2], [a41, a42, a43, g]], 5
    )
    b_sol = np.array([a51, a52, a53, a54, g], dtype=np.float64)
    b_hat = np.array([a41, a42, a43, g, 0.0], dtype=np.float64)
    return ButcherTableau(
        a_lower=a_lower,
        a_diagonal=np.array([0.0, g, g, g, g], dtype=np.float64),
        a_predictor=a_pred,
        c=np.array([0.0, c2, c3, 1.0, 1.0], dtype=np.float64),
        b_sol=b_sol,
        b_error=b_sol - b_hat,
        order=4,
        embedded_order=3,
        dense_order=3,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="Kvaerno4",
    )


def _build_kvaerno5_tableau() -> ButcherTableau:
    # Kvaerno (2004), BIT 44(3), 489-502, ESDIRK54a.
    g = 0.26
    a31, a32 = 0.13, 0.84033320996790809
    a41, a42, a43 = 0.22371961478320505, 0.47675532319799699, -0.06470895363112615
    a51, a52, a53, a54 = (
        0.16648564323248321,
        0.10450018841591720,
        0.03631482272098715,
        -0.13090704451073998,
    )
    a61, a62, a63, a64, a65 = (
        0.13855640231268224,
        0.0,
        -0.04245337201752043,
        0.02446657898003141,
        0.61943039072480676,
    )
    a71, a72, a73, a74, a75, a76 = (
        0.13659751177640291,
        0.0,
        -0.05496908796538376,
        -0.04118626728321046,
        0.62993304899016403,
        0.06962479448202728,
    )
    c = np.array(
        [0.0, 0.52, 1.230333209967908, 0.8957659843500759, 0.43639360985864756, 1.0, 1.0],
        dtype=np.float64,
    )
    ratio32 = c[2] / c[1]
    a_lower = _pad_lower(
        [
            [g],
            [a31, a32],
            [a41, a42, a43],
            [a51, a52, a53, a54],
            [a61, a62, a63, a64, a65],
            [a71, a72, a73, a74, a75, a76],
        ],
        7,
    )
    a_pred = _pad_lower(
        [
            [1.0],
            [1.0 - ratio32, ratio32],
            [-0.19650552613122207, 0.8113579546496623, 0.38514757148155954],
            [0.10375304369958693, 0.937994698066431, -0.04174774176601781, 0.0],
            [-0.17281112873898072, 0.6235784481025847, 0.5492326806363959, 0.0, 0.0],
            [a61, a62, a63, a64, a65, g],
        ],
        7,
    )
    b_sol = np.array([a71, a72, a73, a74, a75, a76, g], dtype=np.float64)
    b_hat = np.array([a61, a62, a63, a64, a65, g, 0.0], dtype=np.float64)
    return ButcherTableau(
        a_lower=a_lower,
        a_diagonal=np.array([0.0, g, g, g, g, g, g], dtype=np.float64),
        a_predictor=a_pred,
        c=c,
        b_sol=b_sol,
        b_error=b_sol - b_hat,
        order=5,
        embedded_order=4,
        dense_order=3,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="Kvaerno5",
    )


def _build_kencarp3_tableau() -> IMEXTableau:
    # Kennedy & Carpenter (2003), Appl. Numer. Math. 44, 139-181, ARK3(2)4L[2]SA.
    g = 1767732205903.0 / 4055673282236.0
    b_sol = np.array(
        [
            1471266399579.0 / 7840856788654.0,
            -4482444167858.0 / 7529755066697.0,
            11266239266428.0 / 11593286722821.0,
            g,
        ],
        dtype=np.float64,
    )
    b_hat = np.array(
        [
            2756255671327.0 / 12835298489170.0,
            -10771552573575.0 / 22201958757719.0,
            9247589265047.0 / 10645013368117.0,
            2193209047091.0 / 5459859503100.0,
        ],
        dtype=np.float64,
    )
    b_err = b_sol - b_hat
    c = np.array([0.0, 2.0 * g, 0.6, 1.0], dtype=np.float64)
    r21 = c[2] / c[1]
    r31 = c[3] / c[1]
    explicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [2.0 * g],
                [5535828885825.0 / 10492691773637.0, 788022342437.0 / 10882634858940.0],
                [
                    6485989280629.0 / 16251701735622.0,
                    -4246266847089.0 / 9704473918619.0,
                    10755448449292.0 / 10357097424841.0,
                ],
            ],
            4,
        ),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=3,
        embedded_order=2,
        dense_order=2,
        name="KenCarp3-explicit",
    )
    implicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [g],
                [2746238789719.0 / 10658868560708.0, -640167445237.0 / 6845629431997.0],
                b_sol[:-1].tolist(),
            ],
            4,
        ),
        a_diagonal=np.array([0.0, g, g, g], dtype=np.float64),
        a_predictor=_pad_lower([[1.0], [1.0 - r21, r21], [1.0 - r31, r31, 0.0]], 4),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=3,
        embedded_order=2,
        dense_order=2,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="KenCarp3-implicit",
    )
    # Ascending powers [theta^1, theta^2].
    b_dense = np.array(
        [
            [4655552711362.0 / 22874653954995.0, -215264564351.0 / 13552729205753.0],
            [-18682724506714.0 / 9892148508045.0, 17870216137069.0 / 13817060693119.0],
            [34259539580243.0 / 13192909600954.0, -28141676662227.0 / 17317692491321.0],
            [584795268549.0 / 6622622206610.0, 2508943948391.0 / 7218656332882.0],
        ],
        dtype=np.float64,
    )
    return IMEXTableau(
        explicit=explicit,
        implicit=implicit,
        order=3,
        embedded_order=2,
        dense_order=2,
        b_dense=b_dense,
        name="KenCarp3",
    )


def _build_kencarp4_tableau() -> IMEXTableau:
    # Kennedy & Carpenter (2003), Appl. Numer. Math. 44, 139-181, ARK4(3)6L[2]SA.
    g = 0.25
    b_sol = np.array(
        [
            82889.0 / 524892.0,
            0.0,
            15625.0 / 83664.0,
            69875.0 / 102672.0,
            -2260.0 / 8211.0,
            g,
        ],
        dtype=np.float64,
    )
    b_hat = np.array(
        [
            4586570599.0 / 29645900160.0,
            0.0,
            178811875.0 / 945068544.0,
            814220225.0 / 1159782912.0,
            -3700637.0 / 11593932.0,
            61727.0 / 225920.0,
        ],
        dtype=np.float64,
    )
    b_err = b_sol - b_hat
    c = np.array(
        [0.0, 0.5, 83.0 / 250.0, 31.0 / 50.0, 17.0 / 20.0, 1.0], dtype=np.float64
    )
    r21, r31, r43, r54 = c[2] / c[1], c[3] / c[1], c[4] / c[3], c[5] / c[4]
    explicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [0.5],
                [13861.0 / 62500.0, 6889.0 / 62500.0],
                [
                    -116923316275.0 / 2393684061468.0,
                    -2731218467317.0 / 15368042101831.0,
                    9408046702089.0 / 11113171139209.0,
                ],
                [
                    -451086348788.0 / 2902428689909.0,
                    -2682348792572.0 / 7519795681897.0,
                    12662868775082.0 / 11960479115383.0,
                    3355817975965.0 / 11060851509271.0,
                ],
                [
                    647845179188.0 / 3216320057751.0,
                    73281519250.0 / 8382639484533.0,
                    552539513391.0 / 3454668386233.0,
                    3354512671639.0 / 8306763924573.0,
                    4040.0 / 17871.0,
                ],
            ],
            6,
        ),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=4,
        embedded_order=3,
        dense_order=3,
        name="KenCarp4-explicit",
    )
    implicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [g],
                [8611.0 / 62500.0, -1743.0 / 31250.0],
                [5012029.0 / 34652500.0, -654441.0 / 2922500.0, 174375.0 / 388108.0],
                [
                    15267082809.0 / 155376265600.0,
                    -71443401.0 / 120774400.0,
                    730878875.0 / 902184768.0,
                    2285395.0 / 8070912.0,
                ],
                b_sol[:-1].tolist(),
            ],
            6,
        ),
        a_diagonal=np.array([0.0, g, g, g, g, g], dtype=np.float64),
        a_predictor=_pad_lower(
            [
                [1.0],
                [1.0 - r21, r21],
                [1.0 - r31, r31, 0.0],
                [1.0 - r43, 0.0, 0.0, r43],
                [1.0 - r54, 0.0, 0.0, 0.0, r54],
            ],
            6,
        ),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=4,
        embedded_order=3,
        dense_order=3,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="KenCarp4-implicit",
    )
    # Ascending powers [theta^1, theta^2, theta^3].
    b_dense = np.array(
        [
            [
                6943876665148.0 / 7220017795957.0,
                -54480133.0 / 30881146.0,
                6818779379841.0 / 7100303317025.0,
            ],
            [0.0, 0.0, 0.0],
            [
                7640104374378.0 / 9702883013639.0,
                -11436875.0 / 14766696.0,
                2173542590792.0 / 12501825683035.0,
            ],
            [
                -20649996744609.0 / 7521556579894.0,
                174696575.0 / 18121608.0,
                -31592104683404.0 / 5083833661969.0,
            ],
            [
                8854892464581.0 / 2390941311638.0,
                -12120380.0 / 966161.0,
                61146701046299.0 / 7138195549469.0,
            ],
            [
                -11397109935349.0 / 6675773540249.0,
                3843.0 / 706.0,
                -17219254887155.0 / 4939391667607.0,
            ],
        ],
        dtype=np.float64,
    )
    return IMEXTableau(
        explicit=explicit,
        implicit=implicit,
        order=4,
        embedded_order=3,
        dense_order=3,
        b_dense=b_dense,
        name="KenCarp4",
    )


def _build_kencarp5_tableau() -> IMEXTableau:
    # Kennedy & Carpenter (2003), Appl. Numer. Math. 44, 139-181, ARK5(4)8L[2]SA.
    g = 41.0 / 200.0
    b_sol = np.array(
        [
            -872700587467.0 / 9133579230613.0,
            0.0,
            0.0,
            22348218063261.0 / 9555858737531.0,
            -1143369518992.0 / 8141816002931.0,
            -39379526789629.0 / 19018526304540.0,
            32727382324388.0 / 42900044865799.0,
            g,
        ],
        dtype=np.float64,
    )
    b_hat = np.array(
        [
            -975461918565.0 / 9796059967033.0,
            0.0,
            0.0,
            78070527104295.0 / 32432590147079.0,
            -548382580838.0 / 3424219808633.0,
            -33438840321285.0 / 15594753105479.0,
            3629800801594.0 / 4656183773603.0,
            4035322873751.0 / 18575991585200.0,
        ],
        dtype=np.float64,
    )
    b_err = b_sol - b_hat
    c = np.array(
        [
            0.0,
            41.0 / 100.0,
            2935347310677.0 / 11292855782101.0,
            1426016391358.0 / 7196633302097.0,
            92.0 / 100.0,
            24.0 / 100.0,
            3.0 / 5.0,
            1.0,
        ],
        dtype=np.float64,
    )
    r21, r31, r41 = c[2] / c[1], c[3] / c[1], c[4] / c[1]
    r52, r64, r74 = c[5] / c[2], c[6] / c[4], c[7] / c[4]
    explicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [41.0 / 100.0],
                [367902744464.0 / 2072280473677.0, 677623207551.0 / 8224143866563.0],
                [
                    1268023523408.0 / 10340822734521.0,
                    0.0,
                    1029933939417.0 / 13636558850479.0,
                ],
                [
                    14463281900351.0 / 6315353703477.0,
                    0.0,
                    66114435211212.0 / 5879490589093.0,
                    -54053170152839.0 / 4284798021562.0,
                ],
                [
                    14090043504691.0 / 34967701212078.0,
                    0.0,
                    15191511035443.0 / 11219624916014.0,
                    -18461159152457.0 / 12425892160975.0,
                    -281667163811.0 / 9011619295870.0,
                ],
                [
                    19230459214898.0 / 13134317526959.0,
                    0.0,
                    21275331358303.0 / 2942455364971.0,
                    -38145345988419.0 / 4862620318723.0,
                    -0.125,
                    -0.125,
                ],
                [
                    -19977161125411.0 / 11928030595625.0,
                    0.0,
                    -40795976796054.0 / 6384907823539.0,
                    177454434618887.0 / 12078138498510.0,
                    782672205425.0 / 8267701900261.0,
                    -69563011059811.0 / 9646580694205.0,
                    7356628210526.0 / 4942186776405.0,
                ],
            ],
            8,
        ),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=5,
        embedded_order=4,
        dense_order=3,
        name="KenCarp5-explicit",
    )
    implicit = ButcherTableau(
        a_lower=_pad_lower(
            [
                [g],
                [41.0 / 400.0, -567603406766.0 / 11931857230679.0],
                [
                    683785636431.0 / 9252920307686.0,
                    0.0,
                    -110385047103.0 / 1367015193373.0,
                ],
                [
                    3016520224154.0 / 10081342136671.0,
                    0.0,
                    30586259806659.0 / 12414158314087.0,
                    -22760509404356.0 / 11113319521817.0,
                ],
                [
                    218866479029.0 / 1489978393911.0,
                    0.0,
                    638256894668.0 / 5436446318841.0,
                    -1179710474555.0 / 5321154724896.0,
                    -60928119172.0 / 8023461067671.0,
                ],
                [
                    1020004230633.0 / 5715676835656.0,
                    0.0,
                    25762820946817.0 / 25263940353407.0,
                    -2161375909145.0 / 9755907335909.0,
                    -211217309593.0 / 5846859502534.0,
                    -4269925059573.0 / 7827059040719.0,
                ],
                b_sol[:-1].tolist(),
            ],
            8,
        ),
        a_diagonal=np.array([0.0, g, g, g, g, g, g, g], dtype=np.float64),
        a_predictor=_pad_lower(
            [
                [1.0],
                [1.0 - r21, r21],
                [1.0 - r31, r31, 0.0],
                [1.0 - r41, r41, 0.0, 0.0],
                [1.0 - r52, 0.0, r52, 0.0, 0.0],
                [1.0 - r64, 0.0, 0.0, 0.0, r64, 0.0],
                [1.0 - r74, 0.0, 0.0, 0.0, r74, 0.0, 0.0],
            ],
            8,
        ),
        c=c,
        b_sol=b_sol,
        b_error=b_err,
        order=5,
        embedded_order=4,
        dense_order=3,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="KenCarp5-implicit",
    )
    # Ascending powers [theta^1, theta^2, theta^3].
    b_dense = np.array(
        [
            [
                -17674230611817.0 / 10670229744614.0,
                43486358583215.0 / 12773830924787.0,
                -9257016797708.0 / 5021505065439.0,
            ],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [
                65168852399939.0 / 7868540260826.0,
                -91478233927265.0 / 11067650958493.0,
                26096422576131.0 / 11239449250142.0,
            ],
            [
                15494834004392.0 / 5936557850923.0,
                -79368583304911.0 / 10890268929626.0,
                92396832856987.0 / 20362823103730.0,
            ],
            [
                -99329723586156.0 / 26959484932159.0,
                -12239297817655.0 / 9152339842473.0,
                30029262896817.0 / 10175596800299.0,
            ],
            [
                -19024464361622.0 / 5461577185407.0,
                115839755401235.0 / 10719374521269.0,
                -26136350496073.0 / 3983972220547.0,
            ],
            [
                -6511271360970.0 / 6095937251113.0,
                5843115559534.0 / 2180450260947.0,
                -5289405421727.0 / 3760307252460.0,
            ],
        ],
        dtype=np.float64,
    )
    return IMEXTableau(
        explicit=explicit,
        implicit=implicit,
        order=5,
        embedded_order=4,
        dense_order=3,
        b_dense=b_dense,
        name="KenCarp5",
    )


def _build_sil3_tableau() -> IMEXTableau:
    # Whitaker & Kar (2013), Mon. Wea. Rev. 141(10), 3426-3434 (varying-diagonal L-stable IMEX).
    c = np.array([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0], dtype=np.float64)
    explicit = ButcherTableau(
        a_lower=_pad_lower([[1.0 / 3.0], [1.0 / 6.0, 0.5], [0.5, -0.5, 1.0]], 4),
        c=c,
        b_sol=np.array([0.5, -0.5, 1.0, 0.0], dtype=np.float64),
        b_error=np.array([0.0, 0.5, -1.0, 0.5], dtype=np.float64),
        order=2,
        embedded_order=2,
        dense_order=2,
        name="Sil3-explicit",
    )
    implicit = ButcherTableau(
        a_lower=_pad_lower([[1.0 / 6.0], [1.0 / 3.0, 0.0], [0.375, 0.0, 0.375]], 4),
        a_diagonal=np.array([0.0, 1.0 / 6.0, 1.0 / 3.0, 0.25], dtype=np.float64),
        a_predictor=_pad_lower([[1.0], [-1.0, 2.0], [-1.0, 2.0, 0.0]], 4),
        c=c,
        b_sol=np.array([0.375, 0.0, 0.375, 0.25], dtype=np.float64),
        b_error=np.array([0.125, 0.0, -0.375, 0.25], dtype=np.float64),
        order=2,
        embedded_order=2,
        dense_order=2,
        a_stable=True,
        l_stable=True,
        stiffly_accurate=True,
        name="Sil3-implicit",
    )
    return IMEXTableau(
        explicit=explicit,
        implicit=implicit,
        order=2,
        embedded_order=2,
        dense_order=2,
        name="Sil3",
    )


EULER_TABLEAU: ButcherTableau = ButcherTableau(
    a_lower=np.zeros((1, 1), dtype=np.float64),
    c=np.array([0.0], dtype=np.float64),
    b_sol=np.array([1.0], dtype=np.float64),
    order=1,
    dense_order=1,
    name="Euler",
)

HEUN_TABLEAU: ButcherTableau = _two_stage_erk(1.0, 0.5, 0.5, "Heun")
EXPLICIT_MIDPOINT_TABLEAU: ButcherTableau = _two_stage_erk(
    0.5, 0.0, 1.0, "ExplicitMidpoint"
)
RALSTON_TABLEAU: ButcherTableau = _two_stage_erk(2.0 / 3.0, 0.25, 0.75, "Ralston")

BOSH3_TABLEAU: ButcherTableau = ButcherTableau(
    a_lower=_pad_lower(
        [[0.5], [0.0, 0.75], [2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0]],
        4,
    ),
    c=np.array([0.0, 0.5, 0.75, 1.0], dtype=np.float64),
    b_sol=np.array([2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 0.0], dtype=np.float64),
    b_error=np.array(
        [2.0 / 9.0 - 7.0 / 24.0, 1.0 / 3.0 - 0.25, 4.0 / 9.0 - 1.0 / 3.0, -0.125],
        dtype=np.float64,
    ),
    order=3,
    embedded_order=2,
    dense_order=3,
    name="Bosh3",
)

TSIT5_TABLEAU: ButcherTableau = _build_tsit5_tableau()
DOPRI5_TABLEAU: ButcherTableau = _build_dopri5_tableau()
DOPRI8_TABLEAU: ButcherTableau = _build_dopri8_tableau()

# Single-implicit-stage ESDIRK/FSAL formulation of Implicit Euler with 2nd-order trapezoidal error.
IMPLICIT_EULER_TABLEAU: ButcherTableau = ButcherTableau(
    a_lower=np.zeros((2, 2), dtype=np.float64),
    a_diagonal=np.array([0.0, 1.0], dtype=np.float64),
    a_predictor=_pad_lower([[1.0]], 2),
    c=np.array([0.0, 1.0], dtype=np.float64),
    b_sol=np.array([0.0, 1.0], dtype=np.float64),
    b_error=np.array([-0.5, 0.5], dtype=np.float64),
    order=1,
    embedded_order=2,
    dense_order=1,
    a_stable=True,
    l_stable=True,
    stiffly_accurate=True,
    name="ImplicitEuler",
)

KVAERNO3_TABLEAU: ButcherTableau = _build_kvaerno3_tableau()
KVAERNO4_TABLEAU: ButcherTableau = _build_kvaerno4_tableau()
KVAERNO5_TABLEAU: ButcherTableau = _build_kvaerno5_tableau()

KENCARP3_TABLEAU: IMEXTableau = _build_kencarp3_tableau()
KENCARP4_TABLEAU: IMEXTableau = _build_kencarp4_tableau()
KENCARP5_TABLEAU: IMEXTableau = _build_kencarp5_tableau()
SIL3_TABLEAU: IMEXTableau = _build_sil3_tableau()


__all__ = [
    "BOSH3_TABLEAU",
    "ButcherTableau",
    "DOPRI5_TABLEAU",
    "DOPRI8_TABLEAU",
    "EULER_TABLEAU",
    "EXPLICIT_MIDPOINT_TABLEAU",
    "HEUN_TABLEAU",
    "IMEXTableau",
    "IMPLICIT_EULER_TABLEAU",
    "KENCARP3_TABLEAU",
    "KENCARP4_TABLEAU",
    "KENCARP5_TABLEAU",
    "KVAERNO3_TABLEAU",
    "KVAERNO4_TABLEAU",
    "KVAERNO5_TABLEAU",
    "RALSTON_TABLEAU",
    "SIL3_TABLEAU",
    "TSIT5_TABLEAU",
]
