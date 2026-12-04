#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import builtins
from collections.abc import Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from ..._fingerprint import canonical_fingerprint
from ..._strict import StrictModule
from ..._validation import finite_real_scalar
from ...linalg import (
    AbstractSparseLinearOperator,
    ArraySpace,
    FailurePolicy,
    OperatorProperties,
)
from ...optim import (
    AbstractConvexCone,
    Bounds,
    ConicProgram,
    ConvexProgramResult,
    ConvexSolvePolicy,
    ConvexWarmStart,
    DensePrimalDualQP,
    ExponentialCone,
    LinearProgram,
    MixedIntegerCandidate,
    MixedIntegerProgram,
    MixedIntegerResult,
    MixedIntegerSolvePolicy,
    MPAXr2HPDHG,
    MPAXraPDHG,
    NativeHomogeneousConic,
    NativeMixedIntegerBranchAndBound,
    NonnegativeCone,
    PowerCone,
    ProductCone,
    QuadraticProgram,
    SecondOrderCone,
    solve_conic_program,
    solve_convex_program,
    solve_linear_program,
    solve_mixed_integer_program,
    solve_quadratic_program,
    ZeroCone,
)
from ...sparse import EdgeRelation, SparseCoordinateOperator
from ...typing import checked, parse
from ._objectives import (
    BlackLittermanObjective,
    CVaRObjective,
    DrawdownRiskObjective,
    EVaRObjective,
    FiniteScenarioKellyObjective,
    KLDivergenceRobustObjective,
    MeanVarianceObjective,
    PowerImpactTerm,
    SpectralRiskObjective,
    TrackingErrorObjective,
    WassersteinDROObjective,
)
from ._problem import ForecastLaw, PortfolioProblem


type CanonicalPortfolioProgram = (
    LinearProgram | QuadraticProgram | ConicProgram | MixedIntegerProgram
)
type PortfolioProgramKind = Literal["lp", "qp", "conic", "mip"]
type PortfolioLowering = Literal["dense", "sparse"]
type PortfolioSolvePolicy = ConvexSolvePolicy | MixedIntegerSolvePolicy


@final
class PortfolioPlan(StrictModule):
    """Deterministic variable layout and native canonical route."""

    variable_slices: tuple[tuple[str, int, int], ...] = eqx.field(static=True)
    weight_shape: tuple[int, ...] = eqx.field(static=True)
    canonical_kind: PortfolioProgramKind = eqx.field(static=True)
    objective_kind: str = eqx.field(static=True)
    integer_indices: tuple[int, ...] = eqx.field(static=True)
    binary_indices: tuple[int, ...] = eqx.field(static=True)
    structure_id: str = eqx.field(static=True)
    lowering: PortfolioLowering = eqx.field(static=True)

    def __init__(
        self,
        *,
        variable_slices: tuple[tuple[str, int, int], ...],
        weight_shape: tuple[int, ...],
        canonical_kind: PortfolioProgramKind,
        objective_kind: str,
        integer_indices: tuple[int, ...],
        binary_indices: tuple[int, ...],
        structure_id: str,
        lowering: PortfolioLowering = "dense",
    ) -> None:
        canonical_kind = parse(canonical_kind, PortfolioProgramKind, "canonical_kind")
        parsed_lowering = parse(lowering, PortfolioLowering, "lowering")
        slices = tuple(
            (str(name), int(start), int(stop)) for name, start, stop in variable_slices
        )
        if (
            not slices
            or slices[0][0] != "weights"
            or slices[0][1] != 0
            or any(not name or start < 0 or stop <= start for name, start, stop in slices)
        ):
            raise ValueError(
                "variable_slices must begin with one non-empty weight block."
            )
        if any(
            left[2] != right[1] for left, right in zip(slices, slices[1:], strict=False)
        ):
            raise ValueError("variable_slices must be contiguous.")
        shape = tuple(weight_shape)
        if (
            not shape
            or any(size <= 0 for size in shape)
            or int(np.prod(shape)) != slices[0][2]
        ):
            raise ValueError("weight_shape does not match the weight variable slice.")
        identifier, objective = str(structure_id), str(objective_kind)
        if not identifier or not objective:
            raise ValueError("structure_id and objective_kind must be non-empty.")
        integers = tuple(integer_indices)
        binaries = tuple(binary_indices)
        variable_count = slices[-1][2]
        if (
            len(set(integers)) != len(integers)
            or len(set(binaries)) != len(binaries)
            or set(integers) & set(binaries)
            or any(
                index < 0 or index >= variable_count for index in (*integers, *binaries)
            )
        ):
            raise ValueError("Integral variable indices are invalid.")
        self.variable_slices = slices
        self.weight_shape = shape
        self.canonical_kind = canonical_kind
        self.objective_kind = objective
        self.integer_indices, self.binary_indices = integers, binaries
        self.structure_id = identifier
        self.lowering = parsed_lowering

    def slice(self, name: str, /) -> builtins.slice:
        matches = tuple(
            (start, stop) for label, start, stop in self.variable_slices if label == name
        )
        if len(matches) != 1:
            raise KeyError(f"Unknown or ambiguous portfolio variable block {name!r}.")
        return slice(*matches[0])

    @property
    def variable_count(self) -> int:
        return self.variable_slices[-1][2]


@final
class PortfolioCompiled(StrictModule):
    """Native canonical program plus immutable financial decode information."""

    program: CanonicalPortfolioProgram
    plan: PortfolioPlan
    weight_scale: Array
    reference_weights: Array
    numeric_version: Array
    objective_offset: Array
    problem_id: str = eqx.field(static=True)
    forecast_law_id: str = eqx.field(static=True)
    objective_scale: float = eqx.field(static=True)
    constraint_scale: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        program: CanonicalPortfolioProgram,
        plan: PortfolioPlan,
        weight_scale: ArrayLike,
        reference_weights: ArrayLike,
        /,
        *,
        problem_id: str,
        forecast_law_id: str,
        numeric_version: int = 0,
        objective_scale: float = 1.0,
        constraint_scale: float = 1.0,
        objective_offset: ArrayLike = 0.0,
    ) -> None:
        route: PortfolioProgramKind = (
            "mip"
            if isinstance(program, MixedIntegerProgram)
            else "conic"
            if isinstance(program, ConicProgram)
            else "qp"
            if isinstance(program, QuadraticProgram)
            else "lp"
        )
        if plan.canonical_kind != route:
            raise ValueError("The native program kind does not match the portfolio plan.")
        scale = jnp.asarray(weight_scale)
        reference = jnp.asarray(reference_weights, dtype=scale.dtype)
        offset = jnp.asarray(objective_offset, dtype=scale.dtype)
        expected = (plan.variable_slices[0][2],)
        program_variables = (
            program.relaxation.num_variables
            if isinstance(program, MixedIntegerProgram)
            else program.num_variables
        )
        if program_variables != plan.variable_count:
            raise ValueError(
                "The native program and portfolio plan variable counts differ."
            )
        if scale.shape != expected or reference.shape != expected:
            raise ValueError(
                "weight_scale and reference_weights must match the flat weight block."
            )
        if offset.shape != () or not bool(np.isfinite(np.asarray(offset))):
            raise ValueError("objective_offset must be a finite scalar.")
        if (
            not np.all(np.isfinite(np.asarray(scale)))
            or not np.all(np.isfinite(np.asarray(reference)))
            or np.any(np.asarray(scale) <= 0.0)
        ):
            raise ValueError(
                "weight_scale must be positive and decode arrays must be finite."
            )
        obj_scale = finite_real_scalar(objective_scale, "objective_scale")
        con_scale = finite_real_scalar(constraint_scale, "constraint_scale")
        if obj_scale <= 0.0 or con_scale <= 0.0:
            raise ValueError("objective_scale and constraint_scale must be positive.")
        version = int(numeric_version)
        problem_identifier, law_identifier = str(problem_id), str(forecast_law_id)
        if version < 0 or not problem_identifier or not law_identifier:
            raise ValueError("Compiled provenance is invalid.")
        self.program, self.plan = program, plan
        self.weight_scale, self.reference_weights = scale, reference
        self.numeric_version = jnp.asarray(version, dtype=jnp.int32)
        self.objective_offset = offset
        self.problem_id, self.forecast_law_id = problem_identifier, law_identifier
        self.objective_scale = obj_scale
        self.constraint_scale = con_scale


@final
class PortfolioDecision(StrictModule):
    """Decoded financial decision, independent of the optimizer certificate."""

    weights: Array
    trades: Array
    lot_counts: Array
    active: Array
    fees_activated: Array
    canonical_primal: Array
    objective: Array
    structure_id: str = eqx.field(static=True)


@final
class PortfolioOptimizerCertificate(StrictModule):
    """Independent solver/canonical feasibility evidence for a decoded decision."""

    primal_residual: Array
    dual_residual: Array
    complementarity_gap: Array
    certified: Array
    status: Array
    backend: str = eqx.field(static=True)
    structure_id: str = eqx.field(static=True)


@final
class PortfolioResult(StrictModule):
    """Optimization output only; realized portfolio performance is a separate type."""

    decision: PortfolioDecision
    certificate: PortfolioOptimizerCertificate
    numeric_version: Array
    problem_id: str = eqx.field(static=True)
    forecast_law_id: str = eqx.field(static=True)


class _Layout:
    def __init__(self, weight_count: int) -> None:
        self.cursor = 0
        self.slices: dict[str, slice] = {}
        self.add("weights", weight_count)

    def add(self, name: str, size: int) -> slice:
        if name in self.slices or size <= 0:
            raise ValueError("Invalid canonical variable block.")
        selected = slice(self.cursor, self.cursor + int(size))
        self.slices[name] = selected
        self.cursor = selected.stop
        return selected

    def records(self) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (name, block.start, block.stop) for name, block in self.slices.items()
        )


class _COORows:
    """Append-only row-wise COO triplet buffer without dense matrix materialization."""

    def __init__(self, num_columns: int, dtype: np.dtype[Any], /) -> None:
        self.num_columns = num_columns
        self.dtype = dtype
        self.num_rows = 0
        self._rows: list[np.ndarray] = []
        self._cols: list[np.ndarray] = []
        self._vals: list[np.ndarray] = []
        self._rhs: list[np.ndarray] = []

    def add_row(
        self,
        cols: np.ndarray | Sequence[int],
        vals: np.ndarray | Sequence[float],
        rhs: float,
        /,
        *,
        drop_zeros: bool = True,
    ) -> None:
        col_arr = np.asarray(cols, dtype=np.int32)
        val_arr = np.asarray(vals, dtype=self.dtype)
        if col_arr.size:
            if drop_zeros:
                mask = val_arr != 0.0
                col_arr = col_arr[mask]
                val_arr = val_arr[mask]
            if col_arr.size:
                self._rows.append(np.full(col_arr.shape, self.num_rows, dtype=np.int32))
                self._cols.append(col_arr)
                self._vals.append(val_arr)
        self._rhs.append(np.asarray((rhs,), dtype=self.dtype))
        self.num_rows += 1

    def add_block(
        self,
        local_rows: np.ndarray,
        cols: np.ndarray,
        vals: np.ndarray,
        rhs: np.ndarray,
        /,
        *,
        drop_zeros: bool = True,
    ) -> None:
        rhs_arr = np.asarray(rhs, dtype=self.dtype)
        if local_rows.size:
            row_arr = np.asarray(local_rows, dtype=np.int32)
            col_arr = np.asarray(cols, dtype=np.int32)
            val_arr = np.asarray(vals, dtype=self.dtype)
            if drop_zeros:
                mask = val_arr != 0.0
                row_arr = row_arr[mask]
                col_arr = col_arr[mask]
                val_arr = val_arr[mask]
            if row_arr.size:
                self._rows.append(row_arr + self.num_rows)
                self._cols.append(col_arr)
                self._vals.append(val_arr)
        self._rhs.append(rhs_arr)
        self.num_rows += rhs_arr.shape[0]

    def triplets(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rows = (
            np.concatenate(self._rows) if self._rows else np.empty((0,), dtype=np.int32)
        )
        cols = (
            np.concatenate(self._cols) if self._cols else np.empty((0,), dtype=np.int32)
        )
        vals = (
            np.concatenate(self._vals) if self._vals else np.empty((0,), dtype=self.dtype)
        )
        rhs = np.concatenate(self._rhs) if self._rhs else np.empty((0,), dtype=self.dtype)
        return rows, cols, vals, rhs

    def to_dense(self, scale: float = 1.0, /) -> tuple[np.ndarray, np.ndarray]:
        rows, cols, vals, rhs = self.triplets()
        matrix = np.zeros((self.num_rows, self.num_columns), dtype=self.dtype)
        if rows.size:
            np.add.at(matrix, (rows, cols), vals)
        if scale != 1.0:
            matrix *= scale
            rhs = rhs * scale
        return matrix, rhs


class _ProgramAssembly:
    """Shared COO constraint, cone, and quadratic accumulator for dense/sparse lowering."""

    def __init__(self, variables: int, dtype: np.dtype[Any], /) -> None:
        self.variables = variables
        self.dtype = dtype
        self.linear = np.zeros((variables,), dtype=dtype)
        self.equalities = _COORows(variables, dtype)
        self.inequalities = _COORows(variables, dtype)
        self.cone_blocks: list[
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, AbstractConvexCone]
        ] = []
        self._quad_rows: list[np.ndarray] = []
        self._quad_cols: list[np.ndarray] = []
        self._quad_vals: list[np.ndarray] = []

    def add_cone(
        self,
        local_rows: np.ndarray,
        cols: np.ndarray,
        vals: np.ndarray,
        rhs: np.ndarray,
        cone: AbstractConvexCone,
        /,
        *,
        drop_zeros: bool = True,
    ) -> None:
        row_arr = np.asarray(local_rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        val_arr = np.asarray(vals, dtype=self.dtype)
        rhs_arr = np.asarray(rhs, dtype=self.dtype)
        if drop_zeros and row_arr.size:
            mask = val_arr != 0.0
            row_arr = row_arr[mask]
            col_arr = col_arr[mask]
            val_arr = val_arr[mask]
        self.cone_blocks.append((row_arr, col_arr, val_arr, rhs_arr, cone))

    def add_quadratic_coo(
        self,
        rows: np.ndarray,
        cols: np.ndarray,
        vals: np.ndarray,
        /,
        *,
        drop_zeros: bool = True,
    ) -> None:
        row_arr = np.asarray(rows, dtype=np.int32)
        col_arr = np.asarray(cols, dtype=np.int32)
        val_arr = np.asarray(vals, dtype=self.dtype)
        if drop_zeros and row_arr.size:
            mask = val_arr != 0.0
            row_arr = row_arr[mask]
            col_arr = col_arr[mask]
            val_arr = val_arr[mask]
        if row_arr.size:
            self._quad_rows.append(row_arr)
            self._quad_cols.append(col_arr)
            self._quad_vals.append(val_arr)

    @property
    def has_quadratic(self) -> bool:
        return bool(self._quad_vals) and any(
            bool(np.any(vals != 0.0)) for vals in self._quad_vals
        )

    def quadratic_triplets(
        self, scale: float = 1.0, /
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._quad_rows:
            empty_i = np.empty((0,), dtype=np.int32)
            return empty_i, empty_i, np.empty((0,), dtype=self.dtype)
        rows = np.concatenate(self._quad_rows)
        cols = np.concatenate(self._quad_cols)
        vals = np.concatenate(self._quad_vals)
        if scale != 1.0:
            vals = vals * scale
        return rows, cols, vals

    def dense_quadratic(self, scale: float = 1.0, /) -> np.ndarray:
        matrix = np.zeros((self.variables, self.variables), dtype=self.dtype)
        rows, cols, vals = self.quadratic_triplets(scale)
        if rows.size:
            np.add.at(matrix, (rows, cols), vals)
        return matrix


def _uses_sparse_factor_quadratic(
    problem: PortfolioProblem, lowering: PortfolioLowering, /
) -> bool:
    if lowering != "sparse" or not problem.forecast.has_factor_covariance:
        return False
    objective = problem.objective
    if isinstance(objective, MeanVarianceObjective):
        return objective.risk_aversion > 0.0
    return isinstance(objective, (TrackingErrorObjective, BlackLittermanObjective))


def _objective_auxiliaries(problem: PortfolioProblem, layout: _Layout) -> None:
    objective = problem.objective
    scenarios = problem.forecast.scenario_count
    if isinstance(objective, FiniteScenarioKellyObjective):
        layout.add("log_growth", scenarios)
    elif isinstance(objective, CVaRObjective):
        layout.add("cvar_threshold", 1)
        layout.add("cvar_excess", scenarios)
    elif isinstance(objective, (EVaRObjective, KLDivergenceRobustObjective)):
        layout.add("entropy_location", 1)
        layout.add("entropy_scale", 1)
        layout.add("entropy_perspective", scenarios)
    elif isinstance(objective, SpectralRiskObjective):
        atoms = objective.confidences.shape[0]
        layout.add("spectral_thresholds", atoms)
        layout.add("spectral_excess", atoms * scenarios)
    elif isinstance(objective, DrawdownRiskObjective):
        returns = problem.forecast.scenario_returns
        if returns is None:
            raise RuntimeError("Validated drawdown risk is missing its scenario paths.")
        entries = returns.shape[0] * returns.shape[1]
        layout.add("running_peak", entries)
        layout.add("drawdown", entries)
        layout.add("maximum_drawdown", returns.shape[0])
    elif isinstance(objective, WassersteinDROObjective):
        layout.add("dro_dual_norm", 1)
        if objective.cvar_confidence is not None:
            layout.add("dro_cvar_threshold", 1)
            layout.add("dro_cvar_excess", scenarios)


def _weight_topology(problem: PortfolioProblem) -> tuple[tuple[int, ...], int, int]:
    tree = problem.constraints.scenario_tree
    assets = problem.forecast.asset_count
    if tree is None:
        return (assets,), 1, assets
    shape = (tree.scenario_count, tree.stage_count, assets)
    return shape, tree.scenario_count * tree.stage_count, int(np.prod(shape))


def _scenario_return_entries(
    problem: PortfolioProblem,
    asset_scale: np.ndarray,
    scenario: int,
    dtype: np.dtype[Any],
    /,
) -> tuple[np.ndarray, np.ndarray]:
    returns = np.asarray(problem.forecast.scenario_returns, dtype=dtype)
    assets = problem.forecast.asset_count
    tree = problem.constraints.scenario_tree
    if tree is None:
        cols = np.arange(assets, dtype=np.int32)
        return cols, returns[scenario] * asset_scale
    stages = tree.stage_count
    start = scenario * stages * assets
    cols = np.arange(start, start + stages * assets, dtype=np.int32)
    vals = (returns[scenario] * asset_scale[None, :]).reshape(-1)
    return cols, vals


def _mean_return_map(
    problem: PortfolioProblem,
    asset_scale: np.ndarray,
    copies: int,
    dtype: np.dtype[Any],
    /,
) -> np.ndarray:
    forecast = problem.forecast
    tree = problem.constraints.scenario_tree
    if forecast.scenario_returns is not None:
        returns = np.asarray(forecast.scenario_returns, dtype=dtype)
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        if tree is None:
            return probabilities @ (returns * asset_scale[None, :])
        return (
            probabilities[:, None, None] * returns * asset_scale[None, None, :]
        ).reshape(-1)
    mean_map = np.tile(
        np.asarray(forecast.expected_returns, dtype=dtype) * asset_scale, copies
    )
    if copies > 1:
        mean_map = mean_map / copies
    return mean_map


def _assemble_base_constraints(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    linear_exposures: slice | None,
    lower: np.ndarray,
    upper: np.ndarray,
    assets: int,
    copies: int,
    asset_scale: np.ndarray,
    dtype: np.dtype[Any],
    /,
) -> None:
    constraints = problem.constraints
    asset_range = np.arange(assets, dtype=np.int32)
    for copy in range(copies):
        start = copy * assets
        cols = start + asset_range
        assembly.equalities.add_row(cols, asset_scale, constraints.budget)
        if constraints.linear_matrix is not None:
            matrix = np.asarray(constraints.linear_matrix, dtype=dtype)
            lows = np.asarray(constraints.linear_lower, dtype=dtype)
            highs = np.asarray(constraints.linear_upper, dtype=dtype)
            if linear_exposures is not None:
                # Lift linear constraints to bounded auxiliary exposures so wide rows
                # remain in ZeroCone instead of forming dense cliques in A_C^T W A_C.
                row_count = matrix.shape[0]
                z_start = linear_exposures.start + copy * row_count
                lower[z_start : z_start + row_count] = lows
                upper[z_start : z_start + row_count] = highs
                for index in range(row_count):
                    scaled = matrix[index] * asset_scale
                    nz = np.flatnonzero(scaled != 0.0)
                    row_cols = np.concatenate(
                        (
                            start + nz.astype(np.int32),
                            np.asarray((z_start + index,), dtype=np.int32),
                        )
                    )
                    row_vals = np.concatenate(
                        (scaled[nz], np.asarray((-1.0,), dtype=dtype))
                    )
                    assembly.equalities.add_row(row_cols, row_vals, 0.0, drop_zeros=False)
            else:
                for index in range(matrix.shape[0]):
                    scaled = matrix[index] * asset_scale
                    if (
                        np.isfinite(lows[index])
                        and np.isfinite(highs[index])
                        and lows[index] == highs[index]
                    ):
                        assembly.equalities.add_row(cols, scaled, float(lows[index]))
                    else:
                        if np.isfinite(highs[index]):
                            assembly.inequalities.add_row(
                                cols, scaled, float(highs[index])
                            )
                        if np.isfinite(lows[index]):
                            assembly.inequalities.add_row(
                                cols, -scaled, float(-lows[index])
                            )

    tree = constraints.scenario_tree
    if tree is not None:
        left, right, asset_indices = tree._nonanticipativity_pairs(assets)
        if left.size:
            row_ids = np.arange(left.size, dtype=np.int32)
            scales = asset_scale[asset_indices]
            assembly.equalities.add_block(
                np.concatenate((row_ids, row_ids)),
                np.concatenate((left, right)),
                np.concatenate((scales, -scales)),
                np.zeros((left.size,), dtype=dtype),
            )


def _assemble_exposure_and_trade_constraints(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    gross: slice | None,
    trade_abs: slice | None,
    assets: int,
    copies: int,
    weight_count: int,
    flat_scale: np.ndarray,
    reference: np.ndarray,
    lower: np.ndarray,
    dtype: np.dtype[Any],
    /,
) -> None:
    constraints = problem.constraints
    tree = constraints.scenario_tree
    if gross is not None:
        if constraints.gross_limit is None:
            raise RuntimeError("The gross exposure block has no declared limit.")
        lower[gross] = 0.0
        idx = np.arange(weight_count, dtype=np.int32)
        row_ids = np.arange(2 * weight_count, dtype=np.int32)
        # Preserve exact row interleaving (-1, +1) per index for dense parity.
        w_rows = row_ids
        w_cols = np.repeat(idx, 2)
        signs = np.tile(np.asarray((-1.0, 1.0), dtype=dtype), weight_count)
        w_vals = signs * np.repeat(flat_scale, 2)
        g_cols = gross.start + w_cols
        g_vals = np.full((2 * weight_count,), -1.0, dtype=dtype)
        assembly.inequalities.add_block(
            np.concatenate((w_rows, w_rows)),
            np.concatenate((w_cols, g_cols)),
            np.concatenate((w_vals, g_vals)),
            np.zeros((2 * weight_count,), dtype=dtype),
        )
        asset_range = np.arange(assets, dtype=np.int32)
        ones = np.ones((assets,), dtype=dtype)
        for copy in range(copies):
            assembly.inequalities.add_row(
                gross.start + copy * assets + asset_range, ones, constraints.gross_limit
            )

    if trade_abs is not None:
        lower[trade_abs] = 0.0
        stages = 1 if tree is None else tree.stage_count
        if stages == 1:
            idx = np.arange(weight_count, dtype=np.int32)
            even = 2 * idx
            odd = even + 1
            rows = np.concatenate((even, even, odd, odd))
            cols = np.concatenate(
                (idx, trade_abs.start + idx, idx, trade_abs.start + idx)
            )
            minus_ones = np.full((weight_count,), -1.0, dtype=dtype)
            vals = np.concatenate((flat_scale, minus_ones, -flat_scale, minus_ones))
            rhs = np.empty((2 * weight_count,), dtype=dtype)
            rhs[0::2] = reference
            rhs[1::2] = -reference
            assembly.inequalities.add_block(rows, cols, vals, rhs)
        else:
            for index in range(weight_count):
                copy = index // assets
                stage = copy % stages
                aux = trade_abs.start + index
                if stage == 0:
                    assembly.inequalities.add_row(
                        (index, aux),
                        (float(flat_scale[index]), -1.0),
                        float(reference[index]),
                    )
                    assembly.inequalities.add_row(
                        (index, aux),
                        (float(-flat_scale[index]), -1.0),
                        float(-reference[index]),
                    )
                else:
                    prev = index - assets
                    assembly.inequalities.add_row(
                        (index, prev, aux),
                        (float(flat_scale[index]), float(-flat_scale[prev]), -1.0),
                        0.0,
                    )
                    assembly.inequalities.add_row(
                        (index, prev, aux),
                        (float(-flat_scale[index]), float(flat_scale[prev]), -1.0),
                        0.0,
                    )
        if constraints.turnover_limit is not None:
            asset_range = np.arange(assets, dtype=np.int32)
            ones = np.ones((assets,), dtype=dtype)
            for copy in range(copies):
                assembly.inequalities.add_row(
                    trade_abs.start + copy * assets + asset_range,
                    ones,
                    constraints.turnover_limit,
                )


def _assemble_power_impact(
    problem: PortfolioProblem,
    impact_term: PowerImpactTerm,
    assembly: _ProgramAssembly,
    impact_epigraph: slice,
    trade_abs: slice | None,
    assets: int,
    copies: int,
    weight_count: int,
    flat_scale: np.ndarray,
    reference: np.ndarray,
    lower: np.ndarray,
    dtype: np.dtype[Any],
    /,
) -> None:
    forecast = problem.forecast
    tree = problem.constraints.scenario_tree
    lower[impact_epigraph] = 0.0
    stages = 1 if tree is None else tree.stage_count
    probabilities = (
        np.ones((1,), dtype=dtype)
        if tree is None
        else np.asarray(forecast.scenario_probabilities, dtype=dtype)
    )
    coeffs = np.tile(np.asarray(impact_term.impact_coefficients, dtype=dtype), copies)
    spreads = (
        None
        if impact_term.spread_costs is None
        else np.tile(np.asarray(impact_term.spread_costs, dtype=dtype), copies)
    )
    cone = PowerCone(impact_term.power_cone_exponent)
    for index in range(weight_count):
        copy = index // assets
        stage = 0 if tree is None else copy % stages
        scenario = 0 if tree is None else copy // stages
        mass = float(probabilities[scenario])
        t_col = impact_epigraph.start + index
        assembly.linear[t_col] += float(coeffs[index]) * mass
        if spreads is not None:
            if trade_abs is None:
                raise RuntimeError("Linear spread costs require an absolute trade block.")
            assembly.linear[trade_abs.start + index] += float(spreads[index]) * mass
        if stage == 0:
            assembly.add_cone(
                np.asarray((0, 2), dtype=np.int32),
                np.asarray((t_col, index), dtype=np.int32),
                np.asarray((-1.0, float(-flat_scale[index])), dtype=dtype),
                np.asarray((0.0, 1.0, float(-reference[index])), dtype=dtype),
                cone,
            )
        else:
            prev = index - assets
            assembly.add_cone(
                np.asarray((0, 2, 2), dtype=np.int32),
                np.asarray((t_col, index, prev), dtype=np.int32),
                np.asarray(
                    (-1.0, float(-flat_scale[index]), float(flat_scale[prev])),
                    dtype=dtype,
                ),
                np.asarray((0.0, 1.0, 0.0), dtype=dtype),
                cone,
            )


def _assemble_discrete_constraints(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    lot_counts: slice | None,
    active: slice | None,
    fee_active: slice | None,
    trade_abs: slice | None,
    lower: np.ndarray,
    upper: np.ndarray,
    lower_physical: np.ndarray,
    upper_physical: np.ndarray,
    reference: np.ndarray,
    flat_scale: np.ndarray,
    /,
) -> tuple[list[int], list[int]]:
    forecast, constraints = problem.forecast, problem.constraints
    tree = constraints.scenario_tree
    assets = forecast.asset_count
    weight_count, dtype = flat_scale.size, lower.dtype
    copies = weight_count // assets
    integer_indices: list[int] = []
    binary_indices: list[int] = []
    if lot_counts is not None:
        if not np.all(np.isfinite(lower_physical)) or not np.all(
            np.isfinite(upper_physical)
        ):
            raise ValueError("Lot constraints require finite weight bounds.")
        if constraints.lot_sizes is None:
            raise RuntimeError("The lot-count block has no declared lot sizes.")
        lots = np.tile(np.asarray(constraints.lot_sizes, dtype=dtype), copies)
        lo_ratio = lower_physical / lots
        hi_ratio = upper_physical / lots
        eps = float(np.finfo(dtype).eps)
        lo_tol = 64.0 * eps * np.maximum(np.abs(lo_ratio), 1.0)
        hi_tol = 64.0 * eps * np.maximum(np.abs(hi_ratio), 1.0)
        lower[lot_counts] = np.ceil(lo_ratio - lo_tol)
        upper[lot_counts] = np.floor(hi_ratio + hi_tol)
        if np.any(lower[lot_counts] > upper[lot_counts]):
            raise ValueError("Weight bounds contain no feasible lot multiple.")
        idx = np.arange(weight_count, dtype=np.int32)
        assembly.equalities.add_block(
            np.concatenate((idx, idx)),
            np.concatenate((idx, lot_counts.start + idx)),
            np.concatenate((flat_scale, np.negative(lots))),
            np.zeros((weight_count,), dtype=dtype),
        )
        integer_indices.extend(range(lot_counts.start, lot_counts.stop))

    if active is not None:
        if not np.all(np.isfinite(lower_physical)) or not np.all(
            np.isfinite(upper_physical)
        ):
            raise ValueError("Cardinality constraints require finite weight bounds.")
        if constraints.maximum_cardinality is None:
            raise RuntimeError(
                "The active-weight block has no declared cardinality limit."
            )
        lower[active], upper[active] = 0.0, 1.0
        magnitude = np.maximum(np.abs(lower_physical), np.abs(upper_physical))
        idx = np.arange(weight_count, dtype=np.int32)
        row_ids = np.arange(2 * weight_count, dtype=np.int32)
        w_cols = np.repeat(idx, 2)
        signs = np.tile(np.asarray((-1.0, 1.0), dtype=dtype), weight_count)
        assembly.inequalities.add_block(
            np.concatenate((row_ids, row_ids)),
            np.concatenate((w_cols, active.start + w_cols)),
            np.concatenate((signs * np.repeat(flat_scale, 2), -np.repeat(magnitude, 2))),
            np.zeros((2 * weight_count,), dtype=dtype),
        )
        asset_range = np.arange(assets, dtype=np.int32)
        ones = np.ones((assets,), dtype=dtype)
        for copy in range(copies):
            assembly.inequalities.add_row(
                active.start + copy * assets + asset_range,
                ones,
                float(constraints.maximum_cardinality),
            )
        binary_indices.extend(range(active.start, active.stop))

    if fee_active is not None:
        if not np.all(np.isfinite(lower_physical)) or not np.all(
            np.isfinite(upper_physical)
        ):
            raise ValueError("Fixed fees require finite weight bounds.")
        if trade_abs is None:
            raise RuntimeError("A fixed-fee block requires an absolute trade block.")
        lower[fee_active], upper[fee_active] = 0.0, 1.0
        stages = 1 if tree is None else tree.stage_count
        probabilities = (
            np.ones((1,), dtype=dtype)
            if tree is None
            else np.asarray(forecast.scenario_probabilities, dtype=dtype)
        )
        fees = np.tile(np.asarray(constraints.fixed_fees, dtype=dtype), copies)
        for index in range(weight_count):
            copy = index // assets
            stage = 0 if tree is None else copy % stages
            scenario = 0 if tree is None else copy // stages
            movement = (
                max(
                    abs(float(lower_physical[index] - reference[index])),
                    abs(float(upper_physical[index] - reference[index])),
                )
                if stage == 0
                else float(upper_physical[index] - lower_physical[index])
            )
            assembly.inequalities.add_row(
                (trade_abs.start + index, fee_active.start + index),
                (1.0, -movement),
                0.0,
            )
            assembly.linear[fee_active.start + index] += float(fees[index]) * float(
                probabilities[scenario]
            )
        binary_indices.extend(range(fee_active.start, fee_active.stop))
    return integer_indices, binary_indices


def _assemble_drawdown_rows(
    problem: PortfolioProblem,
    objective: DrawdownRiskObjective,
    layout: _Layout,
    asset_scale: np.ndarray,
    mean_map: np.ndarray,
    lower: np.ndarray,
    assembly: _ProgramAssembly,
    /,
) -> None:
    forecast = problem.forecast
    assets = asset_scale.size
    weight_count = mean_map.size
    dtype = lower.dtype
    peaks = layout.slices["running_peak"]
    drawdowns = layout.slices["drawdown"]
    maxima = layout.slices["maximum_drawdown"]
    lower[drawdowns], lower[maxima] = 0.0, 0.0
    probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
    assembly.linear[:weight_count] -= objective.return_weight * mean_map
    assembly.linear[maxima] = objective.risk_weight * probabilities
    returns = np.asarray(forecast.scenario_returns, dtype=dtype)
    stages = returns.shape[1]
    asset_range = np.arange(assets, dtype=np.int32)
    for scenario in range(returns.shape[0]):
        cum_cols: list[np.ndarray] = []
        cum_vals: list[np.ndarray] = []
        for stage in range(stages):
            start = (scenario * stages + stage) * assets
            cum_cols.append(start + asset_range)
            cum_vals.append(returns[scenario, stage] * asset_scale)
            all_cols = np.concatenate(cum_cols)
            all_vals = np.concatenate(cum_vals)
            slot = scenario * stages + stage
            peak = peaks.start + slot
            draw = drawdowns.start + slot
            assembly.inequalities.add_row(
                np.concatenate((all_cols, np.asarray((peak,), dtype=np.int32))),
                np.concatenate((all_vals, np.asarray((-1.0,), dtype=dtype))),
                0.0,
            )
            assembly.inequalities.add_row((peak,), (-1.0,), 0.0)
            if stage > 0:
                assembly.inequalities.add_row(
                    (peaks.start + slot - 1, peak), (1.0, -1.0), 0.0
                )
            assembly.inequalities.add_row(
                np.concatenate((all_cols, np.asarray((peak, draw), dtype=np.int32))),
                np.concatenate((-all_vals, np.asarray((1.0, -1.0), dtype=dtype))),
                0.0,
            )
            assembly.inequalities.add_row(
                (draw, maxima.start + scenario), (1.0, -1.0), 0.0
            )


def _assemble_quadratic_objective(
    problem: PortfolioProblem,
    objective: MeanVarianceObjective | TrackingErrorObjective | BlackLittermanObjective,
    layout: _Layout,
    assets: int,
    asset_scale: np.ndarray,
    covariance_blocks: tuple[tuple[int, float], ...],
    lowering: PortfolioLowering,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> float:
    forecast = problem.forecast
    tree = problem.constraints.scenario_tree
    if isinstance(objective, TrackingErrorObjective):
        benchmark = np.asarray(objective.benchmark_weights, dtype=dtype)
        if benchmark.shape != (assets,):
            raise ValueError("benchmark_weights must match the asset universe.")
        aversion, reward = objective.tracking_aversion, objective.return_weight
    elif isinstance(objective, BlackLittermanObjective):
        aversion, reward, benchmark = objective.risk_aversion, 1.0, None
    else:
        aversion, reward, benchmark = (
            objective.risk_aversion,
            objective.return_weight,
            None,
        )

    if _uses_sparse_factor_quadratic(problem, lowering):
        return _assemble_factor_quadratic(
            forecast,
            objective,
            layout,
            assets,
            asset_scale,
            covariance_blocks,
            aversion,
            reward,
            benchmark,
            tree,
            assembly,
            dtype,
        )

    covariance = np.asarray(forecast.dense_covariance(), dtype=dtype)
    expected = np.asarray(forecast.expected_returns, dtype=dtype)
    if isinstance(objective, BlackLittermanObjective):
        posterior_mean, posterior_covariance = objective.posterior(
            forecast.dense_covariance()
        )
        covariance = np.asarray(posterior_covariance, dtype=dtype)
        expected = np.asarray(posterior_mean, dtype=dtype)
    transformed = asset_scale[:, None] * covariance * asset_scale[None, :]
    nz_rows, nz_cols = np.nonzero(transformed != 0.0)
    nz_vals = transformed[nz_rows, nz_cols]
    objective_offset = 0.0
    benchmark_variance = (
        float(benchmark @ covariance @ benchmark) if benchmark is not None else 0.0
    )
    for copy, mass in covariance_blocks:
        offset = copy * assets
        block = slice(offset, offset + assets)
        if aversion > 0.0 and nz_rows.size:
            assembly.add_quadratic_coo(
                offset + nz_rows,
                offset + nz_cols,
                (2.0 * aversion * mass) * nz_vals,
            )
        local_mean = expected * asset_scale
        if tree is not None:
            scenario = copy // tree.stage_count
            local_mean = (
                np.asarray(forecast.scenario_returns, dtype=dtype)[
                    scenario, copy % tree.stage_count
                ]
                * asset_scale
                * float(
                    np.asarray(forecast.scenario_probabilities, dtype=dtype)[scenario]
                )
            )
        assembly.linear[block] -= reward * local_mean
        if benchmark is not None:
            assembly.linear[block] -= (
                2.0 * aversion * mass * (asset_scale * (covariance @ benchmark))
            )
            objective_offset += aversion * mass * benchmark_variance
    return objective_offset


def _assemble_factor_bl_auxiliaries(
    objective: BlackLittermanObjective,
    layout: _Layout,
    assets: int,
    factors: int,
    asset_scale: np.ndarray,
    loadings: np.ndarray,
    factor_cov: np.ndarray,
    idio: np.ndarray,
    covariance_blocks: tuple[tuple[int, float], ...],
    aversion: float,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> None:
    """Lift ``w^T Sigma_post w`` into a sparse PSD sum-of-squares form.

    Uses the exact variational identity
    ``w^T Sigma_post w = min_z { w^T Sigma w + tau (w - P^T z)^T Sigma (w - P^T z) + z^T Omega z }``
    with ``v = w - P^T z`` and ``y_v = B^T v``, keeping ``O(N(K_f + K_v))`` nonzeros.
    """
    pick = np.asarray(objective.pick_matrix, dtype=dtype)
    view_cov = np.asarray(objective.view_covariance, dtype=dtype)
    views = pick.shape[0]
    bl_views = layout.slices["bl_views"]
    bl_residual = layout.slices["bl_residual"]
    bl_res_factors = layout.slices["bl_residual_factors"]
    asset_idx = np.arange(assets, dtype=np.int32)
    f_rows, f_cols = np.meshgrid(
        np.arange(factors, dtype=np.int32),
        np.arange(factors, dtype=np.int32),
        indexing="ij",
    )
    v_rows, v_cols = np.meshgrid(
        np.arange(views, dtype=np.int32),
        np.arange(views, dtype=np.int32),
        indexing="ij",
    )
    b_rows = np.repeat(np.arange(factors, dtype=np.int32), assets)
    b_asset_cols = np.tile(asset_idx, factors)
    b_raw_vals = loadings.T.reshape(-1)
    y_rows = np.arange(factors, dtype=np.int32)
    y_vals = np.full((factors,), -1.0, dtype=dtype)
    p_rows, p_cols = np.nonzero(pick.T != 0.0)
    p_vals = -pick.T[p_rows, p_cols]
    v_diag_vals = np.full((assets,), -1.0, dtype=dtype)

    for copy, mass in covariance_blocks:
        w_offset = copy * assets
        z_offset = bl_views.start + copy * views
        v_offset = bl_residual.start + copy * assets
        yv_offset = bl_res_factors.start + copy * factors
        # diag(asset_scale) w_tilde - P^T z - v = 0
        assembly.equalities.add_block(
            np.concatenate((asset_idx, p_rows.astype(np.int32), asset_idx)),
            np.concatenate(
                (
                    w_offset + asset_idx,
                    z_offset + p_cols.astype(np.int32),
                    v_offset + asset_idx,
                )
            ),
            np.concatenate((asset_scale, p_vals, v_diag_vals)),
            np.zeros((assets,), dtype=dtype),
            drop_zeros=False,
        )
        # B^T v - y_v = 0
        assembly.equalities.add_block(
            np.concatenate((b_rows, y_rows)),
            np.concatenate((v_offset + b_asset_cols, yv_offset + y_rows)),
            np.concatenate((b_raw_vals, y_vals)),
            np.zeros((factors,), dtype=dtype),
            drop_zeros=False,
        )
        tau_scale = 2.0 * aversion * mass * objective.tau
        view_scale = 2.0 * aversion * mass
        assembly.add_quadratic_coo(
            v_offset + asset_idx,
            v_offset + asset_idx,
            tau_scale * idio,
            drop_zeros=False,
        )
        assembly.add_quadratic_coo(
            yv_offset + f_rows.reshape(-1),
            yv_offset + f_cols.reshape(-1),
            tau_scale * factor_cov.reshape(-1),
            drop_zeros=False,
        )
        assembly.add_quadratic_coo(
            z_offset + v_rows.reshape(-1),
            z_offset + v_cols.reshape(-1),
            view_scale * view_cov.reshape(-1),
            drop_zeros=False,
        )


def _assemble_factor_quadratic(
    forecast: ForecastLaw,
    objective: MeanVarianceObjective | TrackingErrorObjective | BlackLittermanObjective,
    layout: _Layout,
    assets: int,
    asset_scale: np.ndarray,
    covariance_blocks: tuple[tuple[int, float], ...],
    aversion: float,
    reward: float,
    benchmark: np.ndarray | None,
    tree: Any,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> float:
    if (
        forecast.factor_loadings is None
        or forecast.factor_covariance is None
        or forecast.idiosyncratic_variance is None
    ):
        raise RuntimeError("Factor covariance components unexpectedly missing.")
    loadings = np.asarray(forecast.factor_loadings, dtype=dtype)
    factor_cov = np.asarray(forecast.factor_covariance, dtype=dtype)
    idio = np.asarray(forecast.idiosyncratic_variance, dtype=dtype)
    if isinstance(objective, BlackLittermanObjective):
        expected = np.asarray(
            objective._factor_posterior_mean(
                forecast.factor_loadings,
                forecast.factor_covariance,
                forecast.idiosyncratic_variance,
            ),
            dtype=dtype,
        )
    else:
        expected = np.asarray(forecast.expected_returns, dtype=dtype)
    factors = loadings.shape[1]
    factor_slice = layout.slices["factor_exposures"]
    asset_idx = np.arange(assets, dtype=np.int32)
    f_rows, f_cols = np.meshgrid(
        np.arange(factors, dtype=np.int32),
        np.arange(factors, dtype=np.int32),
        indexing="ij",
    )
    f_rows_flat = f_rows.reshape(-1)
    f_cols_flat = f_cols.reshape(-1)
    f_vals_flat = factor_cov.reshape(-1)
    scaled_idio = idio * (asset_scale * asset_scale)
    # Build factor equality B^T diag(asset_scale) w_tilde - y = 0 in COO once per copy.
    b_rows = np.repeat(np.arange(factors, dtype=np.int32), assets)
    b_asset_cols = np.tile(asset_idx, factors)
    b_vals = (loadings.T * asset_scale[None, :]).reshape(-1)
    y_rows = np.arange(factors, dtype=np.int32)
    y_vals = np.full((factors,), -1.0, dtype=dtype)
    benchmark_factors = None if benchmark is None else loadings.T @ benchmark
    benchmark_variance = (
        float(
            benchmark @ (idio * benchmark)
            + benchmark_factors @ factor_cov @ benchmark_factors
        )
        if benchmark is not None and benchmark_factors is not None
        else 0.0
    )
    objective_offset = 0.0

    for copy, mass in covariance_blocks:
        w_offset = copy * assets
        y_offset = factor_slice.start + copy * factors
        w_block = slice(w_offset, w_offset + assets)
        y_block = slice(y_offset, y_offset + factors)
        assembly.equalities.add_block(
            np.concatenate((b_rows, y_rows)),
            np.concatenate((w_offset + b_asset_cols, y_offset + y_rows)),
            np.concatenate((b_vals, y_vals)),
            np.zeros((factors,), dtype=dtype),
            drop_zeros=False,
        )
        factor_scale = 2.0 * aversion * mass
        assembly.add_quadratic_coo(
            w_offset + asset_idx,
            w_offset + asset_idx,
            factor_scale * scaled_idio,
            drop_zeros=False,
        )
        assembly.add_quadratic_coo(
            y_offset + f_rows_flat,
            y_offset + f_cols_flat,
            factor_scale * f_vals_flat,
            drop_zeros=False,
        )
        local_mean = expected * asset_scale
        if tree is not None:
            scenario = copy // tree.stage_count
            local_mean = (
                np.asarray(forecast.scenario_returns, dtype=dtype)[
                    scenario, copy % tree.stage_count
                ]
                * asset_scale
                * float(
                    np.asarray(forecast.scenario_probabilities, dtype=dtype)[scenario]
                )
            )
        assembly.linear[w_block] -= reward * local_mean
        if benchmark is not None and benchmark_factors is not None:
            assembly.linear[w_block] -= factor_scale * (asset_scale * idio * benchmark)
            assembly.linear[y_block] -= factor_scale * (factor_cov @ benchmark_factors)
            objective_offset += aversion * mass * benchmark_variance

    if isinstance(objective, BlackLittermanObjective):
        _assemble_factor_bl_auxiliaries(
            objective,
            layout,
            assets,
            factors,
            asset_scale,
            loadings,
            factor_cov,
            idio,
            covariance_blocks,
            aversion,
            assembly,
            dtype,
        )
    return objective_offset


def _assemble_wasserstein_dro(
    problem: PortfolioProblem,
    objective: WassersteinDROObjective,
    layout: _Layout,
    assets: int,
    weight_count: int,
    asset_scale: np.ndarray,
    flat_scale: np.ndarray,
    mean_map: np.ndarray,
    lower: np.ndarray,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> None:
    forecast = problem.forecast
    tree = problem.constraints.scenario_tree
    lam = layout.slices["dro_dual_norm"].start
    lower[lam] = 0.0
    assembly.linear[lam] += objective.risk_weight * objective.effective_radius

    if objective.cvar_confidence is None:
        assembly.linear[:weight_count] -= (
            objective.return_weight + objective.risk_weight
        ) * mean_map
    else:
        eta = layout.slices["dro_cvar_threshold"].start
        excess = layout.slices["dro_cvar_excess"]
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        lower[excess] = 0.0
        assembly.linear[:weight_count] -= objective.return_weight * mean_map
        assembly.linear[eta] += objective.risk_weight
        assembly.linear[excess] += (
            objective.risk_weight * probabilities / (1.0 - objective.cvar_confidence)
        )
        for scenario in range(forecast.scenario_count):
            cols, vals = _scenario_return_entries(problem, asset_scale, scenario, dtype)
            assembly.inequalities.add_row(
                np.concatenate(
                    (cols, np.asarray((eta, excess.start + scenario), dtype=np.int32))
                ),
                np.concatenate((-vals, np.asarray((-1.0, -1.0), dtype=dtype))),
                0.0,
            )

    if tree is not None and objective.order == 2:
        if objective.cvar_confidence is not None or objective.metric != "l2":
            raise ValueError(
                "Order-2 WassersteinDROObjective on a ScenarioTree currently supports "
                "expected-loss (cvar_confidence=None) with metric='l2' only."
            )
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        stride = tree.stage_count * assets
        sqrt_probs = np.repeat(np.sqrt(probabilities), stride)
        idx = np.arange(weight_count, dtype=np.int32)
        local_rows = np.arange(weight_count + 1, dtype=np.int32)
        cols = np.concatenate((np.asarray((lam,), dtype=np.int32), idx))
        vals = np.concatenate(
            (np.asarray((-1.0,), dtype=dtype), -(sqrt_probs * flat_scale))
        )
        assembly.add_cone(
            local_rows,
            cols,
            vals,
            np.zeros((weight_count + 1,), dtype=dtype),
            SecondOrderCone(weight_count + 1),
        )
        return

    if tree is None:
        weight_blocks = (slice(0, assets),)
    else:
        stride = tree.stage_count * assets
        weight_blocks = tuple(
            slice(scenario * stride, (scenario + 1) * stride)
            for scenario in range(tree.scenario_count)
        )

    match objective.metric:
        case "l1":
            for block in weight_blocks:
                size = block.stop - block.start
                idx = np.arange(block.start, block.stop, dtype=np.int32)
                row_ids = np.arange(2 * size, dtype=np.int32)
                w_cols = np.repeat(idx, 2)
                signs = np.tile(np.asarray((-1.0, 1.0), dtype=dtype), size)
                lam_cols = np.full((2 * size,), lam, dtype=np.int32)
                lam_vals = np.full((2 * size,), -1.0, dtype=dtype)
                assembly.inequalities.add_block(
                    np.concatenate((row_ids, row_ids)),
                    np.concatenate((w_cols, lam_cols)),
                    np.concatenate((signs * np.repeat(flat_scale[block], 2), lam_vals)),
                    np.zeros((2 * size,), dtype=dtype),
                )
        case "l2":
            for block in weight_blocks:
                size = block.stop - block.start
                idx = np.arange(block.start, block.stop, dtype=np.int32)
                local_rows = np.arange(size + 1, dtype=np.int32)
                cols = np.concatenate((np.asarray((lam,), dtype=np.int32), idx))
                vals = np.concatenate(
                    (np.asarray((-1.0,), dtype=dtype), -flat_scale[block])
                )
                assembly.add_cone(
                    local_rows,
                    cols,
                    vals,
                    np.zeros((size + 1,), dtype=dtype),
                    SecondOrderCone(size + 1),
                )
        case _:
            assert_never(objective.metric)


def _assemble_scenario_objectives(
    problem: PortfolioProblem,
    layout: _Layout,
    asset_scale: np.ndarray,
    mean_map: np.ndarray,
    lower: np.ndarray,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> None:
    forecast, objective = problem.forecast, problem.objective
    weight_count = mean_map.size
    if isinstance(objective, FiniteScenarioKellyObjective):
        logs = layout.slices["log_growth"]
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        assembly.linear[logs] = -probabilities
        floor_ratio = objective.bankruptcy_floor / objective.initial_wealth
        for scenario in range(forecast.scenario_count):
            cols, vals = _scenario_return_entries(problem, asset_scale, scenario, dtype)
            assembly.add_cone(
                np.concatenate(
                    (
                        np.asarray((0,), dtype=np.int32),
                        np.full(cols.shape, 2, dtype=np.int32),
                    )
                ),
                np.concatenate(
                    (np.asarray((logs.start + scenario,), dtype=np.int32), cols)
                ),
                np.concatenate((np.asarray((-1.0,), dtype=dtype), -vals)),
                np.asarray((0.0, 1.0, 1.0), dtype=dtype),
                ExponentialCone(),
            )
            assembly.inequalities.add_row(cols, -vals, 1.0 - floor_ratio)
    elif isinstance(objective, CVaRObjective):
        eta = layout.slices["cvar_threshold"].start
        excess = layout.slices["cvar_excess"]
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        lower[excess] = 0.0
        assembly.linear[:weight_count] -= objective.return_weight * mean_map
        assembly.linear[eta] = objective.risk_weight
        assembly.linear[excess] = (
            objective.risk_weight * probabilities / (1.0 - objective.confidence)
        )
        for scenario in range(forecast.scenario_count):
            cols, vals = _scenario_return_entries(problem, asset_scale, scenario, dtype)
            assembly.inequalities.add_row(
                np.concatenate(
                    (cols, np.asarray((eta, excess.start + scenario), dtype=np.int32))
                ),
                np.concatenate((-vals, np.asarray((-1.0, -1.0), dtype=dtype))),
                0.0,
            )
    elif isinstance(objective, (EVaRObjective, KLDivergenceRobustObjective)):
        eta = layout.slices["entropy_location"].start
        tau = layout.slices["entropy_scale"].start
        perspective = layout.slices["entropy_perspective"]
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        radius = (
            objective.relative_entropy_radius
            if isinstance(objective, EVaRObjective)
            else objective.radius
        )
        lower[tau] = 0.0
        lower[perspective] = 0.0
        assembly.linear[:weight_count] -= objective.return_weight * mean_map
        assembly.linear[eta] = objective.risk_weight
        assembly.linear[tau] = objective.risk_weight * radius
        for scenario in range(forecast.scenario_count):
            cols, vals = _scenario_return_entries(problem, asset_scale, scenario, dtype)
            assembly.add_cone(
                np.concatenate(
                    (
                        np.zeros(cols.shape, dtype=np.int32),
                        np.asarray((0, 1, 2), dtype=np.int32),
                    )
                ),
                np.concatenate(
                    (
                        cols,
                        np.asarray(
                            (eta, tau, perspective.start + scenario), dtype=np.int32
                        ),
                    )
                ),
                np.concatenate((vals, np.asarray((1.0, -1.0, -1.0), dtype=dtype))),
                np.zeros((3,), dtype=dtype),
                ExponentialCone(),
            )
        p_cols = np.arange(perspective.start, perspective.stop, dtype=np.int32)
        assembly.inequalities.add_row(
            np.concatenate((p_cols, np.asarray((tau,), dtype=np.int32))),
            np.concatenate((probabilities, np.asarray((-1.0,), dtype=dtype))),
            0.0,
        )
    elif isinstance(objective, SpectralRiskObjective):
        thresholds = layout.slices["spectral_thresholds"]
        excess = layout.slices["spectral_excess"]
        lower[excess] = 0.0
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        assembly.linear[:weight_count] -= objective.return_weight * mean_map
        scenarios = forecast.scenario_count
        for atom, (confidence, mass) in enumerate(
            zip(
                np.asarray(objective.confidences),
                np.asarray(objective.weights),
                strict=True,
            )
        ):
            assembly.linear[thresholds.start + atom] = objective.risk_weight * float(mass)
            atom_excess = slice(
                excess.start + atom * scenarios, excess.start + (atom + 1) * scenarios
            )
            assembly.linear[atom_excess] = (
                objective.risk_weight
                * float(mass)
                * probabilities
                / (1.0 - float(confidence))
            )
            for scenario in range(scenarios):
                cols, vals = _scenario_return_entries(
                    problem, asset_scale, scenario, dtype
                )
                assembly.inequalities.add_row(
                    np.concatenate(
                        (
                            cols,
                            np.asarray(
                                (thresholds.start + atom, atom_excess.start + scenario),
                                dtype=np.int32,
                            ),
                        )
                    ),
                    np.concatenate((-vals, np.asarray((-1.0, -1.0), dtype=dtype))),
                    0.0,
                )
    elif isinstance(objective, DrawdownRiskObjective):
        _assemble_drawdown_rows(
            problem, objective, layout, asset_scale, mean_map, lower, assembly
        )


def _assemble_robust_soc_constraints(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    assets: int,
    copies: int,
    asset_scale: np.ndarray,
    dtype: np.dtype[Any],
    /,
) -> None:
    asset_range = np.arange(assets, dtype=np.int32)
    for copy in range(copies):
        start = copy * assets
        for robust in problem.constraints.robust:
            loading = np.asarray(robust.factor_loading, dtype=dtype)
            factors = loading.shape[1]
            nominal_vals = np.asarray(robust.nominal, dtype=dtype) * asset_scale
            factor_matrix = -robust.radius * loading.T * asset_scale[None, :]
            rows_list = [np.zeros((assets,), dtype=np.int32)]
            cols_list = [start + asset_range]
            vals_list = [nominal_vals]
            f_rows = np.repeat(np.arange(1, factors + 1, dtype=np.int32), assets)
            f_cols = start + np.tile(asset_range, factors)
            rows_list.append(f_rows)
            cols_list.append(f_cols)
            vals_list.append(factor_matrix.reshape(-1))
            rhs = np.zeros((factors + 1,), dtype=dtype)
            rhs[0] = robust.bound
            assembly.add_cone(
                np.concatenate(rows_list),
                np.concatenate(cols_list),
                np.concatenate(vals_list),
                rhs,
                SecondOrderCone(factors + 1),
            )


def _build_dense_relaxation(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    bounds: Bounds,
    /,
) -> tuple[LinearProgram | QuadraticProgram | ConicProgram, PortfolioProgramKind]:
    obj_scale = problem.scaling.objective_scale
    con_scale = problem.scaling.constraint_scale
    linear = assembly.linear * obj_scale
    eq_matrix, eq_rhs = assembly.equalities.to_dense(con_scale)
    le_matrix, le_rhs = assembly.inequalities.to_dense(con_scale)
    has_quadratic = assembly.has_quadratic
    if assembly.cone_blocks:
        matrices = [eq_matrix, le_matrix]
        right_sides = [eq_rhs, le_rhs]
        cones: list[AbstractConvexCone] = [
            ZeroCone(eq_matrix.shape[0]),
            NonnegativeCone(le_matrix.shape[0]),
        ]
        for local_rows, cols, vals, rhs, cone in assembly.cone_blocks:
            block = np.zeros((rhs.shape[0], assembly.variables), dtype=assembly.dtype)
            if local_rows.size:
                np.add.at(block, (local_rows, cols), vals)
            matrices.append(block)
            right_sides.append(rhs)
            cones.append(cone)
        quadratic_dense = (
            jnp.asarray(assembly.dense_quadratic(obj_scale)) if has_quadratic else None
        )
        return (
            ConicProgram(
                quadratic_dense,
                jnp.asarray(linear),
                jnp.asarray(np.concatenate(matrices, axis=0)),
                jnp.asarray(np.concatenate(right_sides, axis=0)),
                ProductCone(tuple(cones)),
                bounds=bounds,
                problem_id=problem.problem_id,
                convexity_evidence="construction",
            ),
            "conic",
        )
    if has_quadratic:
        return (
            QuadraticProgram(
                jnp.asarray(assembly.dense_quadratic(obj_scale)),
                jnp.asarray(linear),
                equality_matrix=jnp.asarray(eq_matrix),
                equality_rhs=jnp.asarray(eq_rhs),
                inequality_matrix=jnp.asarray(le_matrix),
                inequality_rhs=jnp.asarray(le_rhs),
                bounds=bounds,
                problem_id=problem.problem_id,
                convexity_evidence="construction",
            ),
            "qp",
        )
    return (
        LinearProgram(
            jnp.asarray(linear),
            equality_matrix=jnp.asarray(eq_matrix),
            equality_rhs=jnp.asarray(eq_rhs),
            inequality_matrix=jnp.asarray(le_matrix),
            inequality_rhs=jnp.asarray(le_rhs),
            bounds=bounds,
            problem_id=problem.problem_id,
        ),
        "lp",
    )


def _build_sparse_relaxation(
    problem: PortfolioProblem,
    assembly: _ProgramAssembly,
    bounds: Bounds,
    /,
) -> tuple[ConicProgram, PortfolioProgramKind]:
    obj_scale = problem.scaling.objective_scale
    con_scale = problem.scaling.constraint_scale
    linear = assembly.linear * obj_scale
    dtype = assembly.dtype
    variables = assembly.variables
    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []
    rhs_chunks: list[np.ndarray] = []
    cones: list[AbstractConvexCone] = []
    cursor = 0

    eq_rows, eq_cols, eq_vals, eq_rhs = assembly.equalities.triplets()
    if assembly.equalities.num_rows > 0:
        if eq_rows.size:
            row_chunks.append(eq_rows + cursor)
            col_chunks.append(eq_cols)
            val_chunks.append(eq_vals * con_scale if con_scale != 1.0 else eq_vals)
        rhs_chunks.append(eq_rhs * con_scale if con_scale != 1.0 else eq_rhs)
        cones.append(ZeroCone(assembly.equalities.num_rows))
        cursor += assembly.equalities.num_rows

    le_rows, le_cols, le_vals, le_rhs = assembly.inequalities.triplets()
    if assembly.inequalities.num_rows > 0:
        if le_rows.size:
            row_chunks.append(le_rows + cursor)
            col_chunks.append(le_cols)
            val_chunks.append(le_vals * con_scale if con_scale != 1.0 else le_vals)
        rhs_chunks.append(le_rhs * con_scale if con_scale != 1.0 else le_rhs)
        cones.append(NonnegativeCone(assembly.inequalities.num_rows))
        cursor += assembly.inequalities.num_rows

    for local_rows, cols, vals, rhs, cone in assembly.cone_blocks:
        if local_rows.size:
            row_chunks.append(local_rows + cursor)
            col_chunks.append(cols)
            val_chunks.append(vals)
        rhs_chunks.append(rhs)
        cones.append(cone)
        cursor += rhs.shape[0]

    all_rows = (
        np.concatenate(row_chunks) if row_chunks else np.empty((0,), dtype=np.int32)
    )
    all_cols = (
        np.concatenate(col_chunks) if col_chunks else np.empty((0,), dtype=np.int32)
    )
    all_vals = np.concatenate(val_chunks) if val_chunks else np.empty((0,), dtype=dtype)
    all_rhs = np.concatenate(rhs_chunks) if rhs_chunks else np.empty((0,), dtype=dtype)
    var_space = ArraySpace((variables,), dtype=dtype)
    con_space = ArraySpace((cursor,), dtype=dtype)
    constraint_relation = EdgeRelation(
        all_cols,
        all_rows,
        source_size=variables,
        target_size=cursor,
    )
    constraint_operator = SparseCoordinateOperator(
        constraint_relation,
        jnp.asarray(all_vals, dtype=dtype),
        source=var_space,
        target=con_space,
    )

    quadratic_operator: SparseCoordinateOperator | None = None
    if assembly.has_quadratic:
        q_rows, q_cols, q_vals = assembly.quadratic_triplets(obj_scale)
        quadratic_relation = EdgeRelation(
            q_cols,
            q_rows,
            source_size=variables,
            target_size=variables,
        )
        quadratic_operator = SparseCoordinateOperator(
            quadratic_relation,
            jnp.asarray(q_vals, dtype=dtype),
            source=var_space,
            target=var_space,
            properties=OperatorProperties(
                self_adjoint=True,
                positive_semidefinite=True,
                evidence={
                    "self_adjoint": "construction",
                    "positive_semidefinite": "construction",
                },
            ),
        )

    return (
        ConicProgram(
            quadratic_operator,
            jnp.asarray(linear),
            constraint_operator,
            jnp.asarray(all_rhs),
            ProductCone(tuple(cones)),
            bounds=bounds,
            problem_id=problem.problem_id,
            convexity_evidence="construction",
        ),
        "conic",
    )


def _linear_bound_roles(problem: PortfolioProblem, /) -> list[list[bool]] | None:
    constraints = problem.constraints
    if (
        constraints.linear_matrix is None
        or constraints.linear_lower is None
        or constraints.linear_upper is None
    ):
        return None
    lows = np.asarray(constraints.linear_lower)
    highs = np.asarray(constraints.linear_upper)
    return [
        [
            bool(np.isfinite(lo)),
            bool(np.isfinite(hi)),
            bool(np.isfinite(lo) and np.isfinite(hi) and lo == hi),
        ]
        for lo, hi in zip(lows, highs, strict=True)
    ]


def _structure_fingerprint(
    problem: PortfolioProblem,
    layout: _Layout,
    weight_shape: tuple[int, ...],
    kind: PortfolioProgramKind,
    lower: np.ndarray,
    upper: np.ndarray,
    integer_indices: list[int],
    binary_indices: list[int],
    lowering: PortfolioLowering,
    has_quadratic: bool,
    relaxation_structure_id: str,
    /,
) -> str:
    forecast, constraints, objective = (
        problem.forecast,
        problem.constraints,
        problem.objective,
    )
    tree = constraints.scenario_tree
    fixed_roles = np.isfinite(lower) & np.isfinite(upper) & (lower == upper)
    payload: dict[str, Any] = {
        "kind": "portfolio-program",
        "problem_id": problem.problem_id,
        "asset_ids": list(forecast.asset_ids),
        "physical_law": {
            "law_id": forecast.law.law_id,
            "provenance": forecast.law.provenance,
            "factor_layout_id": forecast.law.factor_layout_id,
            "filtration_id": forecast.law.filtration_id,
        },
        "objective": type(objective).__name__,
        "weight_shape": list(weight_shape),
        "layout": [list(record) for record in layout.records()],
        "canonical": kind,
        "relaxation_structure_id": relaxation_structure_id,
        "has_quadratic": has_quadratic,
        "lower_roles": np.isfinite(lower).tolist(),
        "upper_roles": np.isfinite(upper).tolist(),
        "fixed_roles": fixed_roles.tolist(),
        "linear_pattern": (np.asarray(constraints.linear_matrix) != 0.0).tolist()
        if constraints.linear_matrix is not None
        else None,
        "linear_bound_roles": _linear_bound_roles(problem),
        "robust_patterns": [
            (np.asarray(item.factor_loading) != 0.0).tolist()
            for item in constraints.robust
        ],
        "robust_ids": [item.constraint_id for item in constraints.robust],
        "tree_id": tree.tree_id if tree is not None else None,
        "tree_histories": np.asarray(tree.history_labels).tolist()
        if tree is not None
        else None,
        "integers": integer_indices,
        "binaries": binary_indices,
    }
    if lowering != "dense":
        payload["lowering"] = lowering
    if forecast.has_factor_covariance:
        payload["factor_count"] = forecast.factor_count
    if problem.impact_term is not None:
        payload["impact_exponent"] = problem.impact_term.exponent
        payload["impact_spread"] = problem.impact_term.spread_costs is not None
    if isinstance(objective, WassersteinDROObjective):
        payload["dro_metric"] = objective.metric
        payload["dro_order"] = objective.order
        payload["dro_cvar"] = objective.cvar_confidence is not None
    return canonical_fingerprint(payload)


def _build_portfolio_layout(
    problem: PortfolioProblem,
    selected_lowering: PortfolioLowering,
    assets: int,
    copies: int,
    weight_count: int,
    /,
) -> tuple[
    _Layout,
    slice | None,
    slice | None,
    slice | None,
    slice | None,
    slice | None,
    slice | None,
    slice | None,
]:
    constraints = problem.constraints
    impact_term = problem.impact_term
    layout = _Layout(weight_count)
    gross = (
        layout.add("gross", weight_count) if constraints.gross_limit is not None else None
    )
    needs_trade = (
        constraints.turnover_limit is not None
        or constraints.fixed_fees is not None
        or (impact_term is not None and impact_term.spread_costs is not None)
    )
    trade_abs = layout.add("trade_absolute", weight_count) if needs_trade else None
    lot_counts = (
        layout.add("lot_counts", weight_count)
        if constraints.lot_sizes is not None
        else None
    )
    active = (
        layout.add("active", weight_count)
        if constraints.maximum_cardinality is not None
        else None
    )
    fee_active = (
        layout.add("fee_active", weight_count)
        if constraints.fixed_fees is not None
        else None
    )
    impact_epigraph = (
        layout.add("impact_epigraph", weight_count) if impact_term is not None else None
    )
    linear_exposures = (
        layout.add("linear_exposures", copies * constraints.linear_matrix.shape[0])
        if selected_lowering == "sparse" and constraints.linear_matrix is not None
        else None
    )
    if _uses_sparse_factor_quadratic(problem, selected_lowering):
        layout.add("factor_exposures", copies * problem.forecast.factor_count)
        if isinstance(problem.objective, BlackLittermanObjective):
            views = problem.objective.view_returns.shape[0]
            layout.add("bl_views", copies * views)
            layout.add("bl_residual", copies * assets)
            layout.add("bl_residual_factors", copies * problem.forecast.factor_count)
    _objective_auxiliaries(problem, layout)
    return (
        layout,
        gross,
        trade_abs,
        lot_counts,
        active,
        fee_active,
        impact_epigraph,
        linear_exposures,
    )


def _initialize_weight_bounds(
    problem: PortfolioProblem,
    layout: _Layout,
    assets: int,
    copies: int,
    dtype: np.dtype[Any],
    /,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    constraints = problem.constraints
    variables = layout.cursor
    asset_scale = np.asarray(problem.scaling.weight_scale, dtype=dtype)
    flat_scale = np.tile(asset_scale, copies)
    lower_asset = (
        np.full((assets,), -np.inf, dtype=dtype)
        if constraints.lower_weights is None
        else np.asarray(constraints.lower_weights, dtype=dtype)
    )
    upper_asset = (
        np.full((assets,), np.inf, dtype=dtype)
        if constraints.upper_weights is None
        else np.asarray(constraints.upper_weights, dtype=dtype)
    )
    lower_physical = np.tile(lower_asset, copies)
    upper_physical = np.tile(upper_asset, copies)
    lower = np.full((variables,), -np.inf, dtype=dtype)
    upper = np.full((variables,), np.inf, dtype=dtype)
    lower[layout.slices["weights"]] = lower_physical / flat_scale
    upper[layout.slices["weights"]] = upper_physical / flat_scale
    reference_asset = (
        np.zeros((assets,), dtype=dtype)
        if problem.current_weights is None
        else np.asarray(problem.current_weights, dtype=dtype)
    )
    reference = np.tile(reference_asset, copies)
    return (
        lower,
        upper,
        lower_physical,
        upper_physical,
        asset_scale,
        flat_scale,
        reference,
    )


def _assemble_portfolio_objective(
    problem: PortfolioProblem,
    layout: _Layout,
    assets: int,
    copies: int,
    weight_count: int,
    asset_scale: np.ndarray,
    flat_scale: np.ndarray,
    lower: np.ndarray,
    selected_lowering: PortfolioLowering,
    assembly: _ProgramAssembly,
    dtype: np.dtype[Any],
    /,
) -> float:
    forecast, objective = problem.forecast, problem.objective
    tree = problem.constraints.scenario_tree
    if tree is None:
        covariance_blocks: tuple[tuple[int, float], ...] = ((0, 1.0),)
    else:
        probabilities = np.asarray(forecast.scenario_probabilities, dtype=dtype)
        covariance_blocks = tuple(
            (scenario * tree.stage_count + stage, float(probabilities[scenario]))
            for scenario in range(tree.scenario_count)
            for stage in range(tree.stage_count)
        )
    mean_map = _mean_return_map(problem, asset_scale, copies, dtype)
    if isinstance(
        objective,
        (MeanVarianceObjective, TrackingErrorObjective, BlackLittermanObjective),
    ):
        return _assemble_quadratic_objective(
            problem,
            objective,
            layout,
            assets,
            asset_scale,
            covariance_blocks,
            selected_lowering,
            assembly,
            dtype,
        )
    if isinstance(objective, WassersteinDROObjective):
        _assemble_wasserstein_dro(
            problem,
            objective,
            layout,
            assets,
            weight_count,
            asset_scale,
            flat_scale,
            mean_map,
            lower,
            assembly,
            dtype,
        )
        return 0.0
    _assemble_scenario_objectives(
        problem, layout, asset_scale, mean_map, lower, assembly, dtype
    )
    return 0.0


def _finalize_compiled_program(
    problem: PortfolioProblem,
    layout: _Layout,
    assembly: _ProgramAssembly,
    lower: np.ndarray,
    upper: np.ndarray,
    weight_shape: tuple[int, ...],
    integer_indices: list[int],
    binary_indices: list[int],
    selected_lowering: PortfolioLowering,
    flat_scale: np.ndarray,
    reference: np.ndarray,
    objective_offset: float,
    /,
) -> PortfolioCompiled:
    bounds = Bounds(jnp.asarray(lower), jnp.asarray(upper))
    match selected_lowering:
        case "dense":
            relaxation, base_kind = _build_dense_relaxation(problem, assembly, bounds)
        case "sparse":
            relaxation, base_kind = _build_sparse_relaxation(problem, assembly, bounds)
        case _:
            assert_never(selected_lowering)

    if integer_indices or binary_indices:
        program: CanonicalPortfolioProgram = MixedIntegerProgram(
            relaxation,
            integer_indices=tuple(integer_indices),
            binary_indices=tuple(binary_indices),
            program_id=problem.problem_id,
        )
        kind: PortfolioProgramKind = "mip"
    else:
        program = relaxation
        kind = base_kind

    structure = _structure_fingerprint(
        problem,
        layout,
        weight_shape,
        kind,
        lower,
        upper,
        integer_indices,
        binary_indices,
        selected_lowering,
        assembly.has_quadratic,
        relaxation.structure_id,
    )
    plan = PortfolioPlan(
        variable_slices=layout.records(),
        weight_shape=weight_shape,
        canonical_kind=kind,
        objective_kind=type(problem.objective).__name__,
        integer_indices=tuple(integer_indices),
        binary_indices=tuple(binary_indices),
        structure_id=structure,
        lowering=selected_lowering,
    )
    return PortfolioCompiled(
        program,
        plan,
        jnp.asarray(flat_scale),
        jnp.asarray(reference),
        problem_id=problem.problem_id,
        forecast_law_id=problem.forecast.law_id,
        objective_scale=problem.scaling.objective_scale,
        constraint_scale=problem.scaling.constraint_scale,
        objective_offset=jnp.asarray(objective_offset, dtype=flat_scale.dtype),
    )


def compile_portfolio_problem(
    problem: PortfolioProblem,
    /,
    *,
    lowering: PortfolioLowering = "dense",
) -> PortfolioCompiled:
    """Compile one portfolio definition to a deterministic native LP/QP/conic/MIP."""

    if not isinstance(problem, PortfolioProblem):
        raise TypeError("problem must be a PortfolioProblem.")
    selected_lowering = parse(lowering, PortfolioLowering, "lowering")
    assets = problem.forecast.asset_count
    weight_shape, copies, weight_count = _weight_topology(problem)
    (
        layout,
        gross,
        trade_abs,
        lot_counts,
        active,
        fee_active,
        impact_epigraph,
        linear_exposures,
    ) = _build_portfolio_layout(problem, selected_lowering, assets, copies, weight_count)

    dtype = np.asarray(problem.forecast.expected_returns).dtype
    assembly = _ProgramAssembly(layout.cursor, dtype)
    (
        lower,
        upper,
        lower_physical,
        upper_physical,
        asset_scale,
        flat_scale,
        reference,
    ) = _initialize_weight_bounds(problem, layout, assets, copies, dtype)

    _assemble_base_constraints(
        problem,
        assembly,
        linear_exposures,
        lower,
        upper,
        assets,
        copies,
        asset_scale,
        dtype,
    )
    _assemble_exposure_and_trade_constraints(
        problem,
        assembly,
        gross,
        trade_abs,
        assets,
        copies,
        weight_count,
        flat_scale,
        reference,
        lower,
        dtype,
    )
    integer_indices, binary_indices = _assemble_discrete_constraints(
        problem,
        assembly,
        lot_counts,
        active,
        fee_active,
        trade_abs,
        lower,
        upper,
        lower_physical,
        upper_physical,
        reference,
        flat_scale,
    )
    if problem.impact_term is not None and impact_epigraph is not None:
        _assemble_power_impact(
            problem,
            problem.impact_term,
            assembly,
            impact_epigraph,
            trade_abs,
            assets,
            copies,
            weight_count,
            flat_scale,
            reference,
            lower,
            dtype,
        )
    objective_offset = _assemble_portfolio_objective(
        problem,
        layout,
        assets,
        copies,
        weight_count,
        asset_scale,
        flat_scale,
        lower,
        selected_lowering,
        assembly,
        dtype,
    )
    _assemble_robust_soc_constraints(
        problem, assembly, assets, copies, asset_scale, dtype
    )
    return _finalize_compiled_program(
        problem,
        layout,
        assembly,
        lower,
        upper,
        weight_shape,
        integer_indices,
        binary_indices,
        selected_lowering,
        flat_scale,
        reference,
        objective_offset,
    )


def refresh_portfolio_compilation(
    compiled: PortfolioCompiled,
    problem: PortfolioProblem,
    /,
) -> PortfolioCompiled:
    """Refresh numerical data while refusing every structural portfolio change."""

    if not isinstance(compiled, PortfolioCompiled) or not isinstance(
        problem, PortfolioProblem
    ):
        raise TypeError("compiled and problem have incorrect types.")
    candidate = compile_portfolio_problem(problem, lowering=compiled.plan.lowering)
    if candidate.plan.structure_id != compiled.plan.structure_id:
        raise ValueError("Numeric refresh cannot change portfolio structure.")
    return PortfolioCompiled(
        candidate.program,
        compiled.plan,
        candidate.weight_scale,
        candidate.reference_weights,
        problem_id=problem.problem_id,
        forecast_law_id=problem.forecast.law_id,
        numeric_version=int(np.asarray(compiled.numeric_version)) + 1,
        objective_scale=candidate.objective_scale,
        constraint_scale=candidate.constraint_scale,
        objective_offset=candidate.objective_offset,
    )


def _relaxation(
    program: CanonicalPortfolioProgram, /
) -> LinearProgram | QuadraticProgram | ConicProgram:
    return program.relaxation if isinstance(program, MixedIntegerProgram) else program


def _cone_violation_norm(
    cone: AbstractConvexCone,
    slack: Array,
    /,
    *,
    linear_scale: float = 1.0,
) -> float:
    if slack.size == 0:
        return 0.0
    projected = cone.project(slack)
    diff = np.abs(np.asarray(slack - projected))
    if linear_scale != 1.0:
        if isinstance(cone, ProductCone):
            for block, block_slice in zip(cone.cones, cone.slices, strict=True):
                if isinstance(block, (ZeroCone, NonnegativeCone)):
                    diff[block_slice] = diff[block_slice] / linear_scale
        elif isinstance(cone, (ZeroCone, NonnegativeCone)):
            diff = diff / linear_scale
    return float(np.max(diff))


def _primal_feasibility(compiled: PortfolioCompiled, primal: np.ndarray, /) -> float:
    program = _relaxation(compiled.program)
    con_scale = compiled.constraint_scale
    violations: list[float] = []
    lower, upper = np.asarray(program.lower_bounds), np.asarray(program.upper_bounds)
    violations.append(float(np.max(np.maximum(lower - primal, 0.0))))
    violations.append(float(np.max(np.maximum(primal - upper, 0.0))))
    if isinstance(program, (LinearProgram, QuadraticProgram)):
        if program.equality_matrix.shape[0]:
            violations.append(
                float(
                    np.max(
                        np.abs(
                            np.asarray(program.equality_matrix) @ primal
                            - np.asarray(program.equality_rhs)
                        )
                    )
                )
                / con_scale
            )
        if program.inequality_matrix.shape[0]:
            violations.append(
                float(
                    np.max(
                        np.maximum(
                            np.asarray(program.inequality_matrix) @ primal
                            - np.asarray(program.inequality_rhs),
                            0.0,
                        )
                    )
                )
                / con_scale
            )
    elif program.num_constraints > 0:
        primal_array = jnp.asarray(primal, dtype=program.linear.dtype)
        action = (
            jnp.asarray(program.constraint_matrix.mv(primal_array))
            if isinstance(program.constraint_matrix, AbstractSparseLinearOperator)
            else jnp.asarray(program.constraint_matrix) @ primal_array
        )
        slack = jnp.asarray(program.constraint_rhs) - action
        violations.append(
            _cone_violation_norm(program.cone, slack, linear_scale=con_scale)
        )
    if compiled.plan.integer_indices:
        values = primal[np.asarray(compiled.plan.integer_indices)]
        violations.append(float(np.max(np.abs(values - np.rint(values)))))
    if compiled.plan.binary_indices:
        values = primal[np.asarray(compiled.plan.binary_indices)]
        violations.append(float(np.max(np.minimum(np.abs(values), np.abs(values - 1.0)))))
    return max(violations, default=0.0)


def _decode_portfolio_decision_with_residual(
    compiled: PortfolioCompiled,
    primal: ArrayLike,
    /,
    *,
    structure_id: str,
    feasibility_tolerance: float = 1e-6,
) -> tuple[PortfolioDecision, float]:
    if not isinstance(compiled, PortfolioCompiled):
        raise TypeError("compiled must be a PortfolioCompiled.")
    if str(structure_id) != compiled.plan.structure_id:
        raise ValueError("The primal decode structure does not match the portfolio plan.")
    value = jnp.asarray(primal)
    if value.shape != (compiled.plan.variable_count,) or not bool(
        np.all(np.isfinite(np.asarray(value)))
    ):
        raise ValueError(
            "primal must be one finite vector matching the compiled variable count."
        )
    tolerance = float(feasibility_tolerance)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("feasibility_tolerance must be finite and positive.")
    residual = _primal_feasibility(compiled, np.asarray(value))
    if residual > tolerance:
        raise ValueError(
            f"Decoded primal violates the portfolio program by {residual:g}."
        )
    weights_flat = value[compiled.plan.slice("weights")] * compiled.weight_scale
    weights = jnp.reshape(weights_flat, compiled.plan.weight_shape)
    if len(compiled.plan.weight_shape) == 1:
        trades = jnp.reshape(
            weights_flat - compiled.reference_weights,
            compiled.plan.weight_shape,
        )
    else:
        reference = jnp.reshape(
            compiled.reference_weights,
            compiled.plan.weight_shape,
        )
        trades = jnp.concatenate(
            (
                weights[:, :1, :] - reference[:, :1, :],
                weights[:, 1:, :] - weights[:, :-1, :],
            ),
            axis=1,
        )
    empty = jnp.empty((0,), dtype=value.dtype)
    lots = (
        value[compiled.plan.slice("lot_counts")]
        if any(name == "lot_counts" for name, _, _ in compiled.plan.variable_slices)
        else empty
    )
    active = (
        value[compiled.plan.slice("active")]
        if any(name == "active" for name, _, _ in compiled.plan.variable_slices)
        else empty
    )
    fees = (
        value[compiled.plan.slice("fee_active")]
        if any(name == "fee_active" for name, _, _ in compiled.plan.variable_slices)
        else empty
    )
    relaxation = _relaxation(compiled.program)
    linear = jnp.asarray(relaxation.linear)
    if isinstance(relaxation, LinearProgram) or (
        isinstance(relaxation, ConicProgram) and relaxation.quadratic is None
    ):
        raw_objective = linear @ value
    elif isinstance(relaxation.quadratic, AbstractSparseLinearOperator):
        cast_value = value.astype(linear.dtype)
        quad_action = jnp.asarray(relaxation.quadratic.mv(cast_value))
        raw_objective = 0.5 * jnp.vdot(cast_value, quad_action) + linear @ value
    else:
        raw_objective = (
            0.5 * value @ jnp.asarray(relaxation.quadratic) @ value + linear @ value
        )
    objective = raw_objective / jnp.asarray(
        compiled.objective_scale, dtype=raw_objective.dtype
    ) + compiled.objective_offset.astype(raw_objective.dtype)
    return (
        PortfolioDecision(
            weights=weights,
            trades=trades,
            lot_counts=jnp.rint(lots).astype(jnp.int32),
            active=jnp.rint(active).astype(jnp.int32),
            fees_activated=jnp.rint(fees).astype(jnp.int32),
            canonical_primal=value,
            objective=objective,
            structure_id=compiled.plan.structure_id,
        ),
        residual,
    )


def decode_portfolio_decision(
    compiled: PortfolioCompiled,
    primal: ArrayLike,
    /,
    *,
    structure_id: str,
    feasibility_tolerance: float = 1e-6,
) -> PortfolioDecision:
    """Decode only a finite, structurally matched, independently feasible primal."""

    decision, _ = _decode_portfolio_decision_with_residual(
        compiled,
        primal,
        structure_id=structure_id,
        feasibility_tolerance=feasibility_tolerance,
    )
    return decision


def portfolio_result_from_native(
    compiled: PortfolioCompiled,
    result: ConvexProgramResult | MixedIntegerResult,
    /,
    *,
    feasibility_tolerance: float = 1e-6,
) -> PortfolioResult:
    """Pair a decoded decision with separate native and independent certificate evidence."""

    if isinstance(result, ConvexProgramResult):
        primal = result.primal
        status = result.status
        dual = result.dual_residual_norm
        gap = result.complementarity_gap
        backend = result.backend
        native_success = result.successful
    elif isinstance(result, MixedIntegerResult):
        primal = result.primal
        status = result.status
        dual = (
            jnp.asarray(jnp.inf)
            if result.incumbent_relaxation is None
            else result.incumbent_relaxation.dual_residual_norm
        )
        gap = result.absolute_gap
        backend = result.provenance.backend
        native_success = result.successful
    else:
        raise TypeError("result must be a native convex or mixed-integer result.")
    decision, residual_value = _decode_portfolio_decision_with_residual(
        compiled,
        primal,
        structure_id=compiled.plan.structure_id,
        feasibility_tolerance=feasibility_tolerance,
    )
    residual = jnp.asarray(residual_value)
    certified = jnp.asarray(native_success) & (residual <= feasibility_tolerance)
    certificate = PortfolioOptimizerCertificate(
        primal_residual=residual,
        dual_residual=jnp.asarray(dual),
        complementarity_gap=jnp.asarray(gap),
        certified=certified,
        status=jnp.asarray(status, dtype=jnp.int32),
        backend=backend,
        structure_id=compiled.plan.structure_id,
    )
    return PortfolioResult(
        decision=decision,
        certificate=certificate,
        numeric_version=compiled.numeric_version,
        problem_id=compiled.problem_id,
        forecast_law_id=compiled.forecast_law_id,
    )


@checked
def solve_portfolio_problem(
    compiled: PortfolioCompiled,
    /,
    *,
    policy: PortfolioSolvePolicy | None = None,
    feasibility_tolerance: float = 1e-6,
    warm_start: ConvexWarmStart | None = None,
    candidates: tuple[MixedIntegerCandidate, ...] = (),
) -> PortfolioResult:
    """Solve one compiled portfolio program through its canonical native solver."""

    program = compiled.program
    if isinstance(program, MixedIntegerProgram):
        if warm_start is not None:
            raise ValueError(
                "warm_start is only supported for continuous portfolio programs."
            )
        if policy is None:
            mip_policy: MixedIntegerSolvePolicy | None = (
                MixedIntegerSolvePolicy(
                    NativeMixedIntegerBranchAndBound(
                        ConvexSolvePolicy(
                            NativeHomogeneousConic(),
                            failure=FailurePolicy("status"),
                        )
                    )
                )
                if isinstance(program.relaxation, ConicProgram)
                else None
            )
        elif isinstance(policy, MixedIntegerSolvePolicy):
            mip_policy = policy
        else:
            raise TypeError(
                "MixedIntegerProgram requires a MixedIntegerSolvePolicy or None."
            )
        native: ConvexProgramResult | MixedIntegerResult = solve_mixed_integer_program(
            program, mip_policy, candidates=candidates
        )
    else:
        if candidates:
            raise ValueError(
                "candidates are only supported for mixed-integer portfolio programs."
            )
        if isinstance(policy, MixedIntegerSolvePolicy):
            raise TypeError(
                f"{type(program).__name__} requires a ConvexSolvePolicy or None."
            )
        if isinstance(program, LinearProgram):
            native = (
                solve_convex_program(program, policy=policy, warm_start=warm_start).result
                if warm_start is not None
                else solve_linear_program(program, policy=policy)
            )
        elif isinstance(program, QuadraticProgram):
            if policy is None or isinstance(
                policy.method, (DensePrimalDualQP, MPAXraPDHG, MPAXr2HPDHG)
            ):
                native = solve_quadratic_program(
                    program, policy=policy, warm_start=warm_start
                )
            else:
                native = solve_convex_program(
                    program, policy=policy, warm_start=warm_start
                ).result
        else:
            conic_policy = (
                ConvexSolvePolicy(NativeHomogeneousConic()) if policy is None else policy
            )
            native = (
                solve_convex_program(
                    program, policy=conic_policy, warm_start=warm_start
                ).result
                if warm_start is not None
                else solve_conic_program(program, policy=conic_policy)
            )
    return portfolio_result_from_native(
        compiled,
        native,
        feasibility_tolerance=feasibility_tolerance,
    )


__all__ = [
    "CanonicalPortfolioProgram",
    "PortfolioCompiled",
    "PortfolioDecision",
    "PortfolioLowering",
    "PortfolioOptimizerCertificate",
    "PortfolioPlan",
    "PortfolioProgramKind",
    "PortfolioResult",
    "PortfolioSolvePolicy",
    "compile_portfolio_problem",
    "decode_portfolio_decision",
    "portfolio_result_from_native",
    "refresh_portfolio_compilation",
    "solve_portfolio_problem",
]
