#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Binary LLR parity-check factor graphs, QC-LDPC lifting, and differentiable BP."""

from __future__ import annotations

from collections.abc import Sequence
from enum import IntEnum
from math import isfinite
from numbers import Integral
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike, DTypeLike

from .._compute._coloring import (
    color_hypergraph_natural,
    coloring_compute_available,
)
from .._fingerprint import canonical_fingerprint
from .._numerics._checkpointed_scan import checkpointed_scan, CheckpointedScanMode
from .._strict import StrictModule
from .._trainable import NonTrainableState, ParameterOwner
from ..graph import segment_sum
from ..linalg import GMRES, LinearSolvePolicy, TolerancePolicy
from ..nonlinear import (
    FixedPointProblem,
    implicit_root_result,
    ImplicitRootDerivativePolicy,
    NewtonKrylov,
    NonlinearResult,
    NonlinearTermination,
)
from ..sparse import RowRelation
from ..typing import Bool, checked, Dim, Float, Int32, parse, Size
from ._model import (
    DiscreteFactorGraph,
    DiscreteVariableGroup,
    EvenParityFactorGroup,
    VariableSelection,
)


class ParityCheckDim(Dim):
    """Number of GF(2) parity-check equations."""


class ParityVariableDim(Dim):
    """Number of binary codeword variable nodes."""


class ParityEdgeDim(Dim):
    """Number of edges in the parity-check Tanner graph."""


class BaseRowDim(Dim):
    """Number of rows in a quasi-cyclic base protograph matrix."""


class BaseColumnDim(Dim):
    """Number of columns in a quasi-cyclic base protograph matrix."""


class LLRIterationDim(Dim):
    """Unrolled belief-propagation iteration axis."""


type LLRCheckUpdateRule = Literal[
    "boxplus-tanh",
    "boxplus-phi",
    "min-sum",
    "normalized-min-sum",
    "offset-min-sum",
]
type LLRScheduleKind = Literal["flooding", "layered"]


class LLRBeliefPropagationStatus(IntEnum):
    """Portable terminal status for binary LLR parity belief propagation."""

    SYNDROME_SATISFIED = 0
    MAXIMUM_ITERATIONS_REACHED = 1
    NONFINITE_INPUT = 2
    NONFINITE_MESSAGE = 3


def _validate_nonneg_int(name: str, value: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be non-negative.")
    return int(value)


def _validate_positive_int(name: str, value: int, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


def _validate_column_tuple(
    name: str, values: Sequence[int], limit: int, /
) -> tuple[int, ...]:
    items: list[int] = []
    seen: set[int] = set()
    for raw in values:
        col = _validate_nonneg_int(name, raw)
        if col >= limit:
            raise ValueError(f"{name} index {col} is out of bounds for width {limit}.")
        if col in seen:
            raise ValueError(f"{name} indices must be unique.")
        seen.add(col)
        items.append(col)
    return tuple(sorted(items))


@final
class QuasiCyclicLiftingSpec(StrictModule, NonTrainableState):
    """Quasi-cyclic protograph specification for lifted binary parity-check codes."""

    __strict_contract__ = True

    base_matrix: Int32[BaseRowDim, BaseColumnDim]
    lifting_factor: int = eqx.field(static=True)
    punctured_columns: tuple[int, ...] = eqx.field(static=True)
    shortened_columns: tuple[int, ...] = eqx.field(static=True)
    spec_id: str = eqx.field(static=True)

    def __init__(
        self,
        base_matrix: ArrayLike,
        lifting_factor: int,
        /,
        *,
        punctured_columns: Sequence[int] = (),
        shortened_columns: Sequence[int] = (),
    ) -> None:
        raw = np.asarray(base_matrix)
        if raw.ndim != 2 or not np.issubdtype(raw.dtype, np.integer):
            raise ValueError("base_matrix must be a 2D integer array.")
        if raw.shape[0] < 1 or raw.shape[1] < 1:
            raise ValueError("base_matrix must be non-empty.")
        if np.any(raw < -1):
            raise ValueError("base_matrix entries must be >= -1 (-1 denotes zero block).")
        z_c = _validate_positive_int("lifting_factor", lifting_factor)
        punctured = _validate_column_tuple(
            "punctured_columns", punctured_columns, raw.shape[1]
        )
        shortened = _validate_column_tuple(
            "shortened_columns", shortened_columns, raw.shape[1]
        )
        if set(punctured) & set(shortened):
            raise ValueError("punctured_columns and shortened_columns must be disjoint.")
        normalized = np.where(raw >= 0, raw % z_c, -1).astype(np.int32)
        self.base_matrix = jnp.asarray(normalized, dtype=jnp.int32)
        self.lifting_factor = z_c
        self.punctured_columns = punctured
        self.shortened_columns = shortened
        self.spec_id = canonical_fingerprint(
            {
                "kind": "quasi-cyclic-lifting-spec",
                "base_matrix": normalized.tolist(),
                "lifting_factor": z_c,
                "punctured_columns": list(punctured),
                "shortened_columns": list(shortened),
            }
        )


def _build_incidence_relations(
    check_lists: Sequence[Sequence[int]],
    num_variables: int,
) -> tuple[
    RowRelation,
    RowRelation,
    RowRelation,
    RowRelation,
    Array,
    Array,
    Array,
]:
    num_checks = len(check_lists)
    edge_checks_list: list[int] = []
    edge_vars_list: list[int] = []
    edge_slots_list: list[int] = []
    var_to_edges: list[list[int]] = [[] for _ in range(num_variables)]
    var_to_checks: list[list[int]] = [[] for _ in range(num_variables)]
    check_to_edges_list: list[list[int]] = [[] for _ in range(num_checks)]

    edge_idx = 0
    for check_idx, vars_in_check in enumerate(check_lists):
        for slot_idx, var_idx in enumerate(vars_in_check):
            edge_checks_list.append(check_idx)
            edge_vars_list.append(var_idx)
            edge_slots_list.append(slot_idx)
            check_to_edges_list[check_idx].append(edge_idx)
            var_to_edges[var_idx].append(edge_idx)
            var_to_checks[var_idx].append(check_idx)
            edge_idx += 1

    num_edges = edge_idx
    if num_edges == 0:
        raise ValueError("Parity-check graph must contain at least one edge.")

    max_dc = max(len(row) for row in check_lists)
    max_dv = max(max((len(col) for col in var_to_edges), default=0), 1)

    c2e_idx = np.zeros((num_checks, max_dc), dtype=np.int32)
    c2e_valid = np.zeros((num_checks, max_dc), dtype=np.bool_)
    c2v_idx = np.zeros((num_checks, max_dc), dtype=np.int32)
    for check_idx, (e_row, v_row) in enumerate(
        zip(check_to_edges_list, check_lists, strict=True)
    ):
        for slot_idx, (e_id, v_id) in enumerate(zip(e_row, v_row, strict=True)):
            c2e_idx[check_idx, slot_idx] = e_id
            c2v_idx[check_idx, slot_idx] = v_id
            c2e_valid[check_idx, slot_idx] = True

    v2e_idx = np.zeros((num_variables, max_dv), dtype=np.int32)
    v2e_valid = np.zeros((num_variables, max_dv), dtype=np.bool_)
    v2c_idx = np.zeros((num_variables, max_dv), dtype=np.int32)
    for var_idx, (e_col, c_col) in enumerate(
        zip(var_to_edges, var_to_checks, strict=True)
    ):
        for slot_idx, (e_id, c_id) in enumerate(zip(e_col, c_col, strict=True)):
            v2e_idx[var_idx, slot_idx] = e_id
            v2c_idx[var_idx, slot_idx] = c_id
            v2e_valid[var_idx, slot_idx] = True

    return (
        RowRelation(c2e_idx, source_size=num_edges, valid=c2e_valid),
        RowRelation(v2e_idx, source_size=num_edges, valid=v2e_valid),
        RowRelation(c2v_idx, source_size=num_variables, valid=c2e_valid),
        RowRelation(v2c_idx, source_size=num_checks, valid=v2e_valid),
        jnp.asarray(edge_checks_list, dtype=jnp.int32),
        jnp.asarray(edge_vars_list, dtype=jnp.int32),
        jnp.asarray(edge_slots_list, dtype=jnp.int32),
    )


def _greedy_disjoint_check_layers(
    check_lists: Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], ...]:
    num_checks = len(check_lists)
    if num_checks == 0:
        return ()
    if coloring_compute_available():
        offsets = np.empty((num_checks + 1,), dtype=np.int64)
        offsets[0] = 0
        flat_vars: list[int] = []
        max_var = -1
        for idx, vars_in_check in enumerate(check_lists):
            for var in vars_in_check:
                flat_vars.append(var)
                if var > max_var:
                    max_var = var
            offsets[idx + 1] = len(flat_vars)
        resources = np.asarray(flat_vars, dtype=np.int32)
        num_resources = max_var + 1 if max_var >= 0 else 0
        colors, num_colors = color_hypergraph_natural(
            num_checks,
            num_resources,
            offsets,
            resources,
            max_colors=-1,
        )
        layers_native: list[list[int]] = [[] for _ in range(num_colors)]
        for check_idx, color in enumerate(colors.tolist()):
            layers_native[color].append(check_idx)
        return tuple(tuple(layer) for layer in layers_native)

    layers: list[list[int]] = []
    layer_vars: list[set[int]] = []
    for check_idx, vars_in_check in enumerate(check_lists):
        vset = set(vars_in_check)
        placed = False
        for layer, used in zip(layers, layer_vars, strict=True):
            if not (used & vset):
                layer.append(check_idx)
                used.update(vset)
                placed = True
                break
        if not placed:
            layers.append([check_idx])
            layer_vars.append(set(vset))
    return tuple(tuple(layer) for layer in layers)


def _validate_layer_partition(
    layer_groups: Sequence[Sequence[int]],
    num_checks: int,
) -> tuple[tuple[int, ...], ...]:
    layers: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for raw_layer in layer_groups:
        layer = tuple(_validate_nonneg_int("layer check index", idx) for idx in raw_layer)
        if not layer:
            raise ValueError("Each check layer must contain at least one check index.")
        for idx in layer:
            if idx >= num_checks:
                raise ValueError(
                    f"Layer check index {idx} exceeds num_checks={num_checks}."
                )
            if idx in seen:
                raise ValueError(f"Check index {idx} appears in multiple layers.")
            seen.add(idx)
        layers.append(layer)
    if len(seen) != num_checks:
        raise ValueError("layer_groups must partition all check indices 0..num_checks-1.")
    return tuple(layers)


@final
class ParityCheckGraph(StrictModule, NonTrainableState):
    """Sparse binary Tanner graph represented with native RowRelation incidence."""

    __strict_contract__ = True

    check_to_edge: RowRelation
    variable_to_edge: RowRelation
    check_to_variable: RowRelation
    variable_to_check: RowRelation
    edge_checks: Int32[ParityEdgeDim]
    edge_variables: Int32[ParityEdgeDim]
    edge_check_slots: Int32[ParityEdgeDim]
    punctured_mask: Bool[ParityVariableDim]
    shortened_mask: Bool[ParityVariableDim]
    num_checks: Size[ParityCheckDim] = eqx.field(static=True)
    num_variables: Size[ParityVariableDim] = eqx.field(static=True)
    num_edges: Size[ParityEdgeDim] = eqx.field(static=True)
    layer_check_indices: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    graph_id: str = eqx.field(static=True)

    def __init__(
        self,
        check_lists: Sequence[Sequence[int]],
        num_variables: int,
        /,
        *,
        punctured_indices: Sequence[int] = (),
        shortened_indices: Sequence[int] = (),
        layer_groups: Sequence[Sequence[int]] | None = None,
    ) -> None:
        n_vars = _validate_positive_int("num_variables", num_variables)
        n_checks = len(check_lists)
        if n_checks < 1:
            raise ValueError("ParityCheckGraph requires at least one parity check.")
        canonical_checks: list[tuple[int, ...]] = []
        for check_idx, row in enumerate(check_lists):
            cols = tuple(sorted(_validate_nonneg_int("variable index", v) for v in row))
            if not cols:
                raise ValueError(
                    f"Check row {check_idx} must connect to at least one variable."
                )
            if cols[-1] >= n_vars:
                raise ValueError(
                    f"Variable index {cols[-1]} is out of bounds for N={n_vars}."
                )
            if len(set(cols)) != len(cols):
                raise ValueError(
                    f"Check row {check_idx} contains duplicate variable indices."
                )
            canonical_checks.append(cols)

        punctured = _validate_column_tuple("punctured_indices", punctured_indices, n_vars)
        shortened = _validate_column_tuple("shortened_indices", shortened_indices, n_vars)
        if set(punctured) & set(shortened):
            raise ValueError("punctured_indices and shortened_indices must be disjoint.")

        (
            c2e,
            v2e,
            c2v,
            v2c,
            edge_checks,
            edge_variables,
            edge_check_slots,
        ) = _build_incidence_relations(canonical_checks, n_vars)

        layers = (
            _greedy_disjoint_check_layers(canonical_checks)
            if layer_groups is None
            else _validate_layer_partition(layer_groups, n_checks)
        )

        p_mask = np.zeros((n_vars,), dtype=np.bool_)
        if punctured:
            p_mask[list(punctured)] = True
        s_mask = np.zeros((n_vars,), dtype=np.bool_)
        if shortened:
            s_mask[list(shortened)] = True

        self.check_to_edge = c2e
        self.variable_to_edge = v2e
        self.check_to_variable = c2v
        self.variable_to_check = v2c
        self.edge_checks = edge_checks
        self.edge_variables = edge_variables
        self.edge_check_slots = edge_check_slots
        self.punctured_mask = jnp.asarray(p_mask, dtype=jnp.bool_)
        self.shortened_mask = jnp.asarray(s_mask, dtype=jnp.bool_)
        self.num_checks = n_checks
        self.num_variables = n_vars
        self.num_edges = edge_checks.shape[0]
        self.layer_check_indices = layers
        self.graph_id = canonical_fingerprint(
            {
                "kind": "parity-check-graph",
                "num_checks": n_checks,
                "num_variables": n_vars,
                "checks": [list(row) for row in canonical_checks],
                "punctured": list(punctured),
                "shortened": list(shortened),
                "layers": [list(layer) for layer in layers],
            }
        )

    def to_discrete_factor_graph(self) -> DiscreteFactorGraph:
        """Convert this binary Tanner graph into a DiscreteFactorGraph of EvenParityFactorGroups."""
        var_group = DiscreteVariableGroup(
            "bits", shape=(self.num_variables,), num_states=2
        )
        c2v_idx = np.asarray(self.check_to_variable.source_indices, dtype=np.int32)
        c2v_valid = np.asarray(self.check_to_variable.valid, dtype=np.bool_)
        by_degree: dict[int, list[list[int]]] = {}
        for row_idx in range(self.num_checks):
            vars_row = c2v_idx[row_idx, c2v_valid[row_idx]].tolist()
            by_degree.setdefault(len(vars_row), []).append(vars_row)
        factor_groups: list[EvenParityFactorGroup] = []
        for degree in sorted(by_degree):
            rows = np.asarray(by_degree[degree], dtype=np.int32)
            selections = tuple(
                VariableSelection(var_group, rows[:, pos]) for pos in range(degree)
            )
            factor_groups.append(EvenParityFactorGroup(selections))
        return DiscreteFactorGraph((var_group,), tuple(factor_groups))


def parity_graph_from_matrix(
    parity_matrix: ArrayLike,
    /,
    *,
    punctured_indices: Sequence[int] = (),
    shortened_indices: Sequence[int] = (),
    layer_groups: Sequence[Sequence[int]] | None = None,
) -> ParityCheckGraph:
    """Build a sparse ParityCheckGraph from a binary (M, N) parity-check matrix H."""
    host = np.asarray(parity_matrix)
    if host.ndim != 2:
        raise ValueError("parity_matrix must be two-dimensional with shape (M, N).")
    if not (np.issubdtype(host.dtype, np.integer) or np.issubdtype(host.dtype, np.bool_)):
        raise TypeError("parity_matrix must have integer or boolean dtype.")
    binary = (host.astype(np.int64) % 2) != 0
    check_lists = [np.flatnonzero(binary[row]).tolist() for row in range(binary.shape[0])]
    return ParityCheckGraph(
        check_lists,
        binary.shape[1],
        punctured_indices=punctured_indices,
        shortened_indices=shortened_indices,
        layer_groups=layer_groups,
    )


@checked
def build_quasi_cyclic_parity_graph(spec: QuasiCyclicLiftingSpec, /) -> ParityCheckGraph:
    """Lift a quasi-cyclic protograph into a sparse ParityCheckGraph with QC row layers."""
    base = np.asarray(spec.base_matrix, dtype=np.int32)
    m_b, n_b = base.shape
    z_c = spec.lifting_factor
    check_lists: list[list[int]] = []
    layers: list[tuple[int, ...]] = []
    for row_b in range(m_b):
        layer_start = len(check_lists)
        for offset in range(z_c):
            vars_row: list[int] = []
            for col_b in range(n_b):
                shift = int(base[row_b, col_b])
                if shift >= 0:
                    vars_row.append(col_b * z_c + ((offset + shift) % z_c))
            check_lists.append(vars_row)
        layers.append(tuple(range(layer_start, layer_start + z_c)))

    punctured = tuple(
        col_b * z_c + offset for col_b in spec.punctured_columns for offset in range(z_c)
    )
    shortened = tuple(
        col_b * z_c + offset for col_b in spec.shortened_columns for offset in range(z_c)
    )
    return ParityCheckGraph(
        check_lists,
        n_b * z_c,
        punctured_indices=punctured,
        shortened_indices=shortened,
        layer_groups=layers,
    )


def parity_graph_from_alist(alist_text: str, /) -> ParityCheckGraph:
    """Parse a standard MacKay alist sparse parity-check matrix description."""
    if not isinstance(alist_text, str):
        raise TypeError("alist_text must be a string.")
    lines = [line.strip() for line in alist_text.splitlines() if line.strip()]
    if len(lines) < 4:
        raise ValueError("alist_text is incomplete; expected at least 4 non-empty lines.")
    header = [int(tok) for tok in lines[0].split()]
    if len(header) != 2:
        raise ValueError("First alist line must specify '<num_variables> <num_checks>'.")
    num_vars, num_checks = header[0], header[1]
    if num_vars < 1 or num_checks < 1:
        raise ValueError("alist dimensions must be positive.")
    expected_lines = 4 + num_vars + num_checks
    if len(lines) < expected_lines:
        raise ValueError(
            f"alist_text has {len(lines)} non-empty lines; expected at least {expected_lines}."
        )
    check_degrees = [int(tok) for tok in lines[3].split()]
    if len(check_degrees) != num_checks:
        raise ValueError("alist check-degree line length must equal num_checks.")
    check_lines = lines[4 + num_vars : 4 + num_vars + num_checks]
    check_lists: list[list[int]] = []
    for row_idx, (line, degree) in enumerate(
        zip(check_lines, check_degrees, strict=True)
    ):
        entries = [int(tok) for tok in line.split() if int(tok) > 0]
        if len(entries) != degree:
            raise ValueError(
                f"alist check row {row_idx} has {len(entries)} positive entries; expected {degree}."
            )
        check_lists.append([entry - 1 for entry in entries])
    return ParityCheckGraph(check_lists, num_vars)


@final
class LLRBeliefPropagationPlan(StrictModule, NonTrainableState):
    """Configuration plan for 1-scalar-per-edge binary LLR belief propagation."""

    rule: LLRCheckUpdateRule = eqx.field(static=True)
    schedule: LLRScheduleKind = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    damping: float = eqx.field(static=True)
    normalization_factor: float = eqx.field(static=True)
    offset: float = eqx.field(static=True)
    llr_clip: float = eqx.field(static=True)
    stop_on_syndrome: bool = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        rule: LLRCheckUpdateRule = "boxplus-tanh",
        schedule: LLRScheduleKind = "flooding",
        max_iterations: int = 20,
        damping: float = 1.0,
        normalization_factor: float = 0.75,
        offset: float = 0.5,
        llr_clip: float = 30.0,
        stop_on_syndrome: bool = True,
    ) -> None:
        parsed_rule = parse(rule, LLRCheckUpdateRule, "rule")
        parsed_schedule = parse(schedule, LLRScheduleKind, "schedule")
        iters = _validate_positive_int("max_iterations", max_iterations)
        damp = float(damping)
        norm = float(normalization_factor)
        off = float(offset)
        clip = float(llr_clip)
        if not isfinite(damp) or not 0.0 < damp <= 1.0:
            raise ValueError("damping must lie in (0, 1].")
        if not isfinite(norm) or norm <= 0.0:
            raise ValueError("normalization_factor must be finite and positive.")
        if not isfinite(off) or off < 0.0:
            raise ValueError("offset must be finite and non-negative.")
        if not isfinite(clip) or clip <= 0.0:
            raise ValueError("llr_clip must be finite and positive.")
        self.rule = parsed_rule
        self.schedule = parsed_schedule
        self.max_iterations = iters
        self.damping = damp
        self.normalization_factor = norm
        self.offset = off
        self.llr_clip = clip
        self.stop_on_syndrome = bool(stop_on_syndrome)
        self.plan_id = canonical_fingerprint(
            {
                "kind": "llr-belief-propagation-plan",
                "rule": parsed_rule,
                "schedule": parsed_schedule,
                "max_iterations": iters,
                "damping": damp,
                "normalization_factor": norm,
                "offset": off,
                "llr_clip": clip,
                "stop_on_syndrome": self.stop_on_syndrome,
            }
        )


@final
class PreparedLLRBeliefPropagation(StrictModule, NonTrainableState):
    """Topology-compiled execution structure for binary LLR belief propagation."""

    graph: ParityCheckGraph
    plan: LLRBeliefPropagationPlan
    layer_checks: Array
    layer_valid: Array
    prepared_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        graph: ParityCheckGraph,
        plan: LLRBeliefPropagationPlan,
        /,
    ) -> None:
        num_layers = len(graph.layer_check_indices)
        max_width = max(len(layer) for layer in graph.layer_check_indices)
        padded = np.zeros((num_layers, max_width), dtype=np.int32)
        valid = np.zeros((num_layers, max_width), dtype=np.bool_)
        for l_idx, layer in enumerate(graph.layer_check_indices):
            padded[l_idx, : len(layer)] = np.asarray(layer, dtype=np.int32)
            valid[l_idx, : len(layer)] = True
        self.graph = graph
        self.plan = plan
        self.layer_checks = jnp.asarray(padded, dtype=jnp.int32)
        self.layer_valid = jnp.asarray(valid, dtype=jnp.bool_)
        self.prepared_id = canonical_fingerprint(
            {
                "kind": "prepared-llr-bp",
                "graph_id": graph.graph_id,
                "plan_id": plan.plan_id,
            }
        )


@final
class LLRBeliefPropagationResult(StrictModule, NonTrainableState):
    """Posterior LLRs, hard decisions, edge messages, and syndrome evidence."""

    posterior_llrs: Array
    extrinsic_llrs: Array
    hard_bits: Array
    c2v_messages: Array
    syndrome_satisfied: Array
    iterations_used: Array
    final_residual: Array
    status: Array
    valid: Array
    prepared_id: str = eqx.field(static=True)

    @property
    def successful(self) -> Array:
        return self.valid & self.syndrome_satisfied


@final
class ImplicitLLRBeliefPropagationResult(StrictModule, NonTrainableState):
    """Implicit-function LLR BP fixed-point result paired with nonlinear evidence."""

    inference: LLRBeliefPropagationResult
    nonlinear: NonlinearResult
    implicit_derivative: bool = eqx.field(static=True)


@checked
def prepare_llr_belief_propagation(
    graph: ParityCheckGraph,
    plan: LLRBeliefPropagationPlan | None = None,
    /,
) -> PreparedLLRBeliefPropagation:
    """Compile sparse incidence and layered schedules for one ParityCheckGraph."""
    selected = LLRBeliefPropagationPlan() if plan is None else plan
    return PreparedLLRBeliefPropagation(graph, selected)


def _expand_leading(array: Array, target_ndim: int) -> Array:
    extra = target_ndim - array.ndim
    if extra <= 0:
        return array
    return array.reshape((1,) * extra + array.shape)


def _apply_puncture_shorten(
    channel_llrs: Array,
    graph: ParityCheckGraph,
    llr_clip: float,
) -> Array:
    dtype = channel_llrs.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    high = jnp.asarray(llr_clip, dtype=dtype)
    p_mask = _expand_leading(graph.punctured_mask, channel_llrs.ndim)
    s_mask = _expand_leading(graph.shortened_mask, channel_llrs.ndim)
    llrs = jnp.where(p_mask, zero, channel_llrs)
    return jnp.where(s_mask, high, llrs)


def _safe_phi(x: Array, eps: Array) -> Array:
    """Numerically stable Gallager involution phi(x) = -log(tanh(x / 2)) for x > 0."""
    safe_x = jnp.maximum(x, eps)
    exp_neg = jnp.exp(-safe_x)
    log_two = jnp.asarray(0.6931471805599453, dtype=x.dtype)
    log_one_minus = jnp.where(
        safe_x < log_two,
        jnp.log(jnp.maximum(-jnp.expm1(-safe_x), eps)),
        jnp.log1p(-jnp.minimum(exp_neg, jnp.asarray(0.5, dtype=x.dtype))),
    )
    return jnp.log1p(exp_neg) - log_one_minus


def _check_update_boxplus_tanh(
    slot_v2c: Array,
    slot_valid: Array,
    llr_clip: float,
) -> Array:
    dtype = slot_v2c.dtype
    eps = jnp.asarray(4.0 * float(jnp.finfo(dtype).eps), dtype=dtype)
    max_tanh = jnp.asarray(1.0, dtype=dtype) - eps
    clipped = jnp.clip(slot_v2c, -llr_clip, llr_clip)
    t_raw = jnp.clip(
        jnp.tanh(jnp.asarray(0.5, dtype=dtype) * clipped), -max_tanh, max_tanh
    )
    t_val = jnp.where(slot_valid, t_raw, jnp.asarray(1.0, dtype=dtype))
    width = slot_v2c.shape[-1]
    ones = jnp.ones(slot_v2c.shape[:-1] + (1,), dtype=dtype)
    if width == 1:
        extrinsic_t = ones
    else:
        prefix = jnp.concatenate([ones, jnp.cumprod(t_val[..., :-1], axis=-1)], axis=-1)
        rev_prod = jnp.cumprod(t_val[..., 1:][..., ::-1], axis=-1)[..., ::-1]
        suffix = jnp.concatenate([rev_prod, ones], axis=-1)
        extrinsic_t = prefix * suffix
    safe_t = jnp.clip(extrinsic_t, -max_tanh, max_tanh)
    out = jnp.asarray(2.0, dtype=dtype) * jnp.arctanh(safe_t)
    return jnp.where(
        slot_valid, jnp.clip(out, -llr_clip, llr_clip), jnp.asarray(0.0, dtype=dtype)
    )


def _check_update_boxplus_phi(
    slot_v2c: Array,
    slot_valid: Array,
    llr_clip: float,
) -> Array:
    dtype = slot_v2c.dtype
    eps = jnp.asarray(jnp.finfo(dtype).tiny, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    abs_v = jnp.abs(slot_v2c)
    sgn = jnp.where(slot_valid, jnp.where(slot_v2c < zero, -one, one), one)
    total_sgn = jnp.prod(sgn, axis=-1, keepdims=True)
    excl_sgn = total_sgn * sgn

    zero_mask = slot_valid & (abs_v == zero)
    zero_count = jnp.sum(zero_mask, axis=-1, keepdims=True, dtype=jnp.int32)
    other_zero_count = zero_count - zero_mask.astype(jnp.int32)

    phi_val = jnp.where(slot_valid & ~zero_mask, _safe_phi(abs_v, eps), zero)
    padding = jnp.zeros_like(phi_val[..., :1])
    prefix = jnp.concatenate([padding, jnp.cumsum(phi_val[..., :-1], axis=-1)], axis=-1)
    suffix = jnp.concatenate(
        [jnp.cumsum(phi_val[..., :0:-1], axis=-1)[..., ::-1], padding], axis=-1
    )
    excl_phi = prefix + suffix
    clip = jnp.asarray(llr_clip, dtype=dtype)
    magnitude = jnp.minimum(_safe_phi(excl_phi, eps), clip)

    # At exactly one zero input, the derivative is the product of the
    # remaining input tanh magnitudes, with the corresponding signs.
    zero_values = jnp.where(zero_mask, slot_v2c, zero)
    other_zero = jnp.sum(zero_values, axis=-1, keepdims=True) - zero_values
    out = excl_sgn * jnp.where(
        other_zero_count == 0,
        magnitude,
        jnp.where(other_zero_count == 1, jnp.exp(-excl_phi) * other_zero, zero),
    )
    return jnp.where(slot_valid, out, zero)


def _check_update_min_sum(
    slot_v2c: Array,
    slot_valid: Array,
    llr_clip: float,
    scale: float,
    offset: float,
) -> Array:
    dtype = slot_v2c.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    zero = jnp.asarray(0.0, dtype=dtype)
    inf = jnp.asarray(jnp.inf, dtype=dtype)
    sgn = jnp.where(slot_valid, jnp.where(slot_v2c < zero, -one, one), one)
    total_sgn = jnp.prod(sgn, axis=-1, keepdims=True)
    excl_sgn = total_sgn * sgn

    abs_v = jnp.where(slot_valid, jnp.abs(slot_v2c), inf)
    width = slot_v2c.shape[-1]
    idx_grid = _expand_leading(jnp.arange(width, dtype=jnp.int32), slot_v2c.ndim)
    argmin = jnp.argmin(abs_v, axis=-1, keepdims=True).astype(jnp.int32)
    min1 = jnp.take_along_axis(abs_v, argmin, axis=-1)
    is_min1 = idx_grid == argmin
    min2 = jnp.min(jnp.where(is_min1, inf, abs_v), axis=-1, keepdims=True)
    excl_mag = jnp.where(is_min1, min2, min1)
    excl_mag = jnp.where(jnp.isfinite(excl_mag), excl_mag, zero)
    scaled = jnp.maximum(
        jnp.asarray(scale, dtype=dtype) * excl_mag - jnp.asarray(offset, dtype=dtype),
        zero,
    )
    out = excl_sgn * jnp.clip(scaled, zero, jnp.asarray(llr_clip, dtype=dtype))
    return jnp.where(slot_valid, out, zero)


def _apply_check_rule(
    slot_v2c: Array,
    slot_valid: Array,
    plan: LLRBeliefPropagationPlan,
) -> Array:
    if slot_v2c.shape[-1] == 1:
        return jnp.where(slot_valid, jnp.asarray(plan.llr_clip, dtype=slot_v2c.dtype), 0)
    match plan.rule:
        case "boxplus-tanh":
            output = _check_update_boxplus_tanh(slot_v2c, slot_valid, plan.llr_clip)
        case "boxplus-phi":
            output = _check_update_boxplus_phi(slot_v2c, slot_valid, plan.llr_clip)
        case "min-sum":
            output = _check_update_min_sum(slot_v2c, slot_valid, plan.llr_clip, 1.0, 0.0)
        case "normalized-min-sum":
            output = _check_update_min_sum(
                slot_v2c, slot_valid, plan.llr_clip, plan.normalization_factor, 0.0
            )
        case "offset-min-sum":
            output = _check_update_min_sum(
                slot_v2c, slot_valid, plan.llr_clip, 1.0, plan.offset
            )
        case unreachable:
            assert_never(unreachable)
    unary = slot_valid & (jnp.sum(slot_valid, axis=-1, keepdims=True) == 1)
    return jnp.where(unary, jnp.asarray(plan.llr_clip, dtype=slot_v2c.dtype), output)


def _compute_posterior(
    effective_llrs: Array,
    c2v: Array,
    graph: ParityCheckGraph,
    variable_edge_weights: Array | None = None,
) -> tuple[Array, Array]:
    v2e_idx = graph.variable_to_edge.source_indices
    w_edges = (
        None
        if variable_edge_weights is None
        else _expand_leading(variable_edge_weights, c2v.ndim)
    )
    weighted_c2v = c2v if w_edges is None else c2v * w_edges
    raw_gathered = weighted_c2v[..., v2e_idx]
    v2e_valid = _expand_leading(graph.variable_to_edge.valid, raw_gathered.ndim)
    gathered = jnp.where(v2e_valid, raw_gathered, jnp.asarray(0.0, dtype=c2v.dtype))
    extrinsic = jnp.sum(gathered, axis=-1)
    return effective_llrs + extrinsic, extrinsic


def _check_syndrome(
    posterior: Array,
    graph: ParityCheckGraph,
) -> tuple[Array, Array]:
    hard_bits = jnp.where(
        posterior < jnp.asarray(0.0, dtype=posterior.dtype), 1, 0
    ).astype(jnp.int32)
    s_mask = _expand_leading(graph.shortened_mask, hard_bits.ndim)
    hard_bits = jnp.where(s_mask, jnp.asarray(0, dtype=jnp.int32), hard_bits)
    c2v_idx = graph.check_to_variable.source_indices
    raw_bits = hard_bits[..., c2v_idx]
    c2v_valid = _expand_leading(graph.check_to_variable.valid, raw_bits.ndim)
    gathered_bits = jnp.where(c2v_valid, raw_bits, jnp.asarray(0, dtype=jnp.int32))
    syndrome = jnp.sum(gathered_bits, axis=-1, dtype=jnp.int32) % 2
    return hard_bits, jnp.all(syndrome == 0, axis=-1)


def _flooding_iteration(
    prepared: PreparedLLRBeliefPropagation,
    effective_llrs: Array,
    c2v: Array,
    check_edge_weights: Array | None = None,
    variable_edge_weights: Array | None = None,
    check_edge_offsets: Array | None = None,
) -> tuple[Array, Array, Array]:
    graph = prepared.graph
    plan = prepared.plan
    posterior, _ = _compute_posterior(effective_llrs, c2v, graph, variable_edge_weights)
    w_var = (
        None
        if variable_edge_weights is None
        else _expand_leading(variable_edge_weights, c2v.ndim)
    )
    w_c2v = c2v if w_var is None else c2v * w_var
    v2c = posterior[..., graph.edge_variables] - w_c2v
    c2e_idx = graph.check_to_edge.source_indices
    slot_v2c = v2c[..., c2e_idx]
    c2e_valid = _expand_leading(graph.check_to_edge.valid, slot_v2c.ndim)
    slot_c2v = _apply_check_rule(slot_v2c, c2e_valid, plan)
    candidate = slot_c2v[..., graph.edge_checks, graph.edge_check_slots]
    if check_edge_offsets is not None:
        c_off = _expand_leading(check_edge_offsets, candidate.ndim)
        mag = jnp.maximum(jnp.abs(candidate) - c_off, jnp.asarray(0.0, dtype=c2v.dtype))
        candidate = jnp.sign(candidate) * mag
    if check_edge_weights is not None:
        c_w = _expand_leading(check_edge_weights, candidate.ndim)
        candidate = candidate * c_w
    damp = jnp.asarray(plan.damping, dtype=c2v.dtype)
    updated = (jnp.asarray(1.0, dtype=c2v.dtype) - damp) * c2v + damp * candidate
    residual = jnp.max(jnp.abs(updated - c2v), axis=-1)
    next_posterior, _ = _compute_posterior(
        effective_llrs, updated, graph, variable_edge_weights
    )
    return updated, next_posterior, residual


def _layered_iteration_single(
    prepared: PreparedLLRBeliefPropagation,
    effective_llrs: Array,
    c2v: Array,
    check_edge_weights: Array | None = None,
    variable_edge_weights: Array | None = None,
    check_edge_offsets: Array | None = None,
) -> tuple[Array, Array, Array]:
    graph = prepared.graph
    plan = prepared.plan
    posterior, _ = _compute_posterior(effective_llrs, c2v, graph, variable_edge_weights)
    c2e_idx = graph.check_to_edge.source_indices
    c2e_valid = graph.check_to_edge.valid
    c2v_var_idx = graph.check_to_variable.source_indices
    damp = jnp.asarray(plan.damping, dtype=c2v.dtype)
    one_minus_damp = jnp.asarray(1.0, dtype=c2v.dtype) - damp
    zero = jnp.asarray(0.0, dtype=c2v.dtype)

    def layer_body(
        carry: tuple[Array, Array], layer_data: tuple[Array, Array]
    ) -> tuple[tuple[Array, Array], None]:
        cur_c2v, cur_post = carry
        checks, l_valid = layer_data
        layer_edges = c2e_idx[checks]
        layer_vars = c2v_var_idx[checks]
        layer_slot_valid = c2e_valid[checks] & l_valid[:, None]
        old_c2v = cur_c2v[layer_edges]
        edge_weights = (
            None if variable_edge_weights is None else variable_edge_weights[layer_edges]
        )
        old_weighted = old_c2v if edge_weights is None else old_c2v * edge_weights
        slot_v2c = cur_post[layer_vars] - old_weighted
        slot_new = _apply_check_rule(slot_v2c, layer_slot_valid, plan)
        if check_edge_offsets is not None:
            off_vals = check_edge_offsets[layer_edges]
            slot_new = jnp.sign(slot_new) * jnp.maximum(
                jnp.abs(slot_new) - off_vals, zero
            )
        if check_edge_weights is not None:
            slot_new = slot_new * check_edge_weights[layer_edges]
        damped = one_minus_damp * old_c2v + damp * slot_new
        delta = jnp.where(layer_slot_valid, damped - old_c2v, zero)
        flat_edges = layer_edges.reshape((-1,))
        flat_vars = layer_vars.reshape((-1,))
        flat_delta = delta.reshape((-1,))
        next_c2v = cur_c2v + segment_sum(flat_delta, flat_edges, graph.num_edges)
        post_delta = (
            delta
            if edge_weights is None
            else jnp.where(layer_slot_valid, delta * edge_weights, zero)
        )
        next_post = cur_post + segment_sum(
            post_delta.reshape((-1,)), flat_vars, graph.num_variables
        )
        return (next_c2v, next_post), None

    (updated_c2v, updated_post), _ = jax.lax.scan(
        layer_body,
        (c2v, posterior),
        (prepared.layer_checks, prepared.layer_valid),
    )
    residual = jnp.max(jnp.abs(updated_c2v - c2v))
    return updated_c2v, updated_post, residual


def _layered_iteration(
    prepared: PreparedLLRBeliefPropagation,
    effective_llrs: Array,
    c2v: Array,
    check_edge_weights: Array | None = None,
    variable_edge_weights: Array | None = None,
    check_edge_offsets: Array | None = None,
) -> tuple[Array, Array, Array]:
    batch_shape = effective_llrs.shape[:-1]
    if not batch_shape:
        return _layered_iteration_single(
            prepared,
            effective_llrs,
            c2v,
            check_edge_weights,
            variable_edge_weights,
            check_edge_offsets,
        )
    flat_llrs = effective_llrs.reshape((-1, effective_llrs.shape[-1]))
    flat_c2v = c2v.reshape((-1, c2v.shape[-1]))
    upd_c2v, upd_post, res = jax.vmap(
        lambda llr_row, c2v_row: _layered_iteration_single(
            prepared,
            llr_row,
            c2v_row,
            check_edge_weights,
            variable_edge_weights,
            check_edge_offsets,
        )
    )(flat_llrs, flat_c2v)
    return (
        upd_c2v.reshape(c2v.shape),
        upd_post.reshape(effective_llrs.shape),
        res.reshape(batch_shape),
    )


def _finalize_llr_result(
    prepared: PreparedLLRBeliefPropagation,
    effective_llrs: Array,
    c2v: Array,
    posterior: Array,
    iterations_used: Array,
    final_residual: Array,
    input_finite: Array,
    solver_success: Array | None = None,
) -> LLRBeliefPropagationResult:
    graph = prepared.graph
    extrinsic = posterior - effective_llrs
    hard_bits, syndrome_ok = _check_syndrome(posterior, graph)
    msg_finite = jnp.all(jnp.isfinite(c2v), axis=-1) & jnp.all(
        jnp.isfinite(posterior), axis=-1
    )
    valid = input_finite & msg_finite
    if solver_success is not None:
        valid = valid & solver_success
    status = jnp.where(
        ~input_finite,
        jnp.asarray(int(LLRBeliefPropagationStatus.NONFINITE_INPUT), dtype=jnp.int32),
        jnp.where(
            ~msg_finite,
            jnp.asarray(
                int(LLRBeliefPropagationStatus.NONFINITE_MESSAGE), dtype=jnp.int32
            ),
            jnp.where(
                syndrome_ok & valid,
                jnp.asarray(
                    int(LLRBeliefPropagationStatus.SYNDROME_SATISFIED), dtype=jnp.int32
                ),
                jnp.asarray(
                    int(LLRBeliefPropagationStatus.MAXIMUM_ITERATIONS_REACHED),
                    dtype=jnp.int32,
                ),
            ),
        ),
    )
    return LLRBeliefPropagationResult(
        posterior_llrs=posterior,
        extrinsic_llrs=extrinsic,
        hard_bits=hard_bits,
        c2v_messages=c2v,
        syndrome_satisfied=syndrome_ok & valid,
        iterations_used=iterations_used,
        final_residual=final_residual,
        status=status,
        valid=valid,
        prepared_id=prepared.prepared_id,
    )


@checked
def run_llr_belief_propagation(
    prepared: PreparedLLRBeliefPropagation,
    channel_llrs: ArrayLike,
    /,
    *,
    initial_c2v: ArrayLike | None = None,
) -> LLRBeliefPropagationResult:
    """Execute 1-scalar-per-edge flooding or layered LLR BP with syndrome early exit."""
    llrs = jnp.asarray(channel_llrs)
    if jnp.iscomplexobj(llrs):
        raise TypeError("channel_llrs must be real-valued.")
    if not jnp.issubdtype(llrs.dtype, jnp.inexact):
        llrs = llrs.astype(jnp.float64)
    if llrs.ndim < 1 or llrs.shape[-1] != prepared.graph.num_variables:
        raise ValueError(
            f"channel_llrs must end with length {prepared.graph.num_variables}; got {llrs.shape}."
        )
    batch_shape = llrs.shape[:-1]
    input_finite = jnp.all(jnp.isfinite(llrs), axis=-1)
    safe_llrs = jnp.where(jnp.isfinite(llrs), llrs, jnp.asarray(0.0, dtype=llrs.dtype))
    effective_llrs = _apply_puncture_shorten(
        safe_llrs, prepared.graph, prepared.plan.llr_clip
    )
    c2v_init = (
        jnp.zeros(batch_shape + (prepared.graph.num_edges,), dtype=llrs.dtype)
        if initial_c2v is None
        else jnp.asarray(initial_c2v, dtype=llrs.dtype)
    )
    if c2v_init.shape != batch_shape + (prepared.graph.num_edges,):
        raise ValueError(
            f"initial_c2v must have shape {batch_shape + (prepared.graph.num_edges,)}; "
            f"got {c2v_init.shape}."
        )
    post_init, _ = _compute_posterior(effective_llrs, c2v_init, prepared.graph)
    active_init = input_finite
    iters_init = jnp.zeros(batch_shape, dtype=jnp.int32)
    res_init = jnp.zeros(batch_shape, dtype=llrs.dtype)

    def update_active(
        carry: tuple[Array, Array, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array, Array]:
        cur_c2v, cur_post, active, iters, last_res = carry
        match prepared.plan.schedule:
            case "flooding":
                cand_c2v, cand_post, cand_res = _flooding_iteration(
                    prepared, effective_llrs, cur_c2v
                )
            case "layered":
                cand_c2v, cand_post, cand_res = _layered_iteration(
                    prepared, effective_llrs, cur_c2v
                )
            case unreachable:
                assert_never(unreachable)
        mask = active[..., None]
        next_c2v = jnp.where(mask, cand_c2v, cur_c2v)
        next_post = jnp.where(mask, cand_post, cur_post)
        next_res = jnp.where(active, cand_res, last_res)
        next_iters = iters + active.astype(jnp.int32)
        if prepared.plan.stop_on_syndrome:
            _hard_bits, syn_ok = _check_syndrome(next_post, prepared.graph)
            next_active = active & ~syn_ok
        else:
            next_active = active
        return next_c2v, next_post, next_active, next_iters, next_res

    def step_body(
        carry: tuple[Array, Array, Array, Array, Array], _: None
    ) -> tuple[tuple[Array, Array, Array, Array, Array], None]:
        return (
            jax.lax.cond(jnp.any(carry[2]), update_active, lambda state: state, carry),
            None,
        )

    (final_c2v, final_post, _, final_iters, final_res), _ = jax.lax.scan(
        step_body,
        (c2v_init, post_init, active_init, iters_init, res_init),
        xs=None,
        length=prepared.plan.max_iterations,
    )
    return _finalize_llr_result(
        prepared,
        effective_llrs,
        final_c2v,
        final_post,
        final_iters,
        final_res,
        input_finite,
    )


@final
class WeightedLLRBeliefPropagation(StrictModule, ParameterOwner):
    """Learnable per-edge/per-iteration weighted LLR BP using checkpointed_scan."""

    __strict_contract__ = True

    prepared: PreparedLLRBeliefPropagation
    check_edge_weights: Float[LLRIterationDim, ParityEdgeDim]
    variable_edge_weights: Float[LLRIterationDim, ParityEdgeDim]
    check_edge_offsets: Float[LLRIterationDim, ParityEdgeDim]
    channel_weights: Float[ParityVariableDim]
    checkpoint_mode: CheckpointedScanMode = eqx.field(static=True)

    @checked
    def __init__(
        self,
        prepared: PreparedLLRBeliefPropagation,
        /,
        *,
        check_edge_weights: ArrayLike | None = None,
        variable_edge_weights: ArrayLike | None = None,
        check_edge_offsets: ArrayLike | None = None,
        channel_weights: ArrayLike | None = None,
        checkpoint_mode: CheckpointedScanMode = "step",
        dtype: DTypeLike = jnp.float64,
    ) -> None:
        iters = prepared.plan.max_iterations
        edges = prepared.graph.num_edges
        variables = prepared.graph.num_variables
        mode = parse(checkpoint_mode, CheckpointedScanMode, "checkpoint_mode")
        if mode not in ("full", "step"):
            raise ValueError(
                "WeightedLLRBeliefPropagation supports 'full' or 'step' checkpointing."
            )
        resolved_dtype = jnp.dtype(dtype)
        c_w = (
            jnp.ones((iters, edges), dtype=resolved_dtype)
            if check_edge_weights is None
            else jnp.asarray(check_edge_weights, dtype=resolved_dtype)
        )
        v_w = (
            jnp.ones((iters, edges), dtype=resolved_dtype)
            if variable_edge_weights is None
            else jnp.asarray(variable_edge_weights, dtype=resolved_dtype)
        )
        c_o = (
            jnp.zeros((iters, edges), dtype=resolved_dtype)
            if check_edge_offsets is None
            else jnp.asarray(check_edge_offsets, dtype=resolved_dtype)
        )
        ch_w = (
            jnp.ones((variables,), dtype=resolved_dtype)
            if channel_weights is None
            else jnp.asarray(channel_weights, dtype=resolved_dtype)
        )
        self.prepared = prepared
        self.check_edge_weights = c_w
        self.variable_edge_weights = v_w
        self.check_edge_offsets = c_o
        self.channel_weights = ch_w
        self.checkpoint_mode = mode

    def __call__(self, channel_llrs: ArrayLike, /) -> LLRBeliefPropagationResult:
        """Run differentiable weighted LLR BP via checkpointed_scan."""
        llrs = jnp.asarray(channel_llrs)
        if jnp.iscomplexobj(llrs):
            raise TypeError("channel_llrs must be real-valued.")
        if not jnp.issubdtype(llrs.dtype, jnp.inexact):
            llrs = llrs.astype(self.channel_weights.dtype)
        if llrs.ndim < 1 or llrs.shape[-1] != self.prepared.graph.num_variables:
            raise ValueError(
                f"channel_llrs must end with length {self.prepared.graph.num_variables}; "
                f"got {llrs.shape}."
            )
        batch_shape = llrs.shape[:-1]
        input_finite = jnp.all(jnp.isfinite(llrs), axis=-1)
        safe_llrs = jnp.where(
            jnp.isfinite(llrs), llrs, jnp.asarray(0.0, dtype=llrs.dtype)
        )
        weighted_llrs = safe_llrs * self.channel_weights.astype(llrs.dtype)
        effective_llrs = _apply_puncture_shorten(
            weighted_llrs, self.prepared.graph, self.prepared.plan.llr_clip
        )
        c2v_init = jnp.zeros(
            batch_shape + (self.prepared.graph.num_edges,), dtype=llrs.dtype
        )
        post_init, _ = _compute_posterior(
            effective_llrs,
            c2v_init,
            self.prepared.graph,
        )
        res_init = jnp.zeros(batch_shape, dtype=llrs.dtype)
        xs = (
            self.check_edge_weights.astype(llrs.dtype),
            self.variable_edge_weights.astype(llrs.dtype),
            self.check_edge_offsets.astype(llrs.dtype),
        )

        def step_body(
            carry: tuple[Array, Array, Array],
            weights: tuple[Array, Array, Array],
        ) -> tuple[tuple[Array, Array, Array], None]:
            cur_c2v, _, _ = carry
            c_w, v_w, c_o = weights
            match self.prepared.plan.schedule:
                case "flooding":
                    next_c2v, next_post, next_res = _flooding_iteration(
                        self.prepared,
                        effective_llrs,
                        cur_c2v,
                        check_edge_weights=c_w,
                        variable_edge_weights=v_w,
                        check_edge_offsets=c_o,
                    )
                case "layered":
                    next_c2v, next_post, next_res = _layered_iteration(
                        self.prepared,
                        effective_llrs,
                        cur_c2v,
                        check_edge_weights=c_w,
                        variable_edge_weights=v_w,
                        check_edge_offsets=c_o,
                    )
                case unreachable:
                    assert_never(unreachable)
            return (next_c2v, next_post, next_res), None

        (final_c2v, final_post, final_res), _ = checkpointed_scan(
            step_body,
            (c2v_init, post_init, res_init),
            xs,
            length=self.prepared.plan.max_iterations,
            mode=self.checkpoint_mode,
        )
        iters_used = jnp.full(
            batch_shape, self.prepared.plan.max_iterations, dtype=jnp.int32
        )
        return _finalize_llr_result(
            self.prepared,
            effective_llrs,
            final_c2v,
            final_post,
            iters_used,
            final_res,
            input_finite,
        )


@checked
def run_implicit_llr_belief_propagation(
    prepared: PreparedLLRBeliefPropagation,
    channel_llrs: ArrayLike,
    /,
    *,
    edge_weights: ArrayLike | None = None,
    initial_c2v: ArrayLike | None = None,
    termination: NonlinearTermination | None = None,
    derivative_policy: ImplicitRootDerivativePolicy | None = None,
) -> ImplicitLLRBeliefPropagationResult:
    """Solve the LLR BP fixed point with exact implicit differentiation via phydrax.nonlinear."""
    if prepared.plan.rule not in ("boxplus-tanh", "boxplus-phi"):
        raise ValueError(
            "Implicit LLR belief propagation requires a smooth rule ('boxplus-tanh' or 'boxplus-phi')."
        )
    llrs = jnp.asarray(channel_llrs)
    if jnp.iscomplexobj(llrs):
        raise TypeError("channel_llrs must be real-valued.")
    if not jnp.issubdtype(llrs.dtype, jnp.inexact):
        llrs = llrs.astype(jnp.float64)
    if llrs.ndim != 1 or llrs.shape[0] != prepared.graph.num_variables:
        raise ValueError(
            f"Implicit LLR BP expects 1D channel_llrs of length {prepared.graph.num_variables}; "
            f"got {llrs.shape}."
        )
    w_edges = (
        jnp.ones((prepared.graph.num_edges,), dtype=llrs.dtype)
        if edge_weights is None
        else jnp.asarray(edge_weights, dtype=llrs.dtype)
    )
    if w_edges.shape != (prepared.graph.num_edges,):
        raise ValueError(
            f"edge_weights must have shape ({prepared.graph.num_edges},); got {w_edges.shape}."
        )
    c2v_init = (
        jnp.zeros((prepared.graph.num_edges,), dtype=llrs.dtype)
        if initial_c2v is None
        else jnp.asarray(initial_c2v, dtype=llrs.dtype)
    )
    if c2v_init.shape != (prepared.graph.num_edges,):
        raise ValueError(
            f"initial_c2v must have shape ({prepared.graph.num_edges},); got {c2v_init.shape}."
        )
    input_finite = (
        jnp.all(jnp.isfinite(llrs))
        & jnp.all(jnp.isfinite(w_edges))
        & jnp.all(jnp.isfinite(c2v_init))
    )
    safe_llrs = jnp.where(jnp.isfinite(llrs), llrs, jnp.asarray(0.0, dtype=llrs.dtype))
    effective_llrs = _apply_puncture_shorten(
        safe_llrs, prepared.graph, prepared.plan.llr_clip
    )
    iteration = (
        _flooding_iteration
        if prepared.plan.schedule == "flooding"
        else _layered_iteration
    )

    def fixed_point_map(c2v_state: Array, params: tuple[Array, Array]) -> Array:
        eff_in, weights_in = params
        updated, _, _ = iteration(
            prepared, eff_in, c2v_state, check_edge_weights=weights_in
        )
        return updated

    problem = FixedPointProblem(
        fixed_point_map,
        problem_id=f"implicit-llr-bp:{prepared.prepared_id}",
    ).as_nonlinear_problem()
    selected_termination = (
        NonlinearTermination(
            absolute_residual=1e-9,
            relative_residual=1e-9,
            maximum_steps=max(prepared.plan.max_iterations, 30),
        )
        if termination is None
        else termination
    )
    method = NewtonKrylov(
        linear_policy=LinearSolvePolicy(
            GMRES(restart=16),
            tolerance=TolerancePolicy(relative=1e-8, absolute=0.0, max_steps=64),
        )
    )
    nonlinear = implicit_root_result(
        problem,
        c2v_init,
        method=method,
        termination=selected_termination,
        derivative_policy=derivative_policy,
        args=(effective_llrs, w_edges),
    )
    final_c2v = nonlinear.state
    final_post, _ = _compute_posterior(effective_llrs, final_c2v, prepared.graph)
    inference = _finalize_llr_result(
        prepared,
        effective_llrs,
        final_c2v,
        final_post,
        nonlinear.diagnostics.iterations,
        nonlinear.diagnostics.final_residual_norm,
        input_finite,
        solver_success=nonlinear.successful,
    )
    return ImplicitLLRBeliefPropagationResult(
        inference=inference,
        nonlinear=nonlinear,
        implicit_derivative=True,
    )


__all__ = [
    "BaseColumnDim",
    "BaseRowDim",
    "ImplicitLLRBeliefPropagationResult",
    "LLRBeliefPropagationPlan",
    "LLRBeliefPropagationResult",
    "LLRBeliefPropagationStatus",
    "LLRCheckUpdateRule",
    "LLRIterationDim",
    "LLRScheduleKind",
    "ParityCheckDim",
    "ParityCheckGraph",
    "ParityEdgeDim",
    "ParityVariableDim",
    "PreparedLLRBeliefPropagation",
    "QuasiCyclicLiftingSpec",
    "WeightedLLRBeliefPropagation",
    "build_quasi_cyclic_parity_graph",
    "parity_graph_from_alist",
    "parity_graph_from_matrix",
    "prepare_llr_belief_propagation",
    "run_implicit_llr_belief_propagation",
    "run_llr_belief_propagation",
]
