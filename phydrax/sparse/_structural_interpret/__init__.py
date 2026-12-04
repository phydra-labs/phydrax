"""Propagate index sets through a jaxpr to determine sparsity.

Each JAX primitive has a handler that maps input index sets to output index sets.
For example, element-wise ops preserve per-element dependencies, while reductions
union all input dependencies into a single output.

The main entry point is `_prop_jaxpr`, which walks the computation graph
and applies the appropriate handler for each equation.
"""

import sys
from collections.abc import Callable
from functools import partial

import jax
import numpy as np
from jax._src.core import Jaxpr, JaxprEqn, ShapedArray

from ..._compute._structural import NativeDependencyStore
from ._argmax import _prop_argmax
from ._broadcast import _prop_broadcast_in_dim
from ._common import (
    _atom_numel,
    _conservative_indices,
    _empty_index_sets,
    _export_scope,
    _index_sets,
    _native_get_id,
    _native_set_id,
    _native_store,
    _NativeStateIndices,
    _nested_scope,
    IndexSet,
    StateBounds,
    StateConsts,
    StateIndices,
)
from ._comparison import _prop_ge, _prop_gt, _prop_le, _prop_lt
from ._concatenate import _prop_concatenate
from ._cond import _prop_cond
from ._conv import _prop_conv_general_dilated
from ._cumsum import _prop_cumsum
from ._div import _prop_div
from ._dot_general import _prop_dot_general
from ._dynamic_slice import _prop_dynamic_slice, _prop_dynamic_update_slice
from ._elementwise import (
    _prop_add,
    _prop_binary_const,
    _prop_clamp,
    _prop_convert_element_type,
    _prop_integer_pow,
    _prop_min_max,
    _prop_polynomial,
    _prop_sign,
    _prop_sub,
    _prop_ternary_elementwise,
    _prop_unary_elementwise,
    _prop_zero_derivative,
    _prop_zero_derivative_const,
)
from ._equinox._select_if_vmap import _prop_select_if_vmap
from ._equinox._unvmap import _prop_unvmap
from ._gather import _prop_gather
from ._linalg import _prop_qr
from ._mul import _prop_mul
from ._pad import _prop_pad
from ._platform_index import _prop_platform_index
from ._random import _prop_random
from ._reduce import _prop_bitwise_reduce, _prop_reduce
from ._reshape import _prop_reshape
from ._rev import _prop_rev
from ._scan import _prop_scan
from ._scatter import _prop_scatter
from ._select import _prop_select_n
from ._slice import _prop_slice
from ._sort import _prop_sort
from ._split import _prop_split
from ._squeeze import _prop_squeeze
from ._stack import _prop_stack
from ._stock_high import _prop_stock_high
from ._tile import _prop_tile
from ._top_k import _prop_top_k
from ._transpose import _prop_transpose
from ._unstack import _prop_unstack
from ._while import _prop_while


def _prop_jaxpr_native(
    jaxpr: Jaxpr,
    input_ids: list[int],
    store: NativeDependencyStore,
    state_consts: StateConsts | None = None,
    state_bounds: StateBounds | None = None,
) -> list[int]:
    """Propagate dependency handle IDs through a jaxpr using a native C++ arena."""
    state_indices = _NativeStateIndices(store)
    if state_consts is None:
        state_consts = {}
    if state_bounds is None:
        state_bounds = {}

    for var, array_id in zip(jaxpr.invars, input_ids, strict=False):
        state_indices.set_native(var, array_id)
    for var in jaxpr.constvars:
        state_indices.set_native(var, store.empty(_atom_numel(var)))

    for eqn in jaxpr.eqns:
        _prop_dispatch(eqn, state_indices, state_consts, state_bounds)

    return [state_indices.get_native(outvar) for outvar in jaxpr.outvars]


def _prop_jaxpr(
    jaxpr: Jaxpr,
    input_indices: list[list[IndexSet]],
    state_consts: StateConsts | None = None,
    state_bounds: StateBounds | None = None,
) -> list[list[IndexSet]]:
    """Propagate index sets through a jaxpr.

    Args:
        jaxpr: The jaxpr to analyze
        input_indices: List of per-element index set lists, one per input variable
        state_consts: Optional mapping of constant variables to their values.
            Used for precise tracking of static indices in gather/scatter.
        state_bounds: Optional pre-seeded value bounds from an outer scope.
            Used to forward bounded-but-not-constant values into nested jaxprs.

    Returns:
        List of per-element index set lists, one per output variable
    """
    state_indices: StateIndices = {}
    if state_consts is None:
        state_consts = {}
    if state_bounds is None:
        state_bounds = {}

    # Initialize input variables
    for var, indices in zip(jaxpr.invars, input_indices, strict=False):
        state_indices[var] = indices

    # Initialize constant variables (no input dependencies)
    for var in jaxpr.constvars:
        state_indices[var] = _empty_index_sets(_atom_numel(var))

    # Process each equation
    for eqn in jaxpr.eqns:
        _prop_dispatch(eqn, state_indices, state_consts, state_bounds)

    # Return output dependencies
    return [_index_sets(state_indices, outvar) for outvar in jaxpr.outvars]


def _prop_nested_jaxpr(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
    param_key: str,
) -> None:
    """Trace a nested program and its attached constants in an isolated scope."""
    jaxpr = eqn.params.get(param_key)
    if jaxpr is None:
        msg = (
            f"Primitive '{eqn.primitive.name}' has no '{param_key}' parameter. "
            "Report this unsupported JAX primitive to Phydrax."
        )
        raise ValueError(msg)

    inner_consts, inner_bounds = _nested_scope(
        jaxpr.constvars,
        jaxpr.consts,
        eqn.invars,
        jaxpr.invars,
        state_consts,
        state_bounds,
    )
    store = _native_store(state_indices)
    if store is not None:
        input_ids = [_native_get_id(state_indices, invar) for invar in eqn.invars]
        output_ids = _prop_jaxpr_native(
            jaxpr, input_ids, store, inner_consts, inner_bounds
        )
        for outvar, out_id in zip(eqn.outvars, output_ids, strict=False):
            _native_set_id(state_indices, outvar, out_id)
    else:
        input_indices = [_index_sets(state_indices, invar) for invar in eqn.invars]
        output_indices = _prop_jaxpr(jaxpr, input_indices, inner_consts, inner_bounds)
        for outvar, indices in zip(eqn.outvars, output_indices, strict=False):
            state_indices[outvar] = indices
    _export_scope(
        eqn.outvars, jaxpr.outvars, inner_consts, inner_bounds, state_consts, state_bounds
    )


def _prop_reference(
    eqn: JaxprEqn,
    reference: Callable[..., object],
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Trace a registered native primitive through its owning JAX reference."""
    arguments = []
    for atom in eqn.invars:
        aval = atom.aval
        if not isinstance(aval, ShapedArray):
            raise TypeError("Native primitive operands must be shaped arrays.")
        arguments.append(jax.ShapeDtypeStruct(aval.shape, aval.dtype))
    program = jax.make_jaxpr(reference)(*arguments)
    _prop_nested_jaxpr(
        eqn.replace(params={"call_jaxpr": program}),
        state_indices,
        state_consts,
        state_bounds,
        "call_jaxpr",
    )


def _prop_compensated(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Expand only the registered ordered recurrence into its native reference."""
    from ..._numerics._compensated_native import (
        _forward,
        _forward_p,
        _transpose_p,
        _transpose_reference,
    )

    if eqn.primitive is _forward_p:
        reference = _forward
    elif eqn.primitive is _transpose_p:
        reference = partial(_transpose_reference, length=eqn.params["length"])
    else:
        raise NotImplementedError("Foreign compensated reduction primitive.")
    _prop_reference(eqn, reference, state_indices, state_consts, state_bounds)


def _prop_streaming_moments(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Expand only the registered APIC moment stream into its gather reference."""
    from ...discretization.mpm._moments_native import _moments_p, _reference

    if eqn.primitive is not _moments_p:
        raise NotImplementedError("Foreign APIC streaming moment primitive.")
    _prop_reference(
        eqn,
        partial(_reference, outputs=eqn.params["outputs"]),
        state_indices,
        state_consts,
        state_bounds,
    )


def _prop_result_storage(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Keep workspace lifetime constraints out of numerical derivative support."""
    from ...backends._result_storage import (
        _publish_p,
        _publish_reference,
        _reserve_p,
        _reserve_reference,
    )

    if eqn.primitive is _reserve_p:
        reference = _reserve_reference
    elif eqn.primitive is _publish_p:
        reference = _publish_reference
    else:
        raise NotImplementedError("Foreign result-storage primitive.")
    _prop_reference(
        eqn,
        partial(reference, **eqn.params),
        state_indices,
        state_consts,
        state_bounds,
    )


_ARTICULATED_SWEEP_SPECS: dict[str, tuple[str, str, str]] = {
    "phydrax_articulated_inertia_factor": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_factor_p",
        "_factor_reference",
    ),
    "phydrax_articulated_factor_solve": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_solve_p",
        "_solve_reference",
    ),
    "phydrax_articulated_force_reduction": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_forces_p",
        "_forces_reference",
    ),
    "phydrax_articulated_factor_blocks": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_factor_blocks_p",
        "_factor_blocks_reference",
    ),
    "phydrax_articulated_solve_blocks": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_solve_blocks_p",
        "_solve_blocks_reference",
    ),
    "phydrax_articulated_reduce_blocks": (
        "phydrax.discretization.particle._articulated_sweeps",
        "_reduce_blocks_p",
        "_reduce_blocks_reference",
    ),
    "phydrax_articulated_poses": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_poses_p",
        "_poses_reference",
    ),
    "phydrax_articulated_poses_general": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_poses_general_p",
        "_poses_reference",
    ),
    "phydrax_articulated_body_velocity": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_velocity_p",
        "_velocity_reference",
    ),
    "phydrax_articulated_body_velocity_general": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_velocity_general_p",
        "_velocity_reference",
    ),
    "phydrax_articulated_body_velocity_transpose": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_velocity_transpose_p",
        "_velocity_transpose_reference",
    ),
    "phydrax_articulated_body_velocity_transpose_general": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_velocity_transpose_general_p",
        "_velocity_transpose_reference",
    ),
    "phydrax_articulated_motion": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_motion_p",
        "_motion_reference",
    ),
    "phydrax_articulated_motion_general": (
        "phydrax.discretization.particle._articulated_kinematics",
        "_motion_general_p",
        "_motion_reference",
    ),
}


def _prop_articulated_sweeps(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Expand registered articulated tree operations through their owning references."""
    spec = _ARTICULATED_SWEEP_SPECS.get(eqn.primitive.name)
    if spec is None:
        raise NotImplementedError("Foreign articulated sweep primitive.")
    module_name, primitive_attr, reference_attr = spec
    module = sys.modules.get(module_name)
    owned = None if module is None else module.__dict__.get(primitive_attr)
    reference = None if module is None else module.__dict__.get(reference_attr)
    if eqn.primitive is not owned or not callable(reference):
        raise NotImplementedError("Foreign articulated sweep primitive.")
    _prop_reference(
        eqn,
        partial(reference, **eqn.params),
        state_indices,
        state_consts,
        state_bounds,
    )


def _prop_pgs_whitened(
    eqn: JaxprEqn,
    state_indices: StateIndices,
) -> None:
    """Propagate per-world conservative dependency masks for whitened PGS sweeps."""
    module = sys.modules.get("phydrax.applications.contact._pgs_mosaic")
    owned = None if module is None else module.__dict__.get("_pgs_whitened_p")
    if eqn.primitive is not owned:
        raise NotImplementedError("Foreign PGS whitened sweep primitive.")
    first_aval = eqn.outvars[0].aval if eqn.outvars else None
    if not isinstance(first_aval, ShapedArray) or first_aval.ndim < 1:
        _prop_conservative_fallback(eqn, state_indices)
        return
    worlds = first_aval.shape[0]
    if worlds <= 1:
        _prop_conservative_fallback(eqn, state_indices)
        return
    world_inputs: list[list[IndexSet]] = [[] for _ in range(worlds)]
    for invar in eqn.invars:
        in_sets = _index_sets(state_indices, invar)
        aval = invar.aval
        if isinstance(aval, ShapedArray) and aval.ndim >= 1 and aval.shape[0] == worlds:
            stride = len(in_sets) // worlds
            for world in range(worlds):
                world_inputs[world].extend(in_sets[world * stride : (world + 1) * stride])
        else:
            for world in range(worlds):
                world_inputs[world].extend(in_sets)
    for outvar in eqn.outvars:
        numel = _atom_numel(outvar)
        stride = numel // worlds
        combined: list[IndexSet] = []
        for world in range(worlds):
            combined.extend(_conservative_indices(world_inputs[world], stride))
        state_indices[outvar] = combined


def _prop_dispatch(
    eqn: JaxprEqn,
    state_indices: StateIndices,
    state_consts: StateConsts,
    state_bounds: StateBounds,
) -> None:
    """Propagate dependencies through a single equation.

    Keep this exhaustive scientific dispatch explicit despite its branch count:
    substantial propagation rules live in their owning handlers, and the final
    refusal must remain auditable rather than hidden in an open registry.
    """
    match eqn.primitive.name:
        case "argmax" | "argmin":
            _prop_argmax(eqn, state_indices, state_bounds)
        case "empty":
            # Allocation has no input dependencies, including nonempty shapes.
            _prop_zero_derivative(eqn, state_indices)
        # Zero derivative (piecewise constant, ∂f/∂x = 0 a.e.)
        case (
            "floor"  # ∂⌊x⌋/∂x = 0
            | "ceil"  # ∂⌈x⌉/∂x = 0
            | "round"  # ∂round(x)/∂x = 0
            | "is_finite"
            | "clz"
            | "population_count"
            | "not"
            | "shift_left"
            | "shift_right_arithmetic"
            | "shift_right_logical"
        ):
            _prop_zero_derivative(eqn, state_indices)
        case "reduce_and" | "reduce_or" | "reduce_xor":
            _prop_bitwise_reduce(eqn, state_indices, state_consts)
        case "sign":
            _prop_sign(eqn, state_indices)
        case "clamp":
            _prop_clamp(eqn, state_indices)
        case "eq" | "ne" | "lt_to" | "le_to":
            _prop_zero_derivative_const(eqn, state_indices, state_consts)
        case "lt":
            _prop_lt(eqn, state_indices, state_consts, state_bounds)
        case "le":
            _prop_le(eqn, state_indices, state_consts, state_bounds)
        case "gt":
            _prop_gt(eqn, state_indices, state_consts, state_bounds)
        case "ge":
            _prop_ge(eqn, state_indices, state_consts, state_bounds)
        case "and" | "or" | "xor":
            _prop_zero_derivative_const(eqn, state_indices, state_consts)
        case "jit" | "pjit" | "xla_call" | "named_call" | "remat2":
            _prop_nested_jaxpr(eqn, state_indices, state_consts, state_bounds, "jaxpr")
        case "slice":
            _prop_slice(eqn, state_indices, state_consts, state_bounds)
        case "pad":
            _prop_pad(eqn, state_indices)
        case "squeeze":
            _prop_squeeze(eqn, state_indices, state_consts, state_bounds)
        case "broadcast_in_dim":
            _prop_broadcast_in_dim(eqn, state_indices, state_consts, state_bounds)
        case "concatenate":
            _prop_concatenate(eqn, state_indices, state_consts, state_bounds)
        case "reshape":
            _prop_reshape(eqn, state_indices, state_consts, state_bounds)
        case "transpose":
            _prop_transpose(eqn, state_indices, state_consts)
        case "rev":
            _prop_rev(eqn, state_indices)
        case "integer_pow":
            _prop_integer_pow(eqn, state_indices, state_consts, state_bounds)
        case "mul":
            _prop_mul(eqn, state_indices, state_consts, state_bounds)
        case "max" | "min":
            # ∂max/∂x = 1 if x>y else 0, ∂max/∂y = 1 if y>x else 0;
            # ∂min/∂x = 1 if x<y else 0, ∂min/∂y = 1 if y<x else 0.
            _prop_min_max(eqn, state_indices, state_consts, state_bounds)
        case "add" | "add_any":
            _prop_add(eqn, state_indices, state_consts, state_bounds)
        case "sub":
            _prop_sub(eqn, state_indices, state_consts, state_bounds)
        case "div":
            _prop_div(eqn, state_indices, state_consts, state_bounds)
        # Binary elementwise with nonzero partials wrt both operands
        case (
            "pow"  # ∂(x^y)/∂x = y·x^(y-1), ∂(x^y)/∂y = x^y·ln(x)
            | "atan2"  # ∂atan2(y,x)/∂y = x/(x²+y²), ∂/∂x = -y/(x²+y²)
            | "rem"  # ∂(x mod y)/∂x = 1, ∂(x mod y)/∂y = -⌊x/y⌋
            | "nextafter"
            | "complex"
        ):
            _prop_binary_const(eqn, state_indices, state_consts)
        case "polygamma":
            # ∂ψₙ/∂n = 0 (n is integer order), ∂ψₙ/∂x = ψₙ₊₁(x).
            _prop_binary_const(
                eqn, state_indices, state_consts, is_der1_zero_globally=True
            )
        # Unary elementwise with nonzero derivative (diagonal Jacobian)
        case (
            "neg"  # ∂(-x)/∂x = -1
            | "exp"  # ∂eˣ/∂x = eˣ
            | "log"  # ∂log(x)/∂x = 1/x
            | "sin"  # ∂sin(x)/∂x = cos(x)
            | "cos"  # ∂cos(x)/∂x = -sin(x)
            | "tan"  # ∂tan(x)/∂x = sec²(x)
            | "sqrt"  # ∂√x/∂x = 1/(2√x)
            | "abs"  # ∂|x|/∂x = sign(x)
            | "sinh"  # ∂sinh(x)/∂x = cosh(x)
            | "cosh"  # ∂cosh(x)/∂x = sinh(x)
            | "tanh"  # ∂tanh(x)/∂x = sech²(x)
            | "log1p"  # ∂log(1+x)/∂x = 1/(1+x)
            | "expm1"  # ∂(eˣ-1)/∂x = eˣ
            | "acos"  # ∂arccos(x)/∂x = -1/√(1-x²)
            | "acosh"  # ∂arccosh(x)/∂x = 1/√(x²-1)
            | "asin"  # ∂arcsin(x)/∂x = 1/√(1-x²)
            | "asinh"  # ∂arcsinh(x)/∂x = 1/√(x²+1)
            | "atan"  # ∂arctan(x)/∂x = 1/(1+x²)
            | "atanh"  # ∂arctanh(x)/∂x = 1/(1-x²)
            | "cbrt"  # ∂x^(1/3)/∂x = 1/(3x^(2/3))
            | "conj"  # ∂conj(z)/∂z = 1 (Wirtinger)
            | "copy"  # ∂x/∂x = 1
            | "exp2"  # ∂2ˣ/∂x = 2ˣ·ln(2)
            | "logistic"  # ∂σ(x)/∂x = σ(x)(1-σ(x))
            | "real"  # ∂Re(z)/∂z = 1/2
            | "imag"  # ∂Im(z)/∂z = -i/2
            | "rsqrt"  # ∂(1/√x)/∂x = -1/(2x^(3/2))
            | "erf"  # ∂erf(x)/∂x = 2e^(-x²)/√π
            | "erfc"  # ∂erfc(x)/∂x = -2e^(-x²)/√π
            | "erf_inv"  # ∂erf⁻¹(x)/∂x = (√π/2)·exp(erf⁻¹(x)²)
            | "square"  # ∂x²/∂x = 2x
            | "digamma"  # ∂ψ(x)/∂x = ψ₁(x)
            | "lgamma"  # ∂log(Γ(x))/∂x = ψ(x)
            | "bessel_i0e"  # nonzero derivative
            | "bessel_i1e"  # nonzero derivative
        ):
            _prop_unary_elementwise(eqn, state_indices)
        case "regularized_incomplete_beta":
            _prop_ternary_elementwise(eqn, state_indices)
        case "polynomial":
            _prop_polynomial(eqn, state_indices)
        case "call_hi_primitive":
            _prop_stock_high(eqn, state_indices, state_consts, state_bounds)
        case (
            "phydrax_compensated_accumulate_linear"
            | "phydrax_compensated_accumulate_transpose"
        ):
            _prop_compensated(eqn, state_indices, state_consts, state_bounds)
        case "phydrax_apic_streaming_moments":
            _prop_streaming_moments(eqn, state_indices, state_consts, state_bounds)
        case (
            "phydrax_articulated_inertia_factor"
            | "phydrax_articulated_factor_solve"
            | "phydrax_articulated_force_reduction"
            | "phydrax_articulated_factor_blocks"
            | "phydrax_articulated_solve_blocks"
            | "phydrax_articulated_reduce_blocks"
            | "phydrax_articulated_poses"
            | "phydrax_articulated_body_velocity"
            | "phydrax_articulated_body_velocity_transpose"
            | "phydrax_articulated_motion"
            | "phydrax_articulated_poses_general"
            | "phydrax_articulated_body_velocity_general"
            | "phydrax_articulated_body_velocity_transpose_general"
            | "phydrax_articulated_motion_general"
        ):
            _prop_articulated_sweeps(eqn, state_indices, state_consts, state_bounds)
        case "phydrax_pgs_whitened_sweep":
            _prop_pgs_whitened(eqn, state_indices)
        case "phydrax_result_storage_reserve" | "phydrax_result_storage_publish":
            _prop_result_storage(eqn, state_indices, state_consts, state_bounds)
        case "reduce_sum" | "reduce_max" | "reduce_min" | "reduce_prod":
            _prop_reduce(eqn, state_indices)
        case (
            "convert_element_type"
            | "bitcast_convert_type"
            | "reduce_precision"
            | "stop_gradient"
        ):
            _prop_convert_element_type(eqn, state_indices, state_consts, state_bounds)
        case "conv_general_dilated":
            _prop_conv_general_dilated(eqn, state_indices)
        case "custom_jvp_call" | "custom_vjp_call":
            _prop_nested_jaxpr(
                eqn, state_indices, state_consts, state_bounds, "call_jaxpr"
            )
        case "gather":
            _prop_gather(eqn, state_indices, state_consts, state_bounds)
        case "scatter" | "scatter-add" | "scatter-mul" | "scatter-min" | "scatter-max":
            _prop_scatter(eqn, state_indices, state_consts, state_bounds)
        case "select_n":
            _prop_select_n(eqn, state_indices, state_consts, state_bounds)
        case "select_if_vmap":
            _prop_select_if_vmap(eqn, state_indices, state_consts)
        case "iota":
            _prop_iota(eqn, state_indices, state_consts)
        case (
            "random_seed"
            | "random_unwrap"
            | "random_wrap"
            | "random_split"
            | "random_fold_in"
            | "random_bits"
        ):
            _prop_random(eqn, state_indices)
        case "while":
            _prop_while(eqn, state_indices, state_consts, state_bounds, _prop_jaxpr)
        case "cond":
            _prop_cond(eqn, state_indices, state_consts, state_bounds, _prop_jaxpr)
        case "platform_index":
            _prop_platform_index(eqn, state_indices)
        case "dynamic_slice":
            _prop_dynamic_slice(eqn, state_indices, state_consts, state_bounds)
        case "dynamic_update_slice":
            _prop_dynamic_update_slice(eqn, state_indices, state_consts, state_bounds)
        case "top_k":
            _prop_top_k(eqn, state_indices)
        # TODO: add precise handlers for remaining control flow operators.
        # https://docs.jax.dev/en/latest/jax.lax.html#control-flow-operators
        case "scan":
            _prop_scan(eqn, state_indices, state_consts, state_bounds, _prop_jaxpr)
        case "dot_general":
            _prop_dot_general(eqn, state_indices, state_consts)
        case "split":
            _prop_split(eqn, state_indices)
        case "stack":
            _prop_stack(eqn, state_indices, state_consts)
        case "unstack":
            _prop_unstack(eqn, state_indices, state_consts)
        case "tile":
            _prop_tile(eqn, state_indices, state_consts)
        case "sort":
            _prop_sort(eqn, state_indices)
        case "cumsum" | "cumprod" | "cummax" | "cummin":
            _prop_cumsum(eqn, state_indices)
        case "qr":
            _prop_qr(eqn, state_indices)
        case "unvmap_any" | "unvmap_max":  # from Equinox
            _prop_unvmap(eqn, state_indices, state_consts)
        # Conservative fallback: all outputs depend on all inputs.
        case "nonbatchable" | "pure_callback" | "lu" | "cholesky" | "svd" | "eigh":
            _prop_conservative_fallback(eqn, state_indices)
        case _:
            _prop_throw_error(eqn, state_indices)


def _prop_iota(
    eqn: JaxprEqn, state_indices: StateIndices, state_consts: StateConsts
) -> None:
    """Iota generates a constant index array with no input dependencies.

    The output is fully determined by the parameters (shape, dtype, dimension),
    so all dependency sets are empty.
    We also track the concrete values for downstream gather/scatter precision.

    Jaxpr:
        invars: [] (no inputs)
        shape: output shape
        dtype: output dtype
        dimension: axis along which indices increase
    """
    shape = eqn.params["shape"]
    numel = int(np.prod(shape))
    store = _native_store(state_indices)
    if store is not None:
        _native_set_id(state_indices, eqn.outvars[0], store.empty(numel))
    else:
        state_indices[eqn.outvars[0]] = _empty_index_sets(numel)

    dtype = eqn.params["dtype"]
    dim = eqn.params["dimension"]
    state_consts[eqn.outvars[0]] = np.broadcast_to(
        np.arange(shape[dim], dtype=dtype).reshape(
            [shape[dim] if i == dim else 1 for i in range(len(shape))]
        ),
        shape,
    )


def _prop_conservative_fallback(eqn: JaxprEqn, state_indices: StateIndices) -> None:
    """Conservative fallback for primitives without precise handlers.

    Assumes worst-case: every output element may depend on every input element.
    This is correct but may overestimate sparsity (more nonzeros than necessary).

    Used for primitives without precise handlers.
    """
    store = _native_store(state_indices)
    if store is not None:
        input_ids = [_native_get_id(state_indices, invar) for invar in eqn.invars]
        for outvar in eqn.outvars:
            _native_set_id(
                state_indices,
                outvar,
                store.conservative(input_ids, _atom_numel(outvar)),
            )
        return
    all_inputs: list[IndexSet] = []
    for invar in eqn.invars:
        all_inputs.extend(_index_sets(state_indices, invar))
    for outvar in eqn.outvars:
        state_indices[outvar] = _conservative_indices(all_inputs, _atom_numel(outvar))


def _prop_throw_error(eqn: JaxprEqn, state_indices: StateIndices) -> None:
    """Raise an error for unknown primitives.

    This ensures we don't silently produce incorrect sparsity patterns.
    """
    msg = (
        f"No structural sparsity handler for primitive '{eqn.primitive.name}'. "
        "Report this unsupported JAX primitive to Phydrax."
    )
    raise NotImplementedError(msg)
