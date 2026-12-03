#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Exact admission of JAX's stock high-level operations in staged programs.

JAX stages ordinary ``jax.numpy`` operations such as ``searchsorted`` and
``ldexp`` as ``call_hi_primitive`` equations carrying a Python operation
object. Only the stock operation types listed here are admitted; any other
high-level payload is user/library-defined and fails closed, because its
derivative, batching and effect rules are not visible in the program.
"""

from __future__ import annotations

import functools
from types import FunctionType
from typing import Any, Literal, TypeAlias

import jax
from jax._src.hijax import call_hi_primitive_linearized_p, call_hi_primitive_p
from jax._src.lax.lax import _polynomial_lower
from jax._src.numpy.hijax import Nonzero, SearchSorted
from jax._src.numpy.ufuncs import Frexp, Ldexp
from jax.extend import core as jax_core


StockHighOperation: TypeAlias = Literal["searchsorted", "nonzero", "ldexp", "frexp"]

_STOCK_HIGH_OPERATIONS: dict[type, StockHighOperation] = {
    SearchSorted: "searchsorted",
    Nonzero: "nonzero",
    Ldexp: "ldexp",
    Frexp: "frexp",
}


def _admitted_kind(equation: jax_core.JaxprEqn, /) -> StockHighOperation | None:
    """Stock kind of a ``call_hi_primitive`` equation: exact type, no effects."""
    operation = equation.params["_prim"]
    if operation.effects:
        return None
    return _STOCK_HIGH_OPERATIONS.get(type(operation))


def is_opaque_high_operation(equation: jax_core.JaxprEqn, /) -> bool:
    """Whether an equation binds a high-level operation that is not admitted.

    Such an operation hides its program, derivative rules and effects in a
    Python object; walkers must refuse or isolate it, never treat it as a
    standard primitive. Linearized high-level applications are never admitted.
    """
    primitive = equation.primitive
    if primitive is call_hi_primitive_linearized_p:
        return True
    return primitive is call_hi_primitive_p and _admitted_kind(equation) is None


def stock_high_operation(equation: jax_core.JaxprEqn, /) -> StockHighOperation | None:
    """Return the stock operation a high-level equation binds.

    Returns ``None`` for equations that do not bind a high-level operation
    object. Any other operation type, effectful payload, or linearized
    high-level application raises ``TypeError``.
    """
    if is_opaque_high_operation(equation):
        if equation.primitive is call_hi_primitive_linearized_p:
            raise TypeError(
                "Linearized high-level JAX operation needs an explicit program owner."
            )
        operation_type = type(equation.params["_prim"])
        raise TypeError(
            "Unsupported or effectful high-level JAX operation "
            f"{operation_type.__module__}.{operation_type.__qualname__}."
        )
    if equation.primitive is not call_hi_primitive_p:
        return None
    return _admitted_kind(equation)


def stock_high_expansion(equation: jax_core.JaxprEqn, /) -> jax_core.ClosedJaxpr:
    """Trace an admitted stock operation's lowering over its flat input types.

    The expansion's flat inputs and outputs match the equation's. It is the
    executed low-level program, not a derivative rule: bitwise expansions
    such as ``ldexp`` have no useful derivatives of their own.
    """
    if stock_high_operation(equation) is None:
        raise TypeError(
            f"Equation {equation.primitive.name} is not a high-level JAX operation."
        )
    operation = equation.params["_prim"]

    def expanded(*flat_inputs: Any) -> list[Any]:
        inputs = jax.tree_util.tree_unflatten(operation.in_tree, flat_inputs)
        return jax.tree_util.tree_leaves(operation.expand(*inputs))

    return jax.make_jaxpr(expanded)(*operation.in_avals_flat)


def lowered_expansion(equation: jax_core.JaxprEqn, /) -> jax_core.ClosedJaxpr | None:
    """Executed low-level program of an operation whose lowering hides work.

    Stock high-level operations expand to their lowering; ``polynomial``
    expands to its Horner recurrence, which stacks broadcast coefficients and
    scans them once the term count exceeds the unroll threshold. ``None`` for
    every other equation; opaque high-level operations raise ``TypeError``.
    Resource estimates use this; it never replaces derivative or identity
    analysis.
    """
    if equation.primitive is jax.lax.polynomial_p:
        return jax.make_jaxpr(functools.partial(_polynomial_lower, **equation.params))(
            *(variable.aval for variable in equation.invars)
        )
    if stock_high_operation(equation) is None:
        return None
    return stock_high_expansion(equation)


def _closure_value(function: Any, name: str, /) -> Any:
    """Value captured by ``function`` under the free variable ``name``.

    Reads the closure cell directly; ``inspect.getclosurevars`` would also
    disassemble the bytecode to resolve globals, which dominates interval
    interpretation of every staged B-spline jet.
    """
    return function.__closure__[function.__code__.co_freevars.index(name)].cell_contents


def custom_jvp_rule_owner(thunk: Any, /) -> Any | None:
    """Rule owner (a wrapped function) of a staged ``custom_jvp_call`` thunk.

    Unwraps only JAX's own memoized ``jvp_jaxpr_fun`` protocol; the owner's
    ``f`` is the declared JVP rule and ``transforms`` its applied wrappers.
    A call re-bound from a staged equation (for example inside a traced
    ``jit`` body under ``vmap``) wraps the staged thunk in JAX's ``lift_jvp``
    rule, which is followed to the declared rule. Returns ``None`` for any
    other thunk.
    """
    function = getattr(thunk, "f", None)
    if (
        function is None
        or function.__module__ != "jax._src.interpreters.partial_eval"
        or function.__qualname__ != "_memoize.<locals>.memoized"
    ):
        return None
    memoized = _closure_value(function, "fn")
    owner = _closure_value(memoized, "jvp")
    rule = getattr(owner, "f", None)
    if (
        rule is not None
        and rule.__module__ == "jax._src.custom_derivatives"
        and rule.__qualname__ == "lift_jvp.<locals>.jvp"
    ):
        return custom_jvp_rule_owner(_closure_value(rule, "jvp_jaxpr_fun"))
    return owner


def _custom_vjp_thunk_step(thunk: Any, /) -> tuple[Literal["fwd", "dce"], Any] | None:
    """Unwrap one layer of JAX's memoized ``custom_vjp_call`` forward thunk.

    Returns ``("fwd", wrapped_fwd)`` for ``fwd_jaxpr_from_zeros``,
    ``("dce", (inner_thunk, used_outs))`` for ``dce_fwd_jaxpr_thunk``, or
    ``None`` for any foreign or unrecognized thunk.
    """
    function = getattr(thunk, "f", None)
    if (
        not isinstance(function, FunctionType)
        or function.__module__ != "jax._src.interpreters.partial_eval"
        or function.__qualname__ != "_memoize.<locals>.memoized"
    ):
        return None
    memoized = _closure_value(function, "fn")
    if not isinstance(memoized, FunctionType):
        return None
    if (
        memoized.__module__ == "jax._src.interpreters.partial_eval"
        and memoized.__qualname__
        == "DynamicJaxprTrace.process_custom_vjp_call.<locals>.fwd_jaxpr_from_zeros"
    ):
        return ("fwd", _closure_value(memoized, "fwd"))
    if (
        memoized.__module__ == "jax._src.custom_derivatives"
        and memoized.__qualname__ == "_custom_vjp_call_dce.<locals>.dce_fwd_jaxpr_thunk"
    ):
        return (
            "dce",
            (
                _closure_value(memoized, "fwd_jaxpr_thunk"),
                tuple(_closure_value(memoized, "used_outs")),
            ),
        )
    return None


def custom_vjp_rule_owner(thunk: Any, /) -> Any | None:
    """Rule owner (a wrapped function) of a staged ``custom_vjp_call`` thunk.

    Unwraps only JAX's own memoized ``fwd_jaxpr_thunk`` protocol; the owner's
    ``f`` is the declared forward rule and ``transforms`` its applied wrappers.
    A call re-bound from a staged equation (for example inside a traced
    ``jit`` or ``cond`` body under ``vmap``) wraps the staged thunk in JAX's
    ``lift_fwd`` rule, and dead-code elimination wraps it in
    ``dce_fwd_jaxpr_thunk``; both are followed to the declared rule. Returns
    ``None`` for any other thunk.
    """
    step = _custom_vjp_thunk_step(thunk)
    if step is None:
        return None
    kind, payload = step
    if kind == "dce":
        inner_thunk, _ = payload
        return custom_vjp_rule_owner(inner_thunk)
    owner = payload
    rule = getattr(owner, "f", None)
    if (
        isinstance(rule, FunctionType)
        and rule.__module__ == "jax._src.custom_derivatives"
        and rule.__qualname__ == "lift_fwd.<locals>.fwd"
    ):
        return custom_vjp_rule_owner(_closure_value(rule, "fwd_jaxpr_thunk"))
    return owner


__all__ = [
    "StockHighOperation",
    "custom_jvp_rule_owner",
    "custom_vjp_rule_owner",
    "is_opaque_high_operation",
    "lowered_expansion",
    "stock_high_expansion",
    "stock_high_operation",
]
