#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
from jax import Array
from jax.typing import DTypeLike

import phydrax.linalg as la
from phydrax.linalg.svd import SVDSolvePolicy
from phydrax.typing import PyTree

from ..._strict import StrictModule
from ...discretization.contact._interface import (
    ContactInterfaceKinematics,
    ContactInterfacePlan,
)
from ...discretization.contact._kinematics import ContactKinematicsEpoch
from ...typing import ConvertibleToArray
from ._closure import ContactClosurePlan, evaluate_contact_closure
from ._cone import (
    _elliptic_friction_diagonal,
    block_scale,
    certify_contact_cone_impulse,
    classify_contact_cone_branches,
    component_impulse_tolerances,
    component_scales,
    component_velocity_tolerances,
    contact_cone_numeric_revision_matches,
    contact_cone_result_is_certified,
    ContactBlockLaw,
    ContactConeBranch,
    ContactConeNumericRevision,
    ContactConeProgram,
    ContactConeResult,
)
from ._mortar import (
    evaluate_mortar_contact,
    MortarContactPlan,
    MortarContactState,
)
from ._route_state import ContactRouteState


class ContactDerivativeEvidence(StrictModule):
    """Branch qualification and refusal evidence of one contact derivative.

    ``primal_successful`` is the current certification of the differentiated
    primal (including stale-revision refusal); ``successful`` additionally
    requires branch qualification, a finite derivative and, for cone
    derivatives, a natively certified nonsingular fixed-branch Jacobian
    (``jacobian_regular``), a successful implicit linear solve and no friction
    derivative across a frictionless Coulomb boundary
    (``friction_boundary_refused``).
    """

    branch_margin: Array
    primal_successful: Array
    derivative_finite: Array
    branch_qualified: Array
    successful: Array
    source_id: str = eqx.field(static=True)
    numeric_revision: ContactConeNumericRevision | None = None
    route_keys: Array | None = None
    route_mask: Array | None = None
    branch_classification: Array | None = None
    branch_margins: Array | None = None
    linear_successful: Array | None = None
    jacobian_regular: Array | None = None
    regularity_margin: Array | None = None
    friction_boundary_refused: Array | None = None


class ContactClosureGapJVP(StrictModule):
    potential_tangent: Array
    traction_tangent: Array
    evidence: ContactDerivativeEvidence


class ContactClosureGapVJP(StrictModule):
    gap_cotangent: tuple[Array, ...]
    evidence: ContactDerivativeEvidence


def _replace_gaps(
    kinematics: ContactKinematicsEpoch, gaps: tuple[Array, ...], /
) -> ContactKinematicsEpoch:
    if len(gaps) != len(kinematics.batches):
        raise ValueError("Contact gap tuple does not match kinematics batches.")
    batches = tuple(
        eqx.tree_at(lambda value: value.gap, batch, gap)
        for batch, gap in zip(kinematics.batches, gaps, strict=True)
    )
    return eqx.tree_at(lambda value: value.batches, kinematics, batches)


def _closure_gap_outputs(
    plan: ContactClosurePlan,
    kinematics: ContactKinematicsEpoch,
    state: ContactRouteState,
    gaps: tuple[Array, ...],
) -> tuple[Array, Array]:
    replaced = _replace_gaps(kinematics, gaps)
    evaluation = evaluate_contact_closure(plan, replaced, state)
    traction = (
        jnp.concatenate(tuple(batch.normal.traction for batch in evaluation.batches))
        if evaluation.batches
        else jnp.empty((0,), dtype=state.accumulated_slip.dtype)
    )
    return evaluation.evidence.total_potential, traction


def _branch_evidence(
    kinematics: ContactKinematicsEpoch,
    derivative_values: PyTree[Array],
    primal_successful: ConvertibleToArray,
    source_id: str,
    margin_tolerance: float,
) -> ContactDerivativeEvidence:
    margins = []
    for batch in kinematics.batches:
        margins.append(
            jnp.min(
                jnp.where(
                    batch.valid,
                    jnp.minimum(jnp.abs(batch.gap), batch.feature_margin),
                    jnp.inf,
                ),
                initial=jnp.inf,
            )
        )
    branch_margin = (
        jnp.min(jnp.stack(tuple(margins))) if margins else jnp.asarray(jnp.inf)
    )
    leaves = jax.tree.leaves(derivative_values)
    finite = jnp.all(jnp.stack(tuple(jnp.all(jnp.isfinite(leaf)) for leaf in leaves)))
    qualified = branch_margin > margin_tolerance
    return ContactDerivativeEvidence(
        branch_margin,
        jnp.asarray(primal_successful),
        finite,
        qualified,
        jnp.asarray(primal_successful) & finite & qualified,
        source_id,
    )


def contact_closure_gap_jvp(
    plan: ContactClosurePlan,
    kinematics: ContactKinematicsEpoch,
    state: ContactRouteState,
    tangent_gaps: tuple[Array, ...],
    /,
    *,
    margin_tolerance: float = 1.0e-10,
) -> ContactClosureGapJVP:
    gaps = tuple(batch.gap for batch in kinematics.batches)
    if len(tangent_gaps) != len(gaps):
        raise ValueError("Contact tangent gap tuple has invalid length.")
    primal = evaluate_contact_closure(plan, kinematics, state)
    _, tangent = jax.jvp(
        lambda values: _closure_gap_outputs(plan, kinematics, state, values),
        (gaps,),
        (tangent_gaps,),
    )
    evidence = _branch_evidence(
        kinematics,
        tangent,
        primal.evidence.successful,
        plan.closure_id,
        margin_tolerance,
    )
    return ContactClosureGapJVP(tangent[0], tangent[1], evidence)


def contact_closure_gap_vjp(
    plan: ContactClosurePlan,
    kinematics: ContactKinematicsEpoch,
    state: ContactRouteState,
    potential_cotangent: Array,
    traction_cotangent: Array,
    /,
    *,
    margin_tolerance: float = 1.0e-10,
) -> ContactClosureGapVJP:
    gaps = tuple(batch.gap for batch in kinematics.batches)
    primal = evaluate_contact_closure(plan, kinematics, state)
    _, pullback = jax.vjp(
        lambda values: _closure_gap_outputs(plan, kinematics, state, values),
        gaps,
    )
    cotangent = pullback((potential_cotangent, traction_cotangent))[0]
    evidence = _branch_evidence(
        kinematics,
        cotangent,
        primal.evidence.successful,
        plan.closure_id,
        margin_tolerance,
    )
    return ContactClosureGapVJP(cotangent, evidence)


def _optional_parameter_array(
    argument: ConvertibleToArray | None,
    like: Array,
    dtype: DTypeLike,
    name: str,
    /,
) -> Array:
    """Validate one optional parameter array against ``like``."""

    if argument is None:
        return jnp.zeros_like(like)
    array = jnp.asarray(argument, dtype=dtype)
    if array.shape != like.shape:
        raise ValueError(f"{name} has invalid shape.")
    return array


def _parameter_arrays(
    program: ContactConeProgram,
    response_action: ConvertibleToArray | None,
    free_velocity: ConvertibleToArray | None,
    normal_bias: ConvertibleToArray | None,
    compliance: ConvertibleToArray | None,
    static_friction: ConvertibleToArray | None,
    dynamic_friction: ConvertibleToArray | None,
    adhesion: ConvertibleToArray | None = None,
    box_lower: ConvertibleToArray | None = None,
    box_upper: ConvertibleToArray | None = None,
    torsional_friction: ConvertibleToArray | None = None,
    rolling_friction: ConvertibleToArray | None = None,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array, Array, Array, Array]:
    """Validate structured parameter/action arrays against one cone program."""

    if not isinstance(program, ContactConeProgram):
        raise TypeError("program must be ContactConeProgram.")
    dtype = program.free_velocity.dtype
    return (
        _optional_parameter_array(
            response_action, program.free_velocity, dtype, "response_action"
        ),
        _optional_parameter_array(
            free_velocity, program.free_velocity, dtype, "free_velocity"
        ),
        _optional_parameter_array(normal_bias, program.normal_bias, dtype, "normal_bias"),
        _optional_parameter_array(compliance, program.compliance, dtype, "compliance"),
        _optional_parameter_array(
            static_friction, program.static_friction, dtype, "static_friction"
        ),
        _optional_parameter_array(
            dynamic_friction, program.dynamic_friction, dtype, "dynamic_friction"
        ),
        _optional_parameter_array(adhesion, program.adhesion, dtype, "adhesion"),
        _optional_parameter_array(box_lower, program.box_lower, dtype, "box_lower"),
        _optional_parameter_array(box_upper, program.box_upper, dtype, "box_upper"),
        _optional_parameter_array(
            torsional_friction,
            program.torsional_friction,
            dtype,
            "torsional_friction",
        ),
        _optional_parameter_array(
            rolling_friction, program.rolling_friction, dtype, "rolling_friction"
        ),
    )


class ContactConeTangent(StrictModule):
    """Structured parameter/action tangent of one cone program.

    ``response_action`` is the response tangent applied to the solution
    impulse, ``(dW) p*``.  Geometry and inertia parameters enter through it and
    through the free velocity computed by their owners.
    """

    response_action: Array
    free_velocity: Array
    normal_bias: Array
    compliance: Array
    static_friction: Array
    dynamic_friction: Array
    adhesion: Array
    box_lower: Array
    box_upper: Array
    torsional_friction: Array
    rolling_friction: Array

    def __init__(
        self,
        program: ContactConeProgram,
        /,
        *,
        response_action: ConvertibleToArray | None = None,
        free_velocity: ConvertibleToArray | None = None,
        normal_bias: ConvertibleToArray | None = None,
        compliance: ConvertibleToArray | None = None,
        static_friction: ConvertibleToArray | None = None,
        dynamic_friction: ConvertibleToArray | None = None,
        adhesion: ConvertibleToArray | None = None,
        box_lower: ConvertibleToArray | None = None,
        box_upper: ConvertibleToArray | None = None,
        torsional_friction: ConvertibleToArray | None = None,
        rolling_friction: ConvertibleToArray | None = None,
    ) -> None:
        (
            self.response_action,
            self.free_velocity,
            self.normal_bias,
            self.compliance,
            self.static_friction,
            self.dynamic_friction,
            self.adhesion,
            self.box_lower,
            self.box_upper,
            self.torsional_friction,
            self.rolling_friction,
        ) = _parameter_arrays(
            program,
            response_action,
            free_velocity,
            normal_bias,
            compliance,
            static_friction,
            dynamic_friction,
            adhesion,
            box_lower,
            box_upper,
            torsional_friction,
            rolling_friction,
        )


class ContactConeCotangent(StrictModule):
    """Structured parameter/action cotangent returned by the cone VJP.

    The ``response_action`` cotangent ``m`` represents ``dW -> m · (dW p*)``.
    Static friction does not enter fixed-branch equations; its cotangent is
    exactly zero on every admitted branch.  When ``friction_computed`` is
    ``False`` the friction cotangents (``static_friction``,
    ``dynamic_friction``, ``torsional_friction``, and ``rolling_friction``)
    were not requested and are ``None``.
    """

    response_action: Array
    free_velocity: Array
    normal_bias: Array
    compliance: Array
    static_friction: Array | None
    dynamic_friction: Array | None
    friction_computed: bool = eqx.field(static=True)
    adhesion: Array
    box_lower: Array
    box_upper: Array
    torsional_friction: Array | None
    rolling_friction: Array | None

    def __init__(
        self,
        program: ContactConeProgram,
        /,
        *,
        response_action: ConvertibleToArray | None = None,
        free_velocity: ConvertibleToArray | None = None,
        normal_bias: ConvertibleToArray | None = None,
        compliance: ConvertibleToArray | None = None,
        static_friction: ConvertibleToArray | None = None,
        dynamic_friction: ConvertibleToArray | None = None,
        friction_computed: bool = True,
        adhesion: ConvertibleToArray | None = None,
        box_lower: ConvertibleToArray | None = None,
        box_upper: ConvertibleToArray | None = None,
        torsional_friction: ConvertibleToArray | None = None,
        rolling_friction: ConvertibleToArray | None = None,
    ) -> None:
        computed = bool(friction_computed)
        if not computed and (
            static_friction is not None
            or dynamic_friction is not None
            or torsional_friction is not None
            or rolling_friction is not None
        ):
            raise ValueError("Uncomputed friction cotangents must be None.")
        (
            self.response_action,
            self.free_velocity,
            self.normal_bias,
            self.compliance,
            static,
            dynamic,
            self.adhesion,
            self.box_lower,
            self.box_upper,
            torsional,
            rolling,
        ) = _parameter_arrays(
            program,
            response_action,
            free_velocity,
            normal_bias,
            compliance,
            static_friction,
            dynamic_friction,
            adhesion,
            box_lower,
            box_upper,
            torsional_friction,
            rolling_friction,
        )
        self.static_friction = static if computed else None
        self.dynamic_friction = dynamic if computed else None
        self.torsional_friction = torsional if computed else None
        self.rolling_friction = rolling if computed else None
        self.friction_computed = computed


class ContactConeJVP(StrictModule):
    """Fixed-branch cone JVP: impulse tangent with derivative evidence.

    ``impulse_tangent`` is exactly zero unless ``evidence.successful``;
    ``cone_margin`` is the smallest block branch margin in certificate-tolerance
    units.
    """

    impulse_tangent: Array
    cone_margin: Array
    evidence: ContactDerivativeEvidence


class ContactConeVJP(StrictModule):
    """Fixed-branch cone VJP: structured parameter/action cotangent.

    ``cotangent`` is exactly zero unless ``evidence.successful``; ``cone_margin``
    is the smallest block branch margin in certificate-tolerance units.
    """

    cotangent: ContactConeCotangent
    cone_margin: Array
    evidence: ContactDerivativeEvidence


class ContactConeFixedBranch(StrictModule):
    """Fixed contact branch of one certified cone solution.

    Pure classification without linearization: per-block branch labels and
    margins, the congruent block and component scales, the active component
    mask, the contacting/sticking/sliding/frictionless-boundary/bilateral/box
    block masks, per-component box bound masks, active elliptic friction masks,
    block laws, characteristic lengths, and the current certification of the
    solve.
    """

    branch: Array
    margins: Array
    cone_margin: Array
    scale: Array
    mask: Array
    contacting: Array
    sticking: Array
    sliding: Array
    frictionless_boundary: Array
    certified: Array
    program_id: str = eqx.field(static=True)
    component_scale: Array
    characteristic_length: Array
    law: Array
    bilateral: Array
    box: Array
    box_lower_active: Array
    box_upper_active: Array
    elliptic_friction_active: Array


def _box_active_bounds(
    program: ContactConeProgram,
    impulse: Array,
    law_velocity: Array,
    mask: Array,
    /,
) -> tuple[Array, Array]:
    """Per-component strict lower and upper active bound masks for BOX blocks."""

    is_box = (program.layout.law == int(ContactBlockLaw.BOX)) & program.valid
    imp_tol = component_impulse_tolerances(program)
    vel_tol = component_velocity_tolerances(program)
    finite_lower = jnp.isfinite(program.box_lower)
    finite_upper = jnp.isfinite(program.box_upper)
    safe_lower = jnp.where(finite_lower, program.box_lower, 0.0)
    safe_upper = jnp.where(finite_upper, program.box_upper, 0.0)
    at_lower = mask & finite_lower & ((impulse - safe_lower) <= imp_tol)
    at_upper = mask & finite_upper & ((safe_upper - impulse) <= imp_tol)
    lower_active = is_box[:, None] & at_lower & (~at_upper) & (law_velocity > vel_tol)
    upper_active = is_box[:, None] & at_upper & (~at_lower) & (-law_velocity > vel_tol)
    return lower_active, upper_active


def _elliptic_active_friction_mask(program: ContactConeProgram, mask: Array, /) -> Array:
    """Per-component active frictional axes across columns ``1:``."""

    width = program.local_dimension
    if width <= 1:
        return jnp.empty((program.contact_count, 0), dtype=jnp.bool_)
    law_code = program.layout.law
    mu_static = _elliptic_friction_diagonal(
        width,
        law_code,
        program.static_friction,
        program.torsional_friction,
        program.rolling_friction,
    )
    mu_dynamic = _elliptic_friction_diagonal(
        width,
        law_code,
        program.dynamic_friction,
        program.torsional_friction,
        program.rolling_friction,
    )
    return mask[:, 1:] & ((mu_static > 0.0) | (mu_dynamic > 0.0))


def fix_contact_cone_branch(
    program: ContactConeProgram, result: ContactConeResult, /
) -> ContactConeFixedBranch:
    """Classify the fixed branch of ``result`` against the current ``program``."""

    if not isinstance(program, ContactConeProgram):
        raise TypeError("program must be ContactConeProgram.")
    if not isinstance(result, ContactConeResult):
        raise TypeError("result must be ContactConeResult.")
    certificate = certify_contact_cone_impulse(program, result.impulse)
    branch, margins = classify_contact_cone_branches(program, result.impulse, certificate)
    mask = program.layout.component_mask & program.valid[:, None]
    sliding = branch == int(ContactConeBranch.SLIDING)
    sticking = branch == int(ContactConeBranch.STICKING)
    frictionless = branch == int(ContactConeBranch.FRICTIONLESS_BOUNDARY)
    bilateral = branch == int(ContactConeBranch.BILATERAL_ACTIVE)
    box = (
        (branch == int(ContactConeBranch.BOX_INTERIOR))
        | (branch == int(ContactConeBranch.BOX_LOWER))
        | (branch == int(ContactConeBranch.BOX_UPPER))
        | (branch == int(ContactConeBranch.BOX_MIXED))
    )
    box_lower_active, box_upper_active = _box_active_bounds(
        program, result.impulse, certificate.law_velocity, mask
    )
    dtype = program.free_velocity.dtype
    length = program.certificate.characteristic_length.astype(dtype)[
        program.layout.unit_family
    ]
    return ContactConeFixedBranch(
        branch,
        margins,
        jnp.min(margins, initial=jnp.inf),
        block_scale(program),
        mask,
        sliding
        | sticking
        | (branch == int(ContactConeBranch.NORMAL_ACTIVE))
        | frictionless,
        sticking,
        sliding,
        frictionless,
        contact_cone_result_is_certified(program, result),
        program.program_id,
        component_scales(program),
        length,
        program.layout.law,
        bilateral,
        box,
        box_lower_active,
        box_upper_active,
        _elliptic_active_friction_mask(program, mask),
    )


def _unilateral_fixed_branch_residual(
    fixed: ContactConeFixedBranch,
    scaled_impulse: Array,
    scaled_law_velocity: Array,
    friction: Array,
    scaled_adhesion: Array,
    scaled_torsional: Array,
    scaled_rolling: Array,
    /,
) -> Array:
    """Fixed-branch residual for unilateral (Coulomb, normal-only, elliptic) blocks."""

    mask = fixed.mask
    width = scaled_impulse.shape[-1]
    is_coulomb = fixed.law == int(ContactBlockLaw.COULOMB)
    is_elliptic = (fixed.law == int(ContactBlockLaw.COULOMB_TORSIONAL)) | (
        fixed.law == int(ContactBlockLaw.COULOMB_SPATIAL)
    )
    normal_residual = jnp.where(
        fixed.contacting,
        scaled_law_velocity[:, 0],
        scaled_impulse[:, 0] + scaled_adhesion,
    )
    if width == 1:
        return normal_residual[:, None]
    argument = scaled_impulse - scaled_law_velocity
    shifted_arg_normal = argument[:, 0] + scaled_adhesion
    tangent = jnp.where(mask[:, 1:], argument[:, 1:], 0.0)
    tangent_sq = jnp.sum(tangent * tangent, axis=-1)
    has_tangent = is_coulomb & fixed.sliding & (tangent_sq > 0.0)
    safe_tangent_norm = jnp.where(
        has_tangent, jnp.sqrt(jnp.where(has_tangent, tangent_sq, 1.0)), 1.0
    )
    coulomb_boundary = (
        jnp.where(has_tangent, friction * shifted_arg_normal / safe_tangent_norm, 0.0)[
            :, None
        ]
        * tangent
    )
    sliding_residual = scaled_impulse[:, 1:] - coulomb_boundary
    if width >= 4:
        shifted_normal = scaled_impulse[:, 0] + scaled_adhesion
        d_mu = _elliptic_friction_diagonal(
            width,
            fixed.law,
            friction,
            scaled_torsional,
            scaled_rolling,
        )
        dw = jnp.where(mask[:, 1:], d_mu * scaled_law_velocity[:, 1:], 0.0)
        dw_sq = jnp.sum(dw * dw, axis=-1)
        has_dw = is_elliptic & fixed.sliding & (dw_sq > 0.0)
        safe_dw_norm = jnp.where(has_dw, jnp.sqrt(jnp.where(has_dw, dw_sq, 1.0)), 1.0)
        elliptic_sliding = (
            scaled_impulse[:, 1:]
            + jnp.where(has_dw, shifted_normal / safe_dw_norm, 0.0)[:, None]
            * (d_mu * d_mu)
            * scaled_law_velocity[:, 1:]
        )
        sliding_residual = jnp.where(
            is_elliptic[:, None], elliptic_sliding, sliding_residual
        )
    sticking_residual = jnp.where(
        is_elliptic[:, None] & (~fixed.elliptic_friction_active),
        scaled_impulse[:, 1:],
        scaled_law_velocity[:, 1:],
    )
    tangent_residual = jnp.where(
        fixed.sticking[:, None],
        sticking_residual,
        jnp.where(fixed.sliding[:, None], sliding_residual, scaled_impulse[:, 1:]),
    )
    return jnp.concatenate((normal_residual[:, None], tangent_residual), axis=-1)


def contact_cone_fixed_branch_residual(
    fixed: ContactConeFixedBranch,
    scaled_impulse: Array,
    scaled_law_velocity: Array,
    friction: Array,
    /,
    *,
    adhesion: ConvertibleToArray | None = None,
    box_lower: ConvertibleToArray | None = None,
    box_upper: ConvertibleToArray | None = None,
    torsional_friction: ConvertibleToArray | None = None,
    rolling_friction: ConvertibleToArray | None = None,
) -> Array:
    """Fixed-branch block law residual in scaled impulse/law-velocity variables.

    Contacting unilateral blocks impose a zero normal law velocity, separating
    unilateral blocks impose ``p_n + a = 0``, sticking blocks impose zero
    active frictional law velocity, Coulomb sliding blocks impose the dynamic
    Coulomb boundary map ``p_t = μ (a_n + a) a_t / |a_t|`` with ``a = p - w``,
    and elliptic torsional/spatial sliding blocks impose the maximum-dissipation
    normal-cone law ``p_f + ((p_n + a) / ||D_μ w_f||) D_μ^2 w_f = 0``.
    Bilateral blocks impose zero law velocity on all active components; box
    blocks impose ``p - l = 0`` on lower-pinned components, ``p - u = 0`` on
    upper-pinned components, and zero law velocity on interior components.
    Every padded or invalid component imposes ``p = 0``.
    """

    if not isinstance(fixed, ContactConeFixedBranch):
        raise TypeError("fixed must be ContactConeFixedBranch.")
    dtype = scaled_impulse.dtype
    count = scaled_impulse.shape[0]
    block_zeros = jnp.zeros((count,), dtype=dtype)
    comp_scale = fixed.component_scale.astype(dtype)
    length = fixed.characteristic_length.astype(dtype)
    scaled_adhesion = (
        block_zeros
        if adhesion is None
        else _optional_parameter_array(adhesion, block_zeros, dtype, "adhesion")
        / comp_scale[:, 0]
    )
    scaled_box_lower = (
        jnp.zeros_like(scaled_impulse)
        if box_lower is None
        else jnp.where(
            fixed.box_lower_active,
            _optional_parameter_array(box_lower, scaled_impulse, dtype, "box_lower"),
            0.0,
        )
        / comp_scale
    )
    scaled_box_upper = (
        jnp.zeros_like(scaled_impulse)
        if box_upper is None
        else jnp.where(
            fixed.box_upper_active,
            _optional_parameter_array(box_upper, scaled_impulse, dtype, "box_upper"),
            0.0,
        )
        / comp_scale
    )
    scaled_torsional = (
        block_zeros
        if torsional_friction is None
        else _optional_parameter_array(
            torsional_friction, block_zeros, dtype, "torsional_friction"
        )
        / length
    )
    scaled_rolling = (
        block_zeros
        if rolling_friction is None
        else _optional_parameter_array(
            rolling_friction, block_zeros, dtype, "rolling_friction"
        )
        / length
    )
    unilateral_value = _unilateral_fixed_branch_residual(
        fixed,
        scaled_impulse,
        scaled_law_velocity,
        friction,
        scaled_adhesion,
        scaled_torsional,
        scaled_rolling,
    )
    box_value = jnp.where(
        fixed.box_lower_active,
        scaled_impulse - scaled_box_lower,
        jnp.where(
            fixed.box_upper_active,
            scaled_impulse - scaled_box_upper,
            scaled_law_velocity,
        ),
    )
    value = jnp.where(
        fixed.bilateral[:, None],
        scaled_law_velocity,
        jnp.where(fixed.box[:, None], box_value, unilateral_value),
    )
    return jnp.where(fixed.mask, value, scaled_impulse)


class PreparedContactConeSensitivity(StrictModule):
    """One prepared fixed-branch linearization shared by every JVP and VJP.

    The preparation is bound to the exact numeric revision and impulse of the
    result it linearizes.  Reuse re-checks that binding and the current
    program revision on device; a stale preparation yields refused derivatives.
    Geometry admission and the margin requirement are reapplied from the
    arguments of every derivative call.

    ``regularity`` is the native rank certificate of the matrix-free
    fixed-branch Jacobian, computed only under the caller's explicit bounded
    ``SVDSolvePolicy``; ``jacobian_regular`` holds when that certificate proves
    full, locally fixed rank.  Without a certificate no derivative is admitted.
    """

    numeric_revision: ContactConeNumericRevision
    impulse: Array
    fixed_branch: ContactConeFixedBranch
    linearization: la.PreparedLinearization
    jacobian: la.AbstractLinearOperator
    regularity: la.RectangularRankCertificate | None
    jacobian_regular: Array
    regularity_margin: Array
    policy: la.LinearSolvePolicy
    program_id: str = eqx.field(static=True)


def prepare_contact_cone_sensitivity(
    program: ContactConeProgram,
    result: ContactConeResult,
    /,
    *,
    regularity: SVDSolvePolicy | None = None,
    linear_tolerance: float = 1.0e-12,
    linear_iterations: int = 400,
) -> PreparedContactConeSensitivity:
    """Classify the branch and prepare the fixed-branch residual linearization.

    ``regularity`` is an explicit bounded native SVD policy used by
    :func:`phydrax.linalg.certify_rectangular_rank` to prove that the
    fixed-branch Jacobian is nonsingular with a locally fixed rank.  With
    ``None``, or when the certificate does not prove full fixed rank (for
    example sticking blocks whose tangential response rows vanish, or
    duplicated support witnesses), every derivative is refused.  A successful
    single-right-hand-side Krylov solve is never taken as regularity evidence.
    """

    if not isinstance(program, ContactConeProgram):
        raise TypeError("program must be ContactConeProgram.")
    if not isinstance(result, ContactConeResult):
        raise TypeError("result must be ContactConeResult.")
    if regularity is not None and not isinstance(regularity, SVDSolvePolicy):
        raise TypeError("regularity must be SVDSolvePolicy or None.")
    fixed = fix_contact_cone_branch(program, result)
    comp_scale = fixed.component_scale
    dtype = program.free_velocity.dtype

    type _Point = tuple[Array, Array, Array, Array, Array, Array, Array, Array]

    def residual(point: _Point) -> Array:
        (
            scaled_impulse,
            law_free,
            friction,
            adhesion,
            box_lower,
            box_upper,
            torsional_friction,
            rolling_friction,
        ) = point
        impulse = comp_scale * scaled_impulse
        law = comp_scale * (
            program.response.mv(impulse) + program.compliance * impulse + law_free
        )
        return contact_cone_fixed_branch_residual(
            fixed,
            scaled_impulse,
            law,
            friction,
            adhesion=adhesion,
            box_lower=box_lower,
            box_upper=box_upper,
            torsional_friction=torsional_friction,
            rolling_friction=rolling_friction,
        )

    point: _Point = (
        result.impulse / comp_scale,
        program.law_free_velocity,
        program.dynamic_friction,
        program.adhesion,
        program.box_lower,
        program.box_upper,
        program.torsional_friction,
        program.rolling_friction,
    )
    linearization = la.prepare_linearization(residual, point)
    space = program.contact_space
    zero_law = jnp.zeros_like(program.law_free_velocity)
    zero_friction = jnp.zeros_like(program.dynamic_friction)
    zero_adhesion = jnp.zeros_like(program.adhesion)
    zero_box_lower = jnp.zeros_like(program.box_lower)
    zero_box_upper = jnp.zeros_like(program.box_upper)
    zero_torsional = jnp.zeros_like(program.torsional_friction)
    zero_rolling = jnp.zeros_like(program.rolling_friction)

    def jacobian_action(direction: Array) -> Array:
        return linearization.jvp(
            (
                direction,
                zero_law,
                zero_friction,
                zero_adhesion,
                zero_box_lower,
                zero_box_upper,
                zero_torsional,
                zero_rolling,
            )
        )

    def jacobian_transpose(direction: Array) -> Array:
        return linearization.vjp(direction)[0]

    jacobian = la.FunctionLinearOperator(
        jacobian_action,
        source=space,
        target=space,
        transpose_action=jacobian_transpose,
        operator_id=f"{program.program_id}/fixed-branch-jacobian",
    )
    if regularity is None:
        rank_certificate = None
        jacobian_regular = jnp.asarray(False)
        regularity_margin = jnp.asarray(jnp.nan, dtype=dtype)
    else:
        rank_certificate = la.certify_rectangular_rank(jacobian, regularity)
        jacobian_regular = rank_certificate.fixed_rank & (
            rank_certificate.rank == space.size
        )
        regularity_margin = (
            rank_certificate.gap_margin - rank_certificate.singular_value_error_bound
        ).astype(dtype)
    policy = la.LinearSolvePolicy(
        la.GMRES(),
        tolerance=la.TolerancePolicy(
            relative=float(linear_tolerance),
            absolute=0.0,
            max_steps=int(linear_iterations),
        ),
    )
    return PreparedContactConeSensitivity(
        result.evidence.numeric_revision,
        result.impulse,
        fixed,
        linearization,
        jacobian,
        rank_certificate,
        jacobian_regular,
        regularity_margin,
        policy,
        program.program_id,
    )


def contact_cone_fixed_branch_admitted(
    program: ContactConeProgram,
    fixed: ContactConeFixedBranch,
    /,
    *,
    margin_factor: float,
    friction_derivative: bool,
    geometry_admissible: ConvertibleToArray | None = None,
) -> Array:
    """Whether the fixed branch admits derivatives under current requirements.

    Requires the current certification of the solve, a classified branch for
    every valid block, geometry admission, a branch margin above
    ``margin_factor`` certificate tolerances, and, when ``friction_derivative``
    is requested, no frictionless Coulomb block in contact.  Jacobian
    regularity is a separate certificate.
    """

    if not isinstance(fixed, ContactConeFixedBranch):
        raise TypeError("fixed must be ContactConeFixedBranch.")
    if fixed.program_id != program.program_id:
        raise ValueError("Fixed branch belongs to another cone program.")
    admitted = fixed.certified & _qualified(
        program, fixed, margin_factor, geometry_admissible
    )
    if friction_derivative:
        admitted = admitted & ~jnp.any(_friction_boundary(program, fixed))
    return admitted


def _qualified(
    program: ContactConeProgram,
    fixed: ContactConeFixedBranch,
    margin_factor: float,
    geometry_admissible: ConvertibleToArray | None,
    /,
) -> Array:
    """Branch qualification from the current geometry and margin requirement."""

    factor = float(margin_factor)
    if not factor >= 0.0:
        raise ValueError("margin_factor must be nonnegative.")
    admissible = (
        jnp.ones(program.valid.shape, dtype=jnp.bool_)
        if geometry_admissible is None
        else jnp.asarray(geometry_admissible, dtype=jnp.bool_)
    )
    if admissible.shape != program.valid.shape:
        raise ValueError("geometry_admissible must have block shape.")
    classified = (~program.valid) | (fixed.branch != int(ContactConeBranch.UNCLASSIFIED))
    return (
        jnp.all(classified)
        & jnp.all((~program.valid) | admissible)
        & (fixed.cone_margin > factor)
    )


def _friction_boundary_masks(
    program: ContactConeProgram, fixed: ContactConeFixedBranch, /
) -> tuple[Array, Array, Array]:
    """Per-block tangential, torsional, and rolling zero-friction boundaries."""

    law = fixed.law
    is_coulomb = law == int(ContactBlockLaw.COULOMB)
    is_torsional = law == int(ContactBlockLaw.COULOMB_TORSIONAL)
    is_spatial = law == int(ContactBlockLaw.COULOMB_SPATIAL)
    active_contact = program.valid & fixed.contacting
    tangential = (
        active_contact
        & (is_coulomb | is_torsional | is_spatial)
        & (program.dynamic_friction == 0.0)
        & ((program.static_friction == 0.0) | fixed.sliding)
    )
    torsional = (
        active_contact & (is_torsional | is_spatial) & (program.torsional_friction == 0.0)
    )
    rolling = active_contact & is_spatial & (program.rolling_friction == 0.0)
    return tangential, torsional, rolling


def _friction_boundary(
    program: ContactConeProgram, fixed: ContactConeFixedBranch, /
) -> Array:
    """Valid contacting frictional blocks on any zero-friction parameter boundary."""

    tangential, torsional, rolling = _friction_boundary_masks(program, fixed)
    return (
        (program.valid & fixed.frictionless_boundary) | tangential | torsional | rolling
    )


def _derivative_evidence(
    program: ContactConeProgram,
    result: ContactConeResult,
    fixed: PreparedContactConeSensitivity,
    qualified: Array,
    finite: Array,
    linear_successful: Array,
    friction_boundary_refused: Array,
    /,
) -> ContactDerivativeEvidence:
    return ContactDerivativeEvidence(
        fixed.fixed_branch.cone_margin,
        fixed.fixed_branch.certified,
        finite,
        qualified,
        _admitted(fixed, qualified, friction_boundary_refused)
        & finite
        & linear_successful,
        program.program_id,
        numeric_revision=result.evidence.numeric_revision,
        route_keys=program.route_keys,
        route_mask=program.valid,
        branch_classification=fixed.fixed_branch.branch,
        branch_margins=fixed.fixed_branch.margins,
        linear_successful=linear_successful,
        jacobian_regular=fixed.jacobian_regular,
        regularity_margin=fixed.regularity_margin,
        friction_boundary_refused=friction_boundary_refused,
    )


def _admitted(
    fixed: PreparedContactConeSensitivity,
    qualified: Array,
    friction_boundary_refused: Array,
    /,
) -> Array:
    """Admission proven before any derivative action or linear solve runs."""

    return (
        fixed.fixed_branch.certified
        & qualified
        & fixed.jacobian_regular
        & ~friction_boundary_refused
    )


def _sensitivity(
    program: ContactConeProgram,
    result: ContactConeResult,
    sensitivity: PreparedContactConeSensitivity | None,
    regularity: SVDSolvePolicy | None,
    linear_tolerance: float,
    linear_iterations: int,
    /,
) -> PreparedContactConeSensitivity:
    if sensitivity is None:
        return prepare_contact_cone_sensitivity(
            program,
            result,
            regularity=regularity,
            linear_tolerance=linear_tolerance,
            linear_iterations=linear_iterations,
        )
    if not isinstance(sensitivity, PreparedContactConeSensitivity):
        raise TypeError("sensitivity must be PreparedContactConeSensitivity or None.")
    if regularity is not None:
        raise ValueError(
            "regularity is fixed when the sensitivity is prepared; omit it on reuse."
        )
    if sensitivity.program_id != program.program_id:
        raise ValueError("Prepared sensitivity belongs to another cone program.")
    revision_equal = eqx.tree_equal(
        sensitivity.numeric_revision, result.evidence.numeric_revision
    )
    impulse_comparable = (
        sensitivity.impulse.shape == result.impulse.shape
    ) and revision_equal is not False
    current = (
        contact_cone_numeric_revision_matches(program, result)
        & jnp.asarray(revision_equal)
        & (
            jnp.all(sensitivity.impulse == result.impulse)
            if impulse_comparable
            else jnp.asarray(False)
        )
    )
    return eqx.tree_at(
        lambda value: value.fixed_branch.certified,
        sensitivity,
        sensitivity.fixed_branch.certified & current,
    )


def contact_cone_solution_jvp(
    program: ContactConeProgram,
    result: ContactConeResult,
    tangent: ContactConeTangent,
    /,
    *,
    sensitivity: PreparedContactConeSensitivity | None = None,
    regularity: SVDSolvePolicy | None = None,
    margin_factor: float = 1.0,
    geometry_admissible: ConvertibleToArray | None = None,
    linear_tolerance: float = 1.0e-12,
    linear_iterations: int = 400,
) -> ContactConeJVP:
    """Differentiate a certified cone solution on its fixed contact branch.

    The implicit equation is the same block law as the primal; the Jacobian is
    applied matrix-free from one prepared linearization and solved with
    restarted GMRES.  A derivative is admitted only with a native regularity
    certificate of that Jacobian (``regularity`` when preparing here, or the
    one stored in ``sensitivity``).  Stale, uncertified, apex,
    stick/slip-boundary, geometrically inadmissible, insufficient-margin and
    unproven-regularity cases return a zero tangent with refusal evidence, as
    does a friction tangent on a frictionless Coulomb block in contact, whose
    friction derivative is one-sided.  ``margin_factor`` and
    ``geometry_admissible`` are applied on every call, including reuse.
    """

    if not isinstance(tangent, ContactConeTangent):
        raise TypeError("tangent must be ContactConeTangent.")
    fixed = _sensitivity(
        program,
        result,
        sensitivity,
        regularity,
        linear_tolerance,
        linear_iterations,
    )
    qualified = _qualified(
        program, fixed.fixed_branch, margin_factor, geometry_admissible
    )
    tan_boundary, tors_boundary, roll_boundary = _friction_boundary_masks(
        program, fixed.fixed_branch
    )
    full_boundary = program.valid & fixed.fixed_branch.frictionless_boundary
    friction_refused = jnp.any(
        (
            (full_boundary | tan_boundary)
            & ((tangent.dynamic_friction != 0.0) | (tangent.static_friction != 0.0))
        )
        | ((full_boundary | tors_boundary) & (tangent.torsional_friction != 0.0))
        | ((full_boundary | roll_boundary) & (tangent.rolling_friction != 0.0))
    )
    law_tangent = (
        (
            tangent.response_action
            + tangent.compliance * result.impulse
            + tangent.free_velocity
        )
        .at[:, 0]
        .add(tangent.normal_bias)
    )
    admitted = _admitted(fixed, qualified, friction_refused)

    def run(_: None) -> tuple[Array, Array]:
        parameter = fixed.linearization.jvp(
            (
                jnp.zeros_like(result.impulse),
                law_tangent,
                tangent.dynamic_friction,
                tangent.adhesion,
                tangent.box_lower,
                tangent.box_upper,
                tangent.torsional_friction,
                tangent.rolling_friction,
            )
        )
        solution = la.solve(
            la.LinearSystem(fixed.jacobian), -parameter, policy=fixed.policy
        )
        return (
            fixed.fixed_branch.component_scale * solution.value,
            jnp.asarray(solution.successful),
        )

    def skip(_: None) -> tuple[Array, Array]:
        return jnp.zeros_like(result.impulse), jnp.asarray(False)

    candidate, linear_successful = jax.lax.cond(admitted, run, skip, None)
    finite = jnp.all(jnp.isfinite(candidate))
    evidence = _derivative_evidence(
        program,
        result,
        fixed,
        qualified,
        finite,
        linear_successful,
        friction_refused,
    )
    return ContactConeJVP(
        jnp.where(evidence.successful, candidate, 0.0),
        fixed.fixed_branch.cone_margin,
        evidence,
    )


def contact_cone_solution_vjp(
    program: ContactConeProgram,
    result: ContactConeResult,
    impulse_cotangent: ConvertibleToArray,
    /,
    *,
    sensitivity: PreparedContactConeSensitivity | None = None,
    regularity: SVDSolvePolicy | None = None,
    margin_factor: float = 1.0,
    geometry_admissible: ConvertibleToArray | None = None,
    friction_cotangent: bool = True,
    linear_tolerance: float = 1.0e-12,
    linear_iterations: int = 400,
) -> ContactConeVJP:
    """Transpose of :func:`contact_cone_solution_jvp` from the same linearization.

    With ``friction_cotangent=True`` the friction cotangents are returned and
    the VJP is refused when a frictionless Coulomb block is in contact (its
    friction derivative is one-sided).  With ``False`` the friction cotangents
    are not computed and are ``None``.
    """

    fixed = _sensitivity(
        program,
        result,
        sensitivity,
        regularity,
        linear_tolerance,
        linear_iterations,
    )
    qualified = _qualified(
        program, fixed.fixed_branch, margin_factor, geometry_admissible
    )
    friction_refused = (
        jnp.any(_friction_boundary(program, fixed.fixed_branch))
        if friction_cotangent
        else jnp.asarray(False)
    )
    cotangent = jnp.asarray(impulse_cotangent, dtype=program.free_velocity.dtype)
    if cotangent.shape != result.impulse.shape:
        raise ValueError("impulse_cotangent must have the impulse shape.")
    admitted = _admitted(fixed, qualified, friction_refused)

    type _VJPValues = tuple[Array, Array, Array, Array, Array, Array, Array, Array]

    def run(_: None) -> _VJPValues:
        adjoint = la.solve(
            la.LinearSystem(la.transpose(fixed.jacobian)),
            fixed.fixed_branch.component_scale * cotangent,
            policy=fixed.policy,
        )
        (
            _,
            law_bar,
            friction_bar,
            adhesion_bar,
            box_lower_bar,
            box_upper_bar,
            torsional_bar,
            rolling_bar,
        ) = fixed.linearization.vjp(-adjoint.value)
        return (
            law_bar,
            friction_bar,
            adhesion_bar,
            box_lower_bar,
            box_upper_bar,
            torsional_bar,
            rolling_bar,
            jnp.asarray(adjoint.successful),
        )

    def skip(_: None) -> _VJPValues:
        return (
            jnp.zeros_like(program.law_free_velocity),
            jnp.zeros_like(program.dynamic_friction),
            jnp.zeros_like(program.adhesion),
            jnp.zeros_like(program.box_lower),
            jnp.zeros_like(program.box_upper),
            jnp.zeros_like(program.torsional_friction),
            jnp.zeros_like(program.rolling_friction),
            jnp.asarray(False),
        )

    (
        law_cotangent,
        friction_value,
        adhesion_value,
        box_lower_value,
        box_upper_value,
        torsional_value,
        rolling_value,
        linear_successful,
    ) = jax.lax.cond(admitted, run, skip, None)
    finite = (
        jnp.all(jnp.isfinite(law_cotangent))
        & jnp.all(jnp.isfinite(adhesion_value))
        & jnp.all(jnp.isfinite(box_lower_value))
        & jnp.all(jnp.isfinite(box_upper_value))
        & (
            (
                jnp.all(jnp.isfinite(friction_value))
                & jnp.all(jnp.isfinite(torsional_value))
                & jnp.all(jnp.isfinite(rolling_value))
            )
            if friction_cotangent
            else jnp.asarray(True)
        )
    )
    evidence = _derivative_evidence(
        program,
        result,
        fixed,
        qualified,
        finite,
        linear_successful,
        friction_refused,
    )
    accepted = evidence.successful
    law_cotangent = jnp.where(accepted, law_cotangent, 0.0)
    return ContactConeVJP(
        ContactConeCotangent(
            program,
            response_action=law_cotangent,
            free_velocity=law_cotangent,
            normal_bias=law_cotangent[:, 0],
            compliance=law_cotangent * result.impulse,
            dynamic_friction=(
                jnp.where(accepted, friction_value, 0.0) if friction_cotangent else None
            ),
            friction_computed=friction_cotangent,
            adhesion=jnp.where(accepted, adhesion_value, 0.0),
            box_lower=jnp.where(accepted, box_lower_value, 0.0),
            box_upper=jnp.where(accepted, box_upper_value, 0.0),
            torsional_friction=(
                jnp.where(accepted, torsional_value, 0.0) if friction_cotangent else None
            ),
            rolling_friction=(
                jnp.where(accepted, rolling_value, 0.0) if friction_cotangent else None
            ),
        ),
        fixed.fixed_branch.cone_margin,
        evidence,
    )


class MortarGapJVP(StrictModule):
    traction_tangent: Array
    evidence: ContactDerivativeEvidence


def mortar_gap_jvp(
    plan: MortarContactPlan,
    interface: ContactInterfacePlan,
    kinematics: ContactInterfaceKinematics,
    state: MortarContactState,
    tangent_gap: Array,
    /,
    *,
    margin_tolerance: float = 1.0e-10,
) -> MortarGapJVP:
    gap = kinematics.gap
    tangent = jnp.asarray(tangent_gap, dtype=gap.dtype)
    if tangent.shape != gap.shape:
        raise ValueError("Mortar tangent gap has invalid shape.")

    def traction(gap_value: Array) -> Array:
        changed = eqx.tree_at(lambda value: value.gap, kinematics, gap_value)
        return evaluate_mortar_contact(plan, interface, changed, state).traction

    primal = evaluate_mortar_contact(plan, interface, kinematics, state)
    _, traction_tangent = jax.jvp(traction, (gap,), (tangent,))
    margin = jnp.min(
        jnp.where(interface.valid, jnp.abs(gap), jnp.inf),
        initial=jnp.inf,
    )
    finite = jnp.all(jnp.isfinite(traction_tangent))
    evidence = ContactDerivativeEvidence(
        margin,
        primal.evidence.successful,
        finite,
        margin > margin_tolerance,
        primal.evidence.successful & finite & (margin > margin_tolerance),
        plan.plan_id,
    )
    return MortarGapJVP(traction_tangent, evidence)


__all__ = [
    "ContactClosureGapJVP",
    "ContactClosureGapVJP",
    "ContactConeCotangent",
    "ContactConeFixedBranch",
    "ContactConeJVP",
    "ContactConeTangent",
    "ContactConeVJP",
    "ContactDerivativeEvidence",
    "MortarGapJVP",
    "contact_closure_gap_jvp",
    "contact_closure_gap_vjp",
    "contact_cone_fixed_branch_admitted",
    "contact_cone_fixed_branch_residual",
    "contact_cone_solution_jvp",
    "contact_cone_solution_vjp",
    "mortar_gap_jvp",
    "fix_contact_cone_branch",
    "prepare_contact_cone_sensitivity",
    "PreparedContactConeSensitivity",
]
