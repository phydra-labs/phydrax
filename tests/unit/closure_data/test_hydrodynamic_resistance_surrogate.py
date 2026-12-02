#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for the leakage-safe SPD Cholesky 6x6 resistance surrogate."""

from __future__ import annotations

import math

import equinox as eqx
import hypothesis
import hypothesis.strategies as st
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest
from jax import Array

import phydrax as phx
import phydrax.geometry as geom
from phydrax._admissibility import AdmissibilityReason
from phydrax._identity import SemanticProvenance
from phydrax._model import FrozenModel
from phydrax._trainable import ExplicitFreeze, NonTrainableState
from phydrax.closure_data import (
    CholeskyResistanceFeatureExtractor,
    ClosureSample,
    ClosureSampleKey,
    hydrodynamic_resistance_numeric_revision,
    LeakageSafePartition,
    LeakageSafePartitionPlan,
    LearnedResistanceSurrogatePlan,
    pack_spd_cholesky_targets,
    PartitionAssignment,
    PreparedLearnedResistanceSurrogate,
    ResistanceSupportEnvelope,
    ResistanceSupportEvidence,
    TrainOnlyNormalizer,
    TubeBodyResistanceFeatures,
)
from phydrax.discretization.particle import (
    ParticleSetPlan,
    RigidBodySetPlan,
    RigidImplicitResistanceStepPlan,
)
from phydrax.nn.models import MLP, ModifiedMLP
from phydrax.nn.parameters import PositiveDefiniteTransform
from phydrax.operators.integral.layer_potential._confined_stokes3d import (
    PlaneWallBlakeKernel3D,
)
from phydrax.operators.integral.layer_potential._regularized_stokes3d import (
    rotate_resistance_6x6,
)
from phydrax.solver._stokes_hydrodynamics import (
    AbstractHydrodynamicResistancePlan,
    AnalyticalStokesResistancePlan,
    GrandResistanceResult,
    LubricatedHydrodynamicResistancePlan,
)


def _axis_angle_quaternion(axis: np.ndarray, angle: float) -> Array:
    unit = axis / float(np.linalg.norm(axis))
    half = 0.5 * angle
    s = math.sin(half)
    return jnp.asarray(
        (math.cos(half), unit[0] * s, unit[1] * s, unit[2] * s),
        dtype=jnp.float64,
    )


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> Array:
    unit = axis / float(np.linalg.norm(axis))
    ux, uy, uz = float(unit[0]), float(unit[1]), float(unit[2])
    c = math.cos(angle)
    s = math.sin(angle)
    omc = 1.0 - c
    mat = np.asarray(
        (
            (c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s),
            (uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s),
            (uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc),
        ),
        dtype=np.float64,
    )
    return jnp.asarray(mat, dtype=jnp.float64)


def _quat_multiply(left: Array, right: Array) -> Array:
    lw, lx, ly, lz = left[0], left[1], left[2], left[3]
    rw, rx, ry, rz = right[0], right[1], right[2], right[3]
    return jnp.stack(
        (
            lw * rw - lx * rx - ly * ry - lz * rz,
            lw * rx + lx * rw + ly * rz - lz * ry,
            lw * ry - lx * rz + ly * rw + lz * rx,
            lw * rz + lx * ry - ly * rx + lz * rw,
        )
    )


def _sample_key(index: int, *, case_prefix: str = "tube-case") -> ClosureSampleKey:
    return ClosureSampleKey(
        case_id=f"{case_prefix}-{index}",
        trajectory_id="traj-0",
        realization_id="real-0",
        time_block_id="block-0",
        time_index=0,
    )


def _fit_train_only_normalizer(
    samples: tuple[ClosureSample, ...],
    partition: LeakageSafePartition,
    /,
    *,
    feature_name: str,
    epsilon: float = 1.0e-8,
) -> TrainOnlyNormalizer:
    return TrainOnlyNormalizer.fit(
        samples,
        partition,
        feature_name=feature_name,
        epsilon=epsilon,
    )


def _fit_normalizer_and_partition(
    feature_rows: np.ndarray,
    *,
    schema_id: str = "tube-resistance-schema",
    feature_name: str = "tube-body-features",
    train_count: int | None = None,
) -> tuple[TrainOnlyNormalizer, LeakageSafePartition, tuple[ClosureSample, ...]]:
    n_rows = feature_rows.shape[0]
    n_train = max(1, n_rows - 2) if train_count is None else train_count
    samples = tuple(
        ClosureSample(
            jnp.asarray(feature_rows[idx], dtype=jnp.float64),
            _sample_key(idx),
            schema_id=schema_id,
        )
        for idx in range(n_rows)
    )
    plan = LeakageSafePartitionPlan(
        "case",
        train_fraction=0.6,
        validation_fraction=0.2,
        test_fraction=0.2,
        salt="hydrodynamic-resistance-test",
    )
    assignments = tuple(
        PartitionAssignment(
            sample_id=sample.sample_id,
            group_key=sample.key.group_key("case"),
            split="train"
            if idx < n_train
            else ("validation" if idx == n_train else "test"),
        )
        for idx, sample in enumerate(samples)
    )
    partition = LeakageSafePartition(plan, assignments)
    normalizer = _fit_train_only_normalizer(
        samples,
        partition,
        feature_name=feature_name,
        epsilon=1.0e-8,
    )
    return normalizer, partition, samples


def _build_tube_surrogate_fixture(
    *,
    tube_radius_m: float = 2.0e-3,
    reference_length_m: float = 2.5e-4,
    viscosity_pa_s: float = 1.0e-3,
    static_shape_features: tuple[float, ...] = (0.125, 2.4),
    static_shape_feature_names: tuple[str, ...] = ("radius_ratio", "aspect_ratio"),
    include_azimuthal: bool = False,
    includes_lubrication: bool = False,
    strict_support: bool = False,
    minimum_diagonal: float = 1.0e-5,
    tube_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
    tube_axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    key_seed: int = 11,
) -> tuple[
    LearnedResistanceSurrogatePlan,
    PreparedLearnedResistanceSurrogate,
    MLP,
    TubeBodyResistanceFeatures,
    LeakageSafePartition,
]:
    extractor = TubeBodyResistanceFeatures(
        tube_radius_m,
        tube_center=tube_center,
        tube_axis=tube_axis,
        static_shape_features=static_shape_features,
        static_shape_feature_names=static_shape_feature_names,
        include_azimuthal=include_azimuthal,
    )
    n_dyn = 5 if include_azimuthal else 3
    rng = np.random.default_rng(7)
    train_dyn = np.column_stack(
        (
            rng.uniform(0.05, 0.75, size=10),
            rng.uniform(-0.9, 0.9, size=10),
            rng.uniform(0.05, 0.95, size=10),
            *(
                (
                    rng.uniform(-0.8, 0.8, size=10),
                    rng.uniform(-0.8, 0.8, size=10),
                )
                if include_azimuthal
                else ()
            ),
        )
    )
    assert train_dyn.shape == (10, n_dyn)
    if static_shape_features:
        static_cols = np.broadcast_to(
            np.asarray(static_shape_features, dtype=np.float64)[None, :],
            (10, len(static_shape_features)),
        )
        rows = np.concatenate((train_dyn, static_cols), axis=1)
    else:
        rows = train_dyn

    normalizer, partition, _ = _fit_normalizer_and_partition(rows, train_count=8)
    lo_dyn = (0.0, -1.0, 0.0, -1.0, -1.0) if include_azimuthal else (0.0, -1.0, 0.0)
    hi_dyn = (0.85, 1.0, 1.0, 1.0, 1.0) if include_azimuthal else (0.85, 1.0, 1.0)
    lo = (*lo_dyn, *static_shape_features)
    hi = (*hi_dyn, *static_shape_features)
    envelope = ResistanceSupportEnvelope(
        feature_names=extractor.feature_names,
        lower_bounds=lo,
        upper_bounds=hi,
        maximum_reynolds=0.05,
        reference_length_m=reference_length_m,
        schema_id=normalizer.provenance.schema_id,
        normalizer_id=normalizer.normalizer_id,
        training_preparation_id="prep-tube-resistance-001",
    )
    plan = LearnedResistanceSurrogatePlan(
        normalizer,
        envelope,
        extractor,
        viscosity_pa_s=viscosity_pa_s,
        minimum_diagonal=minimum_diagonal,
        includes_lubrication=includes_lubrication,
        strict_support=strict_support,
    )
    model = MLP(
        in_size=envelope.feature_count,
        out_size=21,
        width_size=24,
        depth=2,
        activation=jax.nn.tanh,
        dtype=jnp.float64,
        key=jr.key(key_seed),
    )
    revision = hydrodynamic_resistance_numeric_revision(plan.semantic_id, model)
    prepared = plan.prepare(model, revision, model_artifact_id="surrogate-tube-001")
    return plan, prepared, model, extractor, partition


@pytest.mark.strict_jax
def test_pack_spd_cholesky_targets_round_trip_and_refusals() -> None:
    rng = np.random.default_rng(123)
    mu = 1.2e-3
    l_ref = 3.5e-4
    min_diag = 1.0e-5

    # Build diverse batched SPD matrices spanning small, medium, and large (> 25)
    # nondimensional Cholesky diagonals plus chiral translation-rotation coupling.
    mats: list[np.ndarray] = []
    for diag_scale in (2.0e-3, 1.5, 35.0):
        raw_l = np.tril(rng.normal(scale=0.35, size=(6, 6)))
        raw_diag = diag_scale * rng.uniform(0.8, 1.5, size=(6,)) + min_diag
        np.fill_diagonal(raw_l, raw_diag)
        r_nondim = raw_l @ raw_l.T
        scale_vec = np.asarray(
            (
                math.sqrt(mu * l_ref),
                math.sqrt(mu * l_ref),
                math.sqrt(mu * l_ref),
                math.sqrt(mu * l_ref**3),
                math.sqrt(mu * l_ref**3),
                math.sqrt(mu * l_ref**3),
            ),
            dtype=np.float64,
        )
        mats.append((scale_vec[:, None] * r_nondim) * scale_vec[None, :])

    batch = jnp.asarray(np.stack(mats, axis=0), dtype=jnp.float64)
    packed_batch = pack_spd_cholesky_targets(batch, mu, l_ref, minimum_diagonal=min_diag)
    assert packed_batch.shape == (3, 21)
    assert bool(jnp.all(jnp.isfinite(packed_batch)))

    transform = PositiveDefiniteTransform(minimum_diagonal=min_diag)
    factors = transform.factor(packed_batch)
    r_nondim_rec = jnp.matmul(
        factors,
        jnp.swapaxes(factors, -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    )
    scale_tt = mu * l_ref
    scale_tr = mu * (l_ref**2)
    scale_rr = mu * (l_ref**3)
    r_phys_rec = jnp.concatenate(
        (
            jnp.concatenate(
                (scale_tt * r_nondim_rec[:, :3, :3], scale_tr * r_nondim_rec[:, :3, 3:]),
                axis=-1,
            ),
            jnp.concatenate(
                (scale_tr * r_nondim_rec[:, 3:, :3], scale_rr * r_nondim_rec[:, 3:, 3:]),
                axis=-1,
            ),
        ),
        axis=-2,
    )
    np.testing.assert_allclose(
        np.asarray(r_phys_rec),
        np.asarray(batch),
        rtol=1.0e-13,
        atol=1.0e-22,
    )

    # Single unbatched (6, 6) matrix also packs to (21,) identically
    packed_single = pack_spd_cholesky_targets(batch[1], mu, l_ref, min_diag)
    assert packed_single.shape == (21,)
    np.testing.assert_allclose(
        np.asarray(packed_single), np.asarray(packed_batch[1]), rtol=1.0e-14, atol=1.0e-14
    )

    # Refusals: indefinite, asymmetric, nonfinite, wrong shape, diagonal below floor
    indefinite = batch[1].at[0, 0].set(-1.0)
    with pytest.raises(ValueError, match="strictly symmetric positive definite"):
        pack_spd_cholesky_targets(indefinite, mu, l_ref, min_diag)

    asymmetric = batch[1].at[0, 3].set(batch[1, 0, 3] + 5.0 * scale_tr)
    with pytest.raises(ValueError, match="symmetry_tolerance"):
        pack_spd_cholesky_targets(asymmetric, mu, l_ref, min_diag)

    nonfinite = batch[1].at[2, 2].set(jnp.nan)
    with pytest.raises(ValueError, match="finite"):
        pack_spd_cholesky_targets(nonfinite, mu, l_ref, min_diag)

    with pytest.raises(ValueError, match=r"trailing shape \(6, 6\)"):
        pack_spd_cholesky_targets(jnp.eye(5, dtype=jnp.float64), mu, l_ref, min_diag)

    tiny_diag = jnp.diag(
        jnp.asarray(
            (1.0e-12 * scale_tt,) * 3 + (1.0e-12 * scale_rr,) * 3,
            dtype=jnp.float64,
        )
    )
    with pytest.raises(ValueError, match="minimum_diagonal"):
        pack_spd_cholesky_targets(tiny_diag, mu, l_ref, minimum_diagonal=1.0e-4)


@pytest.mark.strict_jax
@hypothesis.settings(max_examples=20, deadline=None)
@hypothesis.given(
    seed=st.integers(min_value=0, max_value=500),
    radial_frac=st.floats(min_value=0.0, max_value=0.8),
    azimuth=st.floats(min_value=-math.pi, max_value=math.pi),
    axial=st.floats(min_value=-0.05, max_value=0.05),
    tilt_angle=st.floats(min_value=0.0, max_value=math.pi),
    yaw_angle=st.floats(min_value=-math.pi, max_value=math.pi),
)
def test_spd_guarantee_across_random_mlp_weights_and_hypothesis_draws(
    seed: int,
    radial_frac: float,
    azimuth: float,
    axial: float,
    tilt_angle: float,
    yaw_angle: float,
) -> None:
    tube_r = 2.0e-3
    plan, _, _, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r,
        key_seed=1,
    )
    model = MLP(
        in_size=plan.support.feature_count,
        out_size=21,
        width_size=16,
        depth=2,
        activation=jax.nn.tanh,
        dtype=jnp.float64,
        key=jr.key(seed),
    )
    pos = jnp.asarray(
        (
            radial_frac * tube_r * math.cos(azimuth),
            radial_frac * tube_r * math.sin(azimuth),
            axial,
        ),
        dtype=jnp.float64,
    )
    q_tilt = _axis_angle_quaternion(np.asarray((0.0, 1.0, 0.0)), tilt_angle)
    q_yaw = _axis_angle_quaternion(np.asarray((0.0, 0.0, 1.0)), yaw_angle)
    quat = _quat_multiply(q_yaw, q_tilt)

    result, evidence = plan.predict_with_evidence(model, pos, quat)
    assert isinstance(result, GrandResistanceResult)
    assert isinstance(evidence, ResistanceSupportEvidence)
    assert bool(result.is_spd)
    assert float(result.symmetry_defect) < 1.0e-14
    assert float(result.min_eigenvalue) > 0.0
    assert float(evidence.min_cholesky_diagonal) >= plan.minimum_diagonal
    assert bool(evidence.within_support)
    assert bool(evidence.finite)
    assert bool(evidence.successful)
    assert bool(result.admissibility.globally_eligible)


@pytest.mark.strict_jax
def test_modified_mlp_also_guarantees_strict_spd() -> None:
    plan, _, _, _, _ = _build_tube_surrogate_fixture()
    mod_mlp = ModifiedMLP(
        in_size=plan.support.feature_count,
        out_size=21,
        width_size=16,
        depth=2,
        activation=jax.nn.tanh,
        key=jr.key(42),
    )
    rev = hydrodynamic_resistance_numeric_revision(plan.semantic_id, mod_mlp)
    prepared = plan.prepare(mod_mlp, rev, model_artifact_id="mod-mlp-artifact")
    pos = jnp.asarray((4.0e-4, -3.0e-4, 1.0e-3), dtype=jnp.float64)
    quat = _axis_angle_quaternion(np.asarray((1.0, 1.0, 0.0)), 0.7)
    res, ev = prepared.evaluate_with_evidence(pos, quat)
    assert bool(res.is_spd)
    assert float(res.symmetry_defect) < 1.0e-14
    assert bool(ev.successful)
    assert ev.model_artifact_id == "mod-mlp-artifact"


@pytest.mark.strict_jax
@pytest.mark.parametrize("include_azimuthal", [False, True], ids=["base", "azimuthal"])
def test_tube_frame_covariance_and_axial_translation_invariance(
    include_azimuthal: bool,
) -> None:
    tube_center = (1.5e-3, -0.8e-3, 0.4e-3)
    tube_axis_raw = np.asarray((1.0, 2.0, 3.0), dtype=np.float64)
    tube_axis_unit = tube_axis_raw / float(np.linalg.norm(tube_axis_raw))
    tube_r = 2.5e-3

    _, prepared, _, extractor, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r,
        tube_center=tube_center,
        tube_axis=(1.0, 2.0, 3.0),
        include_azimuthal=include_azimuthal,
        key_seed=19,
    )
    center_arr = jnp.asarray(tube_center, dtype=jnp.float64)
    axis_arr = jnp.asarray(tube_axis_unit, dtype=jnp.float64)
    e1 = extractor.tube_e1
    e2 = jnp.cross(axis_arr, e1)

    # Test all three canonical frame branches:
    #   1) off-axis tilted, 2) on-axis tilted, 3) on-axis aligned with tube axis
    q_align_axis = _axis_angle_quaternion(
        np.cross(np.asarray((0.0, 0.0, 1.0)), tube_axis_unit),
        math.acos(float(tube_axis_unit[2])),
    )
    poses = (
        (
            center_arr + 0.45 * tube_r * e1 - 0.25 * tube_r * e2 + 0.002 * axis_arr,
            _axis_angle_quaternion(np.asarray((0.3, -0.7, 0.6)), 1.15),
        ),
        (
            center_arr + 0.001 * axis_arr,
            _axis_angle_quaternion(np.asarray((0.6, 0.2, -0.4)), 0.85),
        ),
        (
            center_arr - 0.003 * axis_arr,
            q_align_axis,
        ),
    )

    for pos, quat in poses:
        base_res = prepared.evaluate(pos, quat)
        base_feat, _ = extractor(pos, quat)
        assert bool(base_res.is_spd)

        # Axial translation invariance
        pos_shifted = pos + 0.015 * axis_arr
        shifted_res = prepared.evaluate(pos_shifted, quat)
        np.testing.assert_allclose(
            np.asarray(shifted_res.resistance_6x6),
            np.asarray(base_res.resistance_6x6),
            rtol=1.0e-13,
            atol=1.0e-18,
        )

        # Exact SO(2) covariance under arbitrary rotations about tube_axis
        for phi in (0.63, -1.72, 2.51):
            u_phi = _axis_angle_matrix(tube_axis_unit, phi)
            q_phi = _axis_angle_quaternion(tube_axis_unit, phi)
            pos_rot = center_arr + jnp.matmul(
                u_phi, pos - center_arr, precision=jax.lax.Precision.HIGHEST
            )
            quat_rot = _quat_multiply(q_phi, quat)

            rot_feat, _ = extractor(pos_rot, quat_rot)
            np.testing.assert_allclose(
                np.asarray(rot_feat),
                np.asarray(base_feat),
                rtol=1.0e-13,
                atol=1.0e-14,
            )

            rot_res = prepared.evaluate(pos_rot, quat_rot)
            expected_r = rotate_resistance_6x6(base_res.resistance_6x6, u_phi)
            np.testing.assert_allclose(
                np.asarray(rot_res.resistance_6x6),
                np.asarray(expected_r),
                rtol=1.0e-13,
                atol=1.0e-18,
            )

    # Rotation-matrix orientation input agrees identically with quaternion input
    pos0, quat0 = poses[0]
    from phydrax.discretization.particle._rigid_body import quaternion_rotation_matrix

    rot_mat0 = quaternion_rotation_matrix(quat0)
    res_q = prepared.evaluate(pos0, quat0)
    res_m = prepared.evaluate(pos0, rot_mat0)
    np.testing.assert_allclose(
        np.asarray(res_m.resistance_6x6),
        np.asarray(res_q.resistance_6x6),
        rtol=1.0e-13,
        atol=1.0e-18,
    )


@pytest.mark.strict_jax
def test_plain_array_returning_feature_extractor_uses_body_frame_covariance() -> None:
    def _body_only_features(position: Array, orientation: Array) -> Array:
        del orientation
        r_sq = jnp.sum(position * position)
        return jnp.stack((jnp.sqrt(r_sq + jnp.asarray(1.0e-12, dtype=position.dtype)),))

    assert isinstance(_body_only_features, CholeskyResistanceFeatureExtractor)
    rows = np.asarray(((0.0,), (0.2,), (0.4,), (0.6,), (0.8,)), dtype=np.float64)
    normalizer, _, _ = _fit_normalizer_and_partition(rows, train_count=4)
    envelope = ResistanceSupportEnvelope(
        feature_names=("radial_distance",),
        lower_bounds=(0.0,),
        upper_bounds=(1.0,),
        maximum_reynolds=0.1,
        reference_length_m=1.0,
        schema_id=normalizer.provenance.schema_id,
        normalizer_id=normalizer.normalizer_id,
        training_preparation_id="prep-body-frame",
    )
    plan = LearnedResistanceSurrogatePlan(
        normalizer,
        envelope,
        _body_only_features,
        viscosity_pa_s=1.0,
    )
    model = MLP(
        in_size=1,
        out_size=21,
        width_size=8,
        depth=1,
        dtype=jnp.float64,
        key=jr.key(3),
    )
    rev = hydrodynamic_resistance_numeric_revision(plan.semantic_id, model)
    prepared = plan.prepare(model, rev, model_artifact_id="body-frame-001")

    pos = jnp.asarray((0.3, 0.0, 0.0), dtype=jnp.float64)
    q_id = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    q_rot = _axis_angle_quaternion(np.asarray((1.0, 2.0, -1.0)), 1.2)
    r_mat = _axis_angle_matrix(np.asarray((1.0, 2.0, -1.0)), 1.2)

    res_id = prepared.evaluate(pos, q_id)
    res_rot = prepared.evaluate(pos, q_rot)
    np.testing.assert_allclose(
        np.asarray(res_rot.resistance_6x6),
        np.asarray(rotate_resistance_6x6(res_id.resistance_6x6, r_mat)),
        rtol=1.0e-13,
        atol=1.0e-14,
    )


@pytest.mark.strict_jax
def test_out_of_support_clamping_nonfinite_guards_and_strict_mode() -> None:
    tube_r = 2.0e-3
    plan, prepared, model, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r, strict_support=False
    )
    quat = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)

    # 1. Out-of-support radial position (rho / R = 1.25 > 0.85)
    pos_out = jnp.asarray((1.25 * tube_r, 0.0, 0.0), dtype=jnp.float64)
    res_out, ev_out = prepared.evaluate_with_evidence(pos_out, quat)
    assert bool(jnp.all(jnp.isfinite(res_out.resistance_6x6)))
    assert bool(res_out.is_spd)
    assert not bool(ev_out.within_support)
    assert bool(ev_out.finite)
    assert not bool(ev_out.successful)
    assert float(ev_out.min_margin) < -0.35
    assert not bool(res_out.admissibility.globally_eligible)
    assert (
        int(res_out.admissibility.reason_bits) & int(AdmissibilityReason.OUTSIDE_SUPPORT)
    ) != 0

    # Verify out-of-support clamping actually fed normalized zeros (normalizer.mean)
    # to the network rather than extrapolating at rho/R = 1.25!
    zero_norm_out = model(jnp.zeros((plan.support.feature_count,), dtype=jnp.float64))
    mean_factor = PositiveDefiniteTransform(
        minimum_diagonal=plan.minimum_diagonal
    ).factor(zero_norm_out)
    mean_nondim = jnp.matmul(
        mean_factor,
        jnp.swapaxes(mean_factor, -1, -2),
        precision=jax.lax.Precision.HIGHEST,
    )
    mu = plan.viscosity_pa_s
    l_ref = plan.support.reference_length_m
    expected_clamped = jnp.concatenate(
        (
            jnp.concatenate(
                (
                    (mu * l_ref) * mean_nondim[:3, :3],
                    (mu * l_ref**2) * mean_nondim[:3, 3:],
                ),
                axis=1,
            ),
            jnp.concatenate(
                (
                    (mu * l_ref**2) * mean_nondim[3:, :3],
                    (mu * l_ref**3) * mean_nondim[3:, 3:],
                ),
                axis=1,
            ),
        ),
        axis=0,
    )
    # At pos_out = (+x, 0, 0) in a z-axis tube, Q_frame == I_3!
    np.testing.assert_allclose(
        np.asarray(res_out.resistance_6x6),
        np.asarray(expected_clamped),
        rtol=1.0e-14,
        atol=1.0e-22,
    )

    # Invalid derivatives outside support are poisoned to NaN (never fake zero)
    grad_out = jax.grad(lambda p: jnp.sum(prepared.evaluate(p, quat).resistance_6x6))(
        pos_out
    )
    assert bool(jnp.all(jnp.isnan(grad_out)))

    # 2. Nonfinite position still prevents NaN leakage into resistance_6x6
    pos_nan = jnp.asarray((jnp.nan, 0.0, 0.0), dtype=jnp.float64)
    res_nan, ev_nan = prepared.evaluate_with_evidence(pos_nan, quat)
    assert bool(jnp.all(jnp.isfinite(res_nan.resistance_6x6)))
    assert bool(res_nan.is_spd)
    assert not bool(ev_nan.finite)
    assert not bool(ev_nan.within_support)
    assert not bool(ev_nan.successful)
    assert (
        int(res_nan.admissibility.reason_bits) & int(AdmissibilityReason.NONFINITE)
    ) != 0

    # 3. Corrupted nonfinite model output is caught cleanly without NaN leakage
    corrupted = eqx.tree_at(
        lambda m: m.layers[-1].bias,
        model,
        jnp.full((21,), jnp.nan, dtype=jnp.float64),
    )
    pos_in = jnp.asarray((0.3 * tube_r, 0.0, 0.0), dtype=jnp.float64)
    res_bad, ev_bad = plan.predict_with_evidence(corrupted, pos_in, quat)
    assert bool(jnp.all(jnp.isfinite(res_bad.resistance_6x6)))
    assert not bool(ev_bad.model_output_finite)
    assert not bool(ev_bad.finite)
    assert not bool(ev_bad.successful)
    assert (
        int(res_bad.admissibility.reason_bits) & int(AdmissibilityReason.NONFINITE)
    ) != 0

    # 4. strict_support=True succeeds inside support and refuses outside (eager & jit)
    _, strict_prepared, _, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r, strict_support=True
    )
    jit_eval = eqx.filter_jit(strict_prepared.evaluate)
    res_ok = jit_eval(pos_in, quat)
    assert bool(res_ok.is_spd)
    assert bool(res_ok.admissibility.globally_eligible)

    with pytest.raises(eqx.EquinoxRuntimeError, match="outside declared support"):
        jax.block_until_ready(strict_prepared.evaluate(pos_out, quat).resistance_6x6)

    with pytest.raises(eqx.EquinoxRuntimeError, match="outside declared support"):
        jax.block_until_ready(jit_eval(pos_out, quat).resistance_6x6)

    with pytest.raises(
        (eqx.EquinoxRuntimeError, jax.errors.JaxRuntimeError),
        match="outside declared support",
    ):
        jax.block_until_ready(
            jax.jit(lambda p, q: strict_prepared.evaluate(p, q))(
                pos_out, quat
            ).resistance_6x6
        )


@pytest.mark.strict_jax
def test_numeric_revision_provenance_roles_and_contract_refusals() -> None:
    plan, prepared, model, extractor, _ = _build_tube_surrogate_fixture()

    # Roles & contract validation
    assert isinstance(prepared, AbstractHydrodynamicResistancePlan)
    assert isinstance(prepared, ExplicitFreeze)
    assert isinstance(prepared, NonTrainableState)
    assert isinstance(prepared.model, FrozenModel)
    phx.require_parameter_roles(plan, context="surrogate-plan")
    phx.require_parameter_roles(prepared, context="prepared-surrogate")
    phx.typing.validate(plan.support)
    phx.typing.validate(extractor)
    pos_in = jnp.asarray((4.0e-4, 0.0, 0.0), dtype=jnp.float64)
    quat = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    _, evidence = prepared.evaluate_with_evidence(pos_in, quat)
    phx.typing.validate(evidence)

    # NumericRevision mismatch: different weights
    other_model = MLP(
        in_size=plan.support.feature_count,
        out_size=21,
        width_size=24,
        depth=2,
        activation=jax.nn.tanh,
        dtype=jnp.float64,
        key=jr.key(99),
    )
    stale_rev = hydrodynamic_resistance_numeric_revision(plan.semantic_id, other_model)
    with pytest.raises(ValueError, match="Numeric revision"):
        plan.prepare(model, stale_rev, model_artifact_id="stale-weights")

    # NumericRevision mismatch: different semantic provenance
    wrong_sem = SemanticProvenance({"kind": "other-resistance-semantics"})
    wrong_sem_rev = hydrodynamic_resistance_numeric_revision(wrong_sem, model)
    with pytest.raises(ValueError, match="Numeric revision"):
        plan.prepare(model, wrong_sem_rev, model_artifact_id="wrong-sem")

    # Direct PreparedLearnedResistanceSurrogate constructor also enforces revision
    with pytest.raises(ValueError, match="numeric revision"):
        PreparedLearnedResistanceSurrogate(
            FrozenModel(model),
            stale_rev,
            plan,
            model_artifact_id="direct-stale",
        )

    # Wrong model sizes refused
    wrong_out_model = MLP(
        in_size=plan.support.feature_count,
        out_size=6,
        width_size=8,
        depth=1,
        dtype=jnp.float64,
        key=jr.key(5),
    )
    with pytest.raises(ValueError, match="->21"):
        plan.prepare(
            wrong_out_model,
            hydrodynamic_resistance_numeric_revision(plan.semantic_id, wrong_out_model),
            model_artifact_id="bad-out",
        )

    # Support envelope validation refusals
    with pytest.raises(ValueError, match="lower_bounds <= upper_bounds"):
        ResistanceSupportEnvelope(
            feature_names=("a", "b"),
            lower_bounds=(1.0, 0.0),
            upper_bounds=(0.5, 1.0),
            maximum_reynolds=0.1,
            reference_length_m=1.0e-3,
            schema_id="s",
            normalizer_id="n",
            training_preparation_id="p",
        )
    with pytest.raises(ValueError, match="reference_length_m"):
        ResistanceSupportEnvelope(
            feature_names=("a",),
            lower_bounds=(0.0,),
            upper_bounds=(1.0,),
            maximum_reynolds=0.1,
            reference_length_m=0.0,
            schema_id="s",
            normalizer_id="n",
            training_preparation_id="p",
        )
    with pytest.raises(ValueError, match="maximum_reynolds"):
        ResistanceSupportEnvelope(
            feature_names=("a",),
            lower_bounds=(0.0,),
            upper_bounds=(1.0,),
            maximum_reynolds=-0.1,
            reference_length_m=1.0e-3,
            schema_id="s",
            normalizer_id="n",
            training_preparation_id="p",
        )

    # Mismatched normalizer refused by LearnedResistanceSurrogatePlan
    counterfeit_norm = TrainOnlyNormalizer(
        plan.normalizer.mean + 0.5,
        plan.normalizer.scale,
        plan.normalizer.provenance,
        epsilon=plan.normalizer.epsilon,
    )
    with pytest.raises(ValueError, match="normalizer_id"):
        LearnedResistanceSurrogatePlan(
            counterfeit_norm,
            plan.support,
            extractor,
            viscosity_pa_s=plan.viscosity_pa_s,
        )


@pytest.mark.strict_jax
def test_lubrication_composition_double_count_refusal_background_and_step() -> None:
    mu = 1.0e-3
    a = 2.5e-4
    tube_r = 2.0e-3
    _, base_surrogate, _, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r,
        reference_length_m=a,
        viscosity_pa_s=mu,
        includes_lubrication=False,
    )
    _, lub_included_surrogate, _, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r,
        reference_length_m=a,
        viscosity_pa_s=mu,
        includes_lubrication=True,
    )

    wall = PlaneWallBlakeKernel3D(
        jnp.asarray((0.0, 0.0, 0.0), dtype=jnp.float64),
        jnp.asarray((0.0, 0.0, 1.0), dtype=jnp.float64),
    )

    # Double-lubrication refusal when surrogate already includes lubrication
    with pytest.raises(ValueError, match="already includes lubrication"):
        LubricatedHydrodynamicResistancePlan(
            lub_included_surrogate,
            wall,
            effective_radius_m=a,
            viscosity=mu,
            cutoff_gap_m=0.25 * a,
            minimum_gap_m=1.0e-4 * a,
            blend_width_m=0.05 * a,
        )

    # Non-lubricated surrogate composes cleanly with LubricatedHydrodynamicResistancePlan
    lumen = geom.VesselLumen("straight-cylinder", radius=tube_r, axis=(0.0, 0.0, 1.0))
    lub_plan = LubricatedHydrodynamicResistancePlan(
        base_surrogate,
        lumen,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=0.3 * a,
        minimum_gap_m=1.0e-4 * a,
        blend_width_m=0.05 * a,
    )
    assert lub_plan.includes_lubrication is True
    phx.require_parameter_roles(lub_plan, context="lubricated-surrogate")

    # Near wall inside support (rho / tube_r = (tube_r - a - delta) / tube_r ~ 0.87 -> use larger cutoff)
    lub_plan_wide = LubricatedHydrodynamicResistancePlan(
        base_surrogate,
        lumen,
        effective_radius_m=a,
        viscosity=mu,
        cutoff_gap_m=1.0 * a,
        minimum_gap_m=1.0e-4 * a,
        blend_width_m=0.1 * a,
    )
    pos_near = jnp.asarray((tube_r - 1.5 * a, 0.0, 0.0), dtype=jnp.float64)
    quat = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64)
    res_base = base_surrogate.evaluate(pos_near, quat)
    res_lub = lub_plan_wide.evaluate(pos_near, quat)
    assert bool(res_lub.is_spd)
    assert bool(res_lub.admissibility.globally_eligible)
    # Normal squeeze lubrication increases radial x-drag strictly above base surrogate
    assert float(res_lub.resistance_6x6[0, 0]) > float(res_base.resistance_6x6[0, 0])

    # Background velocity flow: exact Galilean invariance & solid-body rotation
    u0 = jnp.asarray((0.02, -0.01, 0.05), dtype=jnp.float64)
    res_uniform = base_surrogate.evaluate(
        pos_near, quat, background_velocity_fn=lambda _x: u0
    )
    expected_uniform = res_uniform.resistance_6x6 @ jnp.concatenate(
        (u0, jnp.zeros((3,), dtype=jnp.float64))
    )
    np.testing.assert_allclose(
        np.asarray(res_uniform.background_wrench_6),
        np.asarray(expected_uniform),
        rtol=1.0e-13,
        atol=1.0e-22,
    )

    omega0 = jnp.asarray((0.3, -0.2, 0.7), dtype=jnp.float64)
    res_rot_bg = base_surrogate.evaluate(
        pos_near, quat, background_velocity_fn=lambda x: jnp.cross(omega0, x)
    )
    expected_rot_bg = res_rot_bg.resistance_6x6 @ jnp.concatenate(
        (jnp.cross(omega0, pos_near), omega0)
    )
    np.testing.assert_allclose(
        np.asarray(res_rot_bg.background_wrench_6),
        np.asarray(expected_rot_bg),
        rtol=1.0e-13,
        atol=1.0e-22,
    )

    # Direct integration with RigidImplicitResistanceStepPlan (overdamped mobility step)
    particles = ParticleSetPlan(
        jnp.asarray((0,), dtype=jnp.int32),
        jnp.asarray((1.0e-9,), dtype=jnp.float64),
        ambient_dimension=3,
    ).prepare()
    bodies = RigidBodySetPlan(
        jnp.asarray((0,), dtype=jnp.int32),
        jnp.asarray((np.eye(3, dtype=np.float64) * 1.0e-15,), dtype=jnp.float64),
    ).prepare(particles)
    step_plan = RigidImplicitResistanceStepPlan(bodies, regime="overdamped")
    kin = bodies.kinematics(
        pos_near[None, :],
        jnp.zeros((1, 3), dtype=jnp.float64),
        quat[None, :],
        jnp.zeros((1, 3), dtype=jnp.float64),
    )
    load = bodies.load(
        jnp.asarray(((0.0, 0.0, 1.0e-9),), dtype=jnp.float64),
        jnp.asarray(((0.0, 0.0, 1.0e-12),), dtype=jnp.float64),
    )
    step_res = step_plan.step(
        kin,
        res_lub.resistance_6x6[None, :, :],
        jnp.asarray(1.0e-3, dtype=jnp.float64),
        external_load=load,
        background_wrench=res_lub.background_wrench_6[None, :],
    )
    assert bool(step_res.admissibility.globally_eligible)
    assert bool(jnp.all(jnp.isfinite(step_res.kinematics.position)))


@pytest.mark.strict_jax
def test_resistance_surrogate_pose_derivatives_match_finite_differences() -> None:
    tube_r = 2.0e-3
    l_ref = 3.0e-4
    mu = 1.0e-3
    _, prepared, _, _, _ = _build_tube_surrogate_fixture(
        tube_radius_m=tube_r,
        reference_length_m=l_ref,
        viscosity_pa_s=mu,
        static_shape_features=(),
        static_shape_feature_names=(),
    )

    pos0 = jnp.asarray((5.0e-4, -3.5e-4, 2.0e-4), dtype=jnp.float64)
    quat0 = _axis_angle_quaternion(np.asarray((0.4, -0.5, 0.7)), 0.8)

    def _loss_pose(p: Array, q: Array) -> Array:
        res = prepared.evaluate(p, q)
        return jnp.sum(res.resistance_6x6 * res.resistance_6x6)

    jac_pos = jax.jacfwd(lambda p: prepared.evaluate(p, quat0).resistance_6x6)(pos0)
    assert jac_pos.shape == (6, 6, 3)
    assert bool(jnp.all(jnp.isfinite(jac_pos)))

    grad_pos = jax.grad(lambda p: _loss_pose(p, quat0))(pos0)
    grad_quat = jax.grad(lambda q: _loss_pose(pos0, q))(quat0)
    assert bool(jnp.all(jnp.isfinite(grad_pos)))
    assert bool(jnp.all(jnp.isfinite(grad_quat)))

    eps_p = 1.0e-7
    fd_pos = np.zeros((3,), dtype=np.float64)
    for idx in range(3):
        delta = jnp.zeros((3,), dtype=jnp.float64).at[idx].set(eps_p)
        fd_pos[idx] = float(
            _loss_pose(pos0 + delta, quat0) - _loss_pose(pos0 - delta, quat0)
        ) / (2.0 * eps_p)
    np.testing.assert_allclose(np.asarray(grad_pos), fd_pos, rtol=1.0e-5, atol=1.0e-18)

    eps_q = 1.0e-6
    fd_quat = np.zeros((4,), dtype=np.float64)
    for idx in range(4):
        delta = jnp.zeros((4,), dtype=jnp.float64).at[idx].set(eps_q)
        fd_quat[idx] = float(
            _loss_pose(pos0, quat0 + delta) - _loss_pose(pos0, quat0 - delta)
        ) / (2.0 * eps_q)
    np.testing.assert_allclose(np.asarray(grad_quat), fd_quat, rtol=1.0e-5, atol=1.0e-18)

    # On-axis (rho == 0) derivatives remain finite (no 0/0 NaN)
    pos_axis = jnp.asarray((0.0, 0.0, 1.0e-4), dtype=jnp.float64)
    grad_axis_p, grad_axis_q = jax.grad(_loss_pose, argnums=(0, 1))(pos_axis, quat0)
    assert bool(jnp.all(jnp.isfinite(grad_axis_p)))
    assert bool(jnp.all(jnp.isfinite(grad_axis_q)))


@pytest.mark.strict_jax
def test_resistance_surrogate_cholesky_training_preserves_partition_provenance() -> None:
    tube_r = 2.0e-3
    l_ref = 3.0e-4
    mu = 1.0e-3
    extractor = TubeBodyResistanceFeatures(
        tube_r, static_shape_features=(), static_shape_feature_names=()
    )
    spheroid = AnalyticalStokesResistancePlan(
        "spheroid",
        viscosity=mu,
        semi_axis_parallel=1.5 * l_ref,
        semi_axis_perpendicular=0.75 * l_ref,
    )
    rng = np.random.default_rng(2026)
    positions_np = np.column_stack(
        (
            rng.uniform(0.1 * tube_r, 0.65 * tube_r, size=10),
            rng.uniform(-0.2 * tube_r, 0.2 * tube_r, size=10),
            rng.uniform(-0.002, 0.002, size=10),
        )
    )
    quats_list = [
        _axis_angle_quaternion(rng.normal(size=3), float(rng.uniform(0.2, 2.5)))
        for _ in range(10)
    ]

    raw_feats_list = []
    canonical_r_list = []
    for idx in range(10):
        p_i = jnp.asarray(positions_np[idx], dtype=jnp.float64)
        q_i = quats_list[idx]
        f_i, q_frame_i = extractor(p_i, q_i)
        r_world_i = spheroid.evaluate(p_i, q_i).resistance_6x6
        r_canon_i = rotate_resistance_6x6(r_world_i, q_frame_i.T)
        raw_feats_list.append(np.asarray(f_i))
        canonical_r_list.append(np.asarray(r_canon_i))

    feat_mat = np.stack(raw_feats_list, axis=0)
    r_canon_batch = jnp.asarray(np.stack(canonical_r_list, axis=0), dtype=jnp.float64)
    targets = pack_spd_cholesky_targets(r_canon_batch, mu, l_ref, minimum_diagonal=1.0e-5)

    feat_norm, partition, feat_samples = _fit_normalizer_and_partition(
        feat_mat, train_count=8
    )
    # Build matching target samples sharing exact partition assignments
    target_samples = tuple(
        ClosureSample(targets[idx], feat_samples[idx].key, schema_id="cholesky-targets")
        for idx in range(10)
    )
    target_assignments = tuple(
        PartitionAssignment(
            sample_id=target_samples[idx].sample_id,
            group_key=target_samples[idx].key.group_key("case"),
            split=partition.assignment_for(feat_samples[idx].sample_id).split,
        )
        for idx in range(10)
    )
    target_partition = LeakageSafePartition(partition.plan, target_assignments)
    # Use shared partition ID check refusal test first
    with pytest.raises(ValueError, match="partition provenance"):
        bad_out_norm = _fit_train_only_normalizer(
            target_samples,
            target_partition,
            feature_name="cholesky-21",
            epsilon=1.0e-8,
        )
        env_tmp = ResistanceSupportEnvelope(
            feature_names=extractor.feature_names,
            lower_bounds=(0.0, -1.0, 0.0),
            upper_bounds=(0.85, 1.0, 1.0),
            maximum_reynolds=0.05,
            reference_length_m=l_ref,
            schema_id=feat_norm.provenance.schema_id,
            normalizer_id=feat_norm.normalizer_id,
            training_preparation_id="prep-check",
        )
        LearnedResistanceSurrogatePlan(
            feat_norm,
            env_tmp,
            extractor,
            viscosity_pa_s=mu,
            cholesky_output_normalizer=bad_out_norm,
        )

    # Fit output normalizer strictly on the SAME leakage-safe partition
    combined_assignments = (*partition.assignments, *target_assignments)
    joint_partition = LeakageSafePartition(partition.plan, combined_assignments)
    joint_feat_norm = _fit_train_only_normalizer(
        feat_samples, joint_partition, feature_name="tube-features", epsilon=1.0e-8
    )
    joint_out_norm = _fit_train_only_normalizer(
        target_samples, joint_partition, feature_name="cholesky-targets", epsilon=1.0e-8
    )
    # Verify holdout samples never leaked into either normalizer
    assert len(joint_feat_norm.provenance.training_sample_ids) == 8
    assert len(joint_out_norm.provenance.training_sample_ids) == 8
    assert feat_samples[8].sample_id not in joint_feat_norm.provenance.training_sample_ids
    assert (
        target_samples[9].sample_id not in joint_out_norm.provenance.training_sample_ids
    )

    train_envelope = ResistanceSupportEnvelope(
        feature_names=extractor.feature_names,
        lower_bounds=(0.0, -1.0, 0.0),
        upper_bounds=(0.85, 1.0, 1.0),
        maximum_reynolds=0.05,
        reference_length_m=l_ref,
        schema_id=joint_feat_norm.provenance.schema_id,
        normalizer_id=joint_feat_norm.normalizer_id,
        training_preparation_id="prep-trained-spheroid",
    )
    train_plan = LearnedResistanceSurrogatePlan(
        joint_feat_norm,
        train_envelope,
        extractor,
        viscosity_pa_s=mu,
        cholesky_output_normalizer=joint_out_norm,
        minimum_diagonal=1.0e-5,
    )

    train_pos = jnp.asarray(positions_np[:8], dtype=jnp.float64)
    train_quats = jnp.stack(quats_list[:8], axis=0)
    train_r_world = jnp.stack(
        [
            spheroid.evaluate(train_pos[i], train_quats[i]).resistance_6x6
            for i in range(8)
        ],
        axis=0,
    )
    scale_ref = jnp.asarray(mu * l_ref, dtype=jnp.float64)

    def _train_loss(live_model: MLP) -> Array:
        def _single(p: Array, q: Array, r_ref: Array) -> Array:
            pred_res, _ = train_plan.predict_with_evidence(live_model, p, q)
            diff = (pred_res.resistance_6x6 - r_ref) / scale_ref
            return jnp.mean(diff * diff)

        return jnp.mean(jax.vmap(_single)(train_pos, train_quats, train_r_world))

    live = MLP(
        in_size=3,
        out_size=21,
        width_size=16,
        depth=2,
        activation=jax.nn.tanh,
        dtype=jnp.float64,
        key=jr.key(77),
    )
    loss_initial, grads_initial = eqx.filter_value_and_grad(_train_loss)(live)
    assert bool(jnp.isfinite(loss_initial))
    assert any(
        bool(jnp.any(leaf != 0.0))
        for leaf in jax.tree.leaves(grads_initial)
        if eqx.is_array(leaf)
    )

    lr = jnp.asarray(0.05, dtype=jnp.float64)
    for _ in range(8):
        _, grads = eqx.filter_value_and_grad(_train_loss)(live)
        updates = jax.tree.map(
            lambda g: -lr * g if eqx.is_array(g) else None,
            grads,
            is_leaf=eqx.is_array,
        )
        live = eqx.apply_updates(live, updates)
    loss_final = _train_loss(live)
    assert float(loss_final) < float(loss_initial)

    # Freeze trained model with matching NumericRevision and verify exact output parity
    trained_rev = hydrodynamic_resistance_numeric_revision(train_plan.semantic_id, live)
    frozen_surrogate = train_plan.prepare(
        live, trained_rev, model_artifact_id="trained-spheroid-001"
    )
    pred_live, _ = train_plan.predict_with_evidence(live, train_pos[0], train_quats[0])
    pred_frozen = frozen_surrogate.evaluate(train_pos[0], train_quats[0])
    np.testing.assert_array_equal(
        np.asarray(pred_frozen.resistance_6x6),
        np.asarray(pred_live.resistance_6x6),
    )
    assert bool(pred_frozen.is_spd)


@pytest.mark.strict_jax
def test_tube_body_resistance_features_microfluidic_float32_radial_frame_alignment() -> (
    None
):
    """C4: Microfluidic tube (R = 20 um) keeps exact radial frame & SO(2) in float32."""
    tube_r = 2.0e-5
    extractor = TubeBodyResistanceFeatures(
        tube_r,
        tube_center=(0.0, 0.0, 0.0),
        tube_axis=(0.0, 0.0, 1.0),
        include_azimuthal=True,
    )
    quat_id = jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float32)

    # At rho = 7 um (rho/R = 0.35), old tol = 64 * eps * max(R, 1) = 7.63e-6 m wrongly
    # treated the body as on-axis and snapped e1 to tube_e1 regardless of azimuth.
    for angle in (0.0, 0.5 * math.pi, math.pi, -0.75 * math.pi):
        pos = jnp.asarray(
            (7.0e-6 * math.cos(angle), 7.0e-6 * math.sin(angle), 1.5e-5),
            dtype=jnp.float32,
        )
        raw_feats, q_frame = extractor(pos, quat_id)
        expected_e1 = np.asarray(
            (math.cos(angle), math.sin(angle), 0.0), dtype=np.float32
        )
        expected_e2 = np.asarray(
            (-math.sin(angle), math.cos(angle), 0.0), dtype=np.float32
        )
        np.testing.assert_allclose(
            np.asarray(q_frame[:, 0]), expected_e1, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            np.asarray(q_frame[:, 1]), expected_e2, rtol=1.0e-6, atol=1.0e-6
        )
        np.testing.assert_allclose(
            float(raw_feats[0]), 7.0e-6 / tube_r, rtol=1.0e-6, atol=1.0e-6
        )
