#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""RayBulk frozen-topology differentiable material calibration for optim and UQ.

Freezes discovered and Fermat-refined wave path topologies once, groups scene
surfaces by hierarchically coarsened 64-bit octahedral Morton surface hashes
(:func:`phydrax.geometry.coarsen_surface_hash`), and exposes pure differentiable
RSRP/power/CIR forward predictions, Gauss-Newton residuals, and exact Gaussian
log-likelihoods plugging directly into :mod:`phydrax.optim` and :mod:`phydrax.uq`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike
from jaxtyping import PyTree

from ..._fingerprint import array_tree_fingerprint, canonical_fingerprint
from ..._likelihoods import CircularComplexGaussianLikelihood, GaussianLikelihood
from ..._probability import DiagonalNormalLaw
from ..._strict import StrictModule
from ..._trainable import fixed_field, NonTrainableState, ParameterOwner
from ..._validation import nonnegative_integer, positive_finite_float
from ...geometry._path_discovery import (
    discover_wave_paths,
    FermatStationPlan,
    PathDiscoveryPlan,
    refine_fermat_paths,
    RefinedWavePaths,
)
from ...geometry._surface_hash import coarsen_surface_hash, SpatialSurfaceHashConfig
from ...typing import checked, Dim, Float64, Int32, parse, Size, UInt64
from ...uq._posterior import (
    ExpBijector,
    ParameterSpace,
    PosteriorProblem,
    SigmoidIntervalBijector,
)
from ._field_replay import CoherentFieldReplayPlan, replay_coherent_paths
from ._materials import RFMaterialSpec
from ._scene import PropagationScene, SceneFaceDim


type CalibrationObservableKind = Literal["rsrp-db", "power-linear", "cir-complex"]


class CalibrationGroupDim(Dim, minimum=1):
    """Number of coarsened surface-hash material calibration groups."""


@final
class MaterialGroupMapping(StrictModule, NonTrainableState):
    """Coarsened spatial-surface-hash grouping from scene faces to calibration groups."""

    __strict_contract__ = True

    group_hashes: UInt64[CalibrationGroupDim]
    face_group_indices: Int32[SceneFaceDim]
    coarsen_shift_bits: int = eqx.field(static=True)
    num_groups: Size[CalibrationGroupDim] = eqx.field(static=True)
    face_count: Size[SceneFaceDim] = eqx.field(static=True)
    mapping_id: str = eqx.field(static=True)

    def __init__(
        self,
        face_surface_hashes: ArrayLike,
        /,
        *,
        coarsen_shift_bits: int = 0,
        hash_config: SpatialSurfaceHashConfig | None = None,
    ) -> None:
        shift = nonnegative_integer(coarsen_shift_bits, "coarsen_shift_bits")
        coarsened = np.asarray(
            coarsen_surface_hash(face_surface_hashes, shift, config=hash_config),
            dtype=np.uint64,
        )
        if coarsened.ndim != 1 or coarsened.shape[0] < 1:
            raise ValueError("face_surface_hashes must be a non-empty 1D uint64 array.")
        unique_hashes, inverse = np.unique(coarsened, return_inverse=True)
        face_groups = inverse.astype(np.int32)
        self.group_hashes = jnp.asarray(unique_hashes, dtype=jnp.uint64)
        self.face_group_indices = jnp.asarray(face_groups, dtype=jnp.int32)
        self.coarsen_shift_bits = shift
        self.num_groups = unique_hashes.shape[0]
        self.face_count = coarsened.shape[0]
        self.mapping_id = canonical_fingerprint(
            {
                "kind": "material-group-mapping",
                "coarsen_shift_bits": shift,
                "hashes": array_tree_fingerprint(unique_hashes),
                "faces": array_tree_fingerprint(face_groups),
            }
        )


@final
class CalibrationParameterSpec(StrictModule, ParameterOwner):
    """Trainable per-group material parameters for frozen-topology calibration."""

    __strict_contract__ = True

    permittivity_a: Float64[CalibrationGroupDim]
    conductivity_c: Float64[CalibrationGroupDim]
    scattering_coefficient: Float64[CalibrationGroupDim]
    roughness_rms_m: Float64[CalibrationGroupDim]
    num_groups: Size[CalibrationGroupDim] = eqx.field(static=True)

    def __init__(
        self,
        permittivity_a: ArrayLike,
        conductivity_c: ArrayLike,
        *,
        scattering_coefficient: ArrayLike | None = None,
        roughness_rms_m: ArrayLike | None = None,
    ) -> None:
        a = jnp.asarray(permittivity_a, dtype=jnp.float64)
        c = jnp.asarray(conductivity_c, dtype=jnp.float64)
        if a.ndim != 1 or a.shape[0] < 1 or c.shape != a.shape:
            raise ValueError(
                "permittivity_a and conductivity_c must be non-empty 1D arrays of equal length."
            )
        n = a.shape[0]
        s = (
            jnp.zeros((n,), dtype=jnp.float64)
            if scattering_coefficient is None
            else jnp.asarray(scattering_coefficient, dtype=jnp.float64)
        )
        r = (
            jnp.zeros((n,), dtype=jnp.float64)
            if roughness_rms_m is None
            else jnp.asarray(roughness_rms_m, dtype=jnp.float64)
        )
        if s.shape != (n,) or r.shape != (n,):
            raise ValueError(
                f"scattering_coefficient and roughness_rms_m must have shape ({n},)."
            )
        self.permittivity_a = a
        self.conductivity_c = c
        self.scattering_coefficient = s
        self.roughness_rms_m = r
        self.num_groups = n


@final
class _CalibrationLogLikelihood(StrictModule):
    """Callable PyTree module for ``PosteriorProblem`` without closure array capture."""

    plan: RayBulkCalibrationPlan
    observations: Array = fixed_field()

    def __call__(self, parameters: PyTree[Any], /) -> Array:
        if not isinstance(parameters, CalibrationParameterSpec):
            raise TypeError(
                "Calibration log-likelihood requires a CalibrationParameterSpec."
            )
        return self.plan.log_likelihood(parameters, self.observations)


@final
class _CalibrationPredict(StrictModule):
    """Callable PyTree prediction module for ``PosteriorProblem``."""

    plan: RayBulkCalibrationPlan

    def __call__(self, parameters: PyTree[Any], /) -> Array:
        if not isinstance(parameters, CalibrationParameterSpec):
            raise TypeError("Calibration predictor requires a CalibrationParameterSpec.")
        return self.plan.predict(parameters)


@final
class _CalibrationResidual(StrictModule):
    """Callable PyTree Gauss-Newton residual module for ``PosteriorProblem``."""

    plan: RayBulkCalibrationPlan
    observations: Array = fixed_field()

    def __call__(self, parameters: PyTree[Any], /) -> Array:
        if not isinstance(parameters, CalibrationParameterSpec):
            raise TypeError("Calibration residual requires a CalibrationParameterSpec.")
        return self.plan.residual(parameters, self.observations)


@final
class RayBulkCalibrationPlan(StrictModule):
    """Frozen-path-topology calibration plan over coarsened spatial-hash material groups."""

    scene: PropagationScene
    frozen_paths: tuple[RefinedWavePaths, ...] = fixed_field()
    link_pairs: tuple[tuple[int, int], ...] = eqx.field(static=True)
    group_mapping: MaterialGroupMapping = fixed_field()
    group_template_materials: tuple[RFMaterialSpec, ...]
    replay_plan: CoherentFieldReplayPlan = fixed_field()
    observable: CalibrationObservableKind = eqx.field(static=True)
    noise_std: float = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        scene: PropagationScene,
        frozen_paths: Sequence[RefinedWavePaths],
        link_pairs: Sequence[tuple[int, int]],
        replay_plan: CoherentFieldReplayPlan,
        /,
        *,
        coarsen_shift_bits: int = 0,
        hash_config: SpatialSurfaceHashConfig | None = None,
        observable: CalibrationObservableKind = "rsrp-db",
        noise_std: float = 1.0,
    ) -> None:
        obs_ = parse(observable, CalibrationObservableKind, "observable")
        n_std = positive_finite_float(noise_std, "noise_std")
        paths_t = tuple(frozen_paths)
        pairs_t = tuple((int(tx_i), int(rx_i)) for tx_i, rx_i in link_pairs)
        if not paths_t or len(paths_t) != len(pairs_t):
            raise ValueError(
                "frozen_paths and link_pairs must be non-empty sequences of equal length."
            )
        for p in paths_t:
            if not isinstance(p, RefinedWavePaths):
                raise TypeError("frozen_paths entries must be RefinedWavePaths.")

        mapping = MaterialGroupMapping(
            scene.face_surface_hashes,
            coarsen_shift_bits=coarsen_shift_bits,
            hash_config=hash_config,
        )
        face_mats = np.asarray(scene.face_material_ids, dtype=np.int32)
        face_grps = np.asarray(mapping.face_group_indices, dtype=np.int32)
        templates: list[RFMaterialSpec] = []
        for g_idx in range(mapping.num_groups):
            first_face = int(np.flatnonzero(face_grps == g_idx)[0])
            templates.append(scene.materials[int(face_mats[first_face])])

        # Bind scene faces directly to group indices for zero-overhead replay updates.
        bound_scene = eqx.tree_at(
            lambda s: (s.materials, s.face_material_ids),
            scene,
            (tuple(templates), mapping.face_group_indices),
        )
        self.scene = bound_scene
        self.frozen_paths = paths_t
        self.link_pairs = pairs_t
        self.group_mapping = mapping
        self.group_template_materials = tuple(templates)
        self.replay_plan = replay_plan
        self.observable = obs_
        self.noise_std = n_std
        self.plan_id = canonical_fingerprint(
            {
                "kind": "ray-bulk-calibration-plan",
                "scene_id": scene.scene_id,
                "mapping_id": mapping.mapping_id,
                "replay_plan_id": replay_plan.plan_id,
                "link_pairs": [list(pair) for pair in pairs_t],
                "observable": obs_,
                "noise_std": n_std,
            }
        )

    @classmethod
    @checked
    def prepare(
        cls,
        scene: PropagationScene,
        link_pairs: Sequence[tuple[int, int]],
        discovery_plan: PathDiscoveryPlan,
        fermat_plan: FermatStationPlan,
        replay_plan: CoherentFieldReplayPlan,
        /,
        *,
        coarsen_shift_bits: int = 0,
        hash_config: SpatialSurfaceHashConfig | None = None,
        observable: CalibrationObservableKind = "rsrp-db",
        noise_std: float = 1.0,
    ) -> RayBulkCalibrationPlan:
        """Discover and freeze all link path topologies once before calibration."""
        frozen: list[RefinedWavePaths] = []
        for tx_idx, rx_idx in link_pairs:
            tx = scene.transmitters[tx_idx]
            rx = scene.receivers[rx_idx]
            cands = discover_wave_paths(
                scene.mesh,
                tx.position,
                rx.position,
                discovery_plan,
                wedges=scene.wedges,
                face_object_ids=scene.face_object_ids,
            )
            ref = refine_fermat_paths(
                cands,
                scene.mesh,
                tx.position,
                rx.position,
                fermat_plan,
                wedges=scene.wedges,
            )
            frozen.append(ref)
        return cls(
            scene,
            frozen,
            link_pairs,
            replay_plan,
            coarsen_shift_bits=coarsen_shift_bits,
            hash_config=hash_config,
            observable=observable,
            noise_std=noise_std,
        )

    def initial_parameters(self) -> CalibrationParameterSpec:
        """Extract initial group material parameters from the bound scene templates."""
        return CalibrationParameterSpec(
            jnp.stack([m.permittivity_a for m in self.group_template_materials]),
            jnp.stack([m.conductivity_c for m in self.group_template_materials]),
            scattering_coefficient=jnp.stack(
                [m.scattering_coefficient for m in self.group_template_materials]
            ),
            roughness_rms_m=jnp.stack(
                [m.roughness_rms_m for m in self.group_template_materials]
            ),
        )

    def _scene_with_parameters(
        self, params: CalibrationParameterSpec, /
    ) -> PropagationScene:
        updated_mats = tuple(
            RFMaterialSpec(
                permittivity_a=params.permittivity_a[g],
                permittivity_b=tpl.permittivity_b,
                conductivity_c=params.conductivity_c[g],
                conductivity_d=tpl.conductivity_d,
                thickness_m=tpl.thickness_m,
                scattering_coefficient=params.scattering_coefficient[g],
                xpd_coefficient=tpl.xpd_coefficient,
                roughness_rms_m=params.roughness_rms_m[g],
                alpha_r=tpl.alpha_r,
                alpha_i=tpl.alpha_i,
                lambda_r=tpl.lambda_r,
                scattering_pattern=tpl.scattering_pattern,
                roughness_model=tpl.roughness_model,
                is_pec=tpl.is_pec,
                name=tpl.name,
                provenance=tpl.provenance,
            )
            for g, tpl in enumerate(self.group_template_materials)
        )
        return self.scene.with_materials(updated_mats)

    @checked
    def predict(self, params: CalibrationParameterSpec, /) -> Array:
        """Predict link observables using frozen path topologies (zero BVH re-tracing)."""
        scene_eff = self._scene_with_parameters(params)
        preds: list[Array] = []
        floor = jnp.asarray(1.0e-30, dtype=jnp.float64)
        for refined, (tx_idx, rx_idx) in zip(
            self.frozen_paths, self.link_pairs, strict=True
        ):
            ch = replay_coherent_paths(
                scene_eff, refined, tx_idx, rx_idx, self.replay_plan
            )
            h_mat = ch.narrowband_channel_matrix()
            power = jnp.sum(jnp.abs(h_mat) ** 2)
            match self.observable:
                case "rsrp-db":
                    preds.append(
                        jnp.asarray(10.0, dtype=jnp.float64)
                        * jnp.log10(jnp.maximum(power, floor))
                    )
                case "power-linear":
                    preds.append(power)
                case "cir-complex":
                    preds.append(h_mat.reshape((-1,)))
                case _ as unreachable:
                    assert_never(unreachable)
        if self.observable == "cir-complex":
            return jnp.concatenate(preds, axis=0)
        return jnp.stack(preds, axis=0)

    @checked
    def residual(
        self, params: CalibrationParameterSpec, observations: ArrayLike, /
    ) -> Array:
        """Whitened residual ``(predict(params) - observations) / noise_std``."""
        pred = self.predict(params)
        obs = jnp.asarray(observations, dtype=pred.dtype)
        if obs.shape != pred.shape:
            raise ValueError(
                f"observations must have shape {pred.shape}; got {obs.shape}."
            )
        inv_s = jnp.asarray(1.0 / self.noise_std, dtype=jnp.float64)
        diff = (pred - obs) * inv_s
        if jnp.issubdtype(diff.dtype, jnp.complexfloating):
            return jnp.concatenate((jnp.real(diff), jnp.imag(diff)), axis=0)
        return diff

    @checked
    def loss(self, params: CalibrationParameterSpec, observations: ArrayLike, /) -> Array:
        """Scalar negative-log-likelihood least-squares objective for ``phydrax.optim``."""
        res = self.residual(params, observations)
        return jnp.asarray(0.5, dtype=jnp.float64) * jnp.sum(res * res)

    @checked
    def log_likelihood(
        self, params: CalibrationParameterSpec, observations: ArrayLike, /
    ) -> Array:
        """Exact Gaussian / circular-complex Gaussian log-likelihood for ``phydrax.uq``."""
        pred = self.predict(params)
        obs = jnp.asarray(observations, dtype=pred.dtype)
        if obs.shape != pred.shape:
            raise ValueError(
                f"observations must have shape {pred.shape}; got {obs.shape}."
            )
        scale_arr = jnp.asarray(self.noise_std, dtype=jnp.float64)
        if self.observable == "cir-complex":
            lik_c = CircularComplexGaussianLikelihood(scale_arr)
            return jnp.sum(lik_c.log_prob(pred, obs))
        lik_r = GaussianLikelihood(scale_arr)
        return jnp.sum(lik_r.log_prob(pred, obs))

    def build_posterior_problem(
        self,
        observations: ArrayLike,
        *,
        prior_mean: CalibrationParameterSpec | None = None,
        prior_std: float = 2.0,
    ) -> PosteriorProblem:
        """Build a ``phydrax.uq.PosteriorProblem`` for Laplace, VI, or MCMC calibration."""
        std = positive_finite_float(prior_std, "prior_std")
        init = self.initial_parameters() if prior_mean is None else prior_mean
        obs_dtype = jnp.complex128 if self.observable == "cir-complex" else jnp.float64
        obs_arr = jnp.asarray(observations, dtype=obs_dtype)
        bijectors = CalibrationParameterSpec(
            permittivity_a=init.permittivity_a,
            conductivity_c=init.conductivity_c,
            scattering_coefficient=init.scattering_coefficient,
            roughness_rms_m=init.roughness_rms_m,
        )
        bijector_tree = jax.tree_util.tree_unflatten(
            jax.tree_util.tree_structure(bijectors),
            [
                ExpBijector(),
                ExpBijector(),
                SigmoidIntervalBijector(0.0, 1.0),
                ExpBijector(),
            ],
        )
        safe_init = CalibrationParameterSpec(
            jnp.maximum(init.permittivity_a, jnp.asarray(1.0e-3, dtype=jnp.float64)),
            jnp.maximum(init.conductivity_c, jnp.asarray(1.0e-5, dtype=jnp.float64)),
            scattering_coefficient=jnp.clip(
                init.scattering_coefficient,
                jnp.asarray(1.0e-3, dtype=jnp.float64),
                jnp.asarray(1.0 - 1.0e-3, dtype=jnp.float64),
            ),
            roughness_rms_m=jnp.maximum(
                init.roughness_rms_m, jnp.asarray(1.0e-6, dtype=jnp.float64)
            ),
        )
        priors = jax.tree_util.tree_map(
            lambda m: DiagonalNormalLaw(m, jnp.full_like(m, std), event_shape=m.shape),
            safe_init,
        )
        space = ParameterSpace(safe_init, bijectors=bijector_tree, priors=priors)
        return PosteriorProblem(
            space,
            _CalibrationLogLikelihood(self, obs_arr),
            predict=_CalibrationPredict(self),
            gauss_newton_residual=_CalibrationResidual(self, obs_arr),
        )


__all__ = [
    "CalibrationGroupDim",
    "CalibrationObservableKind",
    "CalibrationParameterSpec",
    "MaterialGroupMapping",
    "RayBulkCalibrationPlan",
]
