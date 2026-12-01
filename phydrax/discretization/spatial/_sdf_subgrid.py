#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Two-level quantized narrow-band signed distance field (SDF) subgrids."""

from __future__ import annotations

import math
from enum import IntFlag
from typing import assert_never, final, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from phydrax._admissibility import (
    AdmissibilityHeader,
    AdmissibilityReason,
    domain_guard,
    DOMAIN_REASON_SHIFT,
    reason_bits_where,
    safe_norm,
    switch_clip,
    switch_where,
    SwitchDeclaration,
)
from phydrax._fingerprint import array_tree_fingerprint, canonical_fingerprint
from phydrax._strict import StrictModule
from phydrax._trainable import NonTrainableState
from phydrax.geometry._capabilities import GeometryCapability
from phydrax.geometry._certificate import (
    DistanceSemantics,
    ExactSDFEnclosureCertificate,
    SignReliability,
    ZeroSetAccuracy,
)
from phydrax.geometry._contracts import CompiledGeometry
from phydrax.geometry.simplicial._bvh import SignedDistanceSign, TriangleBVH
from phydrax.typing import (
    Bool,
    checked,
    ConvertibleToArray,
    Dim,
    Float,
    Float32,
    Int32,
    parse,
    Scalar,
    Size,
    UInt8,
    UInt16,
    VariadicDim,
)


type SDFSubgridQuantization = Literal["uint8", "uint16", "float32"]
type SDFHoleRepairMode = Literal["none", "eikonal-relaxation"]


class CoarseXDim(Dim, minimum=1):
    """Number of coarse background cells along the X axis."""


class CoarseYDim(Dim, minimum=1):
    """Number of coarse background cells along the Y axis."""


class CoarseZDim(Dim, minimum=1):
    """Number of coarse background cells along the Z axis."""


class CoarseNodeXDim(Dim, minimum=2):
    """Number of coarse background nodes along the X axis (``CoarseXDim + 1``)."""


class CoarseNodeYDim(Dim, minimum=2):
    """Number of coarse background nodes along the Y axis (``CoarseYDim + 1``)."""


class CoarseNodeZDim(Dim, minimum=2):
    """Number of coarse background nodes along the Z axis (``CoarseZDim + 1``)."""


class SubgridBlockDim(Dim, minimum=0):
    """Number of active sparse narrow-band subgrid blocks."""


class SubgridLocalDim(Dim, minimum=2):
    """Nodes per axis in one duplicated-boundary subgrid block (``S + 1``)."""


class SDFQueryDim(Dim, minimum=0):
    """Leading sample count for one-dimensional SDF query batches."""


class SDFQueryDims(VariadicDim):
    """Arbitrary leading batch dimensions for SDF query results."""


class SDFSubgridReason(IntFlag):
    """Domain admissibility reason bits for quantized subgrid SDF queries."""

    NONE = 0
    OUTSIDE_GRID_BOX = 1 << (DOMAIN_REASON_SHIFT + 0)
    DEGENERATE_GRADIENT = 1 << (DOMAIN_REASON_SHIFT + 1)


_OUTSIDE_BOX_REASON_BITS = int(AdmissibilityReason.OUTSIDE_SUPPORT) | int(
    SDFSubgridReason.OUTSIDE_GRID_BOX
)


SDF_SUBGRID_CLAMP_SWITCH = SwitchDeclaration(
    "discretization.spatial.sdf_subgrid_clamp",
    "signed clearance to the SDF support bounding box",
    smoothness="kink",
    route_note="clamps query coordinates to the SDF box before grid interpolation",
)
SDF_SUBGRID_LEVEL_SELECT_SWITCH = SwitchDeclaration(
    "discretization.spatial.sdf_subgrid_level_select",
    "indirection slot occupancy (>= 0 selects fine subgrid, -1 selects coarse)",
    smoothness="jump",
    route_note="selects between coarse trilinear background and fine quantized subgrid",
)
SDF_SUBGRID_GRADIENT_FLOOR_SWITCH = SwitchDeclaration(
    "discretization.spatial.sdf_subgrid_gradient_floor",
    "gradient Euclidean norm minus gradient_floor",
    smoothness="jump",
    route_note="falls back to deterministic unit direction when trilinear gradient vanishes",
)

# Canonical non-axis-aligned unit fallback direction for vanishing gradients.
_FALLBACK_DIRECTION_RAW = (0.5718465865353257, 0.7055450997557186, 0.41856611625714474)
_FALLBACK_NORM = math.sqrt(sum(c * c for c in _FALLBACK_DIRECTION_RAW))
_FALLBACK_UNIT = tuple(c / _FALLBACK_NORM for c in _FALLBACK_DIRECTION_RAW)

_NEIGHBOR_OFFSETS: tuple[tuple[int, int, int], ...] = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)


def _validate_positive_int(value: object, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 1:
        raise ValueError(f"{name} must be positive; got {value}.")
    return value


def _validate_nonnegative_int(value: object, name: str, /) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative; got {value}.")
    return value


def _validate_finite_float(
    value: object, name: str, /, *, nonnegative: bool = False, positive: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real scalar.")
    scalar = float(value)
    if not math.isfinite(scalar):
        raise ValueError(f"{name} must be finite; got {scalar}.")
    if positive and scalar <= 0.0:
        raise ValueError(f"{name} must be positive; got {scalar}.")
    if nonnegative and scalar < 0.0:
        raise ValueError(f"{name} must be nonnegative; got {scalar}.")
    return scalar


def _validate_vec3_tuple(value: object, name: str, /) -> tuple[float, float, float]:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (3,):
        raise ValueError(f"{name} must have shape (3,); got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    return (float(arr[0]), float(arr[1]), float(arr[2]))


@final
class SDFHoleRepairPolicy(StrictModule, NonTrainableState):
    """Explicit opt-in policy for Eikonal sign-flip hole repair on open meshes."""

    __strict_contract__ = True

    mode: SDFHoleRepairMode = eqx.field(static=True)
    max_iterations: int = eqx.field(static=True)
    eikonal_tolerance: float = eqx.field(static=True)
    policy_id: str = eqx.field(static=True)

    def __init__(
        self,
        mode: SDFHoleRepairMode = "none",
        *,
        max_iterations: int = 128,
        eikonal_tolerance: float = 1.0e-2,
    ) -> None:
        mode_ = parse(mode, SDFHoleRepairMode, "mode")
        iters = _validate_positive_int(max_iterations, "max_iterations")
        tol = _validate_finite_float(
            eikonal_tolerance, "eikonal_tolerance", nonnegative=True
        )
        self.mode = mode_
        self.max_iterations = iters
        self.eikonal_tolerance = tol
        self.policy_id = canonical_fingerprint(
            {
                "kind": "sdf-hole-repair-policy",
                "mode": mode_,
                "max_iterations": iters,
                "eikonal_tolerance": tol,
            }
        )


@final
class QuantizedSubgridSDFPlan(StrictModule, NonTrainableState):
    """Immutable host-preparation plan for a two-level quantized narrow-band SDF."""

    __strict_contract__ = True

    coarse_dims: tuple[int, int, int] = eqx.field(static=True)
    subgrid_size: int = eqx.field(static=True)
    quantization: SDFSubgridQuantization = eqx.field(static=True)
    narrow_band_relative: float = eqx.field(static=True)
    narrow_band_thickness: float | None = eqx.field(static=True)
    linearity_tolerance: float = eqx.field(static=True)
    bounds_padding_relative: float = eqx.field(static=True)
    lower_bound: tuple[float, float, float] | None = eqx.field(static=True)
    upper_bound: tuple[float, float, float] | None = eqx.field(static=True)
    sign_mode: SignedDistanceSign = eqx.field(static=True)
    hole_repair: SDFHoleRepairPolicy = eqx.field(static=True)
    batch_size: int = eqx.field(static=True)
    plan_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        coarse_dims: tuple[int, int, int] = (8, 8, 8),
        *,
        subgrid_size: int = 4,
        quantization: SDFSubgridQuantization = "uint16",
        narrow_band_relative: float = 0.08,
        narrow_band_thickness: float | None = None,
        linearity_tolerance: float = 1.0e-5,
        bounds_padding_relative: float = 0.1,
        lower_bound: ConvertibleToArray | None = None,
        upper_bound: ConvertibleToArray | None = None,
        sign_mode: SignedDistanceSign = "winding_number",
        hole_repair: SDFHoleRepairPolicy = SDFHoleRepairPolicy(),
        batch_size: int = 16384,
    ) -> None:
        if not isinstance(coarse_dims, tuple) or len(coarse_dims) != 3:
            raise ValueError("coarse_dims must be a 3-tuple of positive integers.")
        dims = (
            _validate_positive_int(coarse_dims[0], "coarse_dims[0]"),
            _validate_positive_int(coarse_dims[1], "coarse_dims[1]"),
            _validate_positive_int(coarse_dims[2], "coarse_dims[2]"),
        )
        sg_size = _validate_positive_int(subgrid_size, "subgrid_size")
        quant = parse(quantization, SDFSubgridQuantization, "quantization")
        nb_rel = _validate_finite_float(
            narrow_band_relative, "narrow_band_relative", nonnegative=True
        )
        nb_abs = (
            None
            if narrow_band_thickness is None
            else _validate_finite_float(
                narrow_band_thickness, "narrow_band_thickness", nonnegative=True
            )
        )
        lin_tol = _validate_finite_float(
            linearity_tolerance, "linearity_tolerance", nonnegative=True
        )
        pad_rel = _validate_finite_float(
            bounds_padding_relative, "bounds_padding_relative", nonnegative=True
        )
        if (lower_bound is None) != (upper_bound is None):
            raise ValueError("lower_bound and upper_bound must be provided together.")
        low_tuple = (
            None
            if lower_bound is None
            else _validate_vec3_tuple(lower_bound, "lower_bound")
        )
        high_tuple = (
            None
            if upper_bound is None
            else _validate_vec3_tuple(upper_bound, "upper_bound")
        )
        if low_tuple is not None and high_tuple is not None:
            if any(hi <= lo for lo, hi in zip(low_tuple, high_tuple, strict=True)):
                raise ValueError("Every upper_bound coordinate must exceed lower_bound.")
        sign_ = parse(sign_mode, SignedDistanceSign, "sign_mode")
        chunk = _validate_positive_int(batch_size, "batch_size")

        self.coarse_dims = dims
        self.subgrid_size = sg_size
        self.quantization = quant
        self.narrow_band_relative = nb_rel
        self.narrow_band_thickness = nb_abs
        self.linearity_tolerance = lin_tol
        self.bounds_padding_relative = pad_rel
        self.lower_bound = low_tuple
        self.upper_bound = high_tuple
        self.sign_mode = sign_
        self.hole_repair = hole_repair
        self.batch_size = chunk
        self.plan_id = canonical_fingerprint(
            {
                "kind": "quantized-subgrid-sdf-plan",
                "coarse_dims": list(dims),
                "subgrid_size": sg_size,
                "quantization": quant,
                "narrow_band_relative": nb_rel,
                "narrow_band_thickness": nb_abs,
                "linearity_tolerance": lin_tol,
                "bounds_padding_relative": pad_rel,
                "lower_bound": None if low_tuple is None else list(low_tuple),
                "upper_bound": None if high_tuple is None else list(high_tuple),
                "sign_mode": sign_,
                "hole_repair": hole_repair.policy_id,
                "batch_size": chunk,
            }
        )


@final
class QuantizedSubgridSDFEvidence(StrictModule, NonTrainableState):
    """Build-time pruning, quantization, Eikonal repair, and enclosure evidence."""

    coarse_cells: int = eqx.field(static=True)
    active_blocks: int = eqx.field(static=True)
    pruned_outside_band_blocks: int = eqx.field(static=True)
    pruned_linear_blocks: int = eqx.field(static=True)
    quantization_error_bound: float = eqx.field(static=True)
    max_linearity_pruning_error: float = eqx.field(static=True)
    repaired_hole_voxels: int = eqx.field(static=True)
    max_eikonal_defect: float = eqx.field(static=True)
    subgrid_min_value: float = eqx.field(static=True)
    subgrid_max_value: float = eqx.field(static=True)
    compression_ratio: float = eqx.field(static=True)
    enclosure_certified: bool = eqx.field(static=True)
    source_evaluation_error: float | None = eqx.field(static=True)
    source_lipschitz_bound: float | None = eqx.field(static=True)
    finite: bool = eqx.field(static=True)
    evidence_id: str = eqx.field(static=True)

    def __init__(
        self,
        *,
        coarse_cells: int,
        active_blocks: int,
        pruned_outside_band_blocks: int,
        pruned_linear_blocks: int,
        quantization_error_bound: float,
        max_linearity_pruning_error: float,
        repaired_hole_voxels: int,
        max_eikonal_defect: float,
        subgrid_min_value: float,
        subgrid_max_value: float,
        compression_ratio: float,
        enclosure_certified: bool,
        source_evaluation_error: float | None,
        source_lipschitz_bound: float | None,
        finite: bool,
    ) -> None:
        coarse = _validate_positive_int(coarse_cells, "coarse_cells")
        active = _validate_nonnegative_int(active_blocks, "active_blocks")
        pruned_band = _validate_nonnegative_int(
            pruned_outside_band_blocks, "pruned_outside_band_blocks"
        )
        pruned_lin = _validate_nonnegative_int(
            pruned_linear_blocks, "pruned_linear_blocks"
        )
        if active + pruned_band + pruned_lin != coarse:
            raise ValueError(
                "active_blocks + pruned_outside_band_blocks + pruned_linear_blocks "
                "must equal coarse_cells."
            )
        q_bound = _validate_finite_float(
            quantization_error_bound, "quantization_error_bound", nonnegative=True
        )
        lin_err = _validate_finite_float(
            max_linearity_pruning_error, "max_linearity_pruning_error", nonnegative=True
        )
        repaired = _validate_nonnegative_int(repaired_hole_voxels, "repaired_hole_voxels")
        eik_defect = _validate_finite_float(
            max_eikonal_defect, "max_eikonal_defect", nonnegative=True
        )
        sg_min = _validate_finite_float(subgrid_min_value, "subgrid_min_value")
        sg_max = _validate_finite_float(subgrid_max_value, "subgrid_max_value")
        if sg_max < sg_min:
            raise ValueError("subgrid_max_value must be >= subgrid_min_value.")
        comp = _validate_finite_float(
            compression_ratio, "compression_ratio", positive=True
        )
        if not isinstance(enclosure_certified, bool):
            raise TypeError("enclosure_certified must be a bool.")
        if not isinstance(finite, bool):
            raise TypeError("finite must be a bool.")
        src_err = (
            None
            if source_evaluation_error is None
            else _validate_finite_float(
                source_evaluation_error, "source_evaluation_error", nonnegative=True
            )
        )
        src_lip = (
            None
            if source_lipschitz_bound is None
            else _validate_finite_float(
                source_lipschitz_bound, "source_lipschitz_bound", nonnegative=True
            )
        )

        self.coarse_cells = coarse
        self.active_blocks = active
        self.pruned_outside_band_blocks = pruned_band
        self.pruned_linear_blocks = pruned_lin
        self.quantization_error_bound = q_bound
        self.max_linearity_pruning_error = lin_err
        self.repaired_hole_voxels = repaired
        self.max_eikonal_defect = eik_defect
        self.subgrid_min_value = sg_min
        self.subgrid_max_value = sg_max
        self.compression_ratio = comp
        self.enclosure_certified = enclosure_certified
        self.source_evaluation_error = src_err
        self.source_lipschitz_bound = src_lip
        self.finite = finite
        self.evidence_id = canonical_fingerprint(
            {
                "kind": "quantized-subgrid-sdf-evidence",
                "coarse_cells": coarse,
                "active_blocks": active,
                "pruned_outside_band_blocks": pruned_band,
                "pruned_linear_blocks": pruned_lin,
                "quantization_error_bound": q_bound,
                "max_linearity_pruning_error": lin_err,
                "repaired_hole_voxels": repaired,
                "max_eikonal_defect": eik_defect,
                "subgrid_min_value": sg_min,
                "subgrid_max_value": sg_max,
                "compression_ratio": comp,
                "enclosure_certified": enclosure_certified,
                "source_evaluation_error": src_err,
                "source_lipschitz_bound": src_lip,
                "finite": finite,
            }
        )


@final
class QuantizedSDFQueryResult(StrictModule):
    """Signed distance, analytical gradient, normal, and admissibility evidence."""

    __strict_contract__ = True

    distance: Float[SDFQueryDims]
    gradient: Float[SDFQueryDims, Literal[3]]
    normal: Float[SDFQueryDims, Literal[3]]
    in_bounds: Bool[SDFQueryDims]
    used_subgrid: Bool[SDFQueryDims]
    degenerate_gradient: Bool[SDFQueryDims]
    quantization_error_bound: Float[Scalar]
    admissibility: AdmissibilityHeader


@final
class PreparedQuantizedSubgridSDF(StrictModule, NonTrainableState):
    """Two-level coarse dense + sparse quantized duplicated-boundary subgrid SDF."""

    __strict_contract__ = True

    coarse_sdf: Float32[CoarseNodeXDim, CoarseNodeYDim, CoarseNodeZDim]
    indirection_table: Int32[CoarseXDim, CoarseYDim, CoarseZDim]
    subgrid_atlas: (
        UInt8[SubgridBlockDim, SubgridLocalDim, SubgridLocalDim, SubgridLocalDim]
        | UInt16[SubgridBlockDim, SubgridLocalDim, SubgridLocalDim, SubgridLocalDim]
        | Float32[SubgridBlockDim, SubgridLocalDim, SubgridLocalDim, SubgridLocalDim]
    )
    lower_bound: Float32[Literal[3]]
    upper_bound: Float32[Literal[3]]
    coarse_spacing: Float32[Literal[3]]
    fine_spacing: Float32[Literal[3]]
    subgrid_min_value: Float32[Scalar]
    subgrid_scale: Float32[Scalar]
    quantization: SDFSubgridQuantization = eqx.field(static=True)
    coarse_dims: tuple[int, int, int] = eqx.field(static=True)
    subgrid_size: int = eqx.field(static=True)
    active_block_count: Size[SubgridBlockDim] = eqx.field(static=True)
    quantization_error_bound: float = eqx.field(static=True)
    plan: QuantizedSubgridSDFPlan = eqx.field(static=True)
    evidence: QuantizedSubgridSDFEvidence = eqx.field(static=True)
    enclosure: ExactSDFEnclosureCertificate | None = eqx.field(static=True)
    sdf_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        *,
        coarse_sdf: ArrayLike,
        indirection_table: ArrayLike,
        subgrid_atlas: ArrayLike,
        lower_bound: ArrayLike,
        upper_bound: ArrayLike,
        subgrid_min_value: ArrayLike,
        subgrid_scale: ArrayLike,
        quantization: SDFSubgridQuantization,
        coarse_dims: tuple[int, int, int],
        subgrid_size: int,
        quantization_error_bound: float,
        plan: QuantizedSubgridSDFPlan,
        evidence: QuantizedSubgridSDFEvidence,
        enclosure: ExactSDFEnclosureCertificate | None = None,
        sdf_id: str | None = None,
    ) -> None:
        quant = parse(quantization, SDFSubgridQuantization, "quantization")
        sg_size = _validate_positive_int(subgrid_size, "subgrid_size")
        q_bound = _validate_finite_float(
            quantization_error_bound, "quantization_error_bound", nonnegative=True
        )
        if not isinstance(coarse_dims, tuple) or len(coarse_dims) != 3:
            raise ValueError("coarse_dims must be a 3-tuple of positive integers.")
        w, h, d = (
            _validate_positive_int(coarse_dims[0], "coarse_dims[0]"),
            _validate_positive_int(coarse_dims[1], "coarse_dims[1]"),
            _validate_positive_int(coarse_dims[2], "coarse_dims[2]"),
        )
        coarse_arr = jnp.asarray(coarse_sdf, dtype=jnp.float32)
        indir_arr = jnp.asarray(indirection_table, dtype=jnp.int32)
        atlas_arr = jnp.asarray(subgrid_atlas)
        expected_dtype = _quantization_jax_dtype(quant)
        if atlas_arr.dtype != expected_dtype:
            raise TypeError(
                f"subgrid_atlas dtype {atlas_arr.dtype} does not match "
                f"quantization {quant!r} ({expected_dtype})."
            )
        if coarse_arr.shape != (w + 1, h + 1, d + 1):
            raise ValueError(
                f"coarse_sdf must have shape {(w + 1, h + 1, d + 1)}; "
                f"got {coarse_arr.shape}."
            )
        if indir_arr.shape != (w, h, d):
            raise ValueError(
                f"indirection_table must have shape {(w, h, d)}; got {indir_arr.shape}."
            )
        local_dim = sg_size + 1
        if atlas_arr.ndim != 4 or atlas_arr.shape[1:] != (
            local_dim,
            local_dim,
            local_dim,
        ):
            raise ValueError(
                f"subgrid_atlas must have shape (blocks, {local_dim}, {local_dim}, "
                f"{local_dim}); got {atlas_arr.shape}."
            )
        low_arr = jnp.asarray(lower_bound, dtype=jnp.float32)
        high_arr = jnp.asarray(upper_bound, dtype=jnp.float32)
        if low_arr.shape != (3,) or high_arr.shape != (3,):
            raise ValueError("lower_bound and upper_bound must have shape (3,).")
        dims_f32 = jnp.asarray((w, h, d), dtype=jnp.float32)
        coarse_dx = (high_arr - low_arr) / dims_f32
        fine_dx = coarse_dx / jnp.asarray(sg_size, dtype=jnp.float32)
        min_val = jnp.asarray(subgrid_min_value, dtype=jnp.float32).reshape(())
        scale_val = jnp.asarray(subgrid_scale, dtype=jnp.float32).reshape(())
        active_blocks = atlas_arr.shape[0]
        identifier = (
            canonical_fingerprint(
                {
                    "kind": "prepared-quantized-subgrid-sdf",
                    "plan": plan.plan_id,
                    "evidence": evidence.evidence_id,
                    "coarse_dims": [w, h, d],
                    "subgrid_size": sg_size,
                    "quantization": quant,
                    "lower": array_tree_fingerprint(np.asarray(jax.device_get(low_arr))),
                    "upper": array_tree_fingerprint(np.asarray(jax.device_get(high_arr))),
                    "arrays": array_tree_fingerprint(
                        {
                            "coarse_sdf": np.asarray(jax.device_get(coarse_arr)),
                            "indirection_table": np.asarray(jax.device_get(indir_arr)),
                            "subgrid_atlas": np.asarray(jax.device_get(atlas_arr)),
                            "subgrid_min_value": np.asarray(jax.device_get(min_val)),
                            "subgrid_scale": np.asarray(jax.device_get(scale_val)),
                        }
                    ),
                }
            )
            if sdf_id is None
            else str(sdf_id)
        )
        if not identifier:
            raise ValueError("sdf_id must be nonempty.")

        self.coarse_sdf = coarse_arr
        self.indirection_table = indir_arr
        self.subgrid_atlas = atlas_arr
        self.lower_bound = low_arr
        self.upper_bound = high_arr
        self.coarse_spacing = coarse_dx
        self.fine_spacing = fine_dx
        self.subgrid_min_value = min_val
        self.subgrid_scale = scale_val
        self.quantization = quant
        self.coarse_dims = (w, h, d)
        self.subgrid_size = sg_size
        self.active_block_count = active_blocks
        self.quantization_error_bound = q_bound
        self.plan = plan
        self.evidence = evidence
        self.enclosure = enclosure
        self.sdf_id = identifier

    @property
    def fine_dims(self) -> tuple[int, int, int]:
        """Number of fine cells along ``(x, y, z)``."""
        return (
            self.coarse_dims[0] * self.subgrid_size,
            self.coarse_dims[1] * self.subgrid_size,
            self.coarse_dims[2] * self.subgrid_size,
        )


def _quantization_jax_dtype(quantization: SDFSubgridQuantization, /) -> jnp.dtype:
    match quantization:
        case "uint8":
            return jnp.dtype(jnp.uint8)
        case "uint16":
            return jnp.dtype(jnp.uint16)
        case "float32":
            return jnp.dtype(jnp.float32)
        case _ as unreachable:
            assert_never(unreachable)


def _quantization_numpy_dtype(quantization: SDFSubgridQuantization, /) -> np.dtype:
    match quantization:
        case "uint8":
            return np.dtype(np.uint8)
        case "uint16":
            return np.dtype(np.uint16)
        case "float32":
            return np.dtype(np.float32)
        case _ as unreachable:
            assert_never(unreachable)


def _quantization_itemsize(quantization: SDFSubgridQuantization, /) -> int:
    match quantization:
        case "uint8":
            return 1
        case "uint16":
            return 2
        case "float32":
            return 4
        case _ as unreachable:
            assert_never(unreachable)


def _source_bounds_and_certificate(
    source: TriangleBVH | CompiledGeometry,
    /,
) -> tuple[np.ndarray, np.ndarray, ExactSDFEnclosureCertificate | None]:
    if isinstance(source, TriangleBVH):
        verts = np.asarray(source.vertices, dtype=np.float64)
        return np.min(verts, axis=0), np.max(verts, axis=0), None
    if source.ambient_dimension != 3:
        raise ValueError(
            "Quantized subgrid SDF requires a 3-D CompiledGeometry; "
            f"got ambient_dimension={source.ambient_dimension}."
        )
    source.require(GeometryCapability.SIGNED_DISTANCE)
    bounds_host = np.asarray(source.bounds, dtype=np.float64)
    if bounds_host.shape != (2, 3) or not np.all(np.isfinite(bounds_host)):
        raise ValueError("CompiledGeometry must have finite 3-D bounding box.")
    cert = source.field_certificate
    enclosure: ExactSDFEnclosureCertificate | None = None
    if (
        cert.zero_set_accuracy is ZeroSetAccuracy.EXACT
        and cert.sign_reliability is SignReliability.RELIABLE
        and cert.distance_semantics is DistanceSemantics.EXACT
        and cert.validity_region == "all_space"
        and cert.evaluation_error is not None
        and cert.lipschitz_upper_bound is not None
        and cert.lipschitz_upper_bound >= 1.0
    ):
        enclosure = ExactSDFEnclosureCertificate(cert)
    return bounds_host[0], bounds_host[1], enclosure


def _resolve_grid_bounds(
    source_min: np.ndarray,
    source_max: np.ndarray,
    plan: QuantizedSubgridSDFPlan,
    /,
) -> tuple[np.ndarray, np.ndarray]:
    if plan.lower_bound is not None and plan.upper_bound is not None:
        return (
            np.asarray(plan.lower_bound, dtype=np.float64),
            np.asarray(plan.upper_bound, dtype=np.float64),
        )
    span = source_max - source_min
    diag = max(float(np.linalg.norm(span)), 1.0e-6)
    pad = plan.bounds_padding_relative * diag
    lower = source_min - pad
    upper = source_max + pad
    flat_axes = upper <= lower
    if np.any(flat_axes):
        min_pad = max(1.0e-3 * diag, 1.0e-6)
        lower = np.where(flat_axes, lower - min_pad, lower)
        upper = np.where(flat_axes, upper + min_pad, upper)
    return lower, upper


def _evaluate_dense_lattice(
    source: TriangleBVH | CompiledGeometry,
    lower: np.ndarray,
    upper: np.ndarray,
    fine_nodes: tuple[int, int, int],
    plan: QuantizedSubgridSDFPlan,
    /,
) -> np.ndarray:
    nx, ny, nz = fine_nodes
    xs = np.linspace(lower[0], upper[0], nx, dtype=np.float64)
    ys = np.linspace(lower[1], upper[1], ny, dtype=np.float64)
    zs = np.linspace(lower[2], upper[2], nz, dtype=np.float64)
    grid_x, grid_y, grid_z = np.meshgrid(xs, ys, zs, indexing="ij")
    points = np.stack((grid_x, grid_y, grid_z), axis=-1).reshape((-1, 3))
    total = points.shape[0]
    values = np.empty((total,), dtype=np.float64)
    step = plan.batch_size
    for start in range(0, total, step):
        stop = min(start + step, total)
        chunk = jnp.asarray(points[start:stop], dtype=jnp.float64)
        if isinstance(source, TriangleBVH):
            chunk_vals = source.signed_distance(chunk, sign=plan.sign_mode)
        else:
            chunk_vals = jax.vmap(source.signed_distance)(chunk)
        values[start:stop] = np.asarray(chunk_vals, dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Source signed distance evaluation produced nonfinite values.")
    return values.reshape(fine_nodes)


def _axis_slices(offset: int, /) -> tuple[slice, slice]:
    if offset == 0:
        return slice(None), slice(None)
    if offset > 0:
        return slice(0, -offset), slice(offset, None)
    return slice(-offset, None), slice(0, offset)


def _repair_holes_eikonal(
    phi_dense: np.ndarray,
    fine_spacing: np.ndarray,
    policy: SDFHoleRepairPolicy,
    /,
) -> tuple[np.ndarray, int]:
    """Repair open-hole SDF discontinuities via sign-flip init and Eikonal sweeps."""
    match policy.mode:
        case "none":
            return phi_dense, 0
        case "eikonal-relaxation":
            pass
        case _ as unreachable:
            assert_never(unreachable)

    phi = phi_dense.astype(np.float64, copy=True)
    abs_curr = np.abs(phi)
    abs_init = abs_curr.copy()
    hx, hy, hz = float(fine_spacing[0]), float(fine_spacing[1]), float(fine_spacing[2])

    # Phase 1: estimate virtual surface distance where adjacent voxels flip sign
    # across an open hole (Lipschitz jump exceeds grid step).
    for dx, dy, dz in _NEIGHBOR_OFFSETS:
        step_dist = math.sqrt((dx * hx) ** 2 + (dy * hy) ** 2 + (dz * hz) ** 2)
        cx, nx = _axis_slices(dx)
        cy, ny = _axis_slices(dy)
        cz, nz = _axis_slices(dz)
        c_val = phi[cx, cy, cz]
        n_val = phi[nx, ny, nz]
        opp_sign = ((c_val < 0.0) & (n_val > 0.0)) | ((c_val > 0.0) & (n_val < 0.0))
        delta = np.abs(n_val - c_val)
        steep = opp_sign & (0.99 * delta > step_dist)
        if np.any(steep):
            safe_delta = np.where(steep, delta, 1.0)
            est = 0.99 * (step_dist / safe_delta) * np.abs(c_val)
            target = abs_init[cx, cy, cz]
            abs_init[cx, cy, cz] = np.where(steep, np.minimum(target, est), target)

    repaired_mask = abs_init < abs_curr
    phi = np.where(phi < 0.0, -abs_init, abs_init)

    # Phase 2: monotone same-sign Eikonal relaxation sweeps, treating exact
    # zero-isosurface nodes (phi == 0.0) as known distance-0 boundary sources.
    tol_factor = 1.0 + policy.eikonal_tolerance
    sign_pos = phi > 0.0
    sign_neg = phi < 0.0
    sign_zero = phi == 0.0
    for _ in range(policy.max_iterations):
        abs_prev = np.abs(phi)
        abs_next = abs_prev.copy()
        for dx, dy, dz in _NEIGHBOR_OFFSETS:
            step_dist = math.sqrt((dx * hx) ** 2 + (dy * hy) ** 2 + (dz * hz) ** 2)
            cx, nx = _axis_slices(dx)
            cy, ny = _axis_slices(dy)
            cz, nz = _axis_slices(dz)
            can_relax_from = (
                sign_pos[cx, cy, cz] & (sign_pos[nx, ny, nz] | sign_zero[nx, ny, nz])
            ) | (sign_neg[cx, cy, cz] & (sign_neg[nx, ny, nz] | sign_zero[nx, ny, nz]))
            nbr_abs = abs_prev[nx, ny, nz]
            cur_abs = abs_next[cx, cy, cz]
            update = can_relax_from & ((nbr_abs + tol_factor * step_dist) < cur_abs)
            if np.any(update):
                abs_next[cx, cy, cz] = np.where(
                    update, np.minimum(cur_abs, nbr_abs + step_dist), cur_abs
                )
        changed = abs_next < abs_prev
        if not np.any(changed):
            break
        repaired_mask |= changed
        phi = np.where(sign_neg, -abs_next, abs_next)

    return phi, int(np.count_nonzero(repaired_mask))


def _compute_max_eikonal_defect(
    phi_dense: np.ndarray,
    fine_spacing: np.ndarray,
    narrow_band: float,
    /,
) -> float:
    """Compute maximum Godunov upwind Eikonal residual ``||grad(phi)| - 1|``."""
    if min(phi_dense.shape) < 3:
        return 0.0
    hx, hy, hz = float(fine_spacing[0]), float(fine_spacing[1]), float(fine_spacing[2])
    center = phi_dense[1:-1, 1:-1, 1:-1]
    dx_m = (center - phi_dense[:-2, 1:-1, 1:-1]) / hx
    dx_p = (phi_dense[2:, 1:-1, 1:-1] - center) / hx
    dy_m = (center - phi_dense[1:-1, :-2, 1:-1]) / hy
    dy_p = (phi_dense[1:-1, 2:, 1:-1] - center) / hy
    dz_m = (center - phi_dense[1:-1, 1:-1, :-2]) / hz
    dz_p = (phi_dense[1:-1, 1:-1, 2:] - center) / hz

    pos = center >= 0.0
    gx = np.where(
        pos,
        np.maximum(np.maximum(dx_m, -dx_p), 0.0),
        np.maximum(np.maximum(-dx_m, dx_p), 0.0),
    )
    gy = np.where(
        pos,
        np.maximum(np.maximum(dy_m, -dy_p), 0.0),
        np.maximum(np.maximum(-dy_m, dy_p), 0.0),
    )
    gz = np.where(
        pos,
        np.maximum(np.maximum(dz_m, -dz_p), 0.0),
        np.maximum(np.maximum(-dz_m, dz_p), 0.0),
    )
    grad_norm = np.sqrt(gx * gx + gy * gy + gz * gz)
    defect = np.abs(grad_norm - 1.0)
    band_mask = np.abs(center) <= max(narrow_band, 2.0 * max(hx, hy, hz))
    if np.any(band_mask):
        return float(np.max(defect[band_mask]))
    return float(np.max(defect))


def _coarse_block_trilinear(
    coarse_corners: np.ndarray,
    weights_0: np.ndarray,
    weights_1: np.ndarray,
    /,
) -> np.ndarray:
    """Evaluate trilinear interpolation of 8 coarse corners on the (S+1)^3 local lattice."""
    c00 = (
        coarse_corners[0, 0, 0] * weights_0[:, None, None]
        + coarse_corners[1, 0, 0] * weights_1[:, None, None]
    )
    c10 = (
        coarse_corners[0, 1, 0] * weights_0[:, None, None]
        + coarse_corners[1, 1, 0] * weights_1[:, None, None]
    )
    c01 = (
        coarse_corners[0, 0, 1] * weights_0[:, None, None]
        + coarse_corners[1, 0, 1] * weights_1[:, None, None]
    )
    c11 = (
        coarse_corners[0, 1, 1] * weights_0[:, None, None]
        + coarse_corners[1, 1, 1] * weights_1[:, None, None]
    )
    c0 = c00 * weights_0[None, :, None] + c10 * weights_1[None, :, None]
    c1 = c01 * weights_0[None, :, None] + c11 * weights_1[None, :, None]
    return c0 * weights_0[None, None, :] + c1 * weights_1[None, None, :]


def _prune_and_collect_subgrids(
    phi_dense: np.ndarray,
    coarse_f32: np.ndarray,
    coarse_dims: tuple[int, int, int],
    subgrid_size: int,
    narrow_band: float,
    linearity_threshold: float,
    /,
) -> tuple[np.ndarray, list[np.ndarray], int, int, float, float, float]:
    w, h, d = coarse_dims
    indirection = np.full((w, h, d), -1, dtype=np.int32)
    weights_1 = np.linspace(0.0, 1.0, subgrid_size + 1, dtype=np.float64)
    weights_0 = 1.0 - weights_1
    coarse_f64 = coarse_f32.astype(np.float64)

    kept_blocks: list[np.ndarray] = []
    pruned_band = 0
    pruned_linear = 0
    max_lin_err = 0.0
    subgrid_min = math.inf
    subgrid_max = -math.inf

    for ix in range(w):
        x0 = ix * subgrid_size
        x1 = x0 + subgrid_size + 1
        for iy in range(h):
            y0 = iy * subgrid_size
            y1 = y0 + subgrid_size + 1
            for iz in range(d):
                z0 = iz * subgrid_size
                z1 = z0 + subgrid_size + 1
                block = phi_dense[x0:x1, y0:y1, z0:z1]
                b_min = float(np.min(block))
                b_max = float(np.max(block))
                if b_min > narrow_band or b_max < -narrow_band:
                    pruned_band += 1
                    continue
                coarse_interp = _coarse_block_trilinear(
                    coarse_f64[ix : ix + 2, iy : iy + 2, iz : iz + 2],
                    weights_0,
                    weights_1,
                )
                lin_err = float(np.max(np.abs(block - coarse_interp)))
                if lin_err <= linearity_threshold:
                    pruned_linear += 1
                    if lin_err > max_lin_err:
                        max_lin_err = lin_err
                    continue
                indirection[ix, iy, iz] = len(kept_blocks)
                kept_blocks.append(block)
                if b_min < subgrid_min:
                    subgrid_min = b_min
                if b_max > subgrid_max:
                    subgrid_max = b_max

    if not kept_blocks:
        subgrid_min = 0.0
        subgrid_max = 0.0
    return (
        indirection,
        kept_blocks,
        pruned_band,
        pruned_linear,
        max_lin_err,
        subgrid_min,
        subgrid_max,
    )


def _quantize_subgrid_blocks(
    kept_blocks: list[np.ndarray],
    subgrid_size: int,
    quantization: SDFSubgridQuantization,
    subgrid_min: float,
    subgrid_max: float,
    /,
) -> tuple[np.ndarray, float, float, float]:
    local_dim = subgrid_size + 1
    np_dtype = _quantization_numpy_dtype(quantization)
    if not kept_blocks:
        empty = np.empty((0, local_dim, local_dim, local_dim), dtype=np_dtype)
        return empty, 0.0, 1.0, 0.0

    stacked = np.stack(kept_blocks, axis=0)
    match quantization:
        case "float32":
            atlas_f32 = stacked.astype(np.float32)
            max_f32_err = float(np.max(np.abs(atlas_f32.astype(np.float64) - stacked)))
            return atlas_f32, float(subgrid_min), 1.0, max_f32_err
        case "uint8" | "uint16":
            q_max = 255.0 if quantization == "uint8" else 65535.0
            min_f32 = float(np.float32(subgrid_min))
            max_f32 = float(np.float32(subgrid_max))
            if min_f32 > subgrid_min:
                min_f32 = float(np.nextafter(np.float32(min_f32), np.float32(-np.inf)))
            if max_f32 < subgrid_max:
                max_f32 = float(np.nextafter(np.float32(max_f32), np.float32(np.inf)))
            span = max_f32 - min_f32
            if span <= 0.0:
                zeros = np.zeros(stacked.shape, dtype=np_dtype)
                const_err = float(
                    np.max(np.abs(np.float32(min_f32).astype(np.float64) - stacked))
                )
                return zeros, min_f32, 0.0, const_err
            scale_f32 = float(np.float32(span / q_max))
            if min_f32 + q_max * scale_f32 < max_f32:
                scale_f32 = float(np.nextafter(np.float32(scale_f32), np.float32(np.inf)))
            quantized = np.clip(
                np.rint((stacked - min_f32) / scale_f32), 0.0, q_max
            ).astype(np_dtype)
            dequant_f32 = quantized.astype(np.float32) * np.float32(
                scale_f32
            ) + np.float32(min_f32)
            dequant_f64 = quantized.astype(np.float64) * scale_f32 + min_f32
            max_node_err = max(
                float(np.max(np.abs(dequant_f32.astype(np.float64) - stacked))),
                float(np.max(np.abs(dequant_f64 - stacked))),
            )
            q_bound = max(0.5 * scale_f32, max_node_err)
            return quantized, min_f32, scale_f32, q_bound
        case _ as unreachable:
            assert_never(unreachable)


def _outward_bounds_float32(
    lower_raw: np.ndarray, upper_raw: np.ndarray, /
) -> tuple[np.ndarray, np.ndarray]:
    """Round grid bounds outward to ``float32`` so lattice and stored bounds match."""
    lower_f32 = lower_raw.astype(np.float32)
    upper_f32 = upper_raw.astype(np.float32)
    lower_f32 = np.where(
        lower_f32.astype(np.float64) > lower_raw,
        np.nextafter(lower_f32, np.float32(-np.inf)),
        lower_f32,
    )
    upper_f32 = np.where(
        upper_f32.astype(np.float64) < upper_raw,
        np.nextafter(upper_f32, np.float32(np.inf)),
        upper_f32,
    )
    return lower_f32, upper_f32


@checked
def build_quantized_subgrid_sdf(
    source: TriangleBVH | CompiledGeometry,
    plan: QuantizedSubgridSDFPlan = QuantizedSubgridSDFPlan(),
) -> PreparedQuantizedSubgridSDF:
    """Build a two-level quantized narrow-band SDF on host from mesh or analytic source."""
    src_min, src_max, enclosure = _source_bounds_and_certificate(source)
    lower_raw, upper_raw = _resolve_grid_bounds(src_min, src_max, plan)
    lower_f32, upper_f32 = _outward_bounds_float32(lower_raw, upper_raw)
    lower = lower_f32.astype(np.float64)
    upper = upper_f32.astype(np.float64)
    w, h, d = plan.coarse_dims
    sg = plan.subgrid_size
    fine_nodes = (w * sg + 1, h * sg + 1, d * sg + 1)
    fine_spacing = (upper - lower) / np.asarray(
        (w * sg, h * sg, d * sg), dtype=np.float64
    )
    diag = float(np.linalg.norm(upper - lower))
    narrow_band = (
        plan.narrow_band_thickness
        if plan.narrow_band_thickness is not None
        else plan.narrow_band_relative * diag
    )

    phi_dense = _evaluate_dense_lattice(source, lower, upper, fine_nodes, plan)
    phi_dense, repaired_voxels = _repair_holes_eikonal(
        phi_dense, fine_spacing, plan.hole_repair
    )
    max_eikonal = _compute_max_eikonal_defect(phi_dense, fine_spacing, narrow_band)

    coarse_raw = phi_dense[::sg, ::sg, ::sg]
    coarse_f32 = coarse_raw.astype(np.float32)
    coarse_err = float(np.max(np.abs(coarse_f32.astype(np.float64) - coarse_raw)))
    linearity_threshold = plan.linearity_tolerance * diag
    (
        indirection,
        kept_blocks,
        pruned_band,
        pruned_linear,
        max_lin_err,
        subgrid_min,
        subgrid_max,
    ) = _prune_and_collect_subgrids(
        phi_dense,
        coarse_f32,
        plan.coarse_dims,
        sg,
        narrow_band,
        linearity_threshold,
    )
    atlas, min_val, scale_val, subgrid_q_bound = _quantize_subgrid_blocks(
        kept_blocks, sg, plan.quantization, subgrid_min, subgrid_max
    )
    q_bound = max(subgrid_q_bound, coarse_err)

    dense_bytes = int(np.prod(fine_nodes)) * 4
    compressed_bytes = (
        coarse_f32.size * 4
        + indirection.size * 4
        + atlas.size * _quantization_itemsize(plan.quantization)
    )
    compression_ratio = float(dense_bytes) / float(max(compressed_bytes, 1))
    evidence = QuantizedSubgridSDFEvidence(
        coarse_cells=w * h * d,
        active_blocks=len(kept_blocks),
        pruned_outside_band_blocks=pruned_band,
        pruned_linear_blocks=pruned_linear,
        quantization_error_bound=q_bound,
        max_linearity_pruning_error=max_lin_err,
        repaired_hole_voxels=repaired_voxels,
        max_eikonal_defect=max_eikonal,
        subgrid_min_value=subgrid_min,
        subgrid_max_value=subgrid_max,
        compression_ratio=compression_ratio,
        enclosure_certified=enclosure is not None,
        source_evaluation_error=(
            None if enclosure is None else enclosure.field.evaluation_error
        ),
        source_lipschitz_bound=(
            None if enclosure is None else enclosure.field.lipschitz_upper_bound
        ),
        finite=True,
    )
    return PreparedQuantizedSubgridSDF(
        coarse_sdf=coarse_f32,
        indirection_table=indirection,
        subgrid_atlas=atlas,
        lower_bound=lower_f32,
        upper_bound=upper_f32,
        subgrid_min_value=np.float32(min_val),
        subgrid_scale=np.float32(scale_val),
        quantization=plan.quantization,
        coarse_dims=plan.coarse_dims,
        subgrid_size=sg,
        quantization_error_bound=q_bound,
        plan=plan,
        evidence=evidence,
        enclosure=enclosure,
    )


def _trilinear_value_and_gradient(
    f000: Array,
    f100: Array,
    f010: Array,
    f110: Array,
    f001: Array,
    f101: Array,
    f011: Array,
    f111: Array,
    tx: Array,
    ty: Array,
    tz: Array,
    inv_spacing: Array,
    /,
) -> tuple[Array, Array]:
    """Exact analytical trilinear interpolation value and physical gradient."""
    a = f100 - f000
    b = f110 - f010
    c = f101 - f001
    d = f111 - f011

    c00 = f000 + tx * a
    c10 = f010 + tx * b
    c01 = f001 + tx * c
    c11 = f011 + tx * d

    c0 = c00 + ty * (c10 - c00)
    c1 = c01 + ty * (c11 - c01)
    value = c0 + tz * (c1 - c0)

    d0 = a + ty * (b - a)
    d1 = c + ty * (d - c)
    df_dtx = d0 + tz * (d1 - d0)
    df_dty = (c10 - c00) + tz * ((c11 - c01) - (c10 - c00))
    df_dtz = c1 - c0

    gradient = jnp.stack(
        (
            df_dtx * inv_spacing[0],
            df_dty * inv_spacing[1],
            df_dtz * inv_spacing[2],
        ),
        axis=-1,
    )
    return value, gradient


def _gather_coarse_corners(
    coarse_sdf: Array,
    ix: Array,
    iy: Array,
    iz: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    ix1 = ix + jnp.int32(1)
    iy1 = iy + jnp.int32(1)
    iz1 = iz + jnp.int32(1)
    return (
        coarse_sdf[ix, iy, iz].astype(dtype),
        coarse_sdf[ix1, iy, iz].astype(dtype),
        coarse_sdf[ix, iy1, iz].astype(dtype),
        coarse_sdf[ix1, iy1, iz].astype(dtype),
        coarse_sdf[ix, iy, iz1].astype(dtype),
        coarse_sdf[ix1, iy, iz1].astype(dtype),
        coarse_sdf[ix, iy1, iz1].astype(dtype),
        coarse_sdf[ix1, iy1, iz1].astype(dtype),
    )


def _gather_subgrid_corners(
    sdf: PreparedQuantizedSubgridSDF,
    slot: Array,
    lx: Array,
    ly: Array,
    lz: Array,
    dtype: jnp.dtype,
    /,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    atlas = sdf.subgrid_atlas
    lx1 = lx + jnp.int32(1)
    ly1 = ly + jnp.int32(1)
    lz1 = lz + jnp.int32(1)
    raw = (
        atlas[slot, lx, ly, lz].astype(dtype),
        atlas[slot, lx1, ly, lz].astype(dtype),
        atlas[slot, lx, ly1, lz].astype(dtype),
        atlas[slot, lx1, ly1, lz].astype(dtype),
        atlas[slot, lx, ly, lz1].astype(dtype),
        atlas[slot, lx1, ly, lz1].astype(dtype),
        atlas[slot, lx, ly1, lz1].astype(dtype),
        atlas[slot, lx1, ly1, lz1].astype(dtype),
    )
    if sdf.quantization == "float32":
        return raw
    scale = sdf.subgrid_scale.astype(dtype)
    offset = sdf.subgrid_min_value.astype(dtype)
    return (
        raw[0] * scale + offset,
        raw[1] * scale + offset,
        raw[2] * scale + offset,
        raw[3] * scale + offset,
        raw[4] * scale + offset,
        raw[5] * scale + offset,
        raw[6] * scale + offset,
        raw[7] * scale + offset,
    )


def _evaluate_in_box(
    sdf: PreparedQuantizedSubgridSDF,
    box_pos: Array,
    /,
) -> tuple[Array, Array, Array]:
    """Evaluate exact two-level trilinear distance and analytical physical gradient."""
    dtype = box_pos.dtype
    one = jnp.asarray(1.0, dtype=dtype)
    lead_ones = (1,) * (box_pos.ndim - 1)
    lower = sdf.lower_bound.astype(dtype)
    lower_b = lower.reshape((*lead_ones, 3))
    coarse_dx = sdf.coarse_spacing.astype(dtype)
    inv_coarse_dx = one / coarse_dx
    inv_coarse_b = inv_coarse_dx.reshape((*lead_ones, 3))
    w, h, d = sdf.coarse_dims

    c_coord = (box_pos - lower_b) * inv_coarse_b
    # Floor cell selection is discrete; stop gradient on integer indices only.
    c_floor = jax.lax.stop_gradient(jnp.floor(c_coord).astype(jnp.int32))
    ix = jnp.clip(c_floor[..., 0], jnp.int32(0), jnp.int32(w - 1))
    iy = jnp.clip(c_floor[..., 1], jnp.int32(0), jnp.int32(h - 1))
    iz = jnp.clip(c_floor[..., 2], jnp.int32(0), jnp.int32(d - 1))

    tc_x = c_coord[..., 0] - ix.astype(dtype)
    tc_y = c_coord[..., 1] - iy.astype(dtype)
    tc_z = c_coord[..., 2] - iz.astype(dtype)

    coarse_corners = _gather_coarse_corners(sdf.coarse_sdf, ix, iy, iz, dtype)
    coarse_val, coarse_grad = _trilinear_value_and_gradient(
        *coarse_corners, tc_x, tc_y, tc_z, inv_coarse_dx
    )

    if sdf.active_block_count == 0:
        return coarse_val, coarse_grad, jnp.zeros(box_pos.shape[:-1], dtype=jnp.bool_)

    slot = sdf.indirection_table[ix, iy, iz]
    has_subgrid = slot >= jnp.int32(0)
    safe_slot = jnp.maximum(slot, jnp.int32(0))

    sg = sdf.subgrid_size
    sg_f = jnp.asarray(sg, dtype=dtype)
    fine_dx = sdf.fine_spacing.astype(dtype)
    inv_fine_dx = one / fine_dx
    f_local_x = (box_pos[..., 0] - lower[0]) * inv_fine_dx[0] - ix.astype(dtype) * sg_f
    f_local_y = (box_pos[..., 1] - lower[1]) * inv_fine_dx[1] - iy.astype(dtype) * sg_f
    f_local_z = (box_pos[..., 2] - lower[2]) * inv_fine_dx[2] - iz.astype(dtype) * sg_f

    lx = jnp.clip(
        jax.lax.stop_gradient(jnp.floor(f_local_x).astype(jnp.int32)),
        jnp.int32(0),
        jnp.int32(sg - 1),
    )
    ly = jnp.clip(
        jax.lax.stop_gradient(jnp.floor(f_local_y).astype(jnp.int32)),
        jnp.int32(0),
        jnp.int32(sg - 1),
    )
    lz = jnp.clip(
        jax.lax.stop_gradient(jnp.floor(f_local_z).astype(jnp.int32)),
        jnp.int32(0),
        jnp.int32(sg - 1),
    )
    tf_x = f_local_x - lx.astype(dtype)
    tf_y = f_local_y - ly.astype(dtype)
    tf_z = f_local_z - lz.astype(dtype)

    fine_corners = _gather_subgrid_corners(sdf, safe_slot, lx, ly, lz, dtype)
    fine_val, fine_grad = _trilinear_value_and_gradient(
        *fine_corners, tf_x, tf_y, tf_z, inv_fine_dx
    )

    val = switch_where(
        SDF_SUBGRID_LEVEL_SELECT_SWITCH.owner,
        has_subgrid,
        fine_val,
        coarse_val,
        indicator=slot.astype(dtype),
    )
    grad = jnp.where(has_subgrid[..., None], fine_grad, coarse_grad)
    return val, grad, has_subgrid


@checked
def sample_quantized_subgrid_sdf(
    sdf: PreparedQuantizedSubgridSDF,
    points: ArrayLike,
    *,
    gradient_floor: float = 1.0e-8,
) -> QuantizedSDFQueryResult:
    """Sample a two-level quantized SDF with analytical derivatives and extrapolation.

    Inside the SDF bounding box, returns exact trilinear value and exact
    analytical physical partial derivatives matching ``jax.grad``. Outside the
    box, extrapolates continuously with exact matching analytical gradients:
    ``sqrt(d_in(box_pos)**2 + ||q - box_pos||**2)`` when ``d_in >= 0`` (a
    strictly 1-Lipschitz conservative lower bound for enclosed geometry) and
    ``d_in(box_pos) + ||q - box_pos||`` when ``d_in < 0`` (continuous across
    both the box boundary and ``d_in == 0``).
    """
    floor_scalar = _validate_finite_float(gradient_floor, "gradient_floor", positive=True)
    raw = jnp.asarray(points)
    if raw.dtype == jnp.bool_ or jnp.issubdtype(raw.dtype, jnp.complexfloating):
        raise TypeError("Query points must contain real numeric values.")
    if not jnp.issubdtype(raw.dtype, jnp.floating):
        raw = raw.astype(jnp.float64)
    if raw.ndim < 1 or raw.shape[-1] != 3:
        raise ValueError(f"Query points must have trailing shape (3,); got {raw.shape}.")

    dtype = raw.dtype
    zero = jnp.asarray(0.0, dtype=dtype)
    one = jnp.asarray(1.0, dtype=dtype)
    floor = jnp.asarray(floor_scalar, dtype=dtype)
    lead_ones = (1,) * (raw.ndim - 1)
    lower = sdf.lower_bound.astype(dtype).reshape((*lead_ones, 3))
    upper = sdf.upper_bound.astype(dtype).reshape((*lead_ones, 3))

    finite_points = jnp.all(jnp.isfinite(raw), axis=-1)
    safe_points = jnp.where(finite_points[..., None], raw, lower)
    box_pos = switch_clip(
        SDF_SUBGRID_CLAMP_SWITCH.owner,
        safe_points,
        lower,
        upper,
    )
    diff = safe_points - box_pos
    box_margin = jnp.minimum(
        jnp.min(safe_points - lower, axis=-1),
        jnp.min(upper - safe_points, axis=-1),
    )
    in_bounds = finite_points & (box_margin >= zero)

    d_in, g_in, used_subgrid = _evaluate_in_box(sdf, box_pos)
    g_norm = safe_norm(g_in, axis=-1, keepdims=True)
    g_valid = g_norm[..., 0] >= floor
    fallback_dir = jnp.broadcast_to(jnp.asarray(_FALLBACK_UNIT, dtype=dtype), g_in.shape)
    g_unit = switch_where(
        SDF_SUBGRID_GRADIENT_FLOOR_SWITCH.owner,
        g_valid[..., None],
        g_in / domain_guard(g_valid[..., None], g_norm, one),
        fallback_dir,
        indicator=g_norm[..., 0] - floor,
        resolution=floor,
    )

    # Continuous, gradient-consistent outside-box extrapolation:
    # - d_in >= 0: sqrt(d_in(box_pos)^2 + ||q - box_pos||^2) (strictly 1-Lipschitz
    #   and a conservative lower bound for any solid enclosed in the grid box).
    # - d_in < 0: d_in(box_pos) + ||q - box_pos|| (continuous at r = 0 and d_in = 0).
    clamped_axis = (safe_points < lower) | (safe_points > upper)
    g_tang = jnp.where(clamped_axis, zero, g_in)
    r_sq = jnp.sum(diff * diff, axis=-1)
    r = safe_norm(diff, axis=-1)
    nonneg_d = d_in >= zero
    pos_active = (~in_bounds) & nonneg_d
    neg_active = (~in_bounds) & (~nonneg_d)

    s_pos = jnp.sqrt(domain_guard(pos_active, d_in * d_in + r_sq, one))
    extrap_pos_dist = s_pos
    extrap_pos_grad = (diff + d_in[..., None] * g_tang) / s_pos[..., None]

    r_safe = domain_guard(neg_active, r, one)
    extrap_neg_dist = d_in + r
    extrap_neg_grad = diff / r_safe[..., None] + g_tang

    extrap_dist = jnp.where(nonneg_d, extrap_pos_dist, extrap_neg_dist)
    extrap_grad = jnp.where(nonneg_d[..., None], extrap_pos_grad, extrap_neg_grad)
    extrap_g_norm = safe_norm(extrap_grad, axis=-1, keepdims=True)
    extrap_g_valid = extrap_g_norm[..., 0] >= floor
    extrap_normal = jnp.where(
        extrap_g_valid[..., None],
        extrap_grad / domain_guard(extrap_g_valid[..., None], extrap_g_norm, one),
        fallback_dir,
    )

    distance = jnp.where(in_bounds, d_in, extrap_dist)
    gradient = jnp.where(in_bounds[..., None], g_in, extrap_grad)
    normal = jnp.where(in_bounds[..., None], g_unit, extrap_normal)
    degenerate = finite_points & (~g_valid) & in_bounds

    nan = jnp.asarray(jnp.nan, dtype=dtype)
    distance = jnp.where(finite_points, distance, nan)
    gradient = jnp.where(finite_points[..., None], gradient, nan)
    normal = jnp.where(finite_points[..., None], normal, nan)

    reason_bits = (
        reason_bits_where(finite_points, AdmissibilityReason.NONFINITE)
        | reason_bits_where(in_bounds, _OUTSIDE_BOX_REASON_BITS)
        | reason_bits_where(~degenerate, SDFSubgridReason.DEGENERATE_GRADIENT)
    )
    margin = jnp.where(finite_points, box_margin, jnp.asarray(-jnp.inf, dtype=dtype))
    admissibility = AdmissibilityHeader(
        margin,
        reason_bits,
        f"quantized-subgrid-sdf:{sdf.sdf_id}",
        sdf.evidence.evidence_id,
    )
    return QuantizedSDFQueryResult(
        distance=distance,
        gradient=gradient,
        normal=normal,
        in_bounds=in_bounds,
        used_subgrid=used_subgrid & finite_points,
        degenerate_gradient=degenerate,
        quantization_error_bound=jnp.asarray(sdf.quantization_error_bound, dtype=dtype),
        admissibility=admissibility,
    )


__all__ = [
    "CoarseNodeXDim",
    "CoarseNodeYDim",
    "CoarseNodeZDim",
    "CoarseXDim",
    "CoarseYDim",
    "CoarseZDim",
    "PreparedQuantizedSubgridSDF",
    "QuantizedSDFQueryResult",
    "QuantizedSubgridSDFEvidence",
    "QuantizedSubgridSDFPlan",
    "SDFHoleRepairMode",
    "SDFHoleRepairPolicy",
    "SDFQueryDim",
    "SDFQueryDims",
    "SDFSubgridQuantization",
    "SDFSubgridReason",
    "SDF_SUBGRID_CLAMP_SWITCH",
    "SDF_SUBGRID_GRADIENT_FLOOR_SWITCH",
    "SDF_SUBGRID_LEVEL_SELECT_SWITCH",
    "SubgridBlockDim",
    "SubgridLocalDim",
    "build_quantized_subgrid_sdf",
    "sample_quantized_subgrid_sdf",
]
