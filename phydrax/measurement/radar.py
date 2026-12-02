#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Weather-radar polar volumes and FMCW signal transforms."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import assert_never, Literal

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._fingerprint import array_tree_fingerprint, canonical_fingerprint
from .._physical import SpatialCoordinateContract
from .._strict import StrictModule
from .._trainable import NonTrainableState
from .._validation import positive_finite_float, positive_integer
from ..interchange._netcdf_core import NetCDFReader, open_netcdf_resource
from ..qualification import open_reference_artifact, ReferenceArtifactManifest
from ..sensing._waveforms import FMCWWaveform, RadarTimelinePlan
from ..signal._windows import (
    blackman_harris_window,
    blackman_window,
    dolph_chebyshev_window,
    hamming_window,
    taylor_window,
)
from ..typing import checked, parse
from ..units import (
    ANGLE,
    AREA,
    conversion_factor,
    DEGREE,
    derived_unit,
    LENGTH,
    METER,
    ONE,
    RADIAN,
    SECOND,
    TIME,
    UnitDefinition,
)
from ._asset import (
    AcquisitionIdentity,
    DataOrigin,
    DataStage,
    DerivationRecord,
    MeasurementAsset,
)
from ._collection import MeasurementCollection, MeasurementRole, MeasurementRoleAssignment
from ._field import QuantityField, SamplingSemantics, SpatialSamplingKind
from ._quantity import QuantitySpec, ValueLayout


@dataclass(frozen=True, slots=True)
class PolarVolumeSupport:
    azimuth: np.ndarray
    elevation: np.ndarray
    range_gates: np.ndarray
    frame_id: str
    angle_unit: UnitDefinition
    range_unit: UnitDefinition
    sample_shape: tuple[int, int] = field(init=False)
    support_id: str = field(init=False)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.angle_unit, UnitDefinition)
            or self.angle_unit.dimension != ANGLE
            or not isinstance(self.range_unit, UnitDefinition)
            or self.range_unit.dimension != LENGTH
        ):
            raise ValueError(
                "Polar support requires explicit angle and length UnitDefinition values."
            )
        if (
            not isinstance(self.frame_id, str)
            or not self.frame_id
            or self.frame_id != self.frame_id.strip()
        ):
            raise ValueError("frame_id must be canonical nonempty text.")
        azimuth = np.array(self.azimuth, dtype=np.float64, copy=True)
        elevation = np.array(self.elevation, dtype=np.float64, copy=True)
        ranges = np.array(self.range_gates, dtype=np.float64, copy=True)
        if (
            azimuth.ndim != 1
            or azimuth.size < 1
            or ranges.size < 1
            or elevation.shape != azimuth.shape
            or ranges.ndim != 1
            or np.any(ranges < 0.0)
            or not np.all(np.diff(ranges) > 0.0)
        ):
            raise ValueError(
                "Polar support requires ray azimuth/elevation and increasing ranges."
            )
        for value in (azimuth, elevation, ranges):
            if not np.all(np.isfinite(value)):
                raise ValueError("Polar support coordinates must be finite.")
            value.setflags(write=False)
        object.__setattr__(self, "azimuth", azimuth)
        object.__setattr__(self, "elevation", elevation)
        object.__setattr__(self, "range_gates", ranges)
        object.__setattr__(self, "sample_shape", (azimuth.size, ranges.size))
        object.__setattr__(
            self,
            "support_id",
            canonical_fingerprint(
                {
                    "kind": "radar-polar-volume-support",
                    "azimuth": array_tree_fingerprint(azimuth),
                    "elevation": array_tree_fingerprint(elevation),
                    "ranges": array_tree_fingerprint(ranges),
                    "frame": self.frame_id,
                    "angle_unit": self.angle_unit.unit_id,
                    "range_unit": self.range_unit.unit_id,
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class FMCWAcquisition:
    carrier_frequency: float
    chirp_slope: float
    sample_interval: float
    chirp_interval: float
    receiver_positions: np.ndarray
    acquisition_id: str
    coordinate_contract: SpatialCoordinateContract
    time_unit: UnitDefinition
    acquisition_contract_id: str = field(init=False)

    def __post_init__(self) -> None:
        if not isinstance(self.coordinate_contract, SpatialCoordinateContract):
            raise TypeError("coordinate_contract must be SpatialCoordinateContract.")
        if (
            not isinstance(self.time_unit, UnitDefinition)
            or self.time_unit.dimension != TIME
        ):
            raise ValueError("time_unit must be a time UnitDefinition.")
        if (
            not isinstance(self.acquisition_id, str)
            or not self.acquisition_id
            or self.acquisition_id != self.acquisition_id.strip()
        ):
            raise ValueError("acquisition_id must be canonical nonempty text.")
        positions = np.array(self.receiver_positions, dtype=np.float64, copy=True)
        if (
            positions.ndim != 2
            or positions.shape[1] != 3
            or positions.shape[0] < 1
            or not np.all(np.isfinite(positions))
        ):
            raise ValueError("receiver_positions must have shape (receivers, 3).")
        if any(
            value <= 0.0 or not np.isfinite(value)
            for value in (
                self.carrier_frequency,
                self.chirp_slope,
                self.sample_interval,
                self.chirp_interval,
            )
        ):
            raise ValueError("FMCW timing and carrier parameters must be positive.")
        positions.setflags(write=False)
        object.__setattr__(self, "receiver_positions", positions)
        object.__setattr__(
            self,
            "acquisition_contract_id",
            canonical_fingerprint(
                {
                    "kind": "fmcw-acquisition",
                    "carrier_frequency": self.carrier_frequency,
                    "chirp_slope": self.chirp_slope,
                    "sample_interval": self.sample_interval,
                    "chirp_interval": self.chirp_interval,
                    "receiver_positions": array_tree_fingerprint(positions),
                    "coordinates": self.coordinate_contract.spatial_id,
                    "time_unit": self.time_unit.unit_id,
                    "acquisition": self.acquisition_id,
                }
            ),
        )


type FMCWWindowKind = Literal[
    "hann",
    "hamming",
    "blackman",
    "blackman-harris",
    "rectangular",
    "taylor",
    "dolph-chebyshev",
]


def _build_fmcw_window(
    kind: FMCWWindowKind,
    length: int,
    sidelobe_db: float,
    taylor_nbar: int,
    /,
) -> Array:
    match kind:
        case "hann":
            return jnp.hanning(length)
        case "rectangular":
            return jnp.ones((length,), dtype=jnp.asarray(0.0).dtype)
        case "hamming":
            return hamming_window(length, periodic=False)
        case "blackman":
            return blackman_window(length, periodic=False)
        case "blackman-harris":
            return blackman_harris_window(length, periodic=False)
        case "taylor":
            return taylor_window(
                length, nbar=taylor_nbar, sidelobe_db=sidelobe_db, periodic=False
            )
        case "dolph-chebyshev":
            return dolph_chebyshev_window(length, sidelobe_db, periodic=False)
        case _:
            assert_never(kind)


@checked
def fmcw_acquisition_from_waveform(
    waveform: FMCWWaveform,
    sample_rate_hz: float,
    receiver_positions: ArrayLike,
    coordinate_contract: SpatialCoordinateContract,
    /,
    *,
    timeline: RadarTimelinePlan | None = None,
    chirp_interval_s: float | None = None,
    acquisition_id: str = "fmcw-waveform",
    time_unit: UnitDefinition = SECOND,
) -> FMCWAcquisition:
    """Construct an :class:`FMCWAcquisition` from an :class:`FMCWWaveform` and timeline."""
    fs = positive_finite_float(sample_rate_hz, "sample_rate_hz")
    if timeline is not None and chirp_interval_s is not None:
        raise ValueError("Provide at most one of timeline or chirp_interval_s.")
    if timeline is not None:
        pri_s = timeline.nominal_pri_s
        if pri_s <= 0.0:
            raise ValueError("timeline must define a strictly positive nominal PRI.")
    elif chirp_interval_s is not None:
        pri_s = positive_finite_float(chirp_interval_s, "chirp_interval_s")
    else:
        pri_s = waveform.duration_s
    if time_unit.dimension != TIME:
        raise ValueError("time_unit must be a time UnitDefinition.")
    s_to_tu = float(conversion_factor(SECOND, time_unit))
    positions = np.asarray(receiver_positions, dtype=np.float64)
    return FMCWAcquisition(
        carrier_frequency=waveform.carrier_frequency_hz / s_to_tu,
        chirp_slope=abs(waveform.chirp_slope_hz_per_s) / (s_to_tu * s_to_tu),
        sample_interval=(1.0 / fs) * s_to_tu,
        chirp_interval=pri_s * s_to_tu,
        receiver_positions=positions,
        acquisition_id=acquisition_id,
        coordinate_contract=coordinate_contract,
        time_unit=time_unit,
    )


class FMCWTransformResult(StrictModule, NonTrainableState):
    range_doppler_channels: Array
    range_doppler_power: Array
    range_axis: Array
    doppler_axis: Array
    finite: Array
    successful: Array
    range_unit_id: str = eqx.field(static=True)
    doppler_unit_id: str = eqx.field(static=True)
    frame_id: str = eqx.field(static=True)


class FMCWTransformPlan(StrictModule, NonTrainableState):
    acquisition: FMCWAcquisition = eqx.field(static=True)
    window_fast: Array
    window_slow: Array
    propagation_speed: float = eqx.field(static=True)

    @checked
    def __init__(
        self,
        acquisition: FMCWAcquisition,
        fast_samples: int,
        chirps: int,
        /,
        *,
        propagation_speed: float,
        propagation_speed_unit: UnitDefinition,
        window_fast: FMCWWindowKind = "hann",
        window_slow: FMCWWindowKind = "hann",
        window_sidelobe_db: float = 40.0,
        taylor_nbar: int = 4,
    ) -> None:
        for name, value in (("fast_samples", fast_samples), ("chirps", chirps)):
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise TypeError(f"{name} must be an integer.")
            if value < 1:
                raise ValueError(f"{name} must be positive.")
        fast_kind = parse(window_fast, FMCWWindowKind, "window_fast")
        slow_kind = parse(window_slow, FMCWWindowKind, "window_slow")
        sidelobe = positive_finite_float(window_sidelobe_db, "window_sidelobe_db")
        nbar = positive_integer(taylor_nbar, "taylor_nbar")
        target_speed_unit = derived_unit(
            "fmcw-length-per-time",
            (
                (acquisition.coordinate_contract.length_unit, 1),
                (acquisition.time_unit, -1),
            ),
        )
        speed = float(propagation_speed) * float(
            conversion_factor(propagation_speed_unit, target_speed_unit)
        )
        if not np.isfinite(speed) or speed <= 0.0:
            raise ValueError("propagation_speed must be finite and positive.")
        self.acquisition = acquisition
        self.window_fast = _build_fmcw_window(fast_kind, fast_samples, sidelobe, nbar)
        self.window_slow = _build_fmcw_window(slow_kind, chirps, sidelobe, nbar)
        self.propagation_speed = speed

    def evaluate(self, adc: ArrayLike, /) -> FMCWTransformResult:
        values = jnp.asarray(adc)
        expected = (
            self.window_slow.size,
            self.window_fast.size,
            self.acquisition.receiver_positions.shape[0],
        )
        if values.shape != expected or not jnp.issubdtype(
            values.dtype, jnp.complexfloating
        ):
            raise ValueError(f"adc must be complex with shape {expected}.")
        windowed = (
            values
            * self.window_slow.astype(values.dtype)[:, None, None]
            * self.window_fast.astype(values.dtype)[None, :, None]
        )
        range_spectrum = jnp.fft.fft(windowed, axis=1, norm="ortho")[
            :, : self.window_fast.size // 2
        ]
        range_doppler = jnp.fft.fftshift(
            jnp.fft.fft(range_spectrum, axis=0, norm="ortho"), axes=0
        )
        beat = jnp.fft.fftfreq(self.window_fast.size, d=self.acquisition.sample_interval)[
            : self.window_fast.size // 2
        ]
        ranges = (
            jnp.asarray(self.propagation_speed, dtype=beat.dtype)
            * beat
            / jnp.asarray(2.0 * self.acquisition.chirp_slope, dtype=beat.dtype)
        )
        doppler = jnp.fft.fftshift(
            jnp.fft.fftfreq(self.window_slow.size, d=self.acquisition.chirp_interval)
        )
        power = jnp.sum(jnp.real(range_doppler * jnp.conj(range_doppler)), axis=-1)
        finite = jnp.all(jnp.isfinite(power))
        return FMCWTransformResult(
            range_doppler,
            power,
            ranges,
            doppler,
            finite,
            finite,
            self.acquisition.coordinate_contract.length_unit.unit_id,
            derived_unit(
                "fmcw-doppler-frequency",
                ((self.acquisition.time_unit, -1),),
            ).unit_id,
            self.acquisition.coordinate_contract.reference_frame,
        )


@dataclass(frozen=True, slots=True)
class AutomotiveRadarProfile:
    frame_id: str
    range_unit: UnitDefinition
    velocity_unit: UnitDefinition
    radar_cross_section_unit: UnitDefinition

    def __post_init__(self) -> None:
        if (
            not isinstance(self.frame_id, str)
            or not self.frame_id
            or self.frame_id != self.frame_id.strip()
        ):
            raise ValueError("frame_id must be canonical nonempty text.")
        if not all(
            isinstance(unit, UnitDefinition)
            for unit in (
                self.range_unit,
                self.velocity_unit,
                self.radar_cross_section_unit,
            )
        ):
            raise TypeError("Radar profile units must be UnitDefinition values.")
        if (
            self.range_unit.dimension != LENGTH
            or self.velocity_unit.dimension != LENGTH / TIME
            or self.radar_cross_section_unit.dimension != AREA
        ):
            raise ValueError(
                "Radar profile units must have length, velocity, and area dimensions."
            )

    def lower(
        self,
        detections: ArrayLike,
        reference: ReferenceArtifactManifest,
        /,
        *,
        asset_id: str,
    ) -> MeasurementCollection:
        values = np.asarray(detections, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError(
                "detections must contain range, azimuth, radial velocity, and radar cross section."
            )
        from ._support import IndexSampleSupport

        support = IndexSampleSupport(
            (values.shape[0],), ("detection",), frame_id=self.frame_id
        )
        acquisition = AcquisitionIdentity(
            asset_id, asset_id, "automotive-radar", "detection-profile"
        )
        derivation = DerivationRecord(
            DataOrigin.EXTERNAL,
            DataStage.DERIVED,
            transformation_id=f"{asset_id}:radar-profile",
        )
        specifications = (
            ("range", self.range_unit, "physical.range"),
            ("azimuth", RADIAN, "sensor.azimuth"),
            ("radial-velocity", self.velocity_unit, "physical.radial-velocity"),
            ("radar-cross-section", self.radar_cross_section_unit, "radar.cross-section"),
        )
        assets = []
        for column, (name, unit, compatibility) in enumerate(specifications):
            field = QuantityField(
                f"{asset_id}.{name}.field",
                QuantitySpec("radar", name, name, unit, compatibility),
                ValueLayout.scalar(),
                support,
                SamplingSemantics(SpatialSamplingKind.EVENT),
                values[:, column],
            )
            assets.append(
                MeasurementAsset.from_single_reference(
                    f"{asset_id}.{name}",
                    field,
                    reference,
                    derivation,
                    acquisition=acquisition,
                )
            )
        return MeasurementCollection(
            asset_id,
            asset_id,
            tuple(assets),
            tuple(
                MeasurementRoleAssignment(value.asset_id, MeasurementRole.OBSERVATION)
                for value in assets
            ),
        )


_CF_UNIT_ALIASES = {
    "1": ONE,
    "m": METER,
    "meter": METER,
    "meters": METER,
    "rad": RADIAN,
    "radian": RADIAN,
    "radians": RADIAN,
    "deg": DEGREE,
    "degree": DEGREE,
    "degrees": DEGREE,
}


def _require_cf_unit(
    dataset: NetCDFReader, expected: UnitDefinition, name: str, /
) -> None:
    raw = dataset.text_attr("units", variable=name, required=False)
    if raw is None:
        raise ValueError(f"CF/Radial variable {name!r} lacks a units attribute.")
    normalized = raw.strip().lower()
    alias = _CF_UNIT_ALIASES.get(normalized)
    if raw.strip() != expected.symbol and (
        alias is None or alias.unit_id != expected.unit_id
    ):
        raise ValueError(
            f"CF/Radial source unit for {name!r} disagrees with the declared unit."
        )


def _read_cfradial_assets(
    dataset: NetCDFReader,
    reference: ReferenceArtifactManifest,
    *,
    campaign_id: str,
    quantity_units: Mapping[str, UnitDefinition],
    angle_unit: UnitDefinition,
    range_unit: UnitDefinition,
    frame_id: str,
    maximum_gates: int,
) -> list[MeasurementAsset]:
    coord_frame = dataset.text_attr("coordinate_frame", required=False)
    if coord_frame != frame_id:
        raise ValueError(
            "CF/Radial coordinate_frame must exactly match the declared frame_id."
        )
    for coord_name in ("azimuth", "elevation", "range"):
        if not dataset.has_variable(coord_name):
            raise ValueError(f"CF/Radial coordinate {coord_name!r} is absent.")
    _require_cf_unit(dataset, angle_unit, "azimuth")
    _require_cf_unit(dataset, angle_unit, "elevation")
    _require_cf_unit(dataset, range_unit, "range")
    az_shape = dataset.variable_shape("azimuth")
    el_shape = dataset.variable_shape("elevation")
    rg_shape = dataset.variable_shape("range")
    if (
        len(az_shape) != 1
        or len(rg_shape) != 1
        or el_shape != az_shape
        or az_shape[0] < 1
        or rg_shape[0] < 1
    ):
        raise ValueError(
            "Polar support requires ray azimuth/elevation and increasing ranges."
        )
    if az_shape[0] * rg_shape[0] > maximum_gates:
        raise MemoryError("CF/Radial volume exceeds maximum_gates.")
    ray_dims = dataset.variable_dimensions("azimuth")
    range_dims = dataset.variable_dimensions("range")
    if ray_dims != dataset.variable_dimensions("elevation") or ray_dims == range_dims:
        raise ValueError("CF/Radial ray and range dimensions do not match polar support.")
    azimuth, az_valid = dataset.read_cf_variable("azimuth", max_elements=maximum_gates)
    elevation, el_valid = dataset.read_cf_variable(
        "elevation", max_elements=maximum_gates
    )
    ranges, range_valid = dataset.read_cf_variable("range", max_elements=maximum_gates)
    if not (az_valid.all() and el_valid.all() and range_valid.all()):
        raise ValueError("CF/Radial support coordinates must all be valid.")
    support = PolarVolumeSupport(
        azimuth,
        elevation,
        ranges,
        frame_id,
        angle_unit,
        range_unit,
    )
    known = (
        "reflectivity",
        "velocity",
        "spectrum_width",
        "differential_reflectivity",
        "cross_correlation_ratio",
        "differential_phase",
    )
    assets: list[MeasurementAsset] = []
    for name in known:
        if not dataset.has_variable(name):
            continue
        if name not in quantity_units:
            raise ValueError(f"Missing physical unit for CF/Radial field {name!r}.")
        unit = quantity_units[name]
        if not isinstance(unit, UnitDefinition):
            raise TypeError(
                f"Physical unit for CF/Radial field {name!r} must be UnitDefinition."
            )
        _require_cf_unit(dataset, unit, name)
        field_shape = dataset.variable_shape(name)
        field_elements = math.prod(field_shape) if field_shape else 1
        if field_elements > maximum_gates:
            raise MemoryError("CF/Radial volume exceeds maximum_gates.")
        if field_shape != support.sample_shape or dataset.variable_dimensions(name) != (
            *ray_dims,
            *range_dims,
        ):
            raise ValueError(
                f"CF/Radial field {name!r} dimensions disagree with (ray, range) polar support."
            )
        values, valid_mask = dataset.read_cf_variable(name, max_elements=maximum_gates)
        field = QuantityField(
            f"{campaign_id}.{name}",
            QuantitySpec(
                "radar",
                name.replace("_", "-"),
                name.replace("_", "-"),
                unit,
                f"radar.{name}",
            ),
            ValueLayout.scalar(),
            support,
            SamplingSemantics(SpatialSamplingKind.DETECTOR_BIN),
            values,
            valid_mask,
        )
        assets.append(
            MeasurementAsset.from_single_reference(
                f"{campaign_id}.{name}",
                field,
                reference,
                DerivationRecord(
                    DataOrigin.EXTERNAL,
                    DataStage.CALIBRATED,
                    transformation_id=f"{campaign_id}:cfradial",
                ),
            )
        )
    return assets


class CfRadialProvider:
    def read(
        self,
        path: str | Path,
        reference: ReferenceArtifactManifest,
        /,
        *,
        campaign_id: str,
        quantity_units: Mapping[str, UnitDefinition],
        angle_unit: UnitDefinition,
        range_unit: UnitDefinition,
        frame_id: str,
        maximum_gates: int = 100_000_000,
    ) -> MeasurementCollection:
        if (
            not isinstance(angle_unit, UnitDefinition)
            or angle_unit.dimension != ANGLE
            or not isinstance(range_unit, UnitDefinition)
            or range_unit.dimension != LENGTH
        ):
            raise ValueError(
                "CF/Radial angle_unit and range_unit must have angle and length dimensions."
            )
        if not isinstance(frame_id, str) or not frame_id or frame_id != frame_id.strip():
            raise ValueError("frame_id must be canonical nonempty text.")
        if isinstance(maximum_gates, bool) or not isinstance(maximum_gates, Integral):
            raise TypeError("maximum_gates must be an integer.")
        if maximum_gates < 1:
            raise ValueError("maximum_gates must be positive.")
        reference.require_rights()
        source = Path(path).expanduser().absolute()
        max_gates = int(maximum_gates)
        with (
            open_reference_artifact(source, reference) as resource,
            open_netcdf_resource(
                resource,
                max_elements=max_gates,
                max_data_bytes=max_gates * 8,
            ) as dataset,
        ):
            assets = _read_cfradial_assets(
                dataset,
                reference,
                campaign_id=campaign_id,
                quantity_units=quantity_units,
                angle_unit=angle_unit,
                range_unit=range_unit,
                frame_id=frame_id,
                maximum_gates=max_gates,
            )
        if not assets:
            raise ValueError("CF/Radial file contains no supported fields.")
        return MeasurementCollection(
            campaign_id,
            campaign_id,
            tuple(assets),
            tuple(
                MeasurementRoleAssignment(value.asset_id, MeasurementRole.OBSERVATION)
                for value in assets
            ),
        )


__all__ = [
    "AutomotiveRadarProfile",
    "CfRadialProvider",
    "FMCWAcquisition",
    "FMCWTransformPlan",
    "FMCWTransformResult",
    "FMCWWindowKind",
    "PolarVolumeSupport",
    "fmcw_acquisition_from_waveform",
]
