#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""STEP Part 21 geometry, units, uncertainty, and placement decoding."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np

from ..geometry.brep._exact import exact_determinant, gram_deviation_bound
from ..geometry.brep._patches import (
    AbstractCurve,
    AbstractSurfacePatch,
    BSplineCurve,
    BSplineSurfacePatch,
    CircleCurve,
    ConePatch,
    CylinderPatch,
    EllipseCurve,
    ExtrusionSurface,
    LineCurve,
    OffsetCurve,
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._cad_carriers import RigidPlacement
from ._cad_curves import curve_parameter
from ._cad_placement_frame import pose_deviation_bounds, source_frame
from ._cad_policy import (
    CadCodecInvariantError,
    CadImportPolicy,
    CadInterchangeError,
    CadRefusalReason,
    length_factor,
    refuse,
    si_prefix_scale,
)
from ._cad_stage import _validate_curve_parameter_range, CadStage
from ._healing import BRepHealingPolicy
from ._report import AdapterLoss
from ._step_codec import (
    _BSPLINE_CURVE_PARTS,
    _BSPLINE_SURFACE_PARTS,
    _composes_without_rounding,
    _Edge,
    _Enum,
    _Instance,
    _Record,
    _Ref,
    _REPRESENTATIONS,
    _Typed,
    _unit,
    _Units,
)


class _StepGeometryDecoder:
    """Base decoder for STEP accessors, units, curves, surfaces, and placements."""

    def __init__(
        self,
        instances: dict[int, _Instance],
        policy: CadImportPolicy,
        *,
        healing_policy: BRepHealingPolicy | None = None,
        by_type: dict[str, list[_Instance]] | None = None,
        entity_order: dict[int, int] | None = None,
    ) -> None:
        self.instances = instances
        self.policy = policy
        self.healing_policy = healing_policy
        self.by_type = by_type if by_type is not None else {}
        self.entity_order = (
            entity_order
            if entity_order is not None
            else {eid: idx for idx, eid in enumerate(instances)}
        )
        self.repairs: list[AdapterLoss] = []
        self.shell_labels: list[str] = []
        self.orientation_assumptions: tuple[str, ...] = ()
        self.sense_vertices: tuple[np.ndarray, ...] = ()
        self.chain: list[str] = []
        self.units: _Units | None = None
        self.used: dict[str, int] = {}
        self.seen: set[int] = set()
        self.stage: CadStage | None = None
        self.vertices: dict[int, int] = {}
        self.edges: dict[int, _Edge] = {}
        self.faces: dict[int, tuple[int, int]] = {}
        self.solids: dict[int, int] = {}
        self.representations: dict[int, list[int]] = {}
        self.representation_sheets: dict[int, list[int]] = {}
        self.mapped_items: dict[int, list[tuple[int, int, RigidPlacement]]] = {}
        self.occurrence_counts: dict[int, int] = {}
        self.unit_cache: dict[int, _Units] = {}
        self.entity_units: dict[int, _Units] = {}
        self.children: dict[int, tuple[int, ...]] = {}
        self.curve_trims: dict[int, tuple[tuple[float, float], bool]] = {}
        self.conic_carriers: dict[int, int] = {}
        self.source_uncertainties: dict[int, float] = {}
        self.raw_source_uncertainties: dict[str, float] = {}
        self.source_uncertainty_units: dict[int, float] = {}
        self.unrepresentable_uncertainties: dict[int, str] = {}
        self.ignored_units: set[int] = set()
        self.unsupported_style_sides: list[str] = []

    def _refuse(
        self, reason: CadRefusalReason, instance: _Instance | str, message: str
    ) -> CadInterchangeError:
        label = instance if isinstance(instance, str) else instance.label
        return refuse(reason, label, message, tuple(self.chain))

    def _get(self, value: Any, /) -> _Instance:
        if not isinstance(value, _Ref):
            raise self._refuse(
                "malformed",
                self.chain[-1] if self.chain else "?",
                "Expected an instance reference.",
            )
        instance = self.instances[value.id]
        if instance.id not in self.seen:
            self.seen.add(instance.id)
            for record in instance.records:
                self.used[record.name] = self.used.get(record.name, 0) + 1
        return instance

    def _simple(self, instance: _Instance, /) -> _Record:
        if instance.complex:
            raise self._refuse(
                "unsupported-entity", instance, "Unexpected complex instance."
            )
        return instance.records[0]

    def _params(self, instance: _Instance, count: int, /) -> tuple[Any, ...]:
        params = self._simple(instance).params
        if len(params) != count:
            raise self._refuse("malformed", instance, f"Expected {count} parameters.")
        return params

    def _float(self, value: Any, instance: _Instance, /) -> float:
        if isinstance(value, _Typed):
            value = value.value
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not np.isfinite(value)
        ):
            raise self._refuse("malformed", instance, "Expected a finite real parameter.")
        return float(value)

    def _int(self, value: Any, instance: _Instance, /) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._refuse("malformed", instance, "Expected an integer parameter.")
        return value

    def _bool(self, value: Any, instance: _Instance, /) -> bool:
        if not isinstance(value, _Enum) or value.value not in ("T", "F"):
            raise self._refuse("malformed", instance, "Expected a boolean parameter.")
        return value.value == "T"

    def _list(self, value: Any, instance: _Instance, /) -> tuple[Any, ...]:
        if not isinstance(value, tuple):
            raise self._refuse("malformed", instance, "Expected a list parameter.")
        return value

    def _floats(self, value: Any, instance: _Instance, /) -> np.ndarray:
        return np.asarray(
            [self._float(item, instance) for item in self._list(value, instance)],
            dtype=np.float64,
        )

    def _enter(self, instance: _Instance, /) -> None:
        self.chain.append(instance.label)

    def _leave(self) -> None:
        self.chain.pop()

    @property
    def _scale(self) -> _Units:
        if self.units is None:
            raise CadCodecInvariantError(
                "STEP.decoder.units must contain the geometry context; got None"
            )
        return self.units

    def _stage(self) -> CadStage:
        if self.stage is None:
            raise CadCodecInvariantError(
                "STEP.decoder.stage must contain topology staging; got None"
            )
        return self.stage

    # --------------------------------------------------------------- units

    def _unit_value(self, reference: Any, kind: str) -> Fraction:
        instance = self._get(reference)
        self._enter(instance)
        names = instance.names
        if kind not in names:
            raise self._refuse("units", instance, f"Expected a {kind}.")
        extras = names - {"NAMED_UNIT", "SI_UNIT", "CONVERSION_BASED_UNIT", kind}
        if extras or {"SI_UNIT", "CONVERSION_BASED_UNIT"} <= names:
            raise self._refuse(
                "units",
                instance,
                f"STEP.unit must contain supported unit partial entities; got {sorted(names)}.",
            )
        if "SI_UNIT" in names:
            prefix, name = instance.record("SI_UNIT").params
            expected = "METRE" if kind == "LENGTH_UNIT" else "RADIAN"
            if not isinstance(name, _Enum) or name.value != expected:
                raise self._refuse("units", instance, f"Unsupported SI unit for {kind}.")
            if prefix is not None and not isinstance(prefix, _Enum):
                raise self._refuse(
                    "units",
                    instance,
                    f"STEP.unit.prefix must be an SI enumeration or absent; got {prefix!r}.",
                )
            value = si_prefix_scale(prefix.value if prefix is not None else None)
        elif "CONVERSION_BASED_UNIT" in names:
            factor = self._get(instance.record("CONVERSION_BASED_UNIT").params[1])
            self._enter(factor)
            magnitude, base = (
                factor.records[0].params[:2]
                if not factor.complex
                else factor.record("MEASURE_WITH_UNIT").params[:2]
            )
            amount = self._float(magnitude, factor)
            value = Fraction(repr(amount)) * self._unit_value(base, kind)
            self._leave()
        else:
            raise self._refuse("units", instance, "Unsupported unit definition.")
        if value <= 0:
            raise self._refuse(
                "units",
                instance,
                f"STEP.unit.scale must be positive; got {value}.",
            )
        self._leave()
        return value

    def _context_units(self, reference: Any) -> _Units:
        instance = self._get(reference)
        if instance.id in self.unit_cache:
            return self.unit_cache[instance.id]
        self._enter(instance)
        if "GLOBAL_UNIT_ASSIGNED_CONTEXT" not in instance.names:
            raise self._refuse(
                "units", instance, "The representation context assigns no units."
            )
        lengths: list[Fraction] = []
        angles: list[Fraction] = []
        for unit in self._list(
            instance.record("GLOBAL_UNIT_ASSIGNED_CONTEXT").params[0], instance
        ):
            names = (
                self.instances[unit.id].names if isinstance(unit, _Ref) else frozenset()
            )
            if "LENGTH_UNIT" in names:
                lengths.append(self._unit_value(unit, "LENGTH_UNIT"))
            elif "PLANE_ANGLE_UNIT" in names:
                angles.append(self._unit_value(unit, "PLANE_ANGLE_UNIT"))
            else:
                ignored = self._get(unit)
                self.ignored_units.add(ignored.id)
        if len(set(lengths)) != 1 or len(lengths) != 1:
            raise self._refuse(
                "units", instance, "The context must assign exactly one length unit."
            )
        if len(angles) != 1:
            raise self._refuse(
                "units", instance, "The context must assign exactly one plane angle unit."
            )
        units = _Units(
            lengths[0],
            float(angles[0]),
            length_factor(lengths[0], self.policy.coordinate_contract),
            lengths[0] / self.policy.coordinate_contract.length_unit.scale_to_reference,
        )
        if "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT" in instance.names:
            self._context_uncertainties(instance)
        self._leave()
        self.unit_cache[instance.id] = units
        return units

    def _context_uncertainties(self, context: _Instance) -> None:
        references = self._list(
            context.record("GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT").params[0], context
        )
        for reference in references:
            self._record_uncertainty(reference)

    def _record_uncertainty(self, reference: Any) -> None:
        uncertainty = self._get(reference)
        if f"#{uncertainty.id}" in self.raw_source_uncertainties:
            return
        self._enter(uncertainty)
        if self._simple(uncertainty).name != "UNCERTAINTY_MEASURE_WITH_UNIT":
            raise self._refuse(
                "unsupported-entity",
                uncertainty,
                "Expected UNCERTAINTY_MEASURE_WITH_UNIT.",
            )
        magnitude, unit, _, _ = self._params(uncertainty, 4)
        if not isinstance(magnitude, _Typed) or magnitude.name != "LENGTH_MEASURE":
            raise self._refuse(
                "units",
                uncertainty,
                "uncertainty.measure must be LENGTH_MEASURE; got incompatible measure",
            )
        value = self._float(magnitude, uncertainty)
        if value < 0.0:
            raise self._refuse(
                "units",
                uncertainty,
                f"uncertainty.value must be nonnegative; got {value}",
            )
        unit_meters = self._unit_value(unit, "LENGTH_UNIT")
        converted = value * length_factor(unit_meters, self.policy.coordinate_contract)
        if np.isfinite(converted):
            self.source_uncertainties[uncertainty.id] = converted
        else:
            self.unrepresentable_uncertainties[uncertainty.id] = self._get(unit).label
        self.raw_source_uncertainties[f"#{uncertainty.id}"] = value
        self.source_uncertainty_units[uncertainty.id] = float(unit_meters)
        self._leave()

    # ------------------------------------------------------------ geometry

    def _point(self, reference: Any, dimension: int, scaled: bool) -> np.ndarray:
        instance = self._get(reference)
        if self._simple(instance).name != "CARTESIAN_POINT":
            raise self._refuse(
                "unsupported-entity", instance, "Expected CARTESIAN_POINT."
            )
        values = self._floats(self._params(instance, 2)[1], instance)
        if values.shape != (dimension,):
            raise self._refuse("malformed", instance, f"Expected a {dimension}D point.")
        return (
            values * self._scale.scale if scaled and self._scale.scale != 1.0 else values
        )

    def _direction(
        self,
        reference: Any,
        dimension: int,
        *,
        normalize: bool = True,
    ) -> np.ndarray:
        instance = self._get(reference)
        if self._simple(instance).name != "DIRECTION":
            raise self._refuse("unsupported-entity", instance, "Expected DIRECTION.")
        values = self._floats(self._params(instance, 2)[1], instance)
        if values.shape != (dimension,):
            raise self._refuse(
                "malformed", instance, f"Expected a {dimension}D direction."
            )
        return _unit(values, instance.label) if normalize else values

    def _vector(self, reference: Any, dimension: int, scaled: bool) -> np.ndarray:
        instance = self._get(reference)
        if self._simple(instance).name != "VECTOR":
            raise self._refuse("unsupported-entity", instance, "Expected VECTOR.")
        _, orientation, magnitude = self._params(instance, 3)
        length = self._float(magnitude, instance)
        if scaled:
            length *= self._scale.scale
        direction = self._direction(orientation, dimension)
        return direction if length == 1.0 else direction * length

    def _frame3(
        self, reference: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        instance = self._get(reference)
        if self._simple(instance).name != "AXIS2_PLACEMENT_3D":
            raise self._refuse(
                "unsupported-entity", instance, "Expected AXIS2_PLACEMENT_3D."
            )
        _, location, axis, ref = self._params(instance, 4)
        origin = self._point(location, 3, True)
        z = (
            np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            if axis is None
            else self._direction(axis, 3)
        )
        if ref is None:
            ref_ = (
                np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
                if abs(z[0]) < 1.0 - 1.0e-12
                else np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            )
        else:
            ref_ = self._direction(ref, 3)
        along = float(ref_ @ z)
        x = _unit(ref_ if along == 0.0 else ref_ - along * z, instance.label)
        return origin, x, np.cross(z, x), z

    def _frame2(self, reference: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        instance = self._get(reference)
        if self._simple(instance).name != "AXIS2_PLACEMENT_2D":
            raise self._refuse(
                "unsupported-entity", instance, "Expected AXIS2_PLACEMENT_2D."
            )
        _, location, ref = self._params(instance, 3)
        origin = self._point(location, 2, False)
        x = (
            np.asarray((1.0, 0.0), dtype=np.float64)
            if ref is None
            else self._direction(ref, 2)
        )
        return origin, x, np.asarray((-x[1], x[0]), dtype=np.float64)

    def _knots(
        self,
        multiplicities: Any,
        knots: Any,
        count: int,
        degree: int,
        instance: _Instance,
    ) -> np.ndarray:
        values = self._floats(knots, instance)
        repeats = [
            self._int(item, instance) for item in self._list(multiplicities, instance)
        ]
        if len(repeats) != values.shape[0] or any(item < 1 for item in repeats):
            raise self._refuse(
                "malformed", instance, "Knot multiplicities do not match the knots."
            )
        expected = count + degree + 1
        if degree < 1 or degree >= count or sum(repeats) != expected:
            raise self._refuse(
                "malformed", instance, "B-spline knot count or degree is inconsistent."
            )
        if np.any(np.diff(values) <= 0.0):
            raise self._refuse("malformed", instance, "Distinct knots must increase.")
        return np.repeat(values, repeats)

    def _spline_curve(self, instance: _Instance, dimension: int) -> BSplineCurve:
        names = instance.names
        if not names <= _BSPLINE_CURVE_PARTS:
            raise self._refuse(
                "unsupported-entity",
                instance,
                f"Unsupported B-spline curve form {sorted(names - _BSPLINE_CURVE_PARTS)}.",
            )
        if instance.complex:
            degree_, points_, *_ = instance.record("B_SPLINE_CURVE").params
            multiplicities, knots, _ = instance.record("B_SPLINE_CURVE_WITH_KNOTS").params
        else:
            _, degree_, points_, _, _, _, multiplicities, knots, _ = self._params(
                instance, 9
            )
        degree = self._int(degree_, instance)
        points = np.stack(
            [
                self._point(item, dimension, dimension == 3)
                for item in self._list(points_, instance)
            ]
        )
        weights = (
            self._floats(instance.record("RATIONAL_B_SPLINE_CURVE").params[0], instance)
            if "RATIONAL_B_SPLINE_CURVE" in names
            else np.ones(points.shape[0], dtype=np.float64)
        )
        expanded = self._knots(multiplicities, knots, points.shape[0], degree, instance)
        try:
            return BSplineCurve(points, weights, expanded, degree)
        except CadInterchangeError:
            raise
        except ValueError as error:
            raise self._refuse("malformed", instance, str(error)) from error

    def _curve_leaf(self, instance: _Instance, dimension: int, /) -> AbstractCurve:
        if "B_SPLINE_CURVE_WITH_KNOTS" in instance.names:
            return self._spline_curve(instance, dimension)
        record = self._simple(instance)
        scaled = dimension == 3
        factor = self._scale.scale if scaled else 1.0
        try:
            match record.name:
                case "LINE":
                    _, point, vector = self._params(instance, 3)
                    return LineCurve(
                        self._point(point, dimension, scaled),
                        self._vector(vector, dimension, scaled),
                    )
                case "CIRCLE" | "ELLIPSE":
                    if dimension == 3:
                        origin, x, y, _ = self._frame3(record.params[1])
                    else:
                        origin, x, y = self._frame2(record.params[1])
                    radii = [
                        self._float(item, instance) * factor for item in record.params[2:]
                    ]
                    if record.name == "CIRCLE" and len(radii) == 1:
                        return CircleCurve(origin, x, y, radii[0])
                    if record.name == "ELLIPSE" and len(radii) == 2:
                        return EllipseCurve(origin, x, y, radii[0], radii[1])
                    raise self._refuse("malformed", instance, "Invalid conic parameters.")
                case _:
                    raise self._refuse(
                        "unsupported-entity",
                        instance,
                        f"STEP.curve must have a native carrier; got {record.name}.",
                    )
        except CadInterchangeError:
            raise
        except ValueError as error:
            raise self._refuse("malformed", instance, str(error)) from error

    def _curve(self, reference: Any, dimension: int) -> AbstractCurve:
        """Resolve nested STEP curve carriers without using Python recursion."""
        frames: list[tuple[_Instance, str, tuple[Any, ...]]] = []
        current = reference
        entered = 0
        try:
            while True:
                instance = self._get(current)
                self._enter(instance)
                entered += 1
                try:
                    if "B_SPLINE_CURVE_WITH_KNOTS" in instance.names:
                        curve = self._spline_curve(instance, dimension)
                        self._leave()
                        entered -= 1
                        break
                    record = self._simple(instance)
                    if record.name in ("OFFSET_CURVE_2D", "OFFSET_CURVE_3D"):
                        is_planar = record.name == "OFFSET_CURVE_2D"
                        if is_planar != (dimension == 2):
                            raise self._refuse(
                                "malformed",
                                instance,
                                f"{record.name} requires dimension {2 if is_planar else 3}.",
                            )
                        if is_planar:
                            _, basis, distance_, self_intersect = self._params(
                                instance, 4
                            )
                            direction = None
                        else:
                            (
                                _,
                                basis,
                                distance_,
                                self_intersect,
                                ref_direction,
                            ) = self._params(instance, 5)
                            direction = self._direction(ref_direction, 3)
                        if not isinstance(
                            self_intersect, _Enum
                        ) or self_intersect.value not in ("T", "F", "U"):
                            raise self._refuse(
                                "malformed",
                                instance,
                                "Invalid offset-curve self_intersect logical.",
                            )
                        factor = self._scale.scale if dimension == 3 else 1.0
                        distance = -self._float(distance_, instance) * factor
                        frames.append((instance, "offset", (distance, direction)))
                        current = basis
                        continue
                    if record.name == "TRIMMED_CURVE":
                        _, basis, trim1, trim2, sense_, preference = self._params(
                            instance, 6
                        )
                        frames.append(
                            (instance, "trim", (basis, trim1, trim2, sense_, preference))
                        )
                        current = basis
                        continue
                    curve = self._curve_leaf(instance, dimension)
                    self._leave()
                    entered -= 1
                    break
                except CadInterchangeError:
                    raise
                except ValueError as error:
                    raise self._refuse("malformed", instance, str(error)) from error

            while frames:
                instance, kind, values = frames.pop()
                try:
                    if kind == "offset":
                        distance, direction = values
                        curve = OffsetCurve(curve, distance, direction)
                    elif kind == "trim":
                        basis, trim1, trim2, sense_, preference = values
                        if isinstance(basis, _Ref) and basis.id in self.curve_trims:
                            raise self._refuse(
                                "unsupported-entity",
                                instance,
                                "Nested trimmed curves are not admitted.",
                            )
                        sense = self._bool(sense_, instance)
                        if not isinstance(preference, _Enum) or preference.value not in (
                            "PARAMETER",
                            "CARTESIAN",
                            "UNSPECIFIED",
                        ):
                            raise self._refuse(
                                "malformed", instance, "Invalid trimming preference."
                            )
                        first = self._trim_parameter(
                            trim1, curve, dimension, preference.value, instance
                        )
                        last = self._trim_parameter(
                            trim2, curve, dimension, preference.value, instance
                        )
                        if not sense:
                            first, last = last, first
                        if curve.period is not None and last <= first:
                            last += curve.period * (
                                np.floor((first - last) / curve.period) + 1
                            )
                        _validate_curve_parameter_range(
                            curve, first, last, instance.label
                        )
                        self.curve_trims[instance.id] = ((first, last), sense)
                    else:
                        raise CadCodecInvariantError(
                            f"STEP.curve.wrapper must be offset or trim; got {kind!r}"
                        )
                except CadInterchangeError:
                    raise
                except ValueError as error:
                    raise self._refuse("malformed", instance, str(error)) from error
                self._leave()
                entered -= 1
            return curve
        finally:
            while entered:
                self._leave()
                entered -= 1

    def _trim_parameter(
        self,
        selectors: Any,
        curve: AbstractCurve,
        dimension: int,
        preference: str,
        instance: _Instance,
    ) -> float:
        parameters: list[float] = []
        points: list[float] = []
        for selector in self._list(selectors, instance):
            match selector:
                case _Typed(name="PARAMETER_VALUE"):
                    parameters.append(
                        self._float(selector.value, instance)
                        * self._parameter_factor(curve)
                    )
                case _Ref():
                    parameter, gap = curve_parameter(
                        curve, self._point(selector, dimension, dimension == 3)
                    )
                    if gap > self._stage().tolerance:
                        raise self._refuse(
                            "inconsistent-geometry",
                            instance,
                            "Trim point is not on its basis curve.",
                        )
                    points.append(parameter)
                case _:
                    raise self._refuse(
                        "malformed", instance, "Invalid trimming selector."
                    )
        if len(parameters) > 1 or len(points) > 1 or not (parameters or points):
            raise self._refuse(
                "malformed", instance, "A trim requires one parameter and/or point."
            )
        if parameters and points:
            gap = abs(parameters[0] - points[0])
            if curve.period is not None:
                gap = abs((gap + 0.5 * curve.period) % curve.period - 0.5 * curve.period)
            if gap > 1.0e-9 * max(1.0, abs(parameters[0])):
                raise self._refuse(
                    "inconsistent-geometry", instance, "Trim selectors disagree."
                )
        return (
            points[0]
            if points and preference == "CARTESIAN"
            else (parameters or points)[0]
        )

    def _parameter_factor(self, curve: AbstractCurve) -> float:
        while isinstance(curve, OffsetCurve):
            curve = curve.base
        return (
            self._scale.angle_radians
            if isinstance(curve, (CircleCurve, EllipseCurve))
            else 1.0
        )

    def _spline_surface(self, instance: _Instance) -> BSplineSurfacePatch:
        names = instance.names
        if not names <= _BSPLINE_SURFACE_PARTS:
            raise self._refuse(
                "unsupported-entity",
                instance,
                f"Unsupported B-spline surface form {sorted(names - _BSPLINE_SURFACE_PARTS)}.",
            )
        if instance.complex:
            u_degree_, v_degree_, grid_, *_ = instance.record("B_SPLINE_SURFACE").params
            u_mults, v_mults, u_knots, v_knots, _ = instance.record(
                "B_SPLINE_SURFACE_WITH_KNOTS"
            ).params
        else:
            params = self._params(instance, 13)
            u_degree_, v_degree_, grid_ = params[1:4]
            u_mults, v_mults, u_knots, v_knots = params[8:12]
        rows = self._list(grid_, instance)
        points = np.stack(
            [
                np.stack(
                    [self._point(item, 3, True) for item in self._list(row, instance)]
                )
                for row in rows
            ]
        )
        if "RATIONAL_B_SPLINE_SURFACE" in names:
            weight_rows = self._list(
                instance.record("RATIONAL_B_SPLINE_SURFACE").params[0], instance
            )
            weights = np.stack([self._floats(row, instance) for row in weight_rows])
        else:
            weights = np.ones(points.shape[:2], dtype=np.float64)
        u_degree, v_degree = (
            self._int(u_degree_, instance),
            self._int(v_degree_, instance),
        )
        try:
            return BSplineSurfacePatch(
                points,
                weights,
                self._knots(u_mults, u_knots, points.shape[0], u_degree, instance),
                self._knots(v_mults, v_knots, points.shape[1], v_degree, instance),
                u_degree,
                v_degree,
            )
        except CadInterchangeError:
            raise
        except ValueError as error:
            raise self._refuse("malformed", instance, str(error)) from error

    def _surface_leaf(
        self, instance: _Instance, record: _Record, /
    ) -> tuple[AbstractSurfacePatch, tuple[float, float]]:
        angle, scale = self._scale.angle_radians, self._scale.scale
        params = record.params
        try:
            match record.name:
                case "PLANE":
                    origin, x, y, _ = self._frame3(params[1])
                    return PlanePatch(origin, x, y), (scale, scale)
                case "CYLINDRICAL_SURFACE":
                    origin, x, y, z = self._frame3(params[1])
                    radius = self._float(params[2], instance) * scale
                    return CylinderPatch(origin, x, y, z, radius), (angle, scale)
                case "CONICAL_SURFACE":
                    origin, x, y, z = self._frame3(params[1])
                    radius = self._float(params[2], instance) * scale
                    semi = self._float(params[3], instance) * angle
                    return (
                        ConePatch(origin, x, y, z, radius, semi),
                        (angle, scale * float(np.cos(semi))),
                    )
                case "SPHERICAL_SURFACE":
                    origin, x, y, z = self._frame3(params[1])
                    radius = self._float(params[2], instance) * scale
                    return SpherePatch(origin, x, y, z, radius), (angle, angle)
                case "TOROIDAL_SURFACE":
                    origin, x, y, z = self._frame3(params[1])
                    major = self._float(params[2], instance) * scale
                    minor = self._float(params[3], instance) * scale
                    return TorusPatch(origin, x, y, z, major, minor), (angle, angle)
                case "SURFACE_OF_LINEAR_EXTRUSION":
                    curve = self._curve(params[1], 3)
                    patch = ExtrusionSurface(curve, self._vector(params[2], 3, True))
                    return patch, (self._parameter_factor(curve), 1.0)
                case "SURFACE_OF_REVOLUTION":
                    curve = self._curve(params[1], 3)
                    axis = self._get(params[2])
                    if self._simple(axis).name != "AXIS1_PLACEMENT":
                        raise self._refuse(
                            "unsupported-entity", axis, "Expected AXIS1_PLACEMENT."
                        )
                    _, location, direction = self._params(axis, 3)
                    patch = RevolutionSurface(
                        curve,
                        self._point(location, 3, True),
                        self._direction(direction, 3),
                    )
                    return patch, (angle, self._parameter_factor(curve))
                case _:
                    raise self._refuse(
                        "unsupported-entity",
                        instance,
                        f"STEP.surface must have a native carrier; got {record.name}.",
                    )
        except CadInterchangeError:
            raise
        except ValueError as error:
            raise self._refuse("malformed", instance, str(error)) from error

    def _surface(
        self, reference: Any
    ) -> tuple[AbstractSurfacePatch, tuple[float, float]]:
        """Resolve nested STEP surface carriers without using Python recursion."""
        frames: list[tuple[_Instance, Any]] = []
        current = reference
        entered = 0
        try:
            while True:
                instance = self._get(current)
                self._enter(instance)
                entered += 1
                try:
                    if "B_SPLINE_SURFACE_WITH_KNOTS" in instance.names:
                        patch, factors = self._spline_surface(instance), (1.0, 1.0)
                        self._leave()
                        entered -= 1
                        break
                    record = self._simple(instance)
                    if record.name == "OFFSET_SURFACE":
                        _, basis, distance, self_intersect = self._params(instance, 4)
                        if not isinstance(
                            self_intersect, _Enum
                        ) or self_intersect.value not in ("T", "F", "U"):
                            raise self._refuse(
                                "malformed",
                                instance,
                                "Expected a logical self-intersection parameter.",
                            )
                        frames.append((instance, distance))
                        current = basis
                        continue
                    patch, factors = self._surface_leaf(instance, record)
                    self._leave()
                    entered -= 1
                    break
                except CadInterchangeError:
                    raise
                except ValueError as error:
                    raise self._refuse("malformed", instance, str(error)) from error

            while frames:
                instance, distance = frames.pop()
                try:
                    patch = OffsetSurface(
                        patch, self._float(distance, instance) * self._scale.scale
                    )
                except CadInterchangeError:
                    raise
                except ValueError as error:
                    raise self._refuse("malformed", instance, str(error)) from error
                self._leave()
                entered -= 1
            return patch, factors
        finally:
            while entered:
                self._leave()
                entered -= 1

    # ------------------------------------------------------------ placements

    def _compose(
        self, outer: RigidPlacement, inner: RigidPlacement, label: str
    ) -> RigidPlacement:
        composed = outer.compose(inner)
        if self.policy.maximum_placement_deviation > 0.0 or _composes_without_rounding(
            outer, inner, composed
        ):
            return composed
        raise self._refuse(
            "unsupported-entity",
            label,
            "STEP.placement.composition must have zero deviation under a zero placement-deviation limit; got a rounded composed pose.",
        )

    def _placement(self, reference: Any, context: Any) -> RigidPlacement:
        previous = self.units
        self.units = self._context_units(context)
        instance = self._get(reference)
        if self._simple(instance).name != "AXIS2_PLACEMENT_3D":
            raise self._refuse(
                "unsupported-entity",
                instance,
                "STEP.placement must be AXIS2_PLACEMENT_3D; got an unsupported source frame.",
            )
        _, location, axis, ref = self._params(instance, 4)
        origin = self._point(location, 3, False)
        translation_scale = self._scale.exact_scale
        z = (
            np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
            if axis is None
            else self._direction(axis, 3, normalize=False)
        )
        x = (
            np.asarray((1.0, 0.0, 0.0), dtype=np.float64)
            if ref is None
            else self._direction(ref, 3, normalize=False)
        )
        if ref is None and z[1] == 0.0 and z[2] == 0.0:
            x = np.asarray((0.0, 1.0, 0.0), dtype=np.float64)
        self.units = previous
        return self._source_frame(
            x, z, origin, instance.label, translation_scale=translation_scale
        )

    def _source_frame(
        self,
        first_axis: np.ndarray,
        third_axis: np.ndarray,
        translation: np.ndarray,
        label: str,
        *,
        second_axis: np.ndarray | None = None,
        translation_scale: Fraction | None = None,
    ) -> RigidPlacement:
        matrix, enclosure = source_frame(
            first_axis,
            third_axis,
            translation,
            label,
            second_axis=second_axis,
            translation_scale=translation_scale,
        )
        if exact_determinant(matrix[:, :3]) <= 0:
            raise self._refuse(
                "unsupported-entity",
                label,
                "RigidPlacement.rotation must be certified proper; got an unresolved represented frame.",
            )
        rotation_bound, translation_bound = pose_deviation_bounds(matrix, enclosure)
        placement = RigidPlacement(
            matrix[:, :3],
            matrix[:, 3],
            max(rotation_bound, gram_deviation_bound(matrix[:, :3])),
            translation_bound,
            enclosure,
        )
        if self.policy.maximum_placement_deviation > 0.0:
            return placement
        if (
            placement.rotation_deviation_bound == 0.0
            and placement.translation_deviation_bound == 0.0
        ):
            return RigidPlacement(placement.rotation, placement.translation)
        raise self._refuse(
            "unsupported-entity",
            label,
            "STEP.placement must have zero deviation under a zero placement-deviation limit.",
        )

    def _items_context(self, identifier: int) -> Any:
        instance = self.instances[identifier]
        record = next((r for r in instance.records if r.name in _REPRESENTATIONS), None)
        if record is None or len(record.params) != 3:
            raise self._refuse(
                "unsupported-entity", instance, "Expected a shape representation."
            )
        return record.params[2]
