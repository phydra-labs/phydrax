#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""IGES 5.3 parameter, transform, curve, and surface resolution."""

from __future__ import annotations

from fractions import Fraction
from math import radians

import numpy as np

from ..geometry.brep._assembly import BRepAffinePlacement
from ..geometry.brep._constructors import _axis_frame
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
    OffsetSurface,
    PlanePatch,
    RevolutionSurface,
    SpherePatch,
    TorusPatch,
)
from ._cad_carriers import place_curve, place_surface, RigidPlacement
from ._cad_curves import eval_curve_host
from ._cad_policy import CadImportPolicy, CadInterchangeError, refuse
from ._cad_stage import CadStage
from ._healing import BRepHealingPolicy
from ._iges_codec import (
    _Entry,
    _File,
    _Hollerith,
    _integer,
    _MAX_OFFSET_SURFACE_DEPTH,
    _Parameter,
    _real,
)


class _IgesGeometryResolver:
    """Base resolver for IGES entries, transforms, curves, and surfaces."""

    def __init__(
        self,
        file: _File,
        policy: CadImportPolicy,
        factor: float,
        *,
        healing_policy: BRepHealingPolicy | None = None,
    ) -> None:
        self.file = file
        self.policy = policy
        self.factor = factor
        self.healing_policy = healing_policy
        self.stage = CadStage(
            1.0,
            policy.pcurve_fit,
            relative_geometric_tolerance=policy.relative_geometric_tolerance,
            healing_tolerance=(
                0.0 if healing_policy is None else healing_policy.max_healing_tolerance
            ),
        )
        self.active: list[int] = []
        self.used: set[int] = set()
        self.counts: dict[str, int] = {}
        self.placements: dict[tuple[int, float], RigidPlacement] = {}
        self.vertices: dict[tuple[int, int], int] = {}
        self.edges: dict[tuple[int, int], int] = {}
        self.solid_indices: dict[int, int] = {}
        self.exact_placements: dict[int, BRepAffinePlacement] = {}
        self.exact_length_factor = file.unit_meters / Fraction(
            policy.coordinate_contract.length_unit.scale_to_reference
        )

    def entry(
        self, pointer: int, chain: tuple[str, ...], allowed: tuple[int, ...]
    ) -> _Entry:
        if pointer not in self.file.entries:
            raise refuse(
                "dangling-reference",
                f"D{pointer}",
                f"iges.reference.pointer must name a directory entry; got {pointer}",
                chain,
            )
        entry = self.file.entries[pointer]
        if entry.entity_type not in allowed:
            raise refuse(
                "unsupported-entity",
                entry.name,
                f"iges.reference.entity_type must be one of {allowed}; got type {entry.entity_type}, form {entry.form}",
                chain,
            )
        if pointer in self.active:
            raise refuse(
                "cyclic-reference",
                entry.name,
                "iges.reference.graph must be acyclic; got a repeated active reference",
                chain,
            )
        key = str(entry.entity_type)
        if pointer not in self.used:
            self.counts[key] = self.counts.get(key, 0) + 1
        self.used.add(pointer)
        return entry

    def _parameter(self, entry: _Entry, index: int) -> _Parameter:
        return entry.parameters[index] if index < len(entry.parameters) else None

    def integer(self, entry: _Entry, index: int, default: int | None = None) -> int:
        return _integer(
            self._parameter(entry, index), f"{entry.name} P{index + 1}", default
        )

    def count(self, entry: _Entry, index: int) -> int:
        value = self.integer(entry, index)
        if value < 0:
            raise refuse(
                "malformed",
                entry.name,
                f"iges.parameters.count must be nonnegative; got {value}",
            )
        if value > len(entry.parameters):
            raise refuse(
                "malformed",
                entry.name,
                f"iges.parameters.count must fit its source payload; got {value}",
            )
        return value

    def real(self, entry: _Entry, index: int, default: float | None = None) -> float:
        return _real(self._parameter(entry, index), f"{entry.name} P{index + 1}", default)

    def reals(self, entry: _Entry, start: int, count: int) -> np.ndarray:
        return np.asarray(
            [self.real(entry, start + k) for k in range(count)], dtype=np.float64
        )

    def point(self, entry: _Entry, start: int) -> np.ndarray:
        return self.reals(entry, start, 3) * self.factor

    def placement(self, entry: _Entry, chain: tuple[str, ...]) -> RigidPlacement:
        """Resolve a chained IGES transformation without recursive traversal."""
        if entry.transform == 0:
            return RigidPlacement.identity()
        pending: list[tuple[int, RigidPlacement]] = []
        visited: set[int] = set()
        pointer = entry.transform
        result = RigidPlacement.identity()
        while pointer:
            key = (pointer, self.factor)
            cached = self.placements.get(key)
            if cached is not None:
                result = cached
                break
            if pointer in visited:
                raise refuse(
                    "cyclic-reference",
                    f"D{pointer}",
                    "iges.transformation.graph must be acyclic; got a repeated transformation",
                    chain,
                )
            visited.add(pointer)
            matrix = self.entry(pointer, chain, (124,))
            if matrix.form not in (0, 1):
                raise refuse(
                    "unsupported-entity",
                    matrix.name,
                    f"iges.transform.form must be 0 or 1; got {matrix.form}",
                    chain,
                )
            values = self.reals(matrix, 0, 12).reshape(3, 4)
            values[:, 3] *= self.factor
            pending.append(
                (
                    pointer,
                    RigidPlacement.from_matrix(values, matrix.name, reflection=True),
                )
            )
            pointer = matrix.transform
        for transform_id, local in reversed(pending):
            result = result.compose(local)
            self.placements[(transform_id, self.factor)] = result
        return result

    def _exact_real(
        self, entry: _Entry, index: int, default: Fraction | None = None
    ) -> Fraction:
        value = self._parameter(entry, index)
        if value is None:
            if default is not None:
                return default
            raise refuse(
                "malformed",
                entry.name,
                f"iges.parameters.real must be present; got missing parameter P{index + 1}",
            )
        if isinstance(value, _Hollerith):
            raise refuse(
                "malformed",
                entry.name,
                f"iges.parameters.real must contain numeric text; got Hollerith P{index + 1}",
            )
        self.real(entry, index)
        if isinstance(value, int) and not isinstance(value, bool):
            return Fraction(value)
        raw_text = (
            value
            if isinstance(value, str)
            else self.file.raw_param_text(entry.param_offset + index)
        )
        if raw_text is None:
            return Fraction(repr(value))
        try:
            return Fraction(raw_text.replace("D", "E").replace("d", "e"))
        except (ValueError, ZeroDivisionError) as error:
            raise refuse(
                "malformed",
                entry.name,
                f"iges.parameters.real must contain exact decimal text; got P{index + 1}={raw_text!r}",
            ) from error

    def _exact_transform(
        self, pointer: int, chain: tuple[str, ...], /
    ) -> BRepAffinePlacement:
        identity = BRepAffinePlacement.identity()
        if pointer == 0:
            return identity
        cached = self.exact_placements.get(pointer)
        if cached is not None:
            return cached
        pending: list[tuple[int, BRepAffinePlacement]] = []
        visited: set[int] = set()
        current = pointer
        result = identity
        while current:
            cached = self.exact_placements.get(current)
            if cached is not None:
                result = cached
                break
            if current in visited:
                raise refuse(
                    "cyclic-reference",
                    f"D{current}",
                    "iges.transformation.graph must be acyclic; got a repeated transformation",
                    chain,
                )
            visited.add(current)
            matrix = self.entry(current, chain, (124,))
            if matrix.form not in (0, 1):
                raise refuse(
                    "unsupported-entity",
                    matrix.name,
                    f"iges.transform.form must be 0 or 1; got {matrix.form}",
                    chain,
                )
            values = tuple(self._exact_real(matrix, index) for index in range(12))
            translation = tuple(
                values[4 * row + 3] * self.exact_length_factor for row in range(3)
            )
            rows = tuple(
                tuple(values[4 * row + column] for column in range(3))
                + (translation[row],)
                for row in range(3)
            ) + ((Fraction(0), Fraction(0), Fraction(0), Fraction(1)),)
            numeric = np.asarray(
                [[float(rows[row][column]) for column in range(4)] for row in range(3)],
                dtype=np.float64,
            )
            RigidPlacement.from_matrix(numeric, matrix.name, reflection=True)
            pending.append((current, BRepAffinePlacement.from_matrix(rows)))
            current = matrix.transform
        for transform_id, local in reversed(pending):
            result = result.compose(local)
            self.exact_placements[transform_id] = result
        return result

    def _exact_entry_placement(
        self, entry: _Entry, chain: tuple[str, ...]
    ) -> BRepAffinePlacement:
        self.placement(entry, chain)
        return self._exact_transform(entry.transform, chain)

    def _exact_instance_placement(
        self, entry: _Entry, chain: tuple[str, ...]
    ) -> BRepAffinePlacement:
        scale = self._exact_real(entry, 4, Fraction(1))
        if scale != 1:
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.subfigure.scale must equal one; got a scaled instance",
                chain,
            )
        translation = tuple(
            self._exact_real(entry, 1 + axis) * self.exact_length_factor
            for axis in range(3)
        )
        offset = BRepAffinePlacement.from_matrix(
            (
                (Fraction(1), Fraction(0), Fraction(0), translation[0]),
                (Fraction(0), Fraction(1), Fraction(0), translation[1]),
                (Fraction(0), Fraction(0), Fraction(1), translation[2]),
                (Fraction(0), Fraction(0), Fraction(0), Fraction(1)),
            )
        )
        return self._exact_entry_placement(entry, chain).compose(offset)

    # -------------------------------------------------------------- geometry

    def curve(self, pointer: int, chain: tuple[str, ...]) -> AbstractCurve:
        active_base = len(self.active)
        frames: list[tuple[_Entry, RigidPlacement]] = []
        current_pointer = pointer
        current_chain = chain
        try:
            while True:
                entry = self.entry(
                    current_pointer, current_chain, (100, 102, 104, 110, 126)
                )
                current_chain = (*current_chain, entry.name)
                self.active.append(current_pointer)
                placement = self.placement(entry, current_chain)
                if entry.entity_type == 102:
                    count = self.integer(entry, 0)
                    if count != 1:
                        raise refuse(
                            "unsupported-entity",
                            entry.name,
                            f"iges.composite_curve.segments must contain one edge carrier; got {count} segments",
                            current_chain,
                        )
                    frames.append((entry, placement))
                    current_pointer = self.integer(entry, 1)
                    continue
                curve = self._curve_leaf(entry, current_chain)
                curve = place_curve(curve, placement, entry.name)
                self.active.pop()
                while frames:
                    composite, composite_placement = frames.pop()
                    self.active.pop()
                    curve = place_curve(curve, composite_placement, composite.name)
                return curve
        finally:
            while len(self.active) > active_base:
                self.active.pop()

    def _curve_leaf(self, entry: _Entry, chain: tuple[str, ...], /) -> AbstractCurve:
        try:
            match entry.entity_type:
                case 110:
                    start, end = self.point(entry, 0), self.point(entry, 3)
                    length = float(np.linalg.norm(end - start))
                    if not length > 0.0:
                        raise refuse(
                            "inconsistent-geometry",
                            entry.name,
                            "iges.line.length must be positive; got zero",
                            chain,
                        )
                    return LineCurve(start, (end - start) / length)
                case 100:
                    height = self.real(entry, 0) * self.factor
                    center = (
                        np.asarray(
                            (self.real(entry, 1), self.real(entry, 2)), dtype=np.float64
                        )
                        * self.factor
                    )
                    start = (
                        np.asarray(
                            (self.real(entry, 3), self.real(entry, 4)), dtype=np.float64
                        )
                        * self.factor
                    )
                    radius = float(np.linalg.norm(start - center))
                    return CircleCurve(
                        (center[0], center[1], height),
                        (1.0, 0.0, 0.0),
                        (0.0, 1.0, 0.0),
                        radius,
                    )
                case 104:
                    return self._conic(entry, chain)
                case 126:
                    return self._spline_curve(entry, 3)
                case _:
                    raise RuntimeError(
                        "IGES curve leaf reached an unsupported entity type "
                        f"{entry.entity_type}."
                    )
        except CadInterchangeError as error:
            raise refuse(
                error.refusal.reason,
                error.refusal.entity,
                error.refusal.message,
                chain,
            ) from error
        except (ValueError, TypeError) as error:
            raise refuse("malformed", entry.name, str(error), chain) from error

    def _conic(self, entry: _Entry, chain: tuple[str, ...]) -> CircleCurve | EllipseCurve:
        a, b, c, d, e, f = (self.real(entry, k) for k in range(6))
        height = self.real(entry, 6) * self.factor
        if entry.form not in (0, 1):
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.conic.form must describe an ellipse; got a different conic form",
                chain,
            )
        quadratic = np.asarray(((a, 0.5 * b), (0.5 * b, c)), dtype=np.float64)
        linear = np.asarray((d, e), dtype=np.float64)
        eigenvalues, axes = np.linalg.eigh(quadratic)
        if eigenvalues[0] * eigenvalues[1] <= 0.0:
            raise refuse(
                "unsupported-entity",
                entry.name,
                "iges.conic.quadratic must be definite; got a parabolic or hyperbolic conic",
                chain,
            )
        center = -0.5 * np.linalg.solve(quadratic, linear)
        right = -(float(center @ quadratic @ center + linear @ center) + f)
        squared = right / eigenvalues
        if np.any(squared <= 0.0):
            raise refuse(
                "inconsistent-geometry",
                entry.name,
                "iges.conic.squared_radii must be positive; got nonpositive radii",
                chain,
            )
        if b == d == e == 0.0:
            axes = np.eye(2, dtype=np.float64)
            squared = np.asarray((-f / a, -f / c), dtype=np.float64)
        if np.linalg.det(axes) < 0.0:
            axes[:, 1] *= -1.0
        first, second = np.sqrt(squared) * self.factor
        origin = np.asarray(
            (center[0] * self.factor, center[1] * self.factor, height), dtype=np.float64
        )
        first_axis, second_axis = np.pad(axes.T, ((0, 0), (0, 1)))
        if first == second:
            return CircleCurve(origin, first_axis, second_axis, float(first))
        return EllipseCurve(origin, first_axis, second_axis, float(first), float(second))

    def _spline_curve(self, entry: _Entry, dimension: int) -> BSplineCurve:
        upper, degree = self.integer(entry, 0), self.integer(entry, 1)
        if upper < degree or degree < 1 or upper + degree + 2 > len(entry.parameters):
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_curve.sizes must fit its source payload and define a valid control and knot layout; got inconsistent sizes",
            )
        if any(self.integer(entry, index) not in (0, 1) for index in range(2, 6)):
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_curve.properties must be binary; got a nonbinary property",
            )
        count = upper + 1
        start = 6
        knots = self.reals(entry, start, count + degree + 1)
        start += count + degree + 1
        weights = self.reals(entry, start, count)
        start += count
        points = self.reals(entry, start, 3 * count).reshape(count, 3) * self.factor
        domain = self.reals(entry, start + 3 * count, 2)
        if not knots[degree] <= domain[0] < domain[1] <= knots[-degree - 1]:
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_curve.domain must lie within its knot support; got an out-of-support domain",
            )
        return BSplineCurve(points[:, :dimension], weights, knots, degree)

    def direction(self, pointer: int, chain: tuple[str, ...]) -> np.ndarray:
        entry = self.entry(pointer, chain, (123,))
        vector = self.reals(entry, 0, 3)
        norm = float(np.linalg.norm(vector))
        if not norm > 0.0:
            raise refuse(
                "inconsistent-geometry",
                entry.name,
                "iges.direction.norm must be positive; got zero",
                chain,
            )
        return self.placement(entry, chain).vector(vector / norm)

    def location(self, pointer: int, chain: tuple[str, ...]) -> np.ndarray:
        entry = self.entry(pointer, chain, (116,))
        return self.placement(entry, chain).point(self.point(entry, 0))

    def _range(self, entry: _Entry, chain: tuple[str, ...] = ()) -> tuple[float, float]:
        seen: set[int] = set()
        current_chain = chain
        while entry.entity_type == 102:
            if entry.number in seen:
                raise refuse(
                    "cyclic-reference",
                    entry.name,
                    "iges.composite_curve.references must be acyclic.",
                    current_chain,
                )
            seen.add(entry.number)
            current_chain = (*current_chain, entry.name)
            count = self.count(entry, 0)
            if count != 1:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    f"iges.composite_curve.segments must contain one edge carrier; got {count} segments",
                    current_chain,
                )
            pointer = self.integer(entry, 1)
            if pointer in seen:
                raise refuse(
                    "cyclic-reference",
                    entry.name,
                    "iges.composite_curve.references must be acyclic.",
                    current_chain,
                )
            entry = self.entry(pointer, current_chain, (100, 102, 104, 110, 126))
        current_chain = (*current_chain, entry.name)
        match entry.entity_type:
            case 110:
                length = float(
                    np.linalg.norm(self.point(entry, 3) - self.point(entry, 0))
                )
                return 0.0, length
            case 100 | 104:
                if entry.entity_type == 100:
                    center = np.asarray(
                        (self.real(entry, 1), self.real(entry, 2)), dtype=np.float64
                    )
                    start, end = self.reals(entry, 3, 2), self.reals(entry, 5, 2)
                    scale = np.ones(2, dtype=np.float64)
                else:
                    local = self._conic(entry, current_chain)
                    center = np.asarray(local.center, dtype=np.float64)[:2] / self.factor
                    start, end = self.reals(entry, 7, 2), self.reals(entry, 9, 2)
                    radius1 = (
                        float(local.radius)
                        if isinstance(local, CircleCurve)
                        else float(local.first_radius)
                    )
                    radius2 = (
                        float(local.radius)
                        if isinstance(local, CircleCurve)
                        else float(local.second_radius)
                    )
                    frame = np.stack(
                        (
                            np.asarray(local.first_axis, dtype=np.float64)[:2],
                            np.asarray(local.second_axis, dtype=np.float64)[:2],
                        )
                    )
                    start, end = frame @ (start - center), frame @ (end - center)
                    scale = np.asarray((radius1, radius2), dtype=np.float64) / self.factor
                    center = np.zeros(2, dtype=np.float64)
                start, end = (start - center) / scale, (end - center) / scale
                first = float(np.arctan2(start[1], start[0]))
                last = float(np.arctan2(end[1], end[0]))
                while last <= first:
                    last += 2.0 * np.pi
                return first, last
            case 126:
                upper, degree = self.integer(entry, 0), self.integer(entry, 1)
                index = 6 + (upper + degree + 2) + 4 * (upper + 1)
                return self.real(entry, index), self.real(entry, index + 1)
            case _:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    f"iges.curve.entity_type must define a supported parameter range; got {entry.entity_type}",
                    current_chain,
                )

    def surface(self, pointer: int, chain: tuple[str, ...]) -> AbstractSurfacePatch:
        offsets: list[tuple[int, _Entry, RigidPlacement, float]] = []
        seen_offsets: set[int] = set()
        current_ptr = pointer
        current_chain = chain
        while True:
            entry = self.entry(
                current_ptr,
                current_chain,
                (108, 120, 122, 128, 140, 190, 192, 194, 196, 198),
            )
            current_chain = (*current_chain, entry.name)
            if entry.entity_type != 140:
                self.active.append(current_ptr)
                try:
                    placement = self.placement(entry, current_chain)
                    patch = self._surface(entry, current_chain)
                finally:
                    self.active.pop()
                patch = place_surface(patch, placement, entry.name)
                break
            if current_ptr in seen_offsets:
                raise refuse(
                    "cyclic-reference",
                    entry.name,
                    "iges.offset_surface.graph must be acyclic; got a repeated offset surface",
                    current_chain,
                )
            if len(offsets) >= _MAX_OFFSET_SURFACE_DEPTH:
                raise refuse(
                    "limit",
                    entry.name,
                    f"iges.offset_surface chain depth exceeds limit {_MAX_OFFSET_SURFACE_DEPTH}.",
                    current_chain,
                )
            if entry.form != 0:
                raise refuse(
                    "unsupported-entity",
                    entry.name,
                    f"iges.offset_surface.form must equal 0; got {entry.form}",
                    current_chain,
                )
            seen_offsets.add(current_ptr)
            self.active.append(current_ptr)
            try:
                placement = self.placement(entry, current_chain)
                self.reals(entry, 0, 3)
                distance = self.real(entry, 3) * self.factor
                if distance == 0.0:
                    raise refuse(
                        "malformed",
                        entry.name,
                        "iges.offset_surface.distance must be nonzero; got zero",
                        current_chain,
                    )
                next_ptr = self.integer(entry, 4)
            except BaseException:
                self.active.pop()
                for _ptr, _ent, _pl, _dist in reversed(offsets):
                    self.active.pop()
                raise
            offsets.append((current_ptr, entry, placement, distance))
            current_ptr = next_ptr

        for _ptr, entry, placement, distance in reversed(offsets):
            self.active.pop()
            patch = place_surface(OffsetSurface(patch, distance), placement, entry.name)
        return patch

    def _frame(
        self,
        entry: _Entry,
        axis: np.ndarray,
        reference: int | None,
        chain: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray]:
        if reference:
            first = self.direction(reference, chain)
            first = first - (first @ axis) * axis
            first = first / np.linalg.norm(first)
        else:
            first, _ = _axis_frame(axis)
        return first, np.cross(axis, first)

    def _surface(self, entry: _Entry, chain: tuple[str, ...]) -> AbstractSurfacePatch:
        match entry.entity_type:
            case 108:
                normal = self.reals(entry, 0, 3)
                norm = float(np.linalg.norm(normal))
                if not norm > 0.0:
                    raise refuse(
                        "inconsistent-geometry",
                        entry.name,
                        "iges.plane.normal_norm must be positive; got zero",
                        chain,
                    )
                axis = normal / norm
                origin = axis * self.real(entry, 3) / norm * self.factor
                first, second = self._frame(entry, axis, None, chain)
                return PlanePatch(origin, first, second)
            case 190:
                if entry.form not in (0, 1):
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        f"iges.plane_surface.form must be 0 or 1; got {entry.form}",
                        chain,
                    )
                origin = self.location(self.integer(entry, 0), chain)
                axis = self.direction(self.integer(entry, 1), chain)
                ref_ptr = self.integer(entry, 2, 0) if entry.form == 1 else 0
                first, second = self._frame(entry, axis, ref_ptr, chain)
                return PlanePatch(origin, first, second)
            case 192:
                if entry.form not in (0, 1):
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        f"iges.cylinder_surface.form must be 0 or 1; got {entry.form}",
                        chain,
                    )
                origin = self.location(self.integer(entry, 0), chain)
                axis = self.direction(self.integer(entry, 1), chain)
                radius = self.real(entry, 2) * self.factor
                ref_ptr = self.integer(entry, 3, 0) if entry.form == 1 else 0
                first, second = self._frame(entry, axis, ref_ptr, chain)
                return CylinderPatch(origin, first, second, axis, radius)
            case 194:
                if entry.form not in (0, 1):
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        f"iges.cone_surface.form must be 0 or 1; got {entry.form}",
                        chain,
                    )
                origin = self.location(self.integer(entry, 0), chain)
                axis = self.direction(self.integer(entry, 1), chain)
                radius = self.real(entry, 2) * self.factor
                angle = radians(self.real(entry, 3))
                ref_ptr = self.integer(entry, 4, 0) if entry.form == 1 else 0
                first, second = self._frame(entry, axis, ref_ptr, chain)
                return ConePatch(origin, first, second, axis, radius, angle)
            case 196:
                if entry.form not in (0, 1):
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        f"iges.sphere_surface.form must be 0 or 1; got {entry.form}",
                        chain,
                    )
                center = self.location(self.integer(entry, 0), chain)
                radius = self.real(entry, 1) * self.factor
                axis_pointer = self.integer(entry, 2, 0) if entry.form == 1 else 0
                axis = (
                    self.direction(axis_pointer, chain)
                    if axis_pointer
                    else np.asarray((0.0, 0.0, 1.0), dtype=np.float64)
                )
                ref_ptr = self.integer(entry, 3, 0) if entry.form == 1 else 0
                first, second = self._frame(entry, axis, ref_ptr, chain)
                return SpherePatch(center, first, second, axis, radius)
            case 198:
                if entry.form not in (0, 1):
                    raise refuse(
                        "unsupported-entity",
                        entry.name,
                        f"iges.torus_surface.form must be 0 or 1; got {entry.form}",
                        chain,
                    )
                center = self.location(self.integer(entry, 0), chain)
                axis = self.direction(self.integer(entry, 1), chain)
                major, minor = (
                    self.real(entry, 2) * self.factor,
                    self.real(entry, 3) * self.factor,
                )
                ref_ptr = self.integer(entry, 4, 0) if entry.form == 1 else 0
                first, second = self._frame(entry, axis, ref_ptr, chain)
                return TorusPatch(center, first, second, axis, major, minor)
            case 120:
                axis = self.curve(self.integer(entry, 0), chain)
                if not isinstance(axis, LineCurve):
                    raise refuse(
                        "malformed",
                        entry.name,
                        f"iges.revolution.axis must be a line; got {type(axis).__name__}",
                        chain,
                    )
                generatrix_pointer = self.integer(entry, 1)
                generatrix = self.curve(generatrix_pointer, chain)
                if isinstance(generatrix, LineCurve):
                    length = self._range(self.file.entries[generatrix_pointer], chain)[1]
                    generatrix = LineCurve(
                        generatrix.origin, np.asarray(generatrix.direction) * length
                    )
                return RevolutionSurface(generatrix, axis.origin, -axis.direction)
            case 122:
                directrix_pointer = self.integer(entry, 0)
                directrix = self.curve(directrix_pointer, chain)
                end = self.point(entry, 1)
                first_param = self._range(self.file.entries[directrix_pointer], chain)[0]
                start = eval_curve_host(directrix, first_param)
                return ExtrusionSurface(directrix, end - start)
            case 128:
                try:
                    return self._spline_surface(entry)
                except CadInterchangeError as error:
                    raise refuse(
                        error.refusal.reason,
                        error.refusal.entity,
                        error.refusal.message,
                        chain,
                    ) from error
                except (ValueError, TypeError) as error:
                    raise refuse("malformed", entry.name, str(error), chain) from error
            case _:
                raise RuntimeError(
                    f"iges.surface.entity_type must name a supported surface; got {entry.entity_type}"
                )

    def _spline_surface(self, entry: _Entry) -> BSplineSurfacePatch:
        upper_u, upper_v = self.integer(entry, 0), self.integer(entry, 1)
        degree_u, degree_v = self.integer(entry, 2), self.integer(entry, 3)
        count_u, count_v = upper_u + 1, upper_v + 1
        if (
            upper_u < degree_u
            or upper_v < degree_v
            or min(degree_u, degree_v) < 1
            or 4 * count_u * count_v > len(entry.parameters)
        ):
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_surface.sizes must fit its source payload and define a valid control and knot layout; got inconsistent sizes",
            )
        if any(self.integer(entry, index) not in (0, 1) for index in range(4, 9)):
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_surface.properties must be binary; got a nonbinary property",
            )
        start = 9
        u_knots = self.reals(entry, start, count_u + degree_u + 1)
        start += count_u + degree_u + 1
        v_knots = self.reals(entry, start, count_v + degree_v + 1)
        start += count_v + degree_v + 1
        weights = self.reals(entry, start, count_u * count_v)
        start += count_u * count_v
        points = self.reals(entry, start, 3 * count_u * count_v) * self.factor
        domain = self.reals(entry, start + 3 * count_u * count_v, 4)
        if not (
            u_knots[degree_u] <= domain[0] < domain[1] <= u_knots[-degree_u - 1]
            and v_knots[degree_v] <= domain[2] < domain[3] <= v_knots[-degree_v - 1]
        ):
            raise refuse(
                "malformed",
                entry.name,
                "iges.spline_surface.domain must lie within its knot support; got an out-of-support domain",
            )
        return BSplineSurfacePatch(
            points.reshape(count_v, count_u, 3).transpose(1, 0, 2),
            weights.reshape(count_v, count_u).T,
            u_knots,
            v_knots,
            degree_u,
            degree_v,
        )
