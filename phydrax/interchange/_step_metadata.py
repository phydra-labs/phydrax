#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Authored STEP presentation, material, and property metadata, separate from geometric identity."""

from __future__ import annotations

from typing import Any, assert_never, final, Literal, TypeAlias

import equinox as eqx
import numpy as np

from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from ..geometry.brep._model import BRepEntityId, BRepModel
from ..typing import checked, parse


StepMetadataKind: TypeAlias = Literal["name", "color", "layer"]


@final
class StepMetadataConflict(ValueError):
    """An authored label identifies multiple native entities."""

    def __init__(self, entities: tuple[BRepEntityId, ...], /) -> None:
        self.entities = entities
        super().__init__(f"STEP metadata label is not unique: {entities!r}")


def _validate_property_value(value: float | str, field_name: str, /) -> float | str:
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float)):
        raise TypeError(
            f"{field_name} must be a finite real number or string; got {type(value).__name__}"
        )
    numeric = float(value)
    if not np.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite; got {value!r}")
    return numeric


def _validate_unit_symbol(unit_symbol: str | None, field_name: str, /) -> str | None:
    if unit_symbol is None:
        return None
    if not isinstance(unit_symbol, str) or not unit_symbol.strip():
        raise ValueError(
            f"{field_name} must be a nonempty string or None; got {unit_symbol!r}"
        )
    return unit_symbol.strip()


@final
class StepMaterialAssignment(StrictModule):
    """Authored STEP material, density, and property assignment for one native entity."""

    entity: BRepEntityId = eqx.field(static=True)
    material_name: str = eqx.field(static=True)
    density_si: float | None = eqx.field(static=True)
    properties: tuple[tuple[str, float | str, str | None], ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        entity: BRepEntityId,
        material_name: str,
        density_si: float | None = None,
        properties: tuple[tuple[str, float | str, str | None], ...] = (),
    ) -> None:
        if not isinstance(material_name, str) or not material_name.strip():
            raise ValueError(
                f"StepMaterialAssignment.material_name must be a nonempty string; got {material_name!r}"
            )
        resolved_density: float | None = None
        if density_si is not None:
            if isinstance(density_si, (bool, np.bool_)) or not isinstance(
                density_si, (int, float)
            ):
                raise TypeError(
                    f"StepMaterialAssignment.density_si must be a positive finite float or None; got {type(density_si).__name__}"
                )
            resolved_density = float(density_si)
            if not np.isfinite(resolved_density) or resolved_density <= 0.0:
                raise ValueError(
                    f"StepMaterialAssignment.density_si must be positive and finite; got {density_si!r}"
                )
        if not isinstance(properties, tuple):
            raise TypeError(
                f"StepMaterialAssignment.properties must be a tuple; got {type(properties).__name__}"
            )
        normalized: list[tuple[str, float | str, str | None]] = []
        for entry in properties:
            if not isinstance(entry, tuple) or len(entry) != 3:
                raise ValueError(
                    f"StepMaterialAssignment.properties entries must be (name, value, unit_symbol) triples; got {entry!r}"
                )
            prop_name, prop_val, prop_unit = entry
            if not isinstance(prop_name, str) or not prop_name.strip():
                raise ValueError(
                    f"StepMaterialAssignment property name must be a nonempty string; got {prop_name!r}"
                )
            normalized.append(
                (
                    prop_name.strip(),
                    _validate_property_value(
                        prop_val, f"StepMaterialAssignment.properties[{prop_name!r}]"
                    ),
                    _validate_unit_symbol(
                        prop_unit,
                        f"StepMaterialAssignment.properties[{prop_name!r}].unit_symbol",
                    ),
                )
            )
        self.entity = entity
        self.material_name = material_name.strip()
        self.density_si = resolved_density
        self.properties = tuple(
            sorted(
                dict.fromkeys(normalized),
                key=lambda row: (
                    row[0],
                    0 if isinstance(row[1], float) else 1,
                    str(row[1]),
                    "" if row[2] is None else row[2],
                ),
            )
        )


@final
class StepPropertyAssignment(StrictModule):
    """Authored STEP general property assignment for one native entity."""

    entity: BRepEntityId = eqx.field(static=True)
    name: str = eqx.field(static=True)
    value: float | str = eqx.field(static=True)
    unit_symbol: str | None = eqx.field(static=True)

    @checked
    def __init__(
        self,
        entity: BRepEntityId,
        name: str,
        value: float | str,
        unit_symbol: str | None = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(
                f"StepPropertyAssignment.name must be a nonempty string; got {name!r}"
            )
        self.entity = entity
        self.name = name.strip()
        self.value = _validate_property_value(value, "StepPropertyAssignment.value")
        self.unit_symbol = _validate_unit_symbol(
            unit_symbol, "StepPropertyAssignment.unit_symbol"
        )


@final
class StepEntityLabels(StrictModule):
    """Authored presentation labels for one native entity."""

    entity: BRepEntityId = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)
    colors: tuple[tuple[float, float, float], ...] = eqx.field(static=True)
    layers: tuple[str, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        entity: BRepEntityId,
        /,
        *,
        names: tuple[str, ...] = (),
        colors: tuple[tuple[float, float, float], ...] = (),
        layers: tuple[str, ...] = (),
    ) -> None:
        for labels in (names, layers):
            if any(not isinstance(label, str) or not label for label in labels):
                raise ValueError(
                    f"StepEntityLabels.names must contain nonempty strings, as must layers; got {labels!r}"
                )
        if any(
            len(color) != 3 or any(not np.isfinite(c) or not 0 <= c <= 1 for c in color)
            for color in colors
        ):
            raise ValueError(
                f"StepEntityLabels.colors must contain finite RGB triples in [0, 1]; got {colors!r}"
            )
        self.entity = entity
        self.names = tuple(sorted(set(names)))
        self.colors = tuple(sorted(set(colors)))
        self.layers = tuple(sorted(set(layers)))


@final
class StepEntityMetadata(StrictModule):
    """Entity-keyed labels, materials, and properties in model order, outside model identity."""

    model_id: str = eqx.field(static=True)
    rows: tuple[StepEntityLabels, ...] = eqx.field(static=True)
    metadata_id: str = eqx.field(static=True)
    materials: tuple[StepMaterialAssignment, ...] = eqx.field(static=True)
    properties: tuple[StepPropertyAssignment, ...] = eqx.field(static=True)

    @checked
    def __init__(
        self,
        model: BRepModel,
        rows: tuple[StepEntityLabels, ...] = (),
        /,
        *,
        materials: tuple[StepMaterialAssignment, ...] = (),
        properties: tuple[StepPropertyAssignment, ...] = (),
    ) -> None:
        entities = (*model.solid_ids, *model.face_ids, *model.edge_ids, *model.vertex_ids)
        entity_order = {entity: idx for idx, entity in enumerate(entities)}
        by_entity = {row.entity: row for row in rows}
        if len(by_entity) != len(rows) or any(
            entity not in entity_order for entity in by_entity
        ):
            raise ValueError(
                f"StepEntityMetadata.rows must uniquely identify bound model entities; got {[row.entity for row in rows]!r}"
            )
        if not isinstance(materials, tuple) or any(
            not isinstance(item, StepMaterialAssignment) for item in materials
        ):
            raise TypeError(
                "StepEntityMetadata.materials must be a tuple of StepMaterialAssignment."
            )
        if any(item.entity not in entity_order for item in materials):
            raise ValueError(
                "StepEntityMetadata.materials must reference bound model entities."
            )
        if not isinstance(properties, tuple) or any(
            not isinstance(item, StepPropertyAssignment) for item in properties
        ):
            raise TypeError(
                "StepEntityMetadata.properties must be a tuple of StepPropertyAssignment."
            )
        if any(item.entity not in entity_order for item in properties):
            raise ValueError(
                "StepEntityMetadata.properties must reference bound model entities."
            )
        ordered_materials = tuple(
            sorted(
                materials,
                key=lambda item: (
                    entity_order[item.entity],
                    item.material_name,
                    item.density_si is None,
                    0.0 if item.density_si is None else item.density_si,
                    item.properties,
                ),
            )
        )
        ordered_properties = tuple(
            sorted(
                properties,
                key=lambda item: (
                    entity_order[item.entity],
                    item.name,
                    0 if isinstance(item.value, float) else 1,
                    str(item.value),
                    "" if item.unit_symbol is None else item.unit_symbol,
                ),
            )
        )
        self.model_id = model.model_id
        self.rows = tuple(by_entity[entity] for entity in entities if entity in by_entity)
        self.materials = ordered_materials
        self.properties = ordered_properties
        payload: dict[str, Any] = {
            "kind": "step-entity-metadata",
            "model": model.model_id,
            "rows": [
                (row.entity.kind, row.entity.index, row.names, row.colors, row.layers)
                for row in self.rows
            ],
        }
        if ordered_materials:
            payload["materials"] = [
                (
                    item.entity.kind,
                    item.entity.index,
                    item.material_name,
                    item.density_si,
                    item.properties,
                )
                for item in ordered_materials
            ]
        if ordered_properties:
            payload["properties"] = [
                (
                    item.entity.kind,
                    item.entity.index,
                    item.name,
                    item.value,
                    item.unit_symbol,
                )
                for item in ordered_properties
            ]
        self.metadata_id = canonical_fingerprint(payload)

    def entities(
        self,
        kind: StepMetadataKind,
        label: str | tuple[float, float, float],
        /,
        *,
        unique: bool = False,
    ) -> tuple[BRepEntityId, ...]:
        """Resolve authored labels, optionally refusing a nonunique name."""
        kind = parse(kind, StepMetadataKind, "kind")
        selected = []
        for row in self.rows:
            match kind:
                case "name":
                    matches = label in row.names
                case "color":
                    matches = label in row.colors
                case "layer":
                    matches = label in row.layers
                case _:
                    assert_never(kind)
            if matches:
                selected.append(row.entity)
        entities = tuple(selected)
        if unique and len(entities) > 1:
            raise StepMetadataConflict(entities)
        return entities


__all__ = [
    "StepEntityLabels",
    "StepEntityMetadata",
    "StepMaterialAssignment",
    "StepMetadataConflict",
    "StepMetadataKind",
    "StepPropertyAssignment",
]
