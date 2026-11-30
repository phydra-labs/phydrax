#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Canonical material records, constants, and provenance metadata."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import final, Literal, Self

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from .._dtype_names import inexact_result_type
from .._fingerprint import canonical_fingerprint
from .._strict import StrictModule
from .._trainable import NonTrainableState
from ..typing import checked, ConvertibleToArray, parse
from ..units import conversion_factor, UnitDefinition
from ._property import TabulatedProperty
from ._validity import PropertyValidityRange


type MaterialOrigin = Literal["declared", "measured", "literature", "fitted"]
type MaterialProperty = TabulatedProperty | MaterialConstant


def _validate_composition(
    composition: tuple[tuple[str, float], ...], /
) -> tuple[tuple[str, float], ...]:
    if not isinstance(composition, tuple) or not composition:
        raise ValueError(
            "Material identity, components, and sources must be unique, nonempty, and canonical."
        )
    normalized: list[tuple[str, float]] = []
    names: list[str] = []
    for entry in composition:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("Material composition entries must be (component, fraction).")
        name, raw_fraction = entry
        if not isinstance(name, str):
            raise TypeError("Material component names must be strings.")
        fraction = float(raw_fraction)
        if not name or name.strip() != name:
            raise ValueError(
                "Material identity, components, and sources must be unique, nonempty, and canonical."
            )
        if not math.isfinite(fraction) or fraction < 0.0:
            raise ValueError(
                "Material composition must be finite, non-negative, and normalized."
            )
        names.append(name)
        normalized.append((name, fraction))
    canonical = tuple(normalized)
    if len(set(names)) != len(names) or canonical != tuple(sorted(canonical)):
        raise ValueError(
            "Material identity, components, and sources must be unique, nonempty, and canonical."
        )
    if not math.isclose(sum(v for _, v in canonical), 1.0, abs_tol=1e-12, rel_tol=0.0):
        raise ValueError(
            "Material composition must be finite, non-negative, and normalized."
        )
    return canonical


def _validate_source_ids(source_ids: tuple[str, ...], /) -> tuple[str, ...]:
    if not isinstance(source_ids, tuple):
        raise TypeError("source_ids must be a tuple of strings.")
    if any(not isinstance(source, str) for source in source_ids):
        raise TypeError("source_ids entries must be strings.")
    if (
        any(not source or source.strip() != source for source in source_ids)
        or len(set(source_ids)) != len(source_ids)
        or source_ids != tuple(sorted(source_ids))
    ):
        raise ValueError(
            "Material identity, components, and sources must be unique, nonempty, and canonical."
        )
    return source_ids


def _validate_properties(
    properties: tuple[tuple[str, MaterialProperty], ...], /
) -> tuple[tuple[str, MaterialProperty], ...]:
    if not isinstance(properties, tuple):
        raise TypeError("properties must be a tuple of (name, property) pairs.")
    names: list[str] = []
    for entry in properties:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise TypeError("Material property entries must be (name, property) pairs.")
        name, prop = entry
        if not isinstance(name, str):
            raise TypeError("Material property names must be strings.")
        if not name or name.strip() != name:
            raise ValueError(
                "Material property names must be non-empty stripped strings."
            )
        if not isinstance(prop, (TabulatedProperty, MaterialConstant)):
            raise TypeError(
                "Material properties must be TabulatedProperty or MaterialConstant."
            )
        names.append(name)
    if len(set(names)) != len(names) or tuple(names) != tuple(sorted(names)):
        raise ValueError("Material property names must be unique and canonically sorted.")
    return properties


def _property_fingerprint_payload(prop: MaterialProperty, /) -> dict[str, object]:
    if isinstance(prop, MaterialConstant):
        return {"kind": "material-constant", "constant_id": prop.constant_id}
    return {
        "kind": "tabulated-property",
        "argument": prop.argument,
        "values": prop.values,
        "unit": prop.unit.unit_id,
        "argument_unit": None
        if prop.argument_unit is None
        else prop.argument_unit.unit_id,
        "validity": None if prop.validity is None else prop.validity.range_id,
    }


@final
class MaterialConstant(StrictModule, NonTrainableState):
    """Scalar or tensor material constant with explicit unit, origin, and provenance."""

    value: Array
    uncertainty: Array | None
    unit: UnitDefinition = eqx.field(static=True)
    origin: MaterialOrigin = eqx.field(static=True)
    source_id: str = eqx.field(static=True)
    validity: PropertyValidityRange | None = eqx.field(static=True)
    constant_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        value: ConvertibleToArray,
        unit: UnitDefinition,
        *,
        source_id: str,
        origin: MaterialOrigin = "declared",
        uncertainty: ConvertibleToArray | None = None,
        validity: PropertyValidityRange | None = None,
    ) -> None:
        origin_ = parse(origin, MaterialOrigin, "origin")
        if not isinstance(source_id, str):
            raise TypeError("source_id must be a string.")
        source = source_id.strip()
        if not source:
            raise ValueError("source_id must be a non-empty string.")
        raw_value = jnp.asarray(value)
        val_device = raw_value.astype(inexact_result_type(raw_value))
        val_host = np.asarray(val_device)
        if not np.all(np.isfinite(val_host)):
            raise ValueError("MaterialConstant value must be finite.")
        unc_device: Array | None = None
        unc_host: np.ndarray | None = None
        if uncertainty is not None:
            raw_unc = jnp.asarray(uncertainty)
            if jnp.issubdtype(raw_unc.dtype, jnp.complexfloating):
                raise TypeError("MaterialConstant uncertainty must be real-valued.")
            unc_device = raw_unc.astype(inexact_result_type(raw_unc))
            if unc_device.shape != val_device.shape:
                raise ValueError("MaterialConstant uncertainty must match value shape.")
            unc_host = np.asarray(unc_device)
            if not np.all(np.isfinite(unc_host)) or np.any(unc_host < 0.0):
                raise ValueError(
                    "MaterialConstant uncertainty must be finite and non-negative."
                )
        self.value = val_device
        self.uncertainty = unc_device
        self.unit = unit
        self.origin = origin_
        self.source_id = source
        self.validity = validity
        self.constant_id = canonical_fingerprint(
            {
                "kind": "material-constant",
                "value": val_host,
                "unit": unit.unit_id,
                "origin": origin_,
                "source_id": source,
                "uncertainty": unc_host,
                "validity": None if validity is None else validity.range_id,
            }
        )


@final
class MaterialRecord(StrictModule, NonTrainableState):
    """Canonical immutable material record with provenance, properties, and validity."""

    material_id: str = eqx.field(static=True)
    revision: str = eqx.field(static=True)
    composition: tuple[tuple[str, float], ...] = eqx.field(static=True)
    origin: MaterialOrigin = eqx.field(static=True)
    source_ids: tuple[str, ...] = eqx.field(static=True)
    properties: tuple[tuple[str, MaterialProperty], ...]
    validity: PropertyValidityRange | None = eqx.field(static=True)
    record_id: str = eqx.field(static=True)

    @checked
    def __init__(
        self,
        material_id: str,
        revision: str,
        composition: tuple[tuple[str, float], ...],
        source_ids: tuple[str, ...] = (),
        *,
        origin: MaterialOrigin = "declared",
        properties: tuple[tuple[str, MaterialProperty], ...] = (),
        validity: PropertyValidityRange | None = None,
    ) -> None:
        if not isinstance(material_id, str) or not isinstance(revision, str):
            raise TypeError("material_id and revision must be strings.")
        if (
            not material_id
            or material_id.strip() != material_id
            or not revision
            or revision.strip() != revision
        ):
            raise ValueError(
                "Material identity, components, and sources must be unique, nonempty, and canonical."
            )
        composition_ = _validate_composition(composition)
        sources_ = _validate_source_ids(source_ids)
        origin_ = parse(origin, MaterialOrigin, "origin")
        properties_ = _validate_properties(properties)
        self.material_id = material_id
        self.revision = revision
        self.composition = composition_
        self.origin = origin_
        self.source_ids = sources_
        self.properties = properties_
        self.validity = validity
        self.record_id = canonical_fingerprint(
            {
                "kind": "material-record",
                "material_id": material_id,
                "revision": revision,
                "composition": composition_,
                "origin": origin_,
                "source_ids": sources_,
                "properties": [
                    (name, _property_fingerprint_payload(prop))
                    for name, prop in properties_
                ],
                "validity": None if validity is None else validity.range_id,
            }
        )

    @classmethod
    def create(
        cls,
        material_id: str,
        revision: str,
        composition: Mapping[str, float],
        /,
        *,
        origin: MaterialOrigin = "declared",
        source_ids: Iterable[str] = (),
        properties: Mapping[str, MaterialProperty] | None = None,
        validity: PropertyValidityRange | None = None,
    ) -> Self:
        """Build a canonically ordered `MaterialRecord` from mappings and iterables."""

        if not isinstance(material_id, str) or not isinstance(revision, str):
            raise TypeError("material_id and revision must be strings.")
        if not isinstance(composition, Mapping):
            raise TypeError("composition must be a mapping.")
        if any(not isinstance(k, str) for k in composition):
            raise TypeError("Material component names must be strings.")
        raw_sources = tuple(source_ids)
        if any(not isinstance(v, str) for v in raw_sources):
            raise TypeError("source_ids entries must be strings.")
        if properties is not None:
            if not isinstance(properties, Mapping):
                raise TypeError("properties must be a mapping.")
            if any(not isinstance(k, str) for k in properties):
                raise TypeError("Material property names must be strings.")
            normalized_properties = tuple(
                sorted(properties.items(), key=lambda item: item[0])
            )
        else:
            normalized_properties = ()
        return cls(
            material_id.strip(),
            revision.strip(),
            tuple(sorted((k, float(v)) for k, v in composition.items())),
            tuple(sorted(raw_sources)),
            origin=origin,
            properties=normalized_properties,
            validity=validity,
        )

    @checked
    def get_property(
        self,
        name: str,
        /,
        *,
        target_unit: UnitDefinition | None = None,
        argument: ArrayLike | None = None,
    ) -> Array:
        """Return a named property value, optionally converted to ``target_unit``."""

        if not isinstance(name, str):
            raise TypeError("Property name must be a string.")
        selected: MaterialProperty | None = None
        for entry_name, entry_prop in self.properties:
            if entry_name == name:
                selected = entry_prop
                break
        if selected is None:
            raise KeyError(f"Material {self.material_id!r} has no property {name!r}.")
        factor = (
            None if target_unit is None else conversion_factor(selected.unit, target_unit)
        )
        if isinstance(selected, MaterialConstant):
            raw_value = selected.value
        else:
            if argument is None:
                raise ValueError(f"Tabulated property {name!r} requires an argument.")
            raw_value = selected.evaluate(argument)
        if factor is None or factor == 1:
            return raw_value
        return raw_value * jnp.asarray(float(factor), dtype=raw_value.dtype)


__all__ = ["MaterialConstant", "MaterialOrigin", "MaterialRecord"]
