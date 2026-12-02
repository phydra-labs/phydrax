#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, final, Literal, TypeAlias

import jax.numpy as jnp
from jax import Array

from ..._fingerprint import canonical_fingerprint
from ..._model import ValuePort
from ..._strict import StrictModule
from ...exterior._form_type import FormType
from ...typing import checked, parse
from ...units import DIMENSIONLESS, DimensionSignature
from .._utils import _get_size
from .capabilities import OperatorFieldRepresentation
from .data import OperatorOutputSpec
from .representations import (
    CliffordGradeRepresentation,
    TensorFieldLayout,
)


OperatorFieldRole: TypeAlias = Literal["source", "target", "both"]


@final
class OperatorFieldSpec(StrictModule):
    """Static physical semantics for one named operator field."""

    name: str
    channels: int | Literal["scalar"]
    role: OperatorFieldRole
    representation: OperatorFieldRepresentation
    source_name: str | None
    query_name: str | None
    output_spec: OperatorOutputSpec | None
    component_names: tuple[str, ...]
    dimension: DimensionSignature
    scale: tuple[float, ...]
    offset: tuple[float, ...]
    form_type: FormType | None
    tensor_layout: TensorFieldLayout | None
    clifford_layout: CliffordGradeRepresentation | None
    required: bool

    @checked
    def __init__(
        self,
        name: str,
        /,
        *,
        channels: int | Literal["scalar"] = "scalar",
        role: OperatorFieldRole = "both",
        representation: OperatorFieldRepresentation | None = None,
        source_name: str | None = None,
        query_name: str | None = None,
        output_spec: OperatorOutputSpec | None = None,
        component_names: Sequence[str] = (),
        dimension: DimensionSignature = DIMENSIONLESS,
        scale: float | Sequence[float] = 1.0,
        offset: float | Sequence[float] = 0.0,
        form_type: FormType | None = None,
        tensor_layout: TensorFieldLayout | None = None,
        clifford_layout: CliffordGradeRepresentation | None = None,
        required: bool = True,
    ) -> None:
        resolved_name = str(name)
        if not resolved_name:
            raise ValueError("Operator field name must not be empty.")
        role = parse(role, OperatorFieldRole, "role")
        if channels == 0 and not isinstance(channels, bool):
            channel_count = 0
        else:
            channel_count = _get_size(channels)
        if form_type is not None and not isinstance(form_type, FormType):
            raise TypeError("form_type must be a FormType or None.")
        if representation is None:
            if form_type is not None:
                resolved_representation: OperatorFieldRepresentation = "cochain"
            elif clifford_layout is not None:
                resolved_representation = "clifford_multivector"
            elif tensor_layout is not None:
                resolved_representation = "tensor"
            elif channel_count == 0:
                resolved_representation = "geometry"
            elif channels == "scalar":
                resolved_representation = "scalar"
            else:
                resolved_representation = "generic_channels"
        else:
            resolved_representation = representation
        resolved_representation = parse(
            resolved_representation,
            OperatorFieldRepresentation,
            "resolved_representation",
        )
        if channel_count == 0 and (
            role != "source" or resolved_representation != "geometry"
        ):
            raise ValueError(
                "Zero channels are permitted only for source fields with "
                "representation='geometry'."
            )
        names = tuple(str(value) for value in component_names)
        if names and (len(names) != channel_count or len(set(names)) != len(names)):
            raise ValueError("component_names must uniquely name every field channel.")

        def channel_values(
            value: float | Sequence[float],
            label: str,
        ) -> tuple[float, ...]:
            if isinstance(value, (int, float)):
                result = (float(value),) * channel_count
            else:
                result = tuple(float(item) for item in value)
            if len(result) != channel_count or any(
                not math.isfinite(item) for item in result
            ):
                raise ValueError(f"{label} must provide one finite value per channel.")
            return result

        scales = channel_values(scale, "scale")
        offsets = channel_values(offset, "offset")
        if any(value <= 0.0 for value in scales):
            raise ValueError("Field scales must be strictly positive.")
        if tensor_layout is not None:
            if not isinstance(tensor_layout, TensorFieldLayout):
                raise TypeError("tensor_layout must be a TensorFieldLayout or None.")
            if resolved_representation != "tensor":
                raise ValueError(
                    "Structured tensor layouts require representation='tensor'."
                )
            if tensor_layout.channel_count != channel_count:
                raise ValueError(
                    "Tensor layout width must equal the declared field channel count."
                )
            tensor_layout.validate_affine_normalization(scales, offsets)
        if clifford_layout is not None:
            if not isinstance(clifford_layout, CliffordGradeRepresentation):
                raise TypeError(
                    "clifford_layout must be CliffordGradeRepresentation or None."
                )
            if resolved_representation != "clifford_multivector":
                raise ValueError(
                    "Clifford layouts require representation='clifford_multivector'."
                )
            if clifford_layout.packed_size != channel_count:
                raise ValueError(
                    "Clifford packed width must equal the declared field channel count."
                )
            if tensor_layout is not None or form_type is not None:
                raise ValueError(
                    "Clifford fields cannot also declare tensor or cochain layouts."
                )
            clifford_layout.validate_affine_normalization(scales, offsets)
        elif resolved_representation == "clifford_multivector":
            raise ValueError("Clifford multivector fields require a clifford_layout.")
        if resolved_representation == "cochain" and form_type is None:
            raise ValueError("Cochain representation requires an explicit form_type.")
        if resolved_representation == "cochain" and form_type is not None:
            fiber_channels = 1
            for extent in form_type.fiber_shape:
                fiber_channels *= extent
            if fiber_channels != channel_count:
                raise ValueError("Cochain channels must equal the form_type fiber size.")
        if (
            form_type is not None
            and resolved_representation == "cochain"
            and (form_type.degree > 0 or form_type.twist == "twisted")
            and any(value != 0.0 for value in offsets)
        ):
            raise ValueError(
                "Orientation-signed cochain fields require zero dimensional offsets."
            )
        sources = role in ("source", "both")
        targets = role in ("target", "both")
        resolved_source = (
            resolved_name if sources and source_name is None else source_name
        )
        resolved_query = resolved_name if targets and query_name is None else query_name
        if sources and not resolved_source:
            raise ValueError("Source fields require a source_name.")
        if targets and output_spec is None:
            output_spec = OperatorOutputSpec(
                channels,
                component_names=names if channels != "scalar" else (),
            )
        if not targets and output_spec is not None:
            raise ValueError("Source-only fields cannot define an output specification.")
        if targets and not resolved_query:
            raise ValueError("Target fields require a query_name.")
        classification = None if output_spec is None else output_spec.classification
        if classification is not None:
            if role != "target":
                raise ValueError(
                    "Classification fields are target-only until physical label channels are explicitly supported."
                )
            if (
                channels != "scalar"
                or resolved_representation != "scalar"
                or names
                or not dimension.is_dimensionless
                or scales != (1.0,)
                or offsets != (0.0,)
                or form_type is not None
                or tensor_layout is not None
                or clifford_layout is not None
            ):
                raise ValueError(
                    "Classification fields must have no physical channels: use a "
                    "dimensionless scalar field with identity affine semantics and "
                    "no component, cochain, or tensor metadata."
                )
        self.name = resolved_name
        self.channels = channels
        self.representation = resolved_representation
        self.role = role
        self.source_name = None if resolved_source is None else str(resolved_source)
        self.query_name = None if resolved_query is None else str(resolved_query)
        self.output_spec = output_spec
        self.component_names = names
        self.dimension = dimension
        self.scale = scales
        self.offset = offsets
        self.form_type = form_type
        self.tensor_layout = tensor_layout
        self.clifford_layout = clifford_layout
        self.required = bool(required)

    @property
    def channel_count(self) -> int:
        if self.channels == 0 and not isinstance(self.channels, bool):
            return 0
        return _get_size(self.channels)

    @property
    def is_source(self) -> bool:
        return self.role in ("source", "both")

    @property
    def is_target(self) -> bool:
        return self.role in ("target", "both")

    def _source_binding(self) -> str:
        if self.source_name is None:
            raise ValueError(f"Operator field {self.name!r} has no source binding.")
        return self.source_name

    def _target_binding(self) -> tuple[str, OperatorOutputSpec]:
        if self.query_name is None or self.output_spec is None:
            raise ValueError(
                f"Operator field {self.name!r} has no complete query/output target binding."
            )
        return self.query_name, self.output_spec

    @property
    def is_classification(self) -> bool:
        return (
            self.output_spec is not None and self.output_spec.classification is not None
        )

    def nondimensionalize(self, values: Array, /) -> Array:
        array = jnp.asarray(values)
        if self.is_classification:
            return array
        if self.channel_count == 0:
            raise ValueError(
                f"Geometry-only field {self.name!r} has zero value channels."
            )
        scale = jnp.asarray(self.scale, dtype=array.dtype)
        offset = jnp.asarray(self.offset, dtype=array.dtype)
        if self.channels == "scalar":
            return (array - offset[0]) / scale[0]
        if array.shape[-1] != self.channel_count:
            raise ValueError(
                f"Field {self.name!r} expected {self.channel_count} channels; got {array.shape[-1]}."
            )
        return (array - offset) / scale

    def dimensionalize(self, values: Array, /) -> Array:
        array = jnp.asarray(values)
        if self.is_classification:
            return array
        if self.channel_count == 0:
            raise ValueError(
                f"Geometry-only field {self.name!r} has zero value channels."
            )
        scale = jnp.asarray(self.scale, dtype=array.dtype)
        offset = jnp.asarray(self.offset, dtype=array.dtype)
        if self.channels == "scalar":
            return array * scale[0] + offset[0]
        if array.shape[-1] != self.channel_count:
            raise ValueError(
                f"Field {self.name!r} expected {self.channel_count} channels; got {array.shape[-1]}."
            )
        return array * scale + offset

    def value_port(self) -> ValuePort:
        """Return the canonical port of this field's physical value.

        The port's `semantic_id` is the field `name`. Scalar fields have event
        shape `()`; channel fields have the packed channel axis
        `(channel_count,)`, including tensor and Clifford fields, whose layouts
        declare heterogeneous packed blocks rather than one structured event
        shape. Component IDs are `component_names` when declared, otherwise
        `name` for scalar fields and `f"{name}[{i}]"` for channel fields. Every
        component carries the field `dimension`. `representation` is the field
        representation; `vector` maps to contravariant and `covector` to
        covariant variance, every other representation is neutral.
        `normalization_id` fingerprints the declared per-channel affine
        `(scale, offset)`, so identity scaling is an explicit declaration.
        `space_id` fingerprints the declared cochain, tensor, and Clifford
        layouts and is `None` when none is declared. Frames and event axes are
        undeclared.
        """
        count = self.channel_count
        if count == 0:
            raise ValueError(
                f"Geometry-only field {self.name!r} with zero channels does not define a ValuePort."
            )
        if self.component_names:
            components = self.component_names
        elif self.channels == "scalar":
            components = (self.name,)
        else:
            components = tuple(f"{self.name}[{index}]" for index in range(count))
        match self.representation:
            case "vector":
                variance = "contravariant"
            case "covector":
                variance = "covariant"
            case _:
                variance = "neutral"
        structures = (self.form_type, self.tensor_layout, self.clifford_layout)
        space_id = (
            None
            if all(structure is None for structure in structures)
            else canonical_fingerprint(
                {
                    "kind": "operator-field-space",
                    "form_type": None
                    if self.form_type is None
                    else self.form_type.to_dict(),
                    "tensor_layout": (
                        None
                        if self.tensor_layout is None
                        else self.tensor_layout.to_dict()
                    ),
                    "clifford_layout": (
                        None
                        if self.clifford_layout is None
                        else self.clifford_layout.representation_id
                    ),
                }
            )
        )
        return ValuePort(
            self.name,
            event_shape=() if self.channels == "scalar" else (count,),
            component_ids=components,
            representation=self.representation,
            space_id=space_id,
            dimensions=(self.dimension,) * count,
            normalization_id=canonical_fingerprint(
                {
                    "kind": "affine-normalization",
                    "scale": list(self.scale),
                    "offset": list(self.offset),
                }
            ),
            variance=variance,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical JSON-compatible field specification."""
        output_spec = self.output_spec
        return {
            "name": self.name,
            "channels": self.channels,
            "role": self.role,
            "representation": self.representation,
            "source_name": self.source_name,
            "query_name": self.query_name,
            "output_spec": (None if output_spec is None else output_spec.to_dict()),
            "component_names": list(self.component_names),
            "dimension": self.dimension.to_dict(),
            "scale": list(self.scale),
            "offset": list(self.offset),
            "form_type": None if self.form_type is None else self.form_type.to_dict(),
            "tensor_layout": (
                None if self.tensor_layout is None else self.tensor_layout.to_dict()
            ),
            "clifford_layout": (
                None if self.clifford_layout is None else self.clifford_layout.to_dict()
            ),
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], /) -> "OperatorFieldSpec":
        """Restore a field specification from its canonical dictionary."""
        expected = {
            "name",
            "channels",
            "role",
            "representation",
            "source_name",
            "query_name",
            "output_spec",
            "component_names",
            "dimension",
            "scale",
            "offset",
            "form_type",
            "tensor_layout",
            "clifford_layout",
            "required",
        }
        missing = expected - set(value)
        unknown = set(value) - expected
        if missing or unknown:
            raise ValueError(
                "Operator field dictionary must use the current canonical fields; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}."
            )
        raw_dimension = value["dimension"]
        if not isinstance(raw_dimension, Mapping):
            raise TypeError(
                "Serialized operator field dimension must be a canonical mapping."
            )
        output_value = value.get("output_spec")
        output_spec = (
            None if output_value is None else OperatorOutputSpec.from_dict(output_value)
        )
        return cls(
            str(value["name"]),
            channels=value.get("channels", "scalar"),
            role=value.get("role", "both"),
            representation=value.get("representation"),
            source_name=value.get("source_name"),
            query_name=value.get("query_name"),
            output_spec=output_spec,
            component_names=value.get("component_names", ()),
            dimension=DimensionSignature.from_dict(raw_dimension),
            scale=value.get("scale", 1.0),
            offset=value.get("offset", 0.0),
            form_type=(
                None
                if value["form_type"] is None
                else FormType.from_dict(value["form_type"])
            ),
            tensor_layout=(
                None
                if value.get("tensor_layout") is None
                else TensorFieldLayout.from_dict(value["tensor_layout"])
            ),
            clifford_layout=(
                None
                if value.get("clifford_layout") is None
                else CliffordGradeRepresentation.from_dict(value["clifford_layout"])
            ),
            required=bool(value.get("required", True)),
        )


__all__ = [
    "OperatorFieldRole",
    "OperatorFieldSpec",
]
