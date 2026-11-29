#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Column storage for exact layer records; scientific restoration stays with owners."""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from types import MappingProxyType
from typing import Any, NamedTuple

import numpy as np

from .._archive_columns import (
    byte_rows_column,
    byte_rows_column_values,
    ExactTensorArchiveRecipe,
    integer_column,
    integer_column_values,
    IntegerRowsArchiveRecipe,
    StaticColumnArchiveRecipe,
    TextColumnArchiveRecipe,
    TextRowsArchiveRecipe,
)
from .._array_archive import array_payload_digest
from .._fingerprint import canonical_fingerprint


# One execution and one source map digest (16 bytes each) per validated cell.
_MAP_DIGEST_ROW_BYTES = 32


# Only these record fields are projected. All other fields, including scientific
# identities, remain in the ordinary registered model recipe.
_COLUMNS = {
    "LayerColumnProjectionIdentity": {
        "front_row_identities": "text",
        "source_column_ids": "integer_rows",
        "source_column_identities": "text_rows",
        "source_column_root_vertex_ids": "integer_rows",
    },
    "LayerCurvingProjectionTrace": {
        "target_reference_points": "exact",
        "source_piece_ids": "integer_rows",
        **dict.fromkeys(
            (
                "requested_entity_ids",
                "returned_entity_ids",
                "returned_source_ids",
                "returned_source_revisions",
                "returned_frame_ids",
                "failures",
            ),
            "text",
        ),
        **dict.fromkeys(
            ("requested_occurrence_paths", "returned_occurrence_paths"), "text_rows"
        ),
    },
    "LayerCurvingImplicitRootTrace": {
        "target_reference_points": "exact",
        "source_cell_keys": "integer_tensor",
        "root_edge_keys": "integer_tensor",
        "statuses": "text",
        "chart_evidence": "implicit",
    },
    "LayerCurvingMappedChartTrace": {
        **dict.fromkeys(
            ("target_reference_points", "root_reference_points", "source_parameters"),
            "exact",
        ),
        **dict.fromkeys(("source_chart_ids", "source_entity_ids"), "text"),
        "occurrence_paths": "text_rows",
    },
    "LayerCurvingSourceEvidence": {"implicit_chart_evidence": "implicit"},
    "SourceBoundaryChartWitness": {
        "target_reference_rational_tokens": "integer_tensor",
        "source_parameter_rational_tokens": "integer_tensor",
        **dict.fromkeys(("source_chart_ids", "source_entity_ids"), "text"),
        "occurrence_paths": "text_rows",
    },
    "SourceFidelityCertificate": {
        "source_cell_global_ids": "integer_tensor",
        "source_patch_ids": "integer_tensor",
        "source_occurrence_paths": "text_rows",
    },
    "DomainCoverageCertificate": {"facet_source_overlaps": "facet_overlaps"},
    "OverlapSourceStencils": {"rows": "overlap_rows"},
    "RefinedColumnCertification": {"columns": "refined_columns"},
    "NestedReferenceWitnesses": {"fine_reference_exact_vertices": "exact"},
    "ReferenceCellMapWitnesses": {
        "source_reference_exact_vertices": "exact",
        "source_reference_chart_arguments": "expressions",
    },
    # Archived as the "exact" column text of the materialized rows (byte-identical);
    # restored as the integer-dyadic ExactCoordinateBank.
    "_ExactCoordinateBankMap": {"exact_coordinates": "exact_bank"},
    "_RetainedCoordinateBank": {"exact_coordinates": "exact_bank"},
    "ExactPlcCellGeometrySource": {"exact_coordinates": "exact"},
    "PeriodicSimplexForest": {"exact_vertex_coordinates": "exact"},
    "CellGeometrySpec": {"exact_coordinate_bank": "exact_bank"},
    "PerCellRestrictedCellGeometryElement": {
        "target_cell_ids": "integer_tensor",
        "source_cell_ids": "integer_tensor",
        "chart_coefficients": "rational_terms",
    },
    # Both scale with the mesh: one ID per scoped entity and one 32-byte
    # execution/source map digest pair per cell.
    "MeshingScope": {"unqualified_entity_ids": "integer"},
    "CellValidityCertificate": {"cell_map_digests": "map_digest_rows"},
}


def _record_types() -> dict[str, type]:
    from ..discretization._cell_geometry import (
        CellGeometrySpec,
        PerCellRestrictedCellGeometryElement,
    )
    from ..discretization._cell_geometry_validity import CellValidityCertificate
    from ..discretization._exact_plc_geometry import ExactPlcCellGeometrySource
    from ..discretization._nested_reference_types import (
        NestedReferenceWitnesses,
        ReferenceCellMapWitnesses,
    )
    from ..geometry._domain_certification import DomainCoverageCertificate
    from ..geometry._source_boundary_records import SourceBoundaryChartWitness
    from ..geometry._source_fidelity_certificate import SourceFidelityCertificate
    from ._curving import _ExactCoordinateBankMap
    from ._distribution_forest import PeriodicSimplexForest
    from ._layer_core_subdivision import OverlapSourceStencils, RefinedColumnCertification
    from ._layer_curving_records import (
        LayerColumnProjectionIdentity,
        LayerCurvingImplicitRootTrace,
        LayerCurvingMappedChartTrace,
        LayerCurvingProjectionTrace,
        LayerCurvingSourceEvidence,
    )
    from ._mixed_adaptation import _RetainedCoordinateBank
    from ._scope import MeshingScope

    return {
        owner.__name__: owner
        for owner in (
            CellGeometrySpec,
            CellValidityCertificate,
            MeshingScope,
            PerCellRestrictedCellGeometryElement,
            NestedReferenceWitnesses,
            ReferenceCellMapWitnesses,
            DomainCoverageCertificate,
            SourceFidelityCertificate,
            SourceBoundaryChartWitness,
            _ExactCoordinateBankMap,
            _RetainedCoordinateBank,
            ExactPlcCellGeometrySource,
            PeriodicSimplexForest,
            OverlapSourceStencils,
            RefinedColumnCertification,
            LayerColumnProjectionIdentity,
            LayerCurvingImplicitRootTrace,
            LayerCurvingMappedChartTrace,
            LayerCurvingProjectionTrace,
            LayerCurvingSourceEvidence,
        )
    }


def _canonical_integer(text: str, /) -> int:
    if not isinstance(text, str):
        raise TypeError("Layer exact column integers must be decimal text.")
    try:
        value = int(text)
    except ValueError as error:
        raise ValueError("Layer exact column contains an invalid integer.") from error
    if str(value) != text:
        raise ValueError("Layer exact column integer is not canonical.")
    return value


def _exact_fraction(numerator: str, denominator: str, /) -> Fraction:
    first, second = _canonical_integer(numerator), _canonical_integer(denominator)
    if second <= 0:
        raise ValueError("Layer exact column denominator must be positive.")
    value = Fraction(first, second)
    if (value.numerator, value.denominator) != (first, second):
        raise ValueError("Layer exact column fraction is not reduced.")
    return value


def _encode_overlap_row(row: Any, /) -> tuple[str, ...]:
    if (
        type(row) is not tuple
        or len(row) != 2
        or type(row[0]) is not int
        or type(row[1]) is not tuple
    ):
        raise TypeError(
            "Overlap stencil rows require exact immutable target and term data."
        )
    values = [str(row[0])]
    for term in row[1]:
        if (
            type(term) is not tuple
            or len(term) != 3
            or term[0] not in ("layer", "plc")
            or type(term[1]) is not int
            or type(term[2]) is not Fraction
        ):
            raise TypeError(
                "Overlap stencil terms require exact bank, integer and Fraction values."
            )
        values.extend(
            (term[0], str(term[1]), str(term[2].numerator), str(term[2].denominator))
        )
    return tuple(values)


def _encode_facet_overlap(value: Any, /) -> tuple[str, ...]:
    from ..geometry._planar_coverage import FacetOverlap

    if (
        type(value) is not FacetOverlap
        or type(value.source_facet_id) is not int
        or type(value.target_facet_id) is not int
        or type(value.region_pair) is not tuple
        or len(value.region_pair) != 2
        or any(type(region) is not int for region in value.region_pair)
        or type(value.measure) is not Fraction
        or value.semantics not in ("exact", "candidate")
        or value.coordinate_space not in ("physical", "reference")
    ):
        raise TypeError("Facet overlap rows require their exact canonical fields.")
    return (
        str(value.source_facet_id),
        str(value.target_facet_id),
        str(value.region_pair[0]),
        str(value.region_pair[1]),
        str(value.measure.numerator),
        str(value.measure.denominator),
        value.semantics,
        value.coordinate_space,
    )


def _decode_facet_overlap(row: tuple[str, ...], /) -> Any:
    from ..geometry._planar_coverage import FacetOverlap

    if (
        len(row) != 8
        or row[6] not in ("exact", "candidate")
        or row[7] not in ("physical", "reference")
    ):
        raise ValueError("Facet overlap column has an invalid field set.")
    return FacetOverlap(
        _canonical_integer(row[0]),
        _canonical_integer(row[1]),
        (_canonical_integer(row[2]), _canonical_integer(row[3])),
        _exact_fraction(row[4], row[5]),
        row[6],
        row[7],
    )


def _decode_overlap_row(row: tuple[str, ...], /) -> tuple[Any, ...]:
    if not row or (len(row) - 1) % 4:
        raise ValueError("Overlap stencil column row has an invalid extent.")
    target = _canonical_integer(row[0])
    terms = tuple(
        (
            row[index],
            _canonical_integer(row[index + 1]),
            _exact_fraction(row[index + 2], row[index + 3]),
        )
        for index in range(1, len(row), 4)
    )
    return target, terms


def _encode_refined_column(column: Any, /) -> tuple[str, ...]:
    from ._layer_core_subdivision import RefinedColumnEvidence

    if type(column) is not RefinedColumnEvidence:
        raise TypeError("Refined-column rows require their exact owner.")
    values: list[str] = [str(len(column.source_columns))]
    for identifier, weight in column.source_columns:
        if type(identifier) is not int or type(weight) is not Fraction:
            raise TypeError(
                "Refined-column ancestry requires exact integer and Fraction terms."
            )
        values.extend((str(identifier), str(weight.numerator), str(weight.denominator)))
    values.append(str(len(column.target_vertices)))
    for identifier in column.target_vertices:
        if type(identifier) is not int:
            raise TypeError("Refined-column vertex IDs must be exact integers.")
        values.append(str(identifier))
    values.append(str(len(column.wall_distances)))
    for distance in column.wall_distances:
        if type(distance.squared_distance) is not Fraction:
            raise TypeError("Wall distances must retain exact Fractions.")
        values.extend(
            (
                str(distance.squared_distance.numerator),
                str(distance.squared_distance.denominator),
                str(len(distance.supports)),
            )
        )
        for face, barycentric, signed in distance.supports:
            if (
                type(face) is not int
                or len(barycentric) != 3
                or type(signed) is not Fraction
            ):
                raise TypeError(
                    "Wall support must retain its exact face and barycentric data."
                )
            values.append(str(face))
            for scalar in (*barycentric, signed):
                if type(scalar) is not Fraction:
                    raise TypeError("Wall support values must retain exact Fractions.")
                values.extend((str(scalar.numerator), str(scalar.denominator)))
    if type(column.maximum_stretch_squared) is not Fraction:
        raise TypeError("Refined-column stretch must retain its exact Fraction.")
    values.extend(
        (
            str(column.maximum_stretch_squared.numerator),
            str(column.maximum_stretch_squared.denominator),
        )
    )
    return tuple(values)


def _decode_refined_column(row: tuple[str, ...], /) -> Any:
    from ._layer_core_subdivision import NearestWallPointEvidence, RefinedColumnEvidence

    index = 0

    def integer() -> int:
        nonlocal index
        if index >= len(row):
            raise ValueError("Refined-column exact row is truncated.")
        value = _canonical_integer(row[index])
        index += 1
        return value

    def count() -> int:
        value = integer()
        if value < 0 or value > len(row) - index:
            raise ValueError("Refined-column exact row count is invalid.")
        return value

    def fraction() -> Fraction:
        first, second = integer(), integer()
        if second <= 0:
            raise ValueError("Refined-column denominator must be positive.")
        value = Fraction(first, second)
        if (value.numerator, value.denominator) != (first, second):
            raise ValueError("Refined-column fraction is not reduced.")
        return value

    columns = tuple((integer(), fraction()) for _ in range(count()))
    vertices = tuple(integer() for _ in range(count()))
    distances = []
    for _ in range(count()):
        squared = fraction()
        supports = []
        for _ in range(count()):
            face = integer()
            barycentric = (fraction(), fraction(), fraction())
            supports.append((face, barycentric, fraction()))
        distances.append(NearestWallPointEvidence(squared, tuple(supports)))
    stretch = fraction()
    if index != len(row):
        raise ValueError("Refined-column exact row has trailing values.")
    return RefinedColumnEvidence(columns, vertices, tuple(distances), stretch)


def _encode_column(value: Any, kind: str) -> Any:
    if value is None:
        return None
    if type(value) in (
        TextColumnArchiveRecipe,
        TextRowsArchiveRecipe,
        IntegerRowsArchiveRecipe,
        ExactTensorArchiveRecipe,
        StaticColumnArchiveRecipe,
        ImplicitChartRowsArchiveRecipe,
        ExactExpressionRowsArchiveRecipe,
    ):
        return value
    if kind == "text":
        return TextColumnArchiveRecipe.encode(value)
    if kind == "text_rows":
        return TextRowsArchiveRecipe.encode(value)
    if kind == "overlap_rows":
        return TextRowsArchiveRecipe.encode(
            tuple(_encode_overlap_row(row) for row in value)
        )
    if kind == "refined_columns":
        return TextRowsArchiveRecipe.encode(
            tuple(_encode_refined_column(column) for column in value)
        )
    if kind == "facet_overlaps":
        return TextRowsArchiveRecipe.encode(
            tuple(_encode_facet_overlap(row) for row in value)
        )
    if kind == "integer_rows":
        return IntegerRowsArchiveRecipe.encode(value)
    if kind == "integer":
        return integer_column(value)
    if kind == "map_digest_rows":
        return byte_rows_column(value, _MAP_DIGEST_ROW_BYTES)
    if kind == "integer_tensor":
        return ExactTensorArchiveRecipe.encode(value, rational=False)
    if kind in ("exact", "exact_bank"):
        rows = tuple(value) if kind == "exact_bank" else value
        # Rational coordinates use exact decimal text. Algebraic coordinates
        # retain their registered exact scalar representation, deduplicated by row.
        try:
            return ExactTensorArchiveRecipe.encode(rows, rational=True)
        except (TypeError, ValueError):
            return StaticColumnArchiveRecipe.encode(rows)
    if kind == "implicit":
        return ImplicitChartRowsArchiveRecipe.encode(value)
    if kind in ("expressions", "rational_terms"):
        # Restored rows share their table's expression objects. Tokenize each
        # object once so equal rows also share token objects, which the static
        # column then indexes without rebuilding keys. Each memo entry pins its
        # object, so an id is never reused while the memo lives.
        tokens: dict[int, tuple[Any, tuple[Any, ...]]] = {}
        rows = []
        for row in value:
            row_tokens = []
            for item in row:
                entry = tokens.get(id(item))
                if entry is None:
                    token = (
                        ("rational", *item)
                        if kind == "rational_terms"
                        else _expression_tokens(item)
                    )
                    tokens[id(item)] = (item, token)
                else:
                    token = entry[1]
                row_tokens.append(token)
            rows.append(tuple(row_tokens))
        return ExactExpressionRowsArchiveRecipe.encode(tuple(rows))
    raise ValueError("Unknown layer column kind.")


def _decode_column(value: Any, kind: str) -> Any:
    if value is None:
        return None
    allowed = {
        "text": (TextColumnArchiveRecipe,),
        "text_rows": (TextRowsArchiveRecipe,),
        "overlap_rows": (TextRowsArchiveRecipe,),
        "refined_columns": (TextRowsArchiveRecipe,),
        "facet_overlaps": (TextRowsArchiveRecipe,),
        "integer_rows": (IntegerRowsArchiveRecipe,),
        "integer": (np.ndarray,),
        "map_digest_rows": (np.ndarray,),
        "integer_tensor": (ExactTensorArchiveRecipe,),
        "exact": (ExactTensorArchiveRecipe, StaticColumnArchiveRecipe),
        "exact_bank": (ExactTensorArchiveRecipe, StaticColumnArchiveRecipe),
        "implicit": (ImplicitChartRowsArchiveRecipe,),
        "expressions": (ExactExpressionRowsArchiveRecipe,),
        "rational_terms": (ExactExpressionRowsArchiveRecipe,),
    }[kind]
    if type(value) not in allowed:
        raise TypeError("Layer record column has an unexpected recipe type.")
    if isinstance(value, ExactTensorArchiveRecipe) and value.rational != (
        kind in ("exact", "exact_bank")
    ):
        raise ValueError("Layer record column has an unexpected exact scalar type.")
    if kind == "integer":
        return integer_column_values(value)
    if kind == "map_digest_rows":
        return byte_rows_column_values(value, _MAP_DIGEST_ROW_BYTES)
    decoded = value.decode()
    if kind == "overlap_rows":
        return tuple(_decode_overlap_row(row) for row in decoded)
    if kind == "refined_columns":
        return tuple(_decode_refined_column(row) for row in decoded)
    if kind == "facet_overlaps":
        return tuple(_decode_facet_overlap(row) for row in decoded)
    if kind == "expressions":
        return tuple(
            tuple(_expression_from_tokens(item) for item in row) for row in decoded
        )
    if kind == "rational_terms":
        if any(item[0] != "rational" for row in decoded for item in row):
            raise ValueError("Restricted cell columns must retain rational term pairs.")
        # Repeated exact charts share one immutable row within this decode.
        # The table is scoped to this record and is never proof authority.
        rows: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        result = []
        for row in decoded:
            rebuilt = rows.get(row)
            if rebuilt is None:
                rebuilt = tuple((item[1], item[2]) for item in row)
                rows[row] = rebuilt
            result.append(rebuilt)
        return tuple(result)
    if kind == "exact_bank":
        from ..discretization._exact_coordinate_bank import ExactCoordinateBank

        return ExactCoordinateBank.from_rows(decoded)
    return decoded


def _expression_tokens(value: Any) -> tuple[Any, ...]:
    from ..discretization._coordinate_enclosure import RationalPolynomial

    if type(value) is RationalPolynomial:
        return (
            "rational",
            tuple(sorted(value.numerator.items())),
            tuple(sorted(value.denominator.items())),
        )
    if type(value) not in (dict, MappingProxyType):
        raise TypeError("Exact chart columns require canonical polynomial mappings.")
    return (
        "mapping" if type(value) is dict else "mappingproxy",
        tuple(sorted(value.items())),
    )


def _expression_from_tokens(value: tuple[Any, ...]) -> Any:
    from ..discretization._coordinate_enclosure import RationalPolynomial

    if not isinstance(value, tuple) or not value:
        raise TypeError("Exact chart expression column must hold tagged tuples.")
    if value[0] == "rational" and len(value) == 3:
        return RationalPolynomial(dict(value[1]), dict(value[2]))
    if value[0] in ("mapping", "mappingproxy") and len(value) == 2:
        terms = dict(value[1])
        return terms if value[0] == "mapping" else MappingProxyType(terms)
    raise ValueError("Exact chart expression column has an invalid field set.")


class ExactExpressionRowsArchiveRecipe(NamedTuple):
    """Deduplicated expression rows with array-backed exact polynomial terms."""

    kinds: np.ndarray
    polynomial_ends: np.ndarray
    exponents: IntegerRowsArchiveRecipe
    coefficients: ExactTensorArchiveRecipe | StaticColumnArchiveRecipe
    rows: IntegerRowsArchiveRecipe

    @classmethod
    def encode(
        cls, rows: tuple[tuple[Any, ...], ...]
    ) -> ExactExpressionRowsArchiveRecipe:
        column = StaticColumnArchiveRecipe.encode(
            tuple(item for row in rows for item in row)
        )
        kinds = {"mapping": 0, "mappingproxy": 1, "rational": 2}
        polynomials = tuple(
            polynomial
            for item in column.table
            for polynomial in (item[1], item[2] if item[0] == "rational" else ())
        )
        terms = tuple(term for polynomial in polynomials for term in polynomial)
        return cls(
            np.asarray([kinds[item[0]] for item in column.table], dtype=np.int8),
            np.cumsum(np.asarray([len(value) for value in polynomials], np.int64)),
            IntegerRowsArchiveRecipe.encode(tuple(term[0] for term in terms)),
            _encode_column(tuple(term[1] for term in terms), "exact"),
            IntegerRowsArchiveRecipe(
                column.rows,
                np.cumsum(np.asarray([len(row) for row in rows], np.int64)),
            ),
        )

    def decode(self) -> tuple[tuple[Any, ...], ...]:
        kinds = np.asarray(self.kinds)
        if kinds.ndim != 1 or kinds.dtype != np.int8 or np.any((kinds < 0) | (kinds > 2)):
            raise TypeError("Exact expression kinds must be a canonical int8 vector.")
        if (
            type(self.exponents) is not IntegerRowsArchiveRecipe
            or type(self.rows) is not IntegerRowsArchiveRecipe
        ):
            raise TypeError(
                "Exact expression terms and rows require integer row recipes."
            )
        ends = integer_column_values(self.polynomial_ends)
        exponents = self.exponents.decode()
        coefficients = _decode_column(self.coefficients, "exact")
        if (
            len(ends) != 2 * len(kinds)
            or len(exponents) != len(coefficients)
            or (not ends and exponents)
            or (
                ends
                and (
                    ends[0] < 0
                    or any(last < first for first, last in zip(ends, ends[1:]))
                    or ends[-1] != len(exponents)
                )
            )
        ):
            raise ValueError("Exact expression columns must partition aligned terms.")
        terms = tuple(zip(exponents, coefficients, strict=True))
        polynomials = tuple(
            terms[start:end] for start, end in zip((0, *ends)[:-1], ends, strict=True)
        )
        tags = ("mapping", "mappingproxy", "rational")
        table = []
        for index, kind in enumerate(kinds.tolist()):
            numerator, denominator = polynomials[2 * index : 2 * index + 2]
            if kind != 2 and denominator:
                raise ValueError(
                    "Polynomial expression columns cannot carry denominators."
                )
            for polynomial in (numerator, denominator):
                if tuple(sorted(dict(polynomial).items())) != polynomial:
                    raise ValueError(
                        "Expression terms must have unique sorted exponents."
                    )
            table.append(
                (tags[kind], numerator, denominator)
                if kind == 2
                else (tags[kind], numerator)
            )
        rows = self.rows.decode()
        # Reuse the canonical first-occurrence/index admission of static columns.
        StaticColumnArchiveRecipe(tuple(table), self.rows.values).decode()
        return tuple(tuple(table[index] for index in row) for row in rows)


def _implicit_columns_digest(
    integers: ExactTensorArchiveRecipe,
    bounds: np.ndarray,
    statuses: TextColumnArchiveRecipe,
    details: TextColumnArchiveRecipe,
) -> str:
    return canonical_fingerprint(
        (
            integers.shape,
            integers.rational,
            tuple(
                array_payload_digest(value)
                for value in (
                    integers.text.data,
                    integers.text.ends,
                    bounds,
                    statuses.data,
                    statuses.ends,
                    details.data,
                    details.ends,
                )
            ),
        )
    )


class ImplicitChartRowsArchiveRecipe(NamedTuple):
    """Primitive root evidence transposed without changing its owner field set."""

    integers: ExactTensorArchiveRecipe
    bounds: np.ndarray
    statuses: TextColumnArchiveRecipe
    details: TextColumnArchiveRecipe
    content_digest: str

    @classmethod
    def encode(cls, rows: tuple[Any, ...]) -> ImplicitChartRowsArchiveRecipe:
        from ..geometry.implicit._source_charts import ImplicitRootChartEvidence

        rows = tuple(
            ImplicitRootChartEvidence(**row) if type(row) is dict else row for row in rows
        )
        if any(type(row) is not ImplicitRootChartEvidence for row in rows):
            raise TypeError("Implicit chart columns require primitive owner records.")
        integers = tuple(
            (
                row.row,
                row.target_cell_global_id,
                row.target_entity_global_id,
                row.target_local_entity_index,
                *row.source_cell_key,
                *(
                    item
                    for edge in row.root_edge_keys
                    for point in edge
                    for item in point
                ),
            )
            for row in rows
        )
        bounds = np.asarray(
            tuple(
                (
                    row.field_residual_bound,
                    row.target_to_root_lower_bound,
                    row.target_to_root_bound,
                    *row.source_normal_deviation_bounds,
                    row.chart_jacobian_lower,
                    row.chart_injectivity_margin,
                    row.source_gradient_lower,
                )
                for row in rows
            ),
            dtype=np.float64,
        ).reshape((-1, 8))
        integer_rows = ExactTensorArchiveRecipe.encode(integers, rational=False)
        statuses = TextColumnArchiveRecipe.encode(tuple(row.status for row in rows))
        details = TextColumnArchiveRecipe.encode(tuple(row.detail for row in rows))
        return cls(
            integer_rows,
            bounds,
            statuses,
            details,
            _implicit_columns_digest(integer_rows, bounds, statuses, details),
        )

    def decode(self) -> tuple[dict[str, Any], ...]:
        if type(self.integers) is not ExactTensorArchiveRecipe or self.integers.rational:
            raise TypeError("Implicit chart integer column requires exact integers.")
        if (
            type(self.statuses) is not TextColumnArchiveRecipe
            or type(self.details) is not TextColumnArchiveRecipe
            or type(self.integers.text) is not TextColumnArchiveRecipe
        ):
            raise TypeError("Implicit chart text columns require exact text recipes.")
        # Scientific trace IDs intentionally omit some primitive diagnostics.
        # Bind every stored column before replay without changing those IDs or
        # treating this archive integrity check as mathematical certification.
        if self.content_digest != _implicit_columns_digest(
            self.integers, self.bounds, self.statuses, self.details
        ):
            raise ValueError("Implicit chart column content digest does not reproduce.")
        integers = self.integers.decode()
        bounds = np.asarray(self.bounds)
        statuses, details = self.statuses.decode(), self.details.decode()
        if (
            bounds.dtype != np.float64
            or bounds.shape != (len(integers), 8)
            or len(statuses) != len(integers)
            or len(details) != len(integers)
            or any(len(row) != 26 for row in integers)
        ):
            raise ValueError("Implicit chart columns must have aligned primitive rows.")
        return tuple(
            dict(
                row=ids[0],
                target_cell_global_id=ids[1],
                target_entity_global_id=ids[2],
                target_local_entity_index=ids[3],
                source_cell_key=ids[4:8],
                root_edge_keys=tuple(
                    tuple(
                        tuple(ids[8 + edge * 6 + point * 3 : 11 + edge * 6 + point * 3])
                        for point in range(2)
                    )
                    for edge in range(3)
                ),
                status=status,
                field_residual_bound=float(values[0]),
                target_to_root_lower_bound=float(values[1]),
                target_to_root_bound=float(values[2]),
                source_normal_deviation_bounds=(float(values[3]), float(values[4])),
                chart_jacobian_lower=float(values[5]),
                chart_injectivity_margin=float(values[6]),
                source_gradient_lower=float(values[7]),
                detail=detail,
            )
            for ids, values, status, detail in zip(
                integers, bounds, statuses, details, strict=True
            )
        )


def _restore_local_record(
    owner: type, names: tuple[str, ...], fields: dict[str, Any]
) -> Any | None:
    """Check local constructor identities before any source or proof replay."""
    name = owner.__name__
    if name == "OverlapSourceStencils":
        identity = "witness_id"
        rebuilt = owner(
            fields["source_binding_id"], fields["target_mesh_id"], fields["rows"]
        )
    elif name == "RefinedColumnCertification":
        identity = "certification_id"
        rebuilt = owner(
            fields["source_binding_id"],
            fields["specification_id"],
            fields["control_id"],
            fields["policy_id"],
            fields["columns"],
        )
    elif name == "LayerColumnProjectionIdentity":
        identity = "identity_id"
        rebuilt = owner(
            *(fields[key] for key in names if key not in (identity, "allow_unbound")),
            allow_unbound=fields["allow_unbound"],
        )
    elif name == "SourceBoundaryChartWitness":
        identity = "witness_id"
        if fields["cad_plc"] is not None:
            from ._model_codec import restore_model_archive_value

            fields = dict(fields)
            fields["cad_plc"] = restore_model_archive_value(fields["cad_plc"])
        rebuilt = owner(
            **{key: value for key, value in fields.items() if key != identity}
        )
    elif name == "LayerCurvingMappedChartTrace":
        identity = "trace_id"
        rebuilt = owner(*(fields[key] for key in names if key != identity))
    elif name == "LayerCurvingProjectionTrace":
        identity = "trace_id"
        keywords = {
            key: fields[key]
            for key in (
                "normals",
                "tangents",
                "chart_witness_rows",
                "target_reference_points",
            )
        }
        rebuilt = owner(
            *(fields[key] for key in names if key != identity and key not in keywords),
            **keywords,
        )
    elif name == "LayerCurvingImplicitRootTrace":
        from ..geometry.implicit._source_charts import ImplicitRootChartEvidence

        identity = "trace_id"
        constructor_fields = {
            **fields,
            "chart_evidence": tuple(
                ImplicitRootChartEvidence(**row) for row in fields["chart_evidence"]
            ),
        }
        rebuilt = owner(*(constructor_fields[key] for key in names if key != identity))
    else:
        return None
    if getattr(rebuilt, identity) != fields[identity]:
        raise ValueError("Layer archive record constructor identity does not reproduce.")
    # The implicit owner callback deliberately consumes primitive mappings,
    # not a live chart-evidence object as mathematical authority.
    return None if name == "LayerCurvingImplicitRootTrace" else rebuilt


class LayerRecordArchiveRecipe(NamedTuple):
    """Exact stored fields of a whitelisted layer record with row columns."""

    record_type: str
    fields: dict[str, Any]

    def restore(self) -> Any:
        from .._model._structure import _restore_dataclass

        owner = _record_types().get(self.record_type)
        if owner is None:
            raise TypeError("Unknown layer archive record type.")
        if dataclasses.is_dataclass(owner):
            names: tuple[str, ...] = tuple(
                field.name for field in dataclasses.fields(owner)
            )
        elif issubclass(owner, tuple) and "_fields" in owner.__dict__:
            names = owner.__dict__["_fields"]
        else:
            raise TypeError(
                "Layer archive record owner must be a dataclass or NamedTuple."
            )
        if type(self.fields) is not dict or set(self.fields) != set(names):
            raise ValueError("Layer archive record must retain its exact field set.")
        columns = _COLUMNS[self.record_type]
        fields = {
            name: _decode_column(value, columns[name]) if name in columns else value
            for name, value in self.fields.items()
        }
        rebuilt = _restore_local_record(owner, names, fields)
        if rebuilt is not None:
            return rebuilt
        # This restores stored fields, not scientific authority. The existing
        # owner restoration callback still reconstructs and checks identities,
        # source queries, coordinate maps and all mathematical evidence.
        return (
            _restore_dataclass(owner, fields)
            if dataclasses.is_dataclass(owner)
            else owner(**fields)
        )


def is_layer_archive_record(value: Any) -> bool:
    name = type(value).__name__
    return name in _COLUMNS and type(value) is _record_types()[name]


def restore_exact_bank_fields(owner: type, fields: dict[str, Any], /) -> dict[str, Any]:
    """Rebuild each ``exact_bank`` field of ``owner`` from its restored row tuples.

    Outside the column projection a bank field's model recipe is the recipe of
    its row tuples (byte-identical to the former tuple field), so the generic
    restore yields rows that this turns back into the ``ExactCoordinateBank``.
    """
    columns = _COLUMNS.get(owner.__name__)
    if columns is None or "exact_bank" not in columns.values():
        return fields
    if _record_types()[owner.__name__] is not owner:
        return fields
    from ..discretization._exact_coordinate_bank import ExactCoordinateBank

    for name, kind in columns.items():
        if kind == "exact_bank" and fields[name] is not None:
            fields[name] = ExactCoordinateBank.from_rows(fields[name])
    return fields


def layer_record_archive_recipe(value: Any) -> LayerRecordArchiveRecipe | None:
    name = type(value).__name__
    if not is_layer_archive_record(value):
        return None
    names = (
        tuple(field.name for field in dataclasses.fields(value))
        if dataclasses.is_dataclass(value)
        else value._fields
    )
    columns = _COLUMNS[name]
    return LayerRecordArchiveRecipe(
        name,
        {
            field: _encode_column(object.__getattribute__(value, field), columns[field])
            if field in columns
            else object.__getattribute__(value, field)
            for field in names
        },
    )
