from __future__ import annotations

from fractions import Fraction

import pytest

import phydrax.units as units
from phydrax.units import (
    AMOUNT,
    AMPERE_PER_METER,
    AMPERE_SQUARE_METER,
    ANGLE,
    ANGULAR_VELOCITY,
    AREA,
    conversion_factor,
    CURRENT,
    DIMENSIONLESS,
    DimensionSignature,
    DYNAMIC_VISCOSITY,
    ENERGY,
    FORCE,
    INVERSE_SECOND,
    JOULE,
    LENGTH,
    MAGNETIC_DIPOLE_MOMENT,
    MAGNETIC_FIELD_STRENGTH,
    MAGNETIC_FLUX_DENSITY,
    MAGNETIC_FLUX_GRADIENT,
    MASS,
    MILLIPASCAL,
    MILLIPASCAL_SECOND,
    MILLITESLA,
    MILLIWATT,
    NEWTON,
    NEWTON_METER,
    parse_unit,
    PASCAL_SECOND,
    POWER,
    PRESSURE,
    RADIAN_PER_SECOND,
    SQUARE_METER_PER_SECOND,
    TESLA,
    TESLA_PER_METER,
    TIME,
    TORQUE,
    UnitDefinition,
    VELOCITY,
    WATT,
    WATT_PER_SQUARE_METER,
)


def test_unit_parser_round_trips_catalog_symbols() -> None:
    catalog = {
        name: value
        for name, value in vars(units).items()
        if isinstance(value, UnitDefinition)
    }
    assert catalog
    for name, unit in catalog.items():
        assert parse_unit(unit.symbol) == unit, name


def test_unit_parser_handles_composed_exact_rational_units() -> None:
    cases: tuple[tuple[str, DimensionSignature, Fraction], ...] = (
        ("kg/m^3", MASS / LENGTH**3, Fraction(1)),
        ("kg/(m^2*s)", MASS / (LENGTH**2 * TIME), Fraction(1)),
        ("(m/s)^2", VELOCITY**2, Fraction(1)),
        ("1/s", DIMENSIONLESS / TIME, Fraction(1)),
        ("1", DIMENSIONLESS, Fraction(1)),
        ("J/kg", ENERGY / MASS, Fraction(1)),
        ("kJ/mol", ENERGY / AMOUNT, Fraction(1000)),
        ("km/ms", VELOCITY, Fraction(10**6)),
        ("cm^-1", DIMENSIONLESS / LENGTH, Fraction(100)),
        ("Pa*s2/m3", PRESSURE * TIME**2 / LENGTH**3, Fraction(1)),
        ("kPa m^-1", PRESSURE / LENGTH, Fraction(1000)),
        ("cm^(1/2)", LENGTH ** Fraction(1, 2), Fraction(1, 10)),
        (
            "s J^-1/2 m^-1/2",
            TIME / (ENERGY * LENGTH) ** Fraction(1, 2),
            Fraction(1),
        ),
        ("mm^+2 / ms", LENGTH**2 / TIME, Fraction(1, 1000)),
    )
    for expression, dimension, scale in cases:
        unit = parse_unit(expression)
        assert unit.symbol == expression
        assert unit.dimension == dimension, expression
        assert unit.scale_to_reference == scale, expression


def test_unit_parser_equivalent_compositions_and_density_spelling_match() -> None:
    left = parse_unit("kg/(m^2*s)")
    right = parse_unit("kg m^-2 s^-1")
    assert (left.dimension, left.scale_to_reference) == (
        right.dimension,
        right.scale_to_reference,
    )
    assert parse_unit("kg/m3") == units.KILOGRAM_PER_CUBIC_METER


def test_parsed_unit_preserves_dimension_semantics_and_canonical_text() -> None:
    assert parse_unit("kg/m/s").dimension == DimensionSignature(
        {"mass": 1, "length": -1, "time": -1}
    )
    for expression in ("furlong", "m/fortnight", "slug", "degC"):
        with pytest.raises(ValueError, match="unknown unit symbol") as error:
            parse_unit(expression)
        assert repr(expression) in str(error.value)


def test_unit_parser_enforces_exact_external_symbol_grammar() -> None:
    malformed = (
        "",
        " m",
        "kg//m",
        "m^",
        "m^x",
        "(m",
        "m)",
        "kg*",
        "2*m",
        "m(s)",
        "m^1/0",
        "m.s",
        "J/kg K",
    )
    for expression in malformed:
        with pytest.raises(ValueError, match="Unit expression"):
            parse_unit(expression)


def test_rational_power_without_exact_scale_fails_closed() -> None:
    with pytest.raises(ValueError, match="exact rational scale"):
        parse_unit("mm^(1/2)")


def test_non_string_expression_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        parse_unit(units.METER)


def test_electromagnetic_mechanical_and_power_units_and_dimensions() -> None:
    assert POWER == ENERGY / TIME
    assert DYNAMIC_VISCOSITY == PRESSURE * TIME
    assert MAGNETIC_FLUX_DENSITY == FORCE / (CURRENT * LENGTH)
    assert MAGNETIC_FIELD_STRENGTH == CURRENT / LENGTH
    assert MAGNETIC_DIPOLE_MOMENT == CURRENT * AREA
    assert MAGNETIC_FLUX_GRADIENT == MAGNETIC_FLUX_DENSITY / LENGTH
    assert ANGULAR_VELOCITY == ANGLE / TIME
    assert TORQUE == FORCE * LENGTH
    assert MAGNETIC_DIPOLE_MOMENT * MAGNETIC_FLUX_DENSITY == TORQUE
    assert MAGNETIC_DIPOLE_MOMENT * MAGNETIC_FLUX_GRADIENT == FORCE

    parsed_catalog = (
        ("W", WATT, POWER, Fraction(1)),
        ("mW", MILLIWATT, POWER, Fraction(1, 1000)),
        ("W/m^2", WATT_PER_SQUARE_METER, POWER / AREA, Fraction(1)),
        ("T", TESLA, MAGNETIC_FLUX_DENSITY, Fraction(1)),
        ("mT", MILLITESLA, MAGNETIC_FLUX_DENSITY, Fraction(1, 1000)),
        ("A/m", AMPERE_PER_METER, MAGNETIC_FIELD_STRENGTH, Fraction(1)),
        ("A*m^2", AMPERE_SQUARE_METER, MAGNETIC_DIPOLE_MOMENT, Fraction(1)),
        ("T/m", TESLA_PER_METER, MAGNETIC_FLUX_GRADIENT, Fraction(1)),
        ("Pa*s", PASCAL_SECOND, DYNAMIC_VISCOSITY, Fraction(1)),
        ("mPa", MILLIPASCAL, PRESSURE, Fraction(1, 1000)),
        ("mPa*s", MILLIPASCAL_SECOND, DYNAMIC_VISCOSITY, Fraction(1, 1000)),
        ("N", NEWTON, FORCE, Fraction(1)),
        ("N*m", NEWTON_METER, TORQUE, Fraction(1)),
        ("rad/s", RADIAN_PER_SECOND, ANGULAR_VELOCITY, Fraction(1)),
        ("m^2/s", SQUARE_METER_PER_SECOND, AREA / TIME, Fraction(1)),
        ("1/s", INVERSE_SECOND, DIMENSIONLESS / TIME, Fraction(1)),
    )
    for symbol, expected_unit, expected_dim, expected_scale in parsed_catalog:
        resolved = parse_unit(symbol)
        assert resolved == expected_unit, symbol
        assert resolved.dimension == expected_dim, symbol
        assert resolved.scale_to_reference == expected_scale, symbol

    assert conversion_factor(WATT, MILLIWATT) == Fraction(1000)
    assert conversion_factor(TESLA, MILLITESLA) == Fraction(1000)
    assert conversion_factor(PASCAL_SECOND, MILLIPASCAL_SECOND) == Fraction(1000)
    assert conversion_factor(NEWTON_METER, JOULE) == Fraction(1)
    with pytest.raises(ValueError, match="matching dimensions"):
        conversion_factor(TESLA, AMPERE_PER_METER)
    with pytest.raises(ValueError, match="matching dimensions"):
        conversion_factor(RADIAN_PER_SECOND, INVERSE_SECOND)
