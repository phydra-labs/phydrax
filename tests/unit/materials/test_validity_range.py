from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from phydrax import config as pxconfig
from phydrax.materials import (
    MaterialConstant,
    MaterialOrigin,
    MaterialRecord,
    PropertyValidityRange,
    TabulatedProperty,
)
from phydrax.units import (
    derived_unit,
    KELVIN,
    KILOGRAM,
    KILOPASCAL,
    MILLIPASCAL_SECOND,
    MILLITESLA,
    PASCAL,
    PASCAL_SECOND,
    POWER,
    SI_REFERENCE_SYSTEM_ID,
    TESLA,
    TIME,
    UnitDefinition,
)


_MWD_PER_KGHM = derived_unit(
    "MWd/kgHM",
    (
        (UnitDefinition("MW", POWER, SI_REFERENCE_SYSTEM_ID, 1_000_000), 1),
        (UnitDefinition("d", TIME, SI_REFERENCE_SYSTEM_ID, 86_400), 1),
        (KILOGRAM, -1),
    ),
)


def test_correlation_validity_requires_all_physical_coordinates() -> None:
    validity = PropertyValidityRange(
        {"temperature": (300.0, 1000.0, KELVIN), "pressure": (1.0e5, 2.0e7, PASCAL)},
        source_id="synthetic-reference:two-dimensional-support",
    )
    with pytest.raises(ValueError, match="exactly the declared variables"):
        validity.contains(temperature=500.0)
    with pytest.raises(ValueError, match="exactly the declared variables"):
        validity.contains(temperature=500.0, pressure=2e6, burnup=0.0)


def test_closed_ranges_include_endpoints_and_refuse_nonfinite_values() -> None:
    validity = PropertyValidityRange(
        {"temperature": (300.0, 1000.0, KELVIN)},
        source_id="synthetic-reference:closed-temperature-support",
    )
    contains = jax.jit(lambda value: validity.contains(temperature=value))
    values = jnp.asarray([300.0, 1000.0, 299.0, 1001.0, np.nan, np.inf])
    np.testing.assert_array_equal(
        contains(values), [True, True, False, False, False, False]
    )


def test_unbounded_support_still_requires_finite_physical_values() -> None:
    validity = PropertyValidityRange(
        {"burnup": (0.0, math.inf, _MWD_PER_KGHM)},
        source_id="synthetic-reference:unbounded-mathematical-support",
    )
    np.testing.assert_array_equal(
        validity.contains(burnup=jnp.asarray([0.0, 1e6, -1.0, np.inf])),
        [True, True, False, False],
    )
    assert validity.bound("burnup") == (0.0, math.inf, _MWD_PER_KGHM)


def test_validity_range_refuses_string_units_and_fingerprints_unit_identity() -> None:
    with pytest.raises(TypeError, match="UnitDefinition"):
        PropertyValidityRange(
            # ty: ignore[invalid-argument-type]
            {"temperature": (300.0, 1000.0, "K")},
            source_id="synthetic-reference",
        )
    in_pa = PropertyValidityRange(
        {"pressure": (1.0, 10.0, PASCAL)}, source_id="synthetic-reference"
    )
    in_kpa = PropertyValidityRange(
        {"pressure": (1.0, 10.0, KILOPASCAL)}, source_id="synthetic-reference"
    )
    assert in_pa.range_id != in_kpa.range_id


@pytest.mark.parametrize(
    "bounds",
    [(400.0, 300.0), (math.inf, math.inf), (-math.inf, -math.inf), (math.nan, 300.0)],
    ids=["reversed", "positive-infinity-only", "negative-infinity-only", "nan-limit"],
)
def test_invalid_correlation_support_is_refused(bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="ordered limits"):
        PropertyValidityRange(
            {"temperature": (bounds[0], bounds[1], KELVIN)},
            source_id="synthetic-reference",
        )


def test_validity_range_refuses_bool_limits() -> None:
    with pytest.raises(TypeError, match="real number"):
        PropertyValidityRange(
            {"temperature": (False, 100.0, KELVIN)},
            source_id="synthetic-reference",
        )
    with pytest.raises(TypeError, match="real number"):
        PropertyValidityRange(
            {"temperature": (0.0, True, KELVIN)},
            source_id="synthetic-reference",
        )


def test_tabulated_property_units_precision_and_evaluate_with_validity() -> None:
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        TabulatedProperty((300.0, 400.0), (10.0, 20.0), "Pa")

    validity = PropertyValidityRange(
        {"temperature": (320.0, 380.0, KELVIN)}, source_id="synthetic-table"
    )
    table = TabulatedProperty(
        jnp.asarray((300.0, 400.0), dtype=jnp.float32),
        jnp.asarray((1.0e-3, 2.0e-3), dtype=jnp.float32),
        PASCAL_SECOND,
        argument_unit=KELVIN,
        validity=validity,
    )
    assert table.argument.dtype == jnp.float32
    assert table.values.dtype == jnp.float32
    assert table.unit == PASCAL_SECOND
    assert table.argument_unit == KELVIN

    queries = jnp.asarray((250.0, 310.0, 350.0, 390.0, 450.0, np.nan), dtype=jnp.float32)
    evaluate_jit = eqx.filter_jit(lambda prop, q: prop.evaluate_with_validity(q))
    values, in_range = evaluate_jit(table, queries)
    np.testing.assert_array_equal(
        np.asarray(in_range), [False, False, True, False, False, False]
    )
    np.testing.assert_allclose(float(values[2]), 1.5e-3, rtol=1e-6)
    assert bool(jnp.all(jnp.isfinite(values)))

    with pxconfig.context(pxconfig.NumericsConfig(enable_x64=True)):
        table64 = TabulatedProperty(
            jnp.asarray((300.0, 400.0), dtype=jnp.float64),
            jnp.asarray((10.0, 20.0), dtype=jnp.float64),
            PASCAL,
        )
        assert table64.argument.dtype == jnp.float64
        vals64, mask64 = table64.evaluate_with_validity(
            jnp.asarray((299.0, 300.0, 350.0, 400.0, 401.0), dtype=jnp.float64)
        )
        np.testing.assert_array_equal(
            np.asarray(mask64), [False, True, True, True, False]
        )
        np.testing.assert_allclose(float(vals64[2]), 15.0, rtol=1e-12)

    with pytest.raises(ValueError, match="argument_unit"):
        TabulatedProperty(
            (300.0, 400.0),
            (10.0, 20.0),
            PASCAL,
            argument_unit=PASCAL,
            validity=validity,
        )
    two_var = PropertyValidityRange(
        {"temperature": (300.0, 400.0, KELVIN), "pressure": (1.0e5, 2.0e5, PASCAL)},
        source_id="synthetic-two-var",
    )
    with pytest.raises(ValueError, match="exactly one variable"):
        TabulatedProperty((300.0, 400.0), (10.0, 20.0), PASCAL, validity=two_var)
    with pytest.raises(ValueError, match="finite"):
        TabulatedProperty((300.0, 400.0), (10.0, math.nan), PASCAL)
    with pytest.raises(ValueError, match="finite"):
        TabulatedProperty((300.0, 400.0), (10.0, math.inf), PASCAL)


@pytest.mark.parametrize(
    "origin",
    ["declared", "measured", "literature", "fitted"],
)
def test_material_constant_origins_and_validation(origin: MaterialOrigin) -> None:
    constant = MaterialConstant(
        1.0e-3,
        PASCAL_SECOND,
        origin=origin,
        source_id="iapws-2008:293K",
        uncertainty=1.0e-5,
    )
    assert constant.origin == origin
    assert constant.unit == PASCAL_SECOND
    assert constant.uncertainty is not None
    assert float(constant.value) == pytest.approx(1.0e-3)
    assert float(constant.uncertainty) == pytest.approx(1.0e-5)

    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        MaterialConstant(1.0, "Pa*s", source_id="iapws")
    with pytest.raises(ValueError, match="origin"):
        # ty: ignore[invalid-argument-type]
        MaterialConstant(1.0, PASCAL_SECOND, origin="unknown", source_id="iapws")
    with pytest.raises(ValueError, match="source_id"):
        MaterialConstant(1.0, PASCAL_SECOND, source_id="   ")
    with pytest.raises(TypeError):
        # ty: ignore[missing-argument]
        MaterialConstant(1.0, PASCAL_SECOND)
    with pytest.raises(ValueError, match="finite"):
        MaterialConstant(math.nan, PASCAL_SECOND, source_id="iapws")
    with pytest.raises(ValueError, match="non-negative"):
        MaterialConstant(1.0, PASCAL_SECOND, source_id="iapws", uncertainty=-0.1)


def test_material_record_pytree_and_unit_converting_property_lookup() -> None:
    validity = PropertyValidityRange(
        {"temperature": (293.15, 313.15, KELVIN)}, source_id="lab-water-2026"
    )
    viscosity = MaterialConstant(
        1.002e-3,
        PASCAL_SECOND,
        origin="literature",
        source_id="iapws-2008:293.15K",
        validity=validity,
    )
    remanence = TabulatedProperty(
        (293.15, 313.15),
        (0.5, 0.48),
        TESLA,
        argument_unit=KELVIN,
        validity=validity,
    )
    record = MaterialRecord.create(
        "water-pbs",
        "2026.1",
        {"h2o": 0.99, "nacl": 0.01},
        origin="measured",
        source_ids=("lab-water-2026",),
        properties={"remanence": remanence, "viscosity": viscosity},
        validity=validity,
    )
    assert record.origin == "measured"
    assert tuple(name for name, _ in record.properties) == ("remanence", "viscosity")

    leaves, treedef = jax.tree_util.tree_flatten(record)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert eqx.tree_equal(rebuilt, record)

    get_visc_mpas = eqx.filter_jit(
        lambda rec: rec.get_property("viscosity", target_unit=MILLIPASCAL_SECOND)
    )
    np.testing.assert_allclose(float(get_visc_mpas(record)), 1.002, rtol=1e-6)
    np.testing.assert_allclose(
        float(record.get_property("remanence", target_unit=MILLITESLA, argument=303.15)),
        490.0,
        rtol=1e-5,
    )

    with pytest.raises(KeyError, match="missing"):
        record.get_property("missing")
    with pytest.raises(ValueError, match="requires an argument"):
        record.get_property("remanence")
    with pytest.raises(ValueError, match="matching dimensions"):
        record.get_property("viscosity", target_unit=KELVIN)
    with pytest.raises(TypeError):
        # ty: ignore[invalid-argument-type]
        record.get_property("viscosity", target_unit="mPa*s")

    # MaterialRecord enforces non-empty stripped identity, revision, components, and sources.
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord("   ", "2026.1", (("h2o", 1.0),))
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord("water", "   ", (("h2o", 1.0),))
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord(" water ", "2026.1", (("h2o", 1.0),))
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord("water", "2026.1", (("   ", 1.0),))
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord("water", "2026.1", (("h2o", 1.0),), source_ids=("   ",))
    with pytest.raises(ValueError, match="nonempty"):
        MaterialRecord("water", "2026.1", (("h2o", 1.0),), source_ids=(" lab ",))
