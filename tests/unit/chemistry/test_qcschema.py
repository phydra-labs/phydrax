import importlib.util
import sys
import types
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

import phydrax as phx


def _calculation() -> Any:
    units = phx.atomistic.AtomisticUnitSystem.electronvolt_angstrom_dalton_femtosecond()
    system = phx.atomistic.AtomisticSystemPlan(
        # ty: ignore[invalid-argument-type]
        [41, 73],
        # ty: ignore[invalid-argument-type]
        [1, 1],
        # ty: ignore[invalid-argument-type]
        [1.008, 1.008],
        units,
        # ty: ignore[invalid-argument-type]
        molecule_ids=[0, 0],
    )
    state = phx.chemistry.MolecularElectronicSectorPlan(0, 1)
    model = phx.chemistry.ElectronicModelChemistryPlan(
        phx.chemistry.HartreeFockMethodPlan(
            phx.chemistry.ElectronicReferenceKind.RESTRICTED
        ),
        basis=phx.chemistry.BasisSetReference("sto-3g", "provider-library"),
    )
    return phx.chemistry.ElectronicCalculationPlan(
        system,
        state,
        model,
        phx.chemistry.GroundStateTaskPlan.energy_and_forces(),
    )


def test_qcschema_contracts() -> None:
    calculation = _calculation()
    positions = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]])
    payload, exported = phx.chemistry.interchange.electronic_calculation_to_qcschema(
        calculation, positions
    )

    assert exported.status == phx.interchange.AdapterStatus.LOSSLESS
    assert payload["driver"] == "gradient"
    assert payload["molecule"]["molecular_charge"] == 0.0
    assert payload["molecule"]["molecular_multiplicity"] == 1
    assert payload["molecule"]["fix_com"] is True
    assert payload["molecule"]["fix_orientation"] is True
    assert payload["molecule"]["extras"]["phydrax"]["stable_particle_ids"] == [41, 73]

    gradient = np.asarray([[0.0, 0.0, 0.02], [0.0, 0.0, -0.02]])
    record = {
        "success": True,
        "return_result": gradient.tolist(),
        "properties": {"return_energy": -1.1},
        "molecule": payload["molecule"],
        "extras": payload["extras"],
        "provenance": {"creator": "analytic-qcschema-fixture", "version": "1"},
    }
    result, imported = phx.chemistry.interchange.electronic_evaluation_from_qcschema(
        calculation,
        "qcschema-fixture",
        positions,
        record,
    )

    energy_factor = float(
        phx.units.conversion_factor(phx.units.HARTREE, phx.units.ELECTRONVOLT)
    )
    length_factor = float(phx.units.conversion_factor(phx.units.BOHR, phx.units.ANGSTROM))
    np.testing.assert_allclose(result.energy, -1.1 * energy_factor)
    # ty: ignore[no-matching-overload, missing-union-attribute]
    np.testing.assert_allclose(result.forces, -gradient * energy_factor / length_factor)
    assert imported.status == phx.interchange.AdapterStatus.LOSSLESS
    assert result.header.geometry_id == phx.chemistry.electronic_geometry_id(
        calculation.system, positions
    )
    calculation = _calculation()
    positions = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]])
    record = {
        "success": True,
        "return_result": np.zeros((2, 3)).tolist(),
        "properties": {"return_energy": -1.0},
        "molecule": {"extras": {}},
        "provenance": {"creator": "fixture", "version": "1"},
    }

    with pytest.raises(ValueError, match="exact calculation"):
        phx.chemistry.interchange.electronic_evaluation_from_qcschema(
            calculation,
            "qcschema-fixture",
            positions,
            record,
        )


def _qcengine_capabilities() -> phx.chemistry.ElectronicProviderCapabilities:
    return phx.chemistry.ElectronicProviderCapabilities.molecular_ground_state(
        (
            phx.chemistry.ElectronicProperty.ENERGY,
            phx.chemistry.ElectronicProperty.FORCES,
        ),
        (phx.chemistry.ElectronicReferenceKind.RESTRICTED,),
        families=(phx.chemistry.ElectronicMethodFamily.HARTREE_FOCK,),
        conservative_forces=True,
        concurrency="process-isolated",
    )


def test_qcengine_provider_missing_dependency_names_chemistry_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import phydrax.chemistry.interchange._qcengine as qcengine_module

    calculation = _calculation()
    original_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        qcengine_module.importlib.util,
        "find_spec",
        lambda name: (
            None if name in ("qcengine", "qcelemental") else original_find_spec(name)
        ),
    )

    provider = phx.chemistry.interchange.QCEngineProvider(
        "psi4",
        _qcengine_capabilities(),
        model_chemistry_id=calculation.model_chemistry.model_chemistry_id,
    )
    assert provider.provider_version == "unavailable"

    with pytest.raises(ImportError, match=r"phydrax\[chemistry\]"):
        provider.prepare(calculation)
    with pytest.raises(ImportError, match=r"phydrax\[chemistry\]"):
        phx.chemistry.interchange.require_qcengine()


def test_qcengine_provider_mocked_compute_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import phydrax.chemistry.interchange._qcengine as qcengine_module
    import phydrax.chemistry.interchange._qcschema as qcschema_module

    calculation = _calculation()
    positions = np.asarray([[0.0, 0.0, -0.35], [0.0, 0.0, 0.35]], dtype=np.float64)
    gradient = np.asarray([[0.0, 0.0, 0.02], [0.0, 0.0, -0.02]], dtype=np.float64)
    compute_calls: list[dict[str, Any]] = []

    class _FakeAtomicInput:
        payload: dict[str, Any]

        def __init__(self, **payload: Any) -> None:
            self.payload = payload

    class _FakeAtomicResult:
        _record: dict[str, Any]

        def __init__(self, record: dict[str, Any]) -> None:
            self._record = record

        def model_dump(self, *, mode: str = "json") -> dict[str, Any]:
            assert mode == "json"
            return dict(self._record)

    def _fake_compute(
        atomic_input: _FakeAtomicInput,
        program: str,
        *,
        local_options: Mapping[str, Any],
        raise_error: bool,
    ) -> _FakeAtomicResult:
        compute_calls.append(
            {
                "payload": atomic_input.payload,
                "program": program,
                "local_options": dict(local_options),
                "raise_error": raise_error,
            }
        )
        return _FakeAtomicResult(
            {
                "success": True,
                "return_result": gradient.tolist(),
                "properties": {"return_energy": -1.1},
                "molecule": atomic_input.payload["molecule"],
                "extras": atomic_input.payload["extras"],
                "provenance": {"creator": program, "version": "1.9-mock"},
            }
        )

    fake_qcelemental = types.ModuleType("qcelemental")
    fake_qcelemental.__dict__["models"] = types.SimpleNamespace(
        AtomicInput=_FakeAtomicInput
    )
    fake_qcengine = types.ModuleType("qcengine")
    fake_qcengine.__dict__["compute"] = _fake_compute
    monkeypatch.setitem(sys.modules, "qcelemental", fake_qcelemental)
    monkeypatch.setitem(sys.modules, "qcengine", fake_qcengine)

    original_find_spec = importlib.util.find_spec

    def _fake_find_spec(name: str) -> Any:
        if name in ("qcengine", "qcelemental"):
            return object()
        return original_find_spec(name)

    monkeypatch.setattr(qcengine_module.importlib.util, "find_spec", _fake_find_spec)
    monkeypatch.setattr(qcschema_module.importlib.util, "find_spec", _fake_find_spec)
    original_version = qcengine_module.importlib.metadata.version
    monkeypatch.setattr(
        qcengine_module.importlib.metadata,
        "version",
        lambda name: "0.52.0-mock" if name == "qcengine" else original_version(name),
    )

    provider = phx.chemistry.interchange.QCEngineProvider(
        "psi4",
        _qcengine_capabilities(),
        keywords={"e_convergence": 1.0e-10},
        model_chemistry_id=calculation.model_chemistry.model_chemistry_id,
        local_options={"ncores": 2},
    )
    assert provider.provider_version == "0.52.0-mock"

    prepared = provider.prepare(calculation)
    result = prepared.evaluate(positions)

    assert len(compute_calls) == 1
    call = compute_calls[0]
    assert call["program"] == "psi4"
    assert call["local_options"] == {"ncores": 2}
    assert call["raise_error"] is False
    assert call["payload"]["driver"] == "gradient"
    assert call["payload"]["keywords"] == {"e_convergence": 1.0e-10}

    energy_factor = float(
        phx.units.conversion_factor(phx.units.HARTREE, phx.units.ELECTRONVOLT)
    )
    length_factor = float(phx.units.conversion_factor(phx.units.BOHR, phx.units.ANGSTROM))
    assert int(result.header.status) == int(
        phx.chemistry.ElectronicCalculationStatus.SUCCESS
    )
    np.testing.assert_allclose(result.energy, -1.1 * energy_factor)
    # ty: ignore[no-matching-overload, missing-union-attribute]
    np.testing.assert_allclose(result.forces, -gradient * energy_factor / length_factor)
    assert result.header.geometry_id == phx.chemistry.electronic_geometry_id(
        calculation.system, positions
    )

    mismatched_provider = phx.chemistry.interchange.QCEngineProvider(
        "psi4",
        _qcengine_capabilities(),
        model_chemistry_id="different-model-chemistry",
    )
    with pytest.raises(ValueError, match="another model chemistry"):
        mismatched_provider.prepare(calculation)
