#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Cross-frontier closure qualification with raw bounded scientific evidence."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from functools import partial
from pathlib import Path

import numpy as np

from phydrax.algebraic import SparsePolynomialSystem
from phydrax.applications import (
    conformal_bootstrap as cb,
    fuzzy_space,
    numerical_relativity as nr,
    phase_field,
    spin_foam,
    supersymmetric_lattice,
)
from phydrax.geometry import complex as complex_geometry
from phydrax.linalg import certify_interval_psd
from phydrax.operators.quantum.lattice import (
    FiniteGroupActionPlan,
    FiniteGroupIrrepPlan,
    FixedBosonNumberBasis,
    MonomialConfigurationGenerator,
    OrbitSectorResourcePolicy,
    prepare_finite_group_irrep,
    prepare_finite_group_irrep_basis,
    PreparedFiniteGroupIrrepBasis,
    SectorBasisResourcePolicy,
    SU2SectorResourcePolicy,
)
from phydrax.optics import wave
from phydrax.particle_physics import integrate_native_rge, NativeSpectrumModelPlan
from phydrax.qualification import frontier_closure_obligations


def _qualify_pmp() -> tuple[dict[str, bool], dict[str, object]]:
    prefactor = cb.DampedRationalPrefactor("1", "1")
    diagonal = cb.PolynomialMatrixBlock(
        prefactor, [[[["1", "1"]], [["0"]]], [[["0"]], [["1", "1"]]]]
    )
    rank_one = cb.PolynomialMatrixBlock(prefactor, (((("1", "4", "4"),),),))
    negative = cb.PolynomialMatrixBlock(prefactor, (((("1", "-1e-41"),),),))
    witnesses = (
        cb.HalfLineSOSWitness(
            (("1", "0"), ("0", "1")),
            (("1", "0"), ("0", "1")),
            matrix_dimension=2,
        ),
        cb.HalfLineSOSWitness((("1", "2"), ("2", "4")), (("0",),)),
        cb.HalfLineSOSWitness((("1",),), (("0",),)),
    )
    programs = tuple(
        cb.ConformalPolynomialMatrixProgram(
            ("0",),
            ("1",),
            (block,),
            frontend_id="qualification-control",
            frontend_precision_bits=128,
        )
        for block in (diagonal, rank_one, negative)
    )
    functional = ("1",)
    prove = cb.certify_pmp_continuum_positivity
    replay = cb.verify_pmp_continuum_positivity
    diagonal_receipt, rank_one_receipt, negative_receipt = (
        prove(program, functional, (witness,))
        for program, witness in zip(programs, witnesses, strict=True)
    )
    promote = partial(
        cb.certify_bootstrap_bound,
        primal_dual_gap=0.0,
        maximum_primal_dual_gap=0.0,
        block_error_bound=0.0,
        maximum_block_error=0.0,
        spin_tail_certified=True,
    )
    rank_one_bound = promote(programs[1], functional, rank_one_receipt, "0")
    rank_one_proof = rank_one_receipt.blocks[0].constant_proof
    rank = len(rank_one_proof.factor_rows) if rank_one_proof is not None else None
    negative_bound = promote(programs[2], functional, negative_receipt, "0")
    disagreement = negative_receipt.blocks[0].disagreement
    negative_point = 2 * 10**41
    negative_value = 1 + Fraction("-1e-41") * negative_point
    return (
        {
            "diagonal_pmp_polynomial_part_replayed": (
                diagonal_receipt.continuum_positive
                and replay(programs[0], functional, diagonal_receipt)
            ),
            "rank_one_pmp_objective_certified": (
                rank_one_receipt.continuum_positive
                and rank == 1
                and rank_one_bound.status == "certified"
            ),
            "tiny_negative_pmp_tail_rejected_at_promotion": (
                not negative_receipt.continuum_positive
                and disagreement is not None
                and disagreement.difference == Fraction("-1e-41")
                and negative_value < 0
                and negative_bound.status == "inconclusive"
                and negative_bound.failed_gates == ("polynomial-positivity",)
            ),
        },
        {
            "diagonal_certificate_id": diagonal_receipt.certificate_id,
            "rank_one_certificate_id": rank_one_receipt.certificate_id,
            "rank_one_gram_rank": rank,
            "rank_one_bound_status": rank_one_bound.status,
            "rank_one_failed_gates": rank_one_bound.failed_gates,
            "negative_certificate_id": negative_receipt.certificate_id,
            "negative_block_status": negative_receipt.blocks[0].status,
            "negative_coefficient_difference": (
                str(disagreement.difference) if disagreement is not None else None
            ),
            "negative_evaluation_point": str(negative_point),
            "negative_polynomial_value": str(negative_value),
            "negative_bound_status": negative_bound.status,
            "negative_failed_gates": negative_bound.failed_gates,
        },
    )


def run_qualification() -> dict[str, object]:
    irrep_basis = _prepare_irrep_covariance_witness()

    virasoro = cb.prepare_virasoro_elliptic_block(
        cb.VirasoroEllipticBlockPlan(
            2.0,
            (0.1, 0.2, 0.3, 0.4),
            0.7,
            maximum_level=2,
        )
    )
    expected_level_one = ((0.7 + 0.1 - 0.2) * (0.7 + 0.3 - 0.4)) / 1.4
    pmp_checks, pmp_evidence = _qualify_pmp()

    generator = np.random.default_rng(11)
    raw = generator.normal(size=(8, 8)) + 1j * generator.normal(size=(8, 8))
    pfaffian = supersymmetric_lattice.scalable_pfaffian(
        raw - raw.T,
        supersymmetric_lattice.ScalablePfaffianPlan(maximum_dimension=16),
    )

    ricci, quintic = _prepare_complex_geometry_witnesses()

    radial_points = np.linspace(0.0, np.pi / 2.0 - 0.05, 33)
    ads_plan = nr.SphericalConformalAdSPlan(
        radial_points,
        time_step=1e-4,
        steps=2,
    )
    ads = nr.run_spherical_conformal_ads(
        ads_plan,
        nr.prepare_spherical_ads_initial_data(
            ads_plan,
            np.zeros(radial_points.size),
            np.zeros(radial_points.size),
        ),
    )

    fuzzy = fuzzy_space.prepare_fuzzy_sphere_many_body(
        fuzzy_space.FuzzySphereManyBodyPlan(
            2,
            2,
            "boson",
            {0: 1.0, 4: 2.0},
            maximum_basis_dimension=32,
            maximum_nonzero_routes=1024,
        )
    )
    fuzzy_eigenvalues = np.linalg.eigvalsh(np.asarray(fuzzy.dense()))

    sm_plan = NativeSpectrumModelPlan("sm-one-loop", scheme="msbar")
    sm_initial = np.asarray((0.36, 0.65, 1.17, 0.94, 0.024, 0.01, 0.13, -7800.0))
    sm = integrate_native_rge(sm_plan, sm_initial, 91.1876, 1000.0)
    expected_g1 = (
        sm_initial[0] ** -2 - (41.0 / 6.0) / (8.0 * np.pi**2) * np.log(1000.0 / 91.1876)
    ) ** -0.5

    potential = phase_field.PolynomialDefectPotential(
        SparsePolynomialSystem.from_coo(
            ("phi",),
            ("potential",),
            (0, 0, 0),
            ((4,), (2,), (0,)),
            # ty: ignore[invalid-argument-type]
            (0.25, -0.5, 0.25),
        ),
        "phi4",
    )
    defect = phase_field.solve_mapped_infinite_defect(
        phase_field.MappedInfiniteDefectPlan(
            potential,
            # ty: ignore[invalid-argument-type]
            ((1.0,),),
            # ty: ignore[invalid-argument-type]
            (-1.0,),
            # ty: ignore[invalid-argument-type]
            (1.0,),
            collocation_count=33,
            residual_tolerance=1e-7,
        )
    )

    envelope, envelope_initial = _prepare_coupled_envelope_witness()

    spin_resources = SU2SectorResourcePolicy(
        maximum_product_dimension=10_000,
        maximum_sector_dimension=1_000,
        maximum_matrix_elements=1_000_000,
    )
    symbol = spin_foam.su2_15j_symbol((0,) * 10, (0,) * 5, spin_resources)
    boost = spin_foam.evaluate_sl2c_boost(
        spin_foam.SL2CPrincipalSeriesPlan(0.2, 1, 3),
        1,
        0.4,
    )

    positive = certify_interval_psd(((2, -0.25), (-0.25, 2)))
    criteria = {
        "closure_obligation_count": len(frontier_closure_obligations()),
        "interval_psd_margin": float(positive.lower_margin),
        "irrep_covariance_residual": float(irrep_basis.evidence.covariance_residual),
        "virasoro_level_one_error": float(
            abs(complex(virasoro.coefficients[1]) - expected_level_one)
        ),
        **pmp_checks,
        "pfaffian_determinant_residual": float(pfaffian.determinant_identity_residual),
        "maximum_ricci_norm": float(np.max(np.asarray(ricci.ricci_norms))),
        "canonical_projective_variety": bool(quintic.accepted),
        "ads_scalar_norm": float(np.linalg.norm(np.asarray(ads.final_state.scalar))),
        "fuzzy_spectrum_error": float(
            np.linalg.norm(fuzzy_eigenvalues - np.asarray((1, 2, 2, 2, 2, 2)))
        ),
        "sm_g1_error": float(abs(float(sm.parameters[-1, 0]) - expected_g1)),
        "defect_residual": float(defect.evidence.residual_norm),
        "envelope_identity_error": float(
            np.max(np.abs(np.asarray(envelope.final_field) - envelope_initial))
        ),
        "zero_spin_15j_error": float(abs(symbol - 1.0)),
        "sl2c_unitarity_residual": float(boost.unitarity_residual),
    }
    successful = bool(
        criteria["closure_obligation_count"] == 9
        and criteria["interval_psd_margin"] > 0.0
        and criteria["irrep_covariance_residual"] < 1e-10
        and criteria["virasoro_level_one_error"] < 1e-12
        and all(pmp_checks.values())
        and criteria["pfaffian_determinant_residual"] < 1e-8
        and criteria["maximum_ricci_norm"] < 1e-12
        and criteria["canonical_projective_variety"]
        and criteria["ads_scalar_norm"] < 1e-12
        and criteria["fuzzy_spectrum_error"] < 1e-10
        and criteria["sm_g1_error"] < 1e-6
        and criteria["defect_residual"] < 1e-6
        and criteria["envelope_identity_error"] < 1e-10
        and criteria["zero_spin_15j_error"] < 1e-12
        and criteria["sl2c_unitarity_residual"] < 1e-10
    )
    return {
        "kind": "computational-frontier-closure-qualification",
        "criteria": criteria,
        "pmp_evidence": pmp_evidence,
        "successful": successful,
        "claim": "bounded-native-closure-evidence-with-explicit-permanent-scientific-nonclaims",
    }


def _prepare_irrep_covariance_witness() -> PreparedFiniteGroupIrrepBasis:
    sector_resources = SectorBasisResourcePolicy(
        maximum_dimension=32,
        maximum_table_bytes=1_000_000,
    )
    direct = FixedBosonNumberBasis(
        ("a", "b", "c"),
        (2, 2, 2),
        1,
        resources=sector_resources,
    )
    rotation = MonomialConfigurationGenerator(
        "r", direct.site_ids, direct.site_dimensions, (1, 2, 0), order=3
    )
    reflection = MonomialConfigurationGenerator(
        "s", direct.site_ids, direct.site_dimensions, (1, 0, 2), order=2
    )
    action = FiniteGroupActionPlan(
        direct,
        (rotation, reflection),
        OrbitSectorResourcePolicy(
            maximum_group_order=6,
            maximum_orbit_dimension=8,
            maximum_table_bytes=1_000_000,
        ),
    )
    angle = 2.0 * np.pi / 3.0
    irrep = prepare_finite_group_irrep(
        action,
        FiniteGroupIrrepPlan(
            "standard",
            {
                "r": np.asarray(
                    (
                        (np.cos(angle), -np.sin(angle)),
                        (np.sin(angle), np.cos(angle)),
                    )
                ),
                "s": np.diag((1.0, -1.0)),
            },
        ),
    )
    irrep_basis = prepare_finite_group_irrep_basis(irrep)
    return irrep_basis


def _prepare_complex_geometry_witnesses() -> tuple[
    complex_geometry.CalabiYauRicciEvidence, complex_geometry.ProjectiveVarietyEvidence
]:
    metric = np.tile(np.eye(2, dtype="complex128"), (2, 1, 1))
    ricci = complex_geometry.evaluate_calabi_yau_ricci(
        complex_geometry.KahlerMetricJet(
            metric,
            np.zeros((2, 2, 2, 2), complex),
            np.zeros((2, 2, 2, 2), complex),
            np.zeros((2, 2, 2, 2, 2), complex),
            ("first", "second"),
        ),
        maximum_ricci_norm=1e-13,
    )
    quintic_system = SparsePolynomialSystem.from_coo(
        ("z0", "z1", "z2", "z3", "z4"),
        ("quintic",),
        (0, 0, 0, 0, 0),
        tuple(tuple(int(row == column) * 5 for column in range(5)) for row in range(5)),
        np.ones(5),
    )
    quintic = complex_geometry.assess_projective_variety(
        complex_geometry.ProjectiveVarietyPlan(
            "hypersurface",
            quintic_system,
            (1, 1, 1, 1, 1),
            (5,),
        ),
        np.asarray(
            ((1.0, np.exp(1j * np.pi / 5.0), 0.0, 0.0, 0.0),),
            dtype="complex128",
        ),
    )
    return ricci, quintic


def _prepare_coupled_envelope_witness() -> tuple[wave.CoupledEnvelopeRun, np.ndarray]:
    time = np.linspace(-2.0, 2.0, 16, endpoint=False)
    envelope_plan = wave.CoupledEnvelopePlan(
        time,
        # ty: ignore[invalid-argument-type]
        (0.0,),
        # ty: ignore[invalid-argument-type]
        (0.0,),
        # ty: ignore[invalid-argument-type]
        (10.0,),
        np.zeros((1, 16)),
        np.zeros((1, 16)),
        np.zeros(1),
        np.zeros((1, 1, 1, 1)),
        np.zeros((1, 1, 1)),
        np.zeros((1, 1, 1)),
        np.ones(16),
        np.zeros(1),
        raman_fraction=0.0,
        propagation_distance=0.02,
        step_size=0.01,
    )
    envelope_initial = np.exp(-(time**2))[None, None, None, :]
    envelope = wave.propagate_coupled_envelope(envelope_plan, envelope_initial)
    return envelope, envelope_initial


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    encoded = json.dumps(run_qualification(), indent=2, sort_keys=True)
    if arguments.output is None:
        print(encoded)
    else:
        arguments.output.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
