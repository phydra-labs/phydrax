from fractions import Fraction
from typing import assert_type

import jax.numpy as jnp
from jax import Array

from phydrax import algebraic, domain, linalg, metrix, operators, topology
from phydrax.discretization import CellComplexTopology


gram = ((Fraction(1), Fraction(2)), (Fraction(2), Fraction(4)))
proof = linalg.certify_exact_psd(gram)
assert_type(proof, linalg.ExactPSDCertificate)
assert_type(linalg.verify_exact_psd(gram, proof), bool)


def prepared_sensitivity(prepared: linalg.PreparedLinearSolve, rhs: Array) -> None:
    receipt = linalg.certify_linear_solve_enclosure(prepared, rhs, seed=rhs)
    assert_type(receipt, linalg.LinearSolveEnclosure)
    assert_type(
        linalg.verify_linear_solve_enclosure(prepared, rhs, receipt, seed=rhs), bool
    )


def trajectory_observation(
    q: domain.DomainFunction,
    law: domain.DomainFunction,
    time_generator: domain.DomainFunction,
    configuration_generator: domain.DomainFunction,
) -> None:
    observation = operators.noether_balance(
        q,
        law,
        time_generator=time_generator,
        configuration_generator=configuration_generator,
    )
    assert_type(observation, operators.NoetherBalance)
    assert_type(observation.charge, domain.DomainFunction)


def regular_branch(system: algebraic.ExactSparsePolynomialSystem) -> None:
    result = algebraic.track_polynomial_branch(
        system,
        parameter="load",
        unknowns=("x",),
        start=0,
        target=1,
        initial_box=((-1, 1),),
        maximum_step=Fraction(1, 4),
    )
    assert_type(result, algebraic.PolynomialBranchResult)
    assert_type(algebraic.verify_polynomial_branch(system, result), bool)


geometry = metrix.StereographicSpaceForm(2, curvature=jnp.asarray(0.0))
assert_type(geometry.squared_distance(jnp.zeros((2,)), jnp.ones((2,))), Array)


def integral_classes(cells: CellComplexTopology) -> None:
    r = topology.IntegralSheafRestriction(1, 0, ((-1,),))
    result = topology.compute_integral_sheaf_cohomology(cells, ((1,), (1,)), (r,))
    assert_type(result, topology.IntegralSheafCohomologyResult)
    assert_type(result.degree(1), topology.IntegralSheafCohomologyDegree)
