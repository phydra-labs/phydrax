"""Certify the sign of equilibrium displacement sensitivity to stiffness."""

from fractions import Fraction

import jax.numpy as jnp

from phydrax import linalg


def main() -> None:
    # A positive load f = 3 and stiffness k in [7/4, 9/4] give u = f/k.
    # The midpoint and radius are exactly representable here; physical data
    # must include any modeling and conversion error in the declared radii.
    displacement = linalg.ArraySpace((1,), dtype=jnp.float32, space_id="displacement")
    force = linalg.ArraySpace((1,), dtype=jnp.float32, space_id="force")
    stiffness = linalg.DenseLinearOperator(
        jnp.asarray([[2.0]], dtype=jnp.float32), source=displacement, target=force
    )
    prepared = linalg.prepare(
        linalg.LinearSystem(stiffness), linalg.LinearSolvePolicy(linalg.DenseLU())
    )
    rhs = jnp.asarray([3.0], dtype=jnp.float32)
    seed = jnp.asarray([1.0], dtype=jnp.float32)
    matrix_radius = ((Fraction(1, 4),),)
    receipt = linalg.certify_linear_solve_enclosure(
        prepared, rhs, matrix_radius=matrix_radius, seed=seed
    )
    if receipt.matrix_cotangent is None or not linalg.verify_linear_solve_enclosure(
        prepared, rhs, receipt, matrix_radius=matrix_radius, seed=seed
    ):
        print(f"Stiffness sensitivity was not certified: {receipt.status.value}.")
        return

    lower, upper = receipt.matrix_cotangent[0][0]
    print(f"Certified displacement sensitivity du/dk: [{lower}, {upper}]")
    if upper < 0:
        print(
            "Increasing stiffness locally decreases displacement throughout this family."
        )
    else:
        print("This enclosure does not prove a strictly negative sensitivity.")


if __name__ == "__main__":
    main()
