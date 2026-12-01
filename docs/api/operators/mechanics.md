# Mechanics

Continuous-time Lagrangian and Hamiltonian operators on labeled `DomainFunction`s.
See [Lagrangian and Hamiltonian mechanics](../../guides_mechanics.md) for conventions,
examples, and the distinction between residual, energy, and action formulations.

## Composition

::: phydrax.operators.pullback

## Lagrangian mechanics

::: phydrax.operators.canonical_momentum

::: phydrax.operators.euler_lagrange

## Declared Noether balance

The charge uses the convention $J=p\cdot(\eta-v\tau)+L\tau-B$. For pure time
translation with no boundary term, this is $-H$. The observed rate separates
the variational symmetry defect, the Euler–Lagrange residual contribution, and
physical forcing. These pointwise terms do not certify global conservation.

::: phydrax.operators.noether_balance

::: phydrax.operators.NoetherBalance

::: phydrax.operators.NoetherBalanceTerms

## Hamiltonian mechanics

::: phydrax.operators.canonical_hamiltonian_vector_field

::: phydrax.operators.canonical_hamiltonian_residual

::: phydrax.operators.canonical_poisson_bracket

::: phydrax.operators.hamiltonian_vector_field

::: phydrax.operators.poisson_bracket

::: phydrax.operators.hamilton_jacobi_residual

## Decoupled isochoric-volumetric Neo-Hookean hyperelasticity

`NeoHookeanFormulation` distinguishes `"coupled_log"` (`NeoHookeanLaw`,
parameterized by Lamé parameters $\mu, \lambda$) from `"decoupled_isochoric"`
(`DecoupledNeoHookeanLaw` and `decoupled_neo_hookean_*`), whose reference
strain-energy density separates deviatoric distortion from volumetric dilation:

$$
\Psi(F) = \frac{\mu}{2}\bigl(J^{-2/3} I_1 - 3\bigr) + \frac{\kappa}{2}(\ln J)^2,
$$

where $I_1 = \operatorname{tr}(F^{\mathsf T} F)$, $J = \det F$, $\mu > 0$ is the
shear modulus, and $\kappa > 0$ is the physical bulk modulus. Nonpositive
deformation Jacobians ($J \le 0$) and inadmissible material moduli yield
nonfinite outputs and false admissibility flags rather than silently clamping
the constitutive response.

::: phydrax.operators.NeoHookeanFormulation

---

::: phydrax.operators.DecoupledNeoHookeanLaw

---

::: phydrax.operators.decoupled_neo_hookean_reference_energy

---

::: phydrax.operators.decoupled_neo_hookean_reference_energy_from_moduli

---

::: phydrax.operators.decoupled_neo_hookean_first_piola

---

::: phydrax.operators.decoupled_neo_hookean_first_piola_from_moduli

---

::: phydrax.operators.decoupled_neo_hookean_cauchy

---

::: phydrax.operators.decoupled_neo_hookean_cauchy_from_moduli

---

::: phydrax.operators.decoupled_neo_hookean_tangent

---

::: phydrax.operators.decoupled_neo_hookean_tangent_from_moduli

---

::: phydrax.operators.decoupled_neo_hookean_response

---

::: phydrax.operators.decoupled_neo_hookean_response_from_moduli

## Small-strain kinematics and precision diagnostics

Forming $F = I + \nabla u$ and then $E = \frac{1}{2}(F^{\mathsf T} F - I)$
suffers catastrophic floating-point cancellation at small strains, especially
in `float32`. `green_lagrange_strain_from_displacement_gradient` evaluates
$E = \frac{1}{2}(H + H^{\mathsf T} + H^{\mathsf T} H)$ directly from the
displacement gradient $H = \nabla u$ without adding and subtracting the
identity. `diagnose_small_strain_precision` is a pure-JAX diagnostic returning
`SmallStrainPrecisionEvidence` with lost-digit estimates, relative strain error,
condition-amplified arithmetic floor, and a boolean `cancellation_risk` flag.

::: phydrax.operators.green_lagrange_strain_from_displacement_gradient

---

::: phydrax.operators.SmallStrainPrecisionEvidence

---

::: phydrax.operators.diagnose_small_strain_precision
