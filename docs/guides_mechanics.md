# Lagrangian and Hamiltonian mechanics

Phydrax represents mechanics with the same objects used for PDEs: labeled domains,
`DomainFunction`s, differentiable operators, sampled constraints, and scalar objectives.
The labels carry the semantics:

- `"q"`: configuration,
- `"v"`: velocity,
- `"p"`: canonical momentum,
- `"t"`: time.

The operators are continuous-time constructions. They do **not** select a numerical
time integrator and do not make an arbitrary solver symplectic.

## Labeled composition and pullbacks

A Lagrangian or Hamiltonian is a function on state space, while a trajectory is a
function of time. `pullback` composes them by label. If
$H=H(q,p,t)$, then

$$
\operatorname{pullback}(H,\{q\mapsto q(t),p\mapsto p(t)\})
=H(q(t),p(t),t).
$$

Unsubstituted dependencies such as `"t"` pass through when the target domain has the
same label.

```python
import jax.numpy as jnp
import phydrax as phx

q_space = phx.domain.HyperRectangle([-2.0], [2.0], label="q")
p_space = phx.domain.HyperRectangle([-2.0], [2.0], label="p")
time = phx.domain.TimeInterval(0.1, 2.0)
phase_time = phx.domain.ProductDomain(q_space, p_space, time)


@phase_time.Function("q", "p", "t")
def H(q, p, t):
    return 0.5 * jnp.dot(q, q) + 0.5 * jnp.dot(p, p) + t


@time.Function("t")
def q(t):
    return jnp.asarray([jnp.cos(t)])


@time.Function("t")
def p(t):
    return jnp.asarray([-jnp.sin(t)])


energy_along_path = phx.operators.pullback(H, {"q": q, "p": p})
assert jnp.allclose(energy_along_path.func(0.7), 1.2)
```

## Lagrangian mechanics

For a scalar Lagrangian $L(q,v,t)$, `canonical_momentum` constructs

$$
p=\frac{\partial L}{\partial v}.
$$

`euler_lagrange` pulls the velocity derivative back to a trajectory and returns

$$
r_L(t)=\frac{d}{dt}\frac{\partial L}{\partial v}
        -\frac{\partial L}{\partial q}-Q(t).
$$

`Q` is an optional generalized force. The residual has the same trailing shape as
the trajectory value, so coupled vector systems use the same API as scalar systems.

```python
import jax.numpy as jnp
import phydrax as phx

q_space = phx.domain.HyperRectangle([-2.0], [2.0], label="q")
v_space = phx.domain.HyperRectangle([-2.0], [2.0], label="v")
time = phx.domain.TimeInterval(0.0, 2.0)
tangent = phx.domain.ProductDomain(q_space, v_space)


@tangent.Function("q", "v")
def L(q, v):
    return 0.5 * jnp.dot(v, v) - 0.5 * jnp.dot(q, q)


@time.Function("t")
def q(t):
    return jnp.asarray([jnp.cos(t)])


p_of_qv = phx.operators.canonical_momentum(L)
el_residual = phx.operators.euler_lagrange(q, L)
assert jnp.allclose(
    p_of_qv.func(jnp.asarray([0.2]), jnp.asarray([-0.3])),
    jnp.asarray([-0.3]),
)
assert jnp.allclose(el_residual.func(0.4), jnp.asarray([0.0]), atol=1e-10)
```

The Lagrangian must be real and scalar-valued at each point. The configuration and
velocity factors must have equal dimensions. The implementation differentiates the
scalar density with respect to **state values**; `grad(L, var="q")` would instead mean
differentiation with respect to an independent domain coordinate.

## Hamiltonian mechanics

For canonical coordinates $z=(q,p)$ and scalar $H(q,p,t)$,
`canonical_hamiltonian_vector_field` returns

$$
X_H=(H_p,-H_q).
$$

`canonical_hamiltonian_residual` evaluates the two trajectory equations as one
stacked residual:

$$
r_H(t)=\begin{bmatrix}\dot q-H_p\\\dot p+H_q\end{bmatrix}.
$$

The canonical Poisson bracket is

$$
\{F,G\}=F_q\cdot G_p-F_p\cdot G_q.
$$

`hamilton_jacobi_residual` constructs

$$
\partial_t S(x,t)+H\bigl(x,\nabla_xS(x,t),t\bigr).
$$

```python
import jax.numpy as jnp
import phydrax as phx

q_space = phx.domain.HyperRectangle([-2.0], [2.0], label="q")
p_space = phx.domain.HyperRectangle([-2.0], [2.0], label="p")
time = phx.domain.TimeInterval(0.0, 2.0)
phase = phx.domain.ProductDomain(q_space, p_space)


@phase.Function("q", "p")
def H(q, p):
    return 0.5 * jnp.dot(q, q) + 0.5 * jnp.dot(p, p)


@time.Function("t")
def q(t):
    return jnp.asarray([jnp.cos(t)])


@time.Function("t")
def p(t):
    return jnp.asarray([-jnp.sin(t)])


flow = phx.operators.canonical_hamiltonian_vector_field(H)
residual = phx.operators.canonical_hamiltonian_residual(q, p, H)
self_bracket = phx.operators.canonical_poisson_bracket(H, H)
assert jnp.allclose(
    flow.func(jnp.asarray([0.2]), jnp.asarray([0.3])),
    jnp.asarray([0.3, -0.2]),
)
assert jnp.allclose(residual.func(0.7), jnp.asarray([0.0, 0.0]), atol=1e-10)
assert jnp.allclose(self_bracket.func(jnp.asarray([0.2]), jnp.asarray([0.3])), 0.0)
```

## Residual penalties versus signed objectives

These are different mathematical operations:

1. **Strong residual minimization** represents an Euler–Lagrange or Hamiltonian
   residual with `phydrax.conditions.Residual`, samples it through an explicit
   `phydrax.integration` source, and evaluates it with
   `phydrax.terms.ResidualPenalty`. The penalty reduces a nonnegative pointwise
   squared magnitude.
2. **Energy minimization** puts a signed density in
   `phydrax.terms.IntegralFunctional`. The returned integral is not squared.
3. **Stationary action** asks for a stationary point of
   $\mathcal S[q]=\int L(q,\dot q,t)\,dt$. A stationary point need not minimize the
   action, so sending raw action to a gradient-minimizing solver is not generally valid.

For example, a Deep Ritz objective has the form

$$
\mathcal J[u]=\int_\Omega\left(\frac12|\nabla u|^2-fu\right)\,dx.
$$

Use `phydrax.terms.IntegralFunctional` for this signed integral and enforce
essential boundary conditions in the ansatz. See the
[mechanics cookbook](cookbook/mechanics.md) for an end-to-end example.

## Learned Lagrangians and Hamiltonians

A learned scalar `DomainFunction` can be used directly as `lagrangian` or
`hamiltonian`; include that field in `FunctionalSolver.functions` so its parameters are
part of the trainable PyTree. The mechanics operators remain differentiable with
respect to those parameters. Identifiability still belongs to the model and data:
Hamiltonians may be ambiguous up to constants, and learned Lagrangians may have gauge
freedom.

## Neural variational continuum mechanics

`DomainFunction`, pointwise finite-strain mechanics, fixed integration
realizations, and `PreparedFieldEquilibrium` provide two distinct routes:

1. `FunctionalSolver` minimizes a certified scalar potential.
2. `prepare_functional_stationarity` or
   `prepare_virtual_work_equilibrium` builds a nonlinear root for signed saddle
   actions or nonconservative virtual work.

Plane strain, three-dimensional, block-diagonal plane stress, exact/finite-bulk
mixed incompressibility, dead/current/follower loads, fixed-epoch contact,
sharp/diffuse fracture, topology state proposals, continuation, physical
bifurcation certification, and parameter-conditioned operator losses all reuse
these contracts. No route infers a potential from configuration dependence.

History, contact search, crack topology, continuation and topology design commit
only at accepted boundaries. Neural parameter Hessians are not physical
stability operators: buckling and dynamic spectra require an independently
declared physical certification space and operator.

Low sampled objective or residual values are not certificates. Use independent
state/adjoint defects, minimum-J checks, reactions, physical stability,
refinement, held-out parameter cases, and authoritative FE reanalysis.

## Finite-strain Neo-Hookean formulations and small-strain precision

`NeoHookeanFormulation` separates two explicit compressible Neo-Hookean models:

- `"coupled_log"` (`NeoHookeanLaw` and `neo_hookean_*`): logarithmic
  compressible elasticity parameterized by shear modulus $\mu$ and Lamé's first
  parameter $\lambda$.
- `"decoupled_isochoric"` (`DecoupledNeoHookeanLaw` and `decoupled_neo_hookean_*`):
  additive isochoric-volumetric decomposition
  $\Psi(F) = \frac{\mu}{2}(J^{-2/3} I_1 - 3) + \frac{\kappa}{2}(\ln J)^2$,
  parameterized by shear modulus $\mu$ and physical bulk modulus $\kappa$
  (`NeoHookeanParameters`).

Both laws accept `FiniteStrainKinematics` or raw deformation gradients, return
consistent energy, first Piola–Kirchhoff stress, Cauchy stress, and fourth-order
material tangent `dP/dF`, and propagate NaN outputs and false admissibility
flags whenever $J \le 0$ or material moduli are inadmissible.

At small strains ($\|H\| \ll 1$ for $H = \nabla u$), evaluating $F = I + H$
and $E = \frac{1}{2}(F^{\mathsf T} F - I)$ in single precision (`float32`)
cancels leading bits of the identity. Use
`green_lagrange_strain_from_displacement_gradient(H)` to compute
$E = \frac{1}{2}(H + H^{\mathsf T} + H^{\mathsf T} H)$ directly without
cancellation, and audit finite-strain inputs with
`diagnose_small_strain_precision(H, condition_estimate=..., tolerance=...)`.
The returned `SmallStrainPrecisionEvidence` is pure JAX and reports
`estimated_cancellation_digits`, `estimated_relative_strain_error`,
`condition_amplified_floor`, and `cancellation_risk` so workflows can switch to
`float64` (or outer `float64` defect correction) whenever `F = I + grad_u`
loses required accuracy.

```python
import jax.numpy as jnp
import phydrax as phx

H = jnp.asarray([[1.0e-5, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float32)
strain = phx.operators.green_lagrange_strain_from_displacement_gradient(H)
precision = phx.operators.diagnose_small_strain_precision(
    H,
    condition_estimate=1.0e2,
    tolerance=1.0e-4,
)
# precision.cancellation_risk is True for float32 at 1e-5 strain.

params = phx.operators.NeoHookeanParameters.from_shear_bulk(1.0, 5.0)
law = phx.operators.DecoupledNeoHookeanLaw(params)
response = law.evaluate(jnp.eye(3, dtype=jnp.float64) + H.astype(jnp.float64))
```

## Discrete continuum mechanics

The [Material Point Method](guides_material_point_method.md) is a separate
updated-Lagrangian particle-grid discretization with an explicit fixed-temporal
solver. Its APIC, first-Piola, stability, and replay contracts do not follow
automatically from the continuous canonical operators on this page.

## Scope

The current API covers continuous-time canonical mechanics and explicit
noncanonical Poisson structures, including validated brackets, Hamiltonian vector
fields, and operator adapters. Deferred topics include Legendre-transform
inversion, singular Lagrangians, Dirac constraints, variational integrators, and
automatic Noether currents.
