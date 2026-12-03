# Geometry-preserving solvers

Geometric solvers consume explicit state geometry rather than inferring constraints
from state shape. `RKMK` evaluates Runge--Kutta stages in local retraction coordinates.
`CommutatorFreeSolver` composes group-like retractions without explicitly forming Lie
brackets. `SRKMK` handles Stratonovich drift--diffusion systems.

For a separable canonical Hamiltonian `H(q, p) = V(q) + T(p)`, `StormerVerlet` applies
the second-order kick--drift--kick map. Its term must contain a
`SeparableHamiltonianVectorField`; arbitrary ODE terms are rejected rather than treated
as if they were separable Hamiltonian systems.

```python
import jax.numpy as jnp
import phydrax as phx

vector_field = phx.solver.SeparableHamiltonianVectorField(
    lambda t, q, args: q,
    lambda t, p, args: p,
    1,
)
problem = phx.solver.DifferentialProblem(
    vector_field,
    jnp.array([1.0, 0.0]),
    t0=0.0,
    t1=10.0,
)
solution = phx.solver.solve_differential(
    problem,
    save_times=jnp.linspace(0.0, 10.0, 101),
    solver=phx.solver.StormerVerlet(1),
    stepsize_controller=phx.solver.ConstantStepSize(),
    dt0=0.1,
)
```

All native geometric solvers emit `GeometricLocalInterpolation` for dense queries
and root-finding events.

::: phydrax.solver.AbstractGeometricSolver

::: phydrax.solver.GeometricLocalInterpolation

::: phydrax.solver.GeometricEuler

::: phydrax.solver.RKMK

::: phydrax.solver.CommutatorFreeSolver

::: phydrax.solver.SRKMK

::: phydrax.solver.SeparableHamiltonianVectorField

::: phydrax.solver.StormerVerlet
