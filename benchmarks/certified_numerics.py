"""Bounded scientific witness and signed-geometry benchmarks. Run as a module."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

import phydrax as phx
from phydrax import algebraic, linalg as la, topology as top
from phydrax.algebraic import _continuation as branch_owner
from phydrax.applications import conformal_bootstrap as bootstrap
from phydrax.linalg._solve_enclosure import enclose_family

from ._memory import host_allocation_peak
from ._runtime import (
    capture_environment,
    compiler_evidence,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
    measure_synchronized,
)


type Record = dict[str, object]


def _bootstrap() -> Record:
    # (1+2x)^2 has a rank-one, non-diagonally-dominant Gram witness.
    block = bootstrap.PolynomialMatrixBlock(
        bootstrap.DampedRationalPrefactor("1", "1"), (((("1", "4", "4"),),),)
    )
    program = bootstrap.ConformalPolynomialMatrixProgram(
        ("0",),
        ("1",),
        (block,),
        frontend_id="bounded-sos",
        frontend_precision_bits=64,
    )
    witness = bootstrap.HalfLineSOSWitness((("1", "2"), ("2", "4")), (("0",),))
    proof, produce_s = measure_host(
        lambda: bootstrap.certify_pmp_continuum_positivity(program, ("1",), (witness,))
    )
    replay, replay_s = measure_host(
        lambda: bootstrap.verify_pmp_continuum_positivity(program, ("1",), proof)
    )
    if not replay or not proof.continuum_positive:
        raise RuntimeError("Exact sum-of-squares benchmark failed its proof.")
    return {"case": "half-line-sos", "produce_s": produce_s, "replay_s": replay_s}


def _gram(size: int, bits: int) -> Record:
    # Non-diagonally dominant, rank one; input bit length and dimension vary separately.
    v = tuple(Fraction(2**bits + i, 2**bits) for i in range(size))
    matrix = tuple(tuple(a * b for b in v) for a in v)
    cert, generation = measure_host(lambda: la.certify_exact_psd(matrix))
    replay, replay_time = measure_host(lambda: la.verify_exact_psd(matrix, cert))
    if not replay or not cert.positive_semidefinite:
        raise RuntimeError("Exact rank-one matrix failed qualification.")
    _, peak = host_allocation_peak(lambda: la.certify_exact_psd(matrix))
    payload_bits = sum(
        v.numerator.bit_length() + v.denominator.bit_length()
        for row in cert.factor_rows
        for v in row
    )
    payload_bits += sum(
        v.numerator.bit_length() + v.denominator.bit_length() for v in cert.weights
    )
    return {
        "case": "gram",
        "dimension": size,
        "coefficient_bits": bits,
        "produce_s": generation,
        "replay_s": replay_time,
        "host_peak_bytes": peak,
        "retained_witness_scalar_bits": payload_bits,
        "replay": replay,
    }


def _solve(size: int) -> Record:
    matrix = jnp.eye(size, dtype=jnp.float64) * 2
    rhs = jnp.ones(size, dtype=jnp.float64)
    problem = la.LinearSystem(la.DenseLinearOperator(matrix))
    prepared, prep_s = measure_synchronized(
        lambda: la.prepare(problem, la.LinearSolvePolicy(la.DenseLU()))
    )
    many_rhs = jnp.concatenate((rhs[:, None], jnp.eye(size, dtype=rhs.dtype)), axis=1)
    result, candidate_s = measure_synchronized(lambda: la.solve_many(prepared, many_rhs))
    transposed, transpose_s = measure_synchronized(
        lambda: la.solve_transpose(prepared, rhs)
    )
    if not bool(jnp.all(result.successful)) or not bool(jnp.all(transposed.successful)):
        raise RuntimeError("Native diagonal candidate solve failed.")
    # The blocking native timing ends before host transfer; dyadic arithmetic starts
    # after the explicitly received witness data. Report both, not a combined AD time.
    (host_matrix, host_candidate), transfer_s = measure_host(
        lambda: (np.asarray(matrix), np.asarray(result.value))
    )
    a = tuple(tuple(Fraction(float(x)) for x in row) for row in host_matrix)
    inv = tuple(tuple(Fraction(float(x)) for x in row[1:]) for row in host_candidate)
    xhat = tuple(Fraction(float(row[0])) for row in host_candidate)
    unit = (Fraction(1),) * size
    radii = tuple(
        tuple(Fraction(1, 100) if i == j else Fraction(0) for j in range(size))
        for i in range(size)
    )
    proof, proof_s = measure_host(
        lambda: enclose_family(
            a,
            unit,
            xhat,
            inv,
            unit,
            radii,
            (Fraction(0),) * size,
            la.ExactProofResources(),
        )
    )
    receipt, public_s = measure_synchronized(
        lambda: la.certify_linear_solve_enclosure(
            prepared, rhs, seed=rhs, matrix_radius=radii
        )
    )
    replay, replay_s = measure_synchronized(
        lambda: la.verify_linear_solve_enclosure(
            prepared, rhs, receipt, seed=rhs, matrix_radius=radii
        )
    )
    if not replay or proof.boxes is None or receipt.matrix_cotangent is None:
        raise RuntimeError("Expected a proved and replayed solve pullback.")
    return {
        "case": "linear-pullback",
        "dimension": size,
        "prepare_s": prep_s,
        "primal_witness_native_s": candidate_s,
        "transpose_native_s": transpose_s,
        "transfer_s": transfer_s,
        "single_system_proof_s": proof_s,
        "full_producer_s": public_s,
        "replay_s": replay_s,
        "theta": str(proof.theta),
        "status": receipt.status.value,
        "native_retained_bytes": logical_array_bytes(
            (prepared, result.value, transposed.value)
        ),
    }


def _branch(degree: int, steps: int) -> Record:
    system = algebraic.ExactSparsePolynomialSystem.from_coo(
        ("x", "load"), ("equilibrium",), (0, 0), ((1, 0), (0, degree)), (1, -1)
    )

    def track() -> algebraic.PolynomialBranchResult:
        return algebraic.track_polynomial_branch(
            system,
            parameter="load",
            unknowns=("x",),
            start=0,
            target=1,
            initial_box=((Fraction(-1, 16), Fraction(1, 16)),),
            maximum_step=Fraction(1, steps),
            maximum_attempts=128,
        )

    result, produce_s = measure_synchronized(track)
    verified, replay_s = measure_synchronized(
        lambda: algebraic.verify_polynomial_branch(system, result)
    )
    if not result.complete or not verified:
        raise RuntimeError(
            f"Regular polynomial branch not qualified: {result.stop_reason}."
        )
    start = result.start_endpoint
    if start is None:
        raise RuntimeError("A complete branch must have a certified start.")
    first = result.segments[0]
    resources = la.ExactProofResources()
    binding = branch_owner._bind(system, result.parameter, result.unknowns, resources)
    numerical = branch_owner._numeric_system(system, binding.coefficients)
    if numerical is None:
        raise RuntimeError("The admitted polynomial cannot be converted for a candidate.")
    middle = (first.start + first.end) / 2
    inputs = branch_owner._numeric_inputs(
        numerical,
        branch_owner._center(start.enclosure, resources),
        (first.start, middle, first.end),
    )
    if inputs is None:
        raise RuntimeError(
            "The admitted branch start cannot be converted for a candidate."
        )
    _, candidate_s = measure_synchronized(
        lambda: branch_owner._native_trial(
            numerical,
            *inputs,
            binding.source_order,
            binding.columns,
            binding.parameter_index,
        )
    )
    replayed, tube_proof_s = measure_host(
        lambda: branch_owner._prove_segment(
            binding,
            first.start,
            first.end,
            start,
            first.endpoint,
            first.tube,
            first.preconditioner,
            resources,
        )
    )
    if replayed != first:
        raise RuntimeError(
            "Accepted segment does not reproduce its tube and sensitivity."
        )
    return {
        "case": "regular-branch",
        "degree": degree,
        "requested_steps": steps,
        "tracking_s": produce_s,
        "replay_s": replay_s,
        "attempts": result.attempts,
        "first_native_trial_s": candidate_s,
        "first_segment_proof_s": tube_proof_s,
        "rejected_trials": result.attempts - len(result.segments),
        "accepted_segments": len(result.segments),
        "stop": result.stop_reason.value,
    }


def _circle() -> phx.discretization.CellComplexTopology:
    cells = tuple(
        phx.discretization.EntitySet(name, degree, np.array([0], dtype=np.int32))
        for degree, name in enumerate(("vertex", "edge"))
    )
    indices = np.array([0, 0], dtype=np.int32)
    relation = phx.sparse.EdgeRelation(indices, indices, source_size=1, target_size=1)
    incidence = phx.discretization.OrientedIncidence(
        1, cells[0], cells[1], relation, np.array([-1, 1], dtype=np.int32)
    )
    return phx.discretization.CellComplexTopology(cells, (incidence,))


def _cohomology(rank: int, bits: int) -> Record:
    cells = _circle()
    identity = tuple(tuple(int(i == j) for j in range(rank)) for i in range(rank))
    # Unimodular monodromy, with one elementary shear. The incoming image has
    # index 2**bits in one direction and exactly rank one.
    twisted = tuple(
        tuple(
            value + ((1 << bits) if (i, j) == (0, 1) else 0)
            for j, value in enumerate(row)
        )
        for i, row in enumerate(identity)
    )
    maps = (
        top.IntegralSheafRestriction(1, 0, identity),
        top.IntegralSheafRestriction(1, 1, twisted),
    )
    stalks = ((rank,), (rank,))

    def compute() -> top.IntegralSheafCohomologyResult:
        return top.compute_integral_sheaf_cohomology(cells, stalks, maps)

    result, construction = measure_synchronized(compute)
    verified, replay = measure_synchronized(
        lambda: top.verify_integral_sheaf_cohomology(cells, stalks, maps, result)
    )
    degree = result.degree(1)
    if (
        not verified
        or degree.free_rank != rank - 1
        or degree.torsion_invariants != (1 << bits,)
    ):
        raise RuntimeError("Wrong integral shear quotient or failed replay.")
    _, peak = host_allocation_peak(compute)
    return {
        "case": "integral-cocycles",
        "stalk_rank": rank,
        "shear_bits": bits,
        "construction_s": construction,
        "replay_s": replay,
        "host_peak_bytes": peak,
        "reduction": dict(result.evidence.counts),
        "generators": len(degree.generators),
        "free_rank": degree.free_rank,
        "torsion": degree.torsion_invariants,
    }


def _compiled_case(
    name: str, function: Callable[[Array, Array], Array], parameter: Array, points: Array
) -> Record:
    entry = jax.jit(function)
    compiled, timing = measure_lower_and_compile(
        lambda: entry.lower(parameter, points), lambda lowered: lowered.compile()
    )
    result, steady = measure_repeated(
        lambda: compiled(parameter, points), warmup=1, repeats=3
    )
    if not bool(jnp.all(jnp.isfinite(result))):
        raise RuntimeError(f"Nonfinite {name} output.")
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "case": name,
        "point_shape": points.shape,
        **asdict(timing),
        "steady": steady.to_seconds_dict(),
        "compiler": asdict(evidence),
        "logical_input_output_bytes": logical_array_bytes((parameter, points, result)),
    }


def _distance(k: Array, points: Array) -> Array:
    geom = phx.metrix.StereographicSpaceForm(points.shape[-1], curvature=k)
    return jax.vmap(geom.squared_distance)(jnp.zeros_like(points), points)


def _noether_lanes(charge_only: bool) -> Callable[[Array, Array], Array]:
    upper = jnp.asarray([2.0], dtype=jnp.float64)
    lower = -upper
    qspace = phx.domain.HyperRectangle(lower, upper, label="q")
    vspace = phx.domain.HyperRectangle(lower, upper, label="v")
    time = phx.domain.TimeInterval(0.0, 1.0)
    state = phx.domain.ProductDomain(qspace, vspace, time)
    trajectory = time.Function("t")(lambda t: jnp.reshape(t + t * t / 2, (1,)))
    generator = state.Function("t")(lambda t: jnp.reshape(t, (1,)))
    tau = time.Function("t")(lambda t: jnp.zeros_like(t))

    def evaluate(m: Array, times: Array) -> Array:
        law = state.Function("v")(lambda v: m * (v @ v) / 2)
        gauge = state.Function("q")(lambda q: m * q[0])
        balance = phx.operators.noether_balance(
            trajectory,
            law,
            time_generator=tau,
            configuration_generator=generator,
            boundary_term=gauge,
        )
        if charge_only:
            return jax.vmap(balance.charge.func)(times)

        def values(t: Array) -> Array:
            observation = balance.evaluate(t)
            return jnp.stack(
                (
                    observation.charge,
                    observation.charge_rate,
                    observation.symmetry_defect,
                    observation.equation_contribution,
                    observation.force_contribution,
                )
            )

        return jax.vmap(values)(times)

    return evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--case",
        choices=(
            "all",
            "gram",
            "solve",
            "smale",
            "branch",
            "geometry",
            "noether",
            "cohomology",
        ),
        default="all",
    )
    args = parser.parse_args()
    phx.config.configure(phx.config.RuntimeConfig(enable_x64=True))
    selected = args.case
    records: list[Record] = []
    if selected in ("all", "smale"):
        for degree in (2, 4, 8):
            system = algebraic.SparsePolynomialSystem.from_coo(
                ("x",), ("f",), (0, 0), ((0,), (degree,)), np.asarray([-1.0, 1.0])
            )
            result, elapsed = measure_synchronized(
                lambda: algebraic.smale_alpha_certificate(system, np.array([1.0]))
            )
            if not result.approximate_root:
                raise RuntimeError("The regular exact polynomial root was not certified.")
            records.append(
                {
                    "case": "smale",
                    "degree": degree,
                    "seconds": elapsed,
                    "id": result.certificate_id,
                }
            )
    if selected in ("all", "gram"):
        records.extend(_gram(n, bits) for n in (2, 4) for bits in (8, 32))
        records.append(_bootstrap())
        try:
            la.certify_exact_psd((("1e100000000",),))
        except la.ExactProofResourceError as exc:
            records.append(
                {
                    "case": "gram-bit-limit",
                    "outcome": "resource-refused",
                    "reason": str(exc),
                }
            )
        else:
            raise RuntimeError("Unbounded exact coefficient unexpectedly admitted.")
    if selected in ("all", "solve"):
        records.extend(_solve(n) for n in (2, 4))
    if selected in ("all", "branch"):
        records.extend(_branch(p, steps) for p in (1, 2) for steps in (2, 4))
    if selected in ("all", "cohomology"):
        records.extend(_cohomology(n, bits) for n in (2, 4) for bits in (2, 32))
    if selected in ("all", "geometry"):
        for n in (2, 4):
            for batch in (1, 4):
                points = jnp.full((batch, n), 0.25, dtype=jnp.float64)
                zero = jnp.asarray(0.0, dtype=jnp.float64)
                records.append(_compiled_case("flat-distance", _distance, zero, points))
                records.append(
                    _compiled_case(
                        "curvature-gradient", jax.jacfwd(_distance), zero, points
                    )
                )
    if selected in ("all", "noether"):
        points = jnp.linspace(0.2, 0.8, 4, dtype=jnp.float64)
        mass = jnp.asarray(3.0, dtype=jnp.float64)
        full = _noether_lanes(False)
        for name, action in (
            ("noether-charge", _noether_lanes(True)),
            ("noether-balance", full),
            ("noether-parameter-gradient", jax.jacfwd(full)),
        ):
            records.append(_compiled_case(name, action, mass, points))
    text = json.dumps(
        {"environment": capture_environment().to_dict(), "records": records},
        indent=2,
        sort_keys=True,
    )
    if args.output is None:
        print(text)
    else:
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
