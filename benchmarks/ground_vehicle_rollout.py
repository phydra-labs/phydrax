#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#
"""Phase-separated batched rollout benchmark for 6-DOF ground vehicle dynamics.

Measures host preparation, JAX lowering, XLA compilation, and warmed
steady-state execution of ``jax.vmap`` parallel rollouts (``jax.lax.scan`` over
``PreparedGroundVehiclePlant.step_vehicle``) across parallel vehicle counts.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, TypeVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from benchmarks._io import write_json_atomic
from benchmarks._runtime import (
    capture_environment,
    compiler_evidence,
    CompilerMemoryAnalysis,
    logical_array_bytes,
    measure_host,
    measure_lower_and_compile,
    measure_repeated,
)
from phydrax.applications.ground_vehicles import (
    GroundVehicleCommand,
    GroundVehiclePlan,
    GroundVehicleState,
    PreparedGroundVehiclePlant,
)


_T = TypeVar("_T")


class _CompiledExecutable(Protocol):
    def cost_analysis(self) -> Mapping[str, float] | None: ...

    def memory_analysis(self) -> CompilerMemoryAnalysis | None: ...


@dataclass(frozen=True, slots=True)
class BenchmarkConfig:
    """Validated CLI configuration for the ground-vehicle rollout benchmark."""

    vehicle_counts: tuple[int, ...]
    horizon_steps: int
    substeps: int
    dt: float
    smoke: bool
    warmup: int
    repeats: int
    output_json: Path | None


def _compiler_record(compiled: _CompiledExecutable) -> dict[str, Any]:
    evidence = compiler_evidence(
        compiled.cost_analysis(),
        compiled.memory_analysis(),
        source="jax-compiled-executable",
    )
    return {
        "flops": evidence.flops,
        "bytes_accessed": evidence.bytes_accessed,
        "argument_bytes": evidence.argument_bytes,
        "output_bytes": evidence.output_bytes,
        "temporary_bytes": evidence.temporary_bytes,
        "generated_code_bytes": evidence.generated_code_bytes,
        "unavailable_reason": evidence.unavailable_reason,
    }


def _measure_compiled_phase(
    name: str,
    fn: Callable[[Any], _T],
    payload: Any,
    *,
    warmup: int,
    repeats: int,
    vehicle_count: int,
    horizon_steps: int,
) -> tuple[_T, dict[str, Any]]:
    dynamic, static = eqx.partition(payload, eqx.is_array)

    def _entry(leaves: Any) -> _T:
        return fn(eqx.combine(leaves, static))

    jitted = jax.jit(_entry)
    compiled, compilation = measure_lower_and_compile(
        lambda: jitted.lower(dynamic),
        lambda lowered: lowered.compile(),
    )
    result, execution = measure_repeated(
        lambda: compiled(dynamic),
        warmup=warmup,
        repeats=repeats,
    )
    median_s = execution.median_seconds
    total_vehicle_steps = vehicle_count * horizon_steps
    vehicle_steps_per_s = (
        None if median_s is None or median_s <= 0.0 else total_vehicle_steps / median_s
    )
    per_vehicle_step_us = (
        None
        if median_s is None
        else (1_000_000.0 * median_s) / float(total_vehicle_steps)
    )
    record: dict[str, Any] = {
        "phase": name,
        "vehicle_count": vehicle_count,
        "horizon_steps": horizon_steps,
        "total_vehicle_steps": total_vehicle_steps,
        "lowering_seconds": compilation.lowering_seconds,
        "compilation_seconds": compilation.compilation_seconds,
        "execution": execution.to_milliseconds_dict(),
        "vehicle_steps_per_second": vehicle_steps_per_s,
        "per_vehicle_step_microseconds": per_vehicle_step_us,
        "input_logical_bytes": logical_array_bytes(dynamic),
        "output_logical_bytes": logical_array_bytes(result),
        "compiler": _compiler_record(compiled),
    }
    return result, record


def _build_batched_states_and_commands(
    plant: PreparedGroundVehiclePlant,
    vehicle_count: int,
) -> tuple[GroundVehicleState, Array, Array]:
    speeds = jnp.linspace(8.0, 14.0, vehicle_count, dtype=jnp.float64)
    wheel_radius = 0.34
    gear_eff = float(
        plant.default_parameters.gear_ratios[2] * plant.default_parameters.final_ratio
    )
    nominal_speed = 10.0
    nominal_omega = nominal_speed / wheel_radius
    base_state = plant.initial_state(
        linear_velocity=(nominal_speed, 0.0, 0.0),
        wheel_omega=(nominal_omega,) * 4,
        engine_omega=gear_eff * nominal_omega,
        gear=2,
    )
    radius_arr = jnp.asarray(wheel_radius, dtype=jnp.float64)
    gear_eff_arr = jnp.asarray(gear_eff, dtype=jnp.float64)

    def _init_one(v0: Array) -> GroundVehicleState:
        w0 = v0 / radius_arr
        vel = jnp.stack(
            (v0, jnp.asarray(0.0, dtype=jnp.float64), jnp.asarray(0.0, dtype=jnp.float64))
        )
        wheel_omegas = jnp.broadcast_to(w0, (4,))
        return eqx.tree_at(
            lambda s: (
                s.linear_velocity,
                s.drivetrain.wheel_omega,
                s.drivetrain.engine_omega,
            ),
            base_state,
            (vel, wheel_omegas, gear_eff_arr * w0),
        )

    states = jax.vmap(_init_one)(speeds)
    throttles = jnp.linspace(0.25, 0.75, vehicle_count, dtype=jnp.float64)
    steers = jnp.linspace(-0.20, 0.20, vehicle_count, dtype=jnp.float64)
    return states, throttles, steers


def _benchmark_vehicle_count(
    plant: PreparedGroundVehiclePlant,
    vehicle_count: int,
    config: BenchmarkConfig,
) -> dict[str, Any]:
    states, throttles, steers = _build_batched_states_and_commands(plant, vehicle_count)
    dt = jnp.asarray(config.dt, dtype=jnp.float64)
    horizon = config.horizon_steps

    def _batched_rollout(
        args: tuple[PreparedGroundVehiclePlant, GroundVehicleState, Array, Array, Array],
    ) -> tuple[Array, Array, Array, Array]:
        p, init_states, th_batch, st_batch, step_dt = args

        def _rollout_one(
            s0: GroundVehicleState, throttle: Array, steer: Array
        ) -> tuple[Array, Array, Array, Array]:
            cmd = GroundVehicleCommand(
                throttle=throttle,
                brake=jnp.asarray(0.0, dtype=jnp.float64),
                steer=steer,
                clutch=jnp.asarray(0.0, dtype=jnp.float64),
                gear_command=2,
            )

            def _scan_body(
                carry: tuple[GroundVehicleState, Array], _idx: Array
            ) -> tuple[tuple[GroundVehicleState, Array], None]:
                cur_state, all_ok = carry
                res = p.step_vehicle(cur_state, cmd, step_dt)
                return (res.accepted_state, all_ok & res.successful), None

            (final_state, ok), _ = jax.lax.scan(
                _scan_body,
                (s0, jnp.asarray(True, dtype=jnp.bool_)),
                jnp.arange(horizon, dtype=jnp.int32),
            )
            return (
                ok,
                final_state.position,
                final_state.linear_velocity,
                final_state.angular_velocity,
            )

        return jax.vmap(_rollout_one)(init_states, th_batch, st_batch)

    (ok_batch, final_pos, final_vel, final_ang), rollout_record = _measure_compiled_phase(
        "ground_vehicle_vmap_rollout",
        _batched_rollout,
        (plant, states, throttles, steers, dt),
        warmup=config.warmup,
        repeats=config.repeats,
        vehicle_count=vehicle_count,
        horizon_steps=horizon,
    )
    speeds = np.linalg.norm(np.asarray(final_vel, dtype=np.float64), axis=-1)
    yaw_rates = np.asarray(final_ang, dtype=np.float64)[:, 2]
    return {
        "vehicle_count": vehicle_count,
        "horizon_steps": horizon,
        "substeps": config.substeps,
        "dt_seconds": config.dt,
        "rollout": rollout_record,
        "diagnostics": {
            "all_successful": bool(np.all(np.asarray(ok_batch, dtype=np.bool_))),
            "mean_final_speed_mps": float(np.mean(speeds)),
            "mean_final_x_m": float(
                np.mean(np.asarray(final_pos, dtype=np.float64)[:, 0])
            ),
            "max_abs_yaw_rate_rad_s": float(np.max(np.abs(yaw_rates))),
        },
    }


def _parse_args(argv: list[str] | None = None) -> BenchmarkConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a compact smoke sweep (W in {1, 4}, horizon=8 steps).",
    )
    parser.add_argument(
        "--vehicle-counts",
        type=int,
        nargs="+",
        default=None,
        help="Parallel vehicle counts (default: 1 4 for --smoke, else 1 64 512).",
    )
    parser.add_argument("--horizon-steps", type=int, default=None)
    parser.add_argument("--substeps", type=int, default=2)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    counts = (
        ((1, 4) if args.smoke else (1, 64, 512))
        if args.vehicle_counts is None
        else tuple(args.vehicle_counts)
    )
    horizon = (
        (8 if args.smoke else 50) if args.horizon_steps is None else args.horizon_steps
    )
    repeats = (2 if args.smoke else 5) if args.repeats is None else args.repeats
    if not counts or any(w < 1 for w in counts):
        raise ValueError("vehicle_counts must contain positive integers.")
    if horizon < 1 or args.substeps < 1 or args.dt <= 0.0:
        raise ValueError("horizon_steps >= 1, substeps >= 1, and dt > 0 required.")
    if args.warmup < 0 or repeats < 1:
        raise ValueError("warmup must be >= 0 and repeats must be >= 1.")
    return BenchmarkConfig(
        vehicle_counts=counts,
        horizon_steps=horizon,
        substeps=args.substeps,
        dt=args.dt,
        smoke=bool(args.smoke),
        warmup=args.warmup,
        repeats=repeats,
        output_json=args.output_json,
    )


def run_benchmark(config: BenchmarkConfig) -> dict[str, Any]:
    plan = GroundVehiclePlan.passenger_sedan(
        differential_kind="open",
        substeps=config.substeps,
    )
    plant, prepare_seconds = measure_host(plan.prepare)
    records = [
        _benchmark_vehicle_count(plant, vehicle_count, config)
        for vehicle_count in config.vehicle_counts
    ]
    return {
        "benchmark": "ground_vehicle_rollout",
        "smoke": config.smoke,
        "host_prepare_seconds": prepare_seconds,
        "plant_logical_bytes": logical_array_bytes(plant),
        "environment": capture_environment().to_dict(),
        "records": records,
    }


def main(argv: list[str] | None = None) -> None:
    config = _parse_args(argv)
    payload = run_benchmark(config)
    if config.output_json is not None:
        write_json_atomic(config.output_json, payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
