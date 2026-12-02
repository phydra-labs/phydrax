from __future__ import annotations

import json
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.mlir import ir

import phydrax as phx
from phydrax.export._stablehlo_mlir import (
    admit_export_dtypes,
    collect_mlir_tensor_specs,
    ComplexBoundaryMetadata,
    export_stablehlo_module,
    ExportTensorSpec,
    legalize_stablehlo_scatters_and_gathers,
    PrecisionEvidenceEnvelope,
    rewrite_custom_calls_to_opaque_plugins,
    stablehlo_ir_context,
    wrap_complex_boundary,
)
from phydrax.export._tensorrt import TensorRTPluginBinding


_DUMMY_SHA = "a" * 64


def _binding(
    *,
    target: str,
    plugin_name: str,
    dso_path: str = "/opt/plugins/libphydrax_rf.so",
    dso_sha256: str = _DUMMY_SHA,
    plugin_namespace: str = "phydrax",
    creator_func: str = "create_rf_plugin",
    creator_params: dict[str, Any] | None = None,
    backend_config_key: str | None = None,
) -> TensorRTPluginBinding:
    return TensorRTPluginBinding(
        custom_call_target=target,
        dso_path=dso_path,
        dso_sha256=dso_sha256,
        plugin_name=plugin_name,
        plugin_namespace=plugin_namespace,
        creator_func=creator_func,
        creator_params=creator_params,
        backend_config_key=backend_config_key,
    )


def _walk_ops(mlir_text: str, /) -> list[tuple[str, dict[str, str]]]:
    with stablehlo_ir_context(allow_unregistered_dialects=True), ir.Location.unknown():
        parsed = ir.Module.parse(mlir_text)
        assert parsed.operation.verify()
        records: list[tuple[str, dict[str, str]]] = []

        def collect(operation: ir.Operation) -> ir.WalkResult:
            attrs = {
                name: str(operation.attributes[name]) for name in operation.attributes
            }
            records.append((operation.name, attrs))
            return ir.WalkResult.ADVANCE

        parsed.operation.walk(collect)
        return records


def test_export_stablehlo_module_supports_concrete_and_abstract_specs() -> None:
    def linear(x: jax.Array, bias: jax.Array) -> tuple[jax.Array, jax.Array]:
        out = 2.0 * x + bias
        return out, jnp.sum(out)

    x_spec = jax.ShapeDtypeStruct((4,), jnp.float32)
    b_spec = jnp.ones((4,), dtype=jnp.float32)
    exported = export_stablehlo_module(linear, (x_spec, b_spec))

    assert len(exported.out_avals) == 2
    assert exported.out_avals[0].shape == (4,)
    assert exported.out_avals[1].shape == ()
    assert "func.func" in exported.mlir_module()

    with pytest.raises(ValueError, match="at least one input"):
        export_stablehlo_module(linear, ())
    with pytest.raises(TypeError, match="callable"):
        export_stablehlo_module("not-callable", (b_spec,))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "value",
    (
        np.asarray([1.0 + 2.0**-30], dtype=np.float64),
        jax.ShapeDtypeStruct((1,), np.float64),
    ),
)
def test_export_stablehlo_refuses_disabled_input_precision(value: Any) -> None:
    with phx.config.context(phx.config.NumericsConfig(enable_x64=False)):
        with pytest.raises(ValueError, match=r"float64.*silent narrowing"):
            export_stablehlo_module(lambda x: x + x, (value,))


def test_opaque_plugin_rewrite_refuses_a_side_effecting_custom_call() -> None:
    def effectful(x: jax.Array) -> jax.Array:
        return jax.ffi.ffi_call(
            "test_effectful", jax.ShapeDtypeStruct(x.shape, x.dtype), has_side_effect=True
        )(x)

    exported = export_stablehlo_module(
        effectful,
        (jax.ShapeDtypeStruct((2,), np.float32),),
        disabled_checks=(jax.export.DisabledSafetyCheck.custom_call("test_effectful"),),
    )
    with pytest.raises(ValueError, match="side effects"):
        rewrite_custom_calls_to_opaque_plugins(
            exported.mlir_module(),
            (_binding(target="test_effectful", plugin_name="TestEffectful"),),
        )


def test_complex_boundary_split_real_imag_is_bit_exact_and_reversible() -> None:
    def mixed_rf_step(iq: jax.Array, gain: jax.Array) -> tuple[jax.Array, jax.Array]:
        scaled = iq * gain.astype(jnp.complex64)
        power = jnp.real(scaled * jnp.conj(scaled))
        return scaled, power

    # Include negative zero and subnormal values to verify bit-exact round-trip.
    iq_real = np.array([1.25, -0.0, np.float32(1e-40), -3.5], dtype=np.float32)
    iq_imag = np.array([-0.75, 2.5, -0.0, np.float32(2e-40)], dtype=np.float32)
    iq = np.empty((4,), dtype=np.complex64)
    iq.real = iq_real
    iq.imag = iq_imag
    gain = np.array(1.5, dtype=np.float32)

    adapter = wrap_complex_boundary(
        mixed_rf_step,
        (jnp.asarray(iq), jnp.asarray(gain)),
        "split-real-imag",
        input_names=("iq", "gain"),
        output_names=("scaled", "power"),
    )

    assert adapter.metadata.has_complex_inputs is True
    assert adapter.metadata.has_complex_outputs is True
    assert adapter.metadata.lowered_input_count == 3
    assert adapter.metadata.lowered_output_count == 3
    assert adapter.metadata.input_slots[0].lowered_names == ("iq__real", "iq__imag")
    assert adapter.metadata.output_slots[0].lowered_names == (
        "scaled__real",
        "scaled__imag",
    )

    exported = export_stablehlo_module(adapter.wrapped_fn, adapter.lowered_inputs)
    ir_specs = collect_mlir_tensor_specs(exported.mlir_module())
    # Exported boundary and lowered real-pair inputs/outputs carry float32 pairs.
    assert all(spec.dtype == "float32" for spec in ir_specs if spec.dtype != "complex64")
    assert all(aval.dtype == jnp.dtype(jnp.float32) for aval in exported.out_avals)

    # Host round-trip through split_inputs -> lowered callable -> rejoin_outputs.
    opposite_endian_gain = gain.astype(gain.dtype.newbyteorder("S"))
    split_in = adapter.metadata.split_inputs((iq, opposite_endian_gain))
    assert len(split_in) == 3
    assert np.array_equal(split_in[0].view(np.uint32), iq_real.view(np.uint32))
    assert np.array_equal(split_in[1].view(np.uint32), iq_imag.view(np.uint32))
    assert split_in[2].shape == ()
    assert split_in[2].dtype.isnative

    lowered_out = adapter.wrapped_fn(*(jnp.asarray(arr) for arr in split_in))
    rejoined = adapter.metadata.rejoin_outputs(tuple(np.asarray(v) for v in lowered_out))
    expected_scaled, expected_power = mixed_rf_step(jnp.asarray(iq), jnp.asarray(gain))

    assert isinstance(rejoined, tuple)
    assert rejoined[0].dtype == np.dtype(np.complex64)
    assert rejoined[1].dtype == np.dtype(np.float32)
    assert np.array_equal(
        rejoined[0].real.view(np.uint32), np.asarray(expected_scaled).real.view(np.uint32)
    )
    assert np.array_equal(
        rejoined[0].imag.view(np.uint32), np.asarray(expected_scaled).imag.view(np.uint32)
    )
    assert np.array_equal(rejoined[1], np.asarray(expected_power))

    # Canonical metadata JSON round-trip.
    restored = ComplexBoundaryMetadata.from_dict(
        json.loads(json.dumps(adapter.metadata.to_dict()))
    )
    assert restored == adapter.metadata


def test_complex_boundary_refuse_mode_and_invalid_runtime_boundaries() -> None:
    def to_complex(x: jax.Array) -> jax.Array:
        return x.astype(jnp.complex64)

    def real_only(x: jax.Array) -> jax.Array:
        return x + jnp.asarray(1.0, dtype=x.dtype)

    x_f32 = jnp.ones((3,), dtype=jnp.float32)
    x_c64 = jnp.ones((3,), dtype=jnp.complex64)

    # Complex input refused under mode="refuse".
    with pytest.raises(ValueError, match="refuse"):
        wrap_complex_boundary(lambda z: jnp.abs(z), (x_c64,), "refuse")

    # Complex output from real input refused under mode="refuse".
    with pytest.raises(ValueError, match="output:output_0"):
        wrap_complex_boundary(to_complex, (x_f32,), "refuse")

    # Real-only function passes cleanly under mode="refuse".
    adapter = wrap_complex_boundary(real_only, (x_f32,), "refuse")
    assert adapter.metadata.has_complex_inputs is False
    assert adapter.metadata.has_complex_outputs is False

    # Non-finite input refused at split_inputs.
    bad = np.array([1.0, np.nan, 0.0], dtype=np.float32)
    with pytest.raises(ValueError, match="finite"):
        adapter.metadata.split_inputs((bad,))

    # Wrong shape/dtype refused at split_inputs and rejoin_outputs.
    with pytest.raises(ValueError, match="shape"):
        adapter.metadata.split_inputs((np.ones((4,), dtype=np.float32),))
    with pytest.raises(TypeError, match="dtype"):
        adapter.metadata.split_inputs((np.ones((3,), dtype=np.float64),))
    with pytest.raises(ValueError, match="finite"):
        adapter.metadata.rejoin_outputs((np.array([1.0, np.inf, 0.0], dtype=np.float32),))


def test_admit_export_dtypes_refuses_fp64_and_int64_with_precision_envelope() -> None:
    allowed = ("bool", "float16", "bfloat16", "float32", "int32", "int8", "uint8")
    valid_specs = (
        ExportTensorSpec("iq_re", (8,), jnp.float32, role="input"),
        ExportTensorSpec("weights", (8,), jnp.bfloat16, role="input"),
        ExportTensorSpec("mask", (8,), jnp.bool_, role="output"),
    )
    envelope = admit_export_dtypes(valid_specs, allowed, target_name="tensorrt")
    assert envelope.admitted is True
    assert envelope.silent_narrowing_refused is True
    assert envelope.rejected_dtypes == ()
    assert envelope.observed_dtypes == ("bfloat16", "bool", "float32")
    assert (
        PrecisionEvidenceEnvelope.from_dict(json.loads(json.dumps(envelope.to_dict())))
        == envelope
    )

    # Explicit refusal of float64 and int64 (never silent narrowing).
    with pytest.raises(ValueError, match=r"float64.*silent narrowing"):
        admit_export_dtypes(
            (ExportTensorSpec("x", (4,), jnp.float64, role="input"),),
            allowed,
            target_name="tensorrt",
        )
    with pytest.raises(ValueError, match=r"int64.*silent narrowing"):
        admit_export_dtypes(
            (ExportTensorSpec("idx", (4,), jnp.int64, role="internal"),),
            allowed,
            target_name="tensorrt",
        )


def test_collect_mlir_tensor_specs_detects_hidden_internal_fp64() -> None:
    def sneaky_fp64(x: jax.Array) -> jax.Array:
        up = x.astype(jnp.float64) * jnp.asarray(2.0, dtype=jnp.float64)
        return up.astype(jnp.float32)

    exported = export_stablehlo_module(sneaky_fp64, (jnp.ones((4,), dtype=jnp.float32),))
    specs = collect_mlir_tensor_specs(exported.mlir_module())
    assert any(spec.dtype == "float64" for spec in specs)
    with pytest.raises(ValueError, match="float64"):
        admit_export_dtypes(specs, ("float32",), target_name="tensorrt")


def test_ast_rewrite_custom_call_multi_key_nested_regions_and_multi_result() -> None:
    def multi_custom(x: jax.Array, flag: jax.Array) -> jax.Array:
        # 1) Same target disambiguated by distinct backend_config keys (mode=fir vs mode=fft).
        fir_out = jax.ffi.ffi_call(
            "phydrax_rf_dsp",
            jax.ShapeDtypeStruct(x.shape, x.dtype),
        )(x, mode="fir", taps=7)

        # 2) Nested inside stablehlo.while (fori_loop) with multi-result custom_call.
        def loop_body(_i: jax.Array, acc: jax.Array) -> jax.Array:
            a, b = jax.ffi.ffi_call(
                "phydrax_rf_split",
                (
                    jax.ShapeDtypeStruct(acc.shape, acc.dtype),
                    jax.ShapeDtypeStruct(acc.shape, acc.dtype),
                ),
            )(acc, fir_out, scale=0.5)
            return a + b

        looped = jax.lax.fori_loop(
            jnp.asarray(0, dtype=jnp.int32),
            jnp.asarray(2, dtype=jnp.int32),
            loop_body,
            fir_out,
        )

        # 3) Nested inside stablehlo.case (lax.cond) with second backend_config key.
        def true_branch(v: jax.Array) -> jax.Array:
            return jax.ffi.ffi_call(
                "phydrax_rf_dsp",
                jax.ShapeDtypeStruct(v.shape, v.dtype),
            )(v, mode="fft")

        return jax.lax.cond(flag, true_branch, lambda v: v, looped)

    exported = export_stablehlo_module(
        multi_custom,
        (jnp.zeros((4,), dtype=jnp.float32), jnp.asarray(True, dtype=jnp.bool_)),
        disabled_checks=(
            jax.export.DisabledSafetyCheck.custom_call("phydrax_rf_dsp"),
            jax.export.DisabledSafetyCheck.custom_call("phydrax_rf_split"),
        ),
    )

    bindings = (
        _binding(
            target="phydrax_rf_dsp",
            plugin_name="PhydraxFirPlugin",
            creator_params={"gain": 1.25},
            backend_config_key="mode=fir",
        ),
        _binding(
            target="phydrax_rf_dsp",
            plugin_name="PhydraxFftPlugin",
            creator_params={"inverse": False},
            backend_config_key="mode=fft",
        ),
        _binding(
            target="phydrax_rf_split",
            plugin_name="PhydraxSplitPlugin",
            creator_params={"lanes": 2},
        ),
    )

    rewritten = rewrite_custom_calls_to_opaque_plugins(exported.mlir_module(), bindings)
    ops = _walk_ops(rewritten)
    op_names = [name for name, _ in ops]
    assert "stablehlo.custom_call" not in op_names

    plugins = [attrs for name, attrs in ops if name == "tensorrt.opaque_plugin"]
    assert len(plugins) == 3
    plugin_names = sorted(attrs["plugin_name"] for attrs in plugins)
    assert plugin_names == [
        '"PhydraxFftPlugin"',
        '"PhydraxFirPlugin"',
        '"PhydraxSplitPlugin"',
    ]
    fir_attrs = next(
        attrs for attrs in plugins if attrs["plugin_name"] == '"PhydraxFirPlugin"'
    )
    assert fir_attrs["dso_path"] == '"/opt/plugins/libphydrax_rf.so"'
    assert fir_attrs["plugin_namespace"] == '"phydrax"'
    assert fir_attrs["creator_func"] == '"create_rf_plugin"'
    assert "gain = 1.25" in fir_attrs["creator_params"]
    assert "taps = 7" in fir_attrs["creator_params"]


def test_ast_rewrite_refuses_missing_unmatched_and_ambiguous_bindings() -> None:
    def single_custom(x: jax.Array) -> jax.Array:
        return jax.ffi.ffi_call(
            "rf_op",
            jax.ShapeDtypeStruct(x.shape, x.dtype),
        )(x, key_a=1, key_b=2)

    exported = export_stablehlo_module(
        single_custom,
        (jnp.zeros((4,), dtype=jnp.float32),),
        disabled_checks=(jax.export.DisabledSafetyCheck.custom_call("rf_op"),),
    )
    mlir_text = exported.mlir_module()

    # Missing target binding.
    with pytest.raises(ValueError, match="No TensorRT plugin binding registered"):
        rewrite_custom_calls_to_opaque_plugins(mlir_text, ())

    # Unmatched backend_config_key.
    with pytest.raises(ValueError, match="No TensorRT plugin binding matched"):
        rewrite_custom_calls_to_opaque_plugins(
            mlir_text,
            (_binding(target="rf_op", plugin_name="P1", backend_config_key="key_z"),),
        )

    # Ambiguous multiple matching backend_config_key bindings on one custom_call.
    with pytest.raises(ValueError, match="Ambiguous TensorRT plugin bindings"):
        rewrite_custom_calls_to_opaque_plugins(
            mlir_text,
            (
                _binding(target="rf_op", plugin_name="P1", backend_config_key="key_a"),
                _binding(target="rf_op", plugin_name="P2", backend_config_key="key_b"),
            ),
        )

    # Duplicate binding pair refused.
    with pytest.raises(ValueError, match="Duplicate plugin binding"):
        rewrite_custom_calls_to_opaque_plugins(
            mlir_text,
            (
                _binding(target="rf_op", plugin_name="P1", backend_config_key="key_a"),
                _binding(target="rf_op", plugin_name="P2", backend_config_key="key_a"),
            ),
        )

    # Mixing unkeyed and keyed bindings for same target refused.
    with pytest.raises(ValueError, match="cannot mix"):
        rewrite_custom_calls_to_opaque_plugins(
            mlir_text,
            (
                _binding(target="rf_op", plugin_name="P1", backend_config_key=None),
                _binding(target="rf_op", plugin_name="P2", backend_config_key="key_a"),
            ),
        )


def test_legalize_stablehlo_scatters_and_gathers_verifies_ir() -> None:
    def scatter_gather(x: jax.Array, idx: jax.Array) -> tuple[jax.Array, jax.Array]:
        scattered = jnp.zeros((4,), dtype=x.dtype).at[idx].add(x)
        gathered = x.at[idx].get(mode="promise_in_bounds")
        return scattered, gathered

    exported = export_stablehlo_module(
        scatter_gather,
        (
            jnp.ones((6,), dtype=jnp.float32),
            jnp.asarray([0, 1, 2, 3, 4, -1], dtype=jnp.int32),
        ),
    )
    legalized = legalize_stablehlo_scatters_and_gathers(exported.mlir_module())
    ops = _walk_ops(legalized)
    op_names = [name for name, _ in ops]
    assert "stablehlo.clamp" in op_names
    assert "stablehlo.optimization_barrier" in op_names
    # Ensure top-level facade re-exports work cleanly.
    assert (
        phx.export.rewrite_custom_calls_to_opaque_plugins
        is rewrite_custom_calls_to_opaque_plugins
    )
