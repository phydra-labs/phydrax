#
#  Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import phydrax as phx


class _FakeJax2Onnx:
    to_onnx_calls: list[dict[str, Any]]
    allclose_calls: list[dict[str, Any]]

    def __init__(self) -> None:
        self.to_onnx_calls = []
        self.allclose_calls = []

    def to_onnx(self, fn: Any, **kwargs: Any) -> Any:
        width = int(kwargs["inputs"][0][-1])
        sample = jnp.arange(1, 1 + 2 * width, dtype="float64").reshape((2, width))
        self.to_onnx_calls.append(
            {
                "kwargs": kwargs,
                "value": fn(sample),
            }
        )
        Path(kwargs["output_path"]).write_bytes(b"fake-onnx-model")
        return kwargs["output_path"]

    def allclose(
        self,
        fn: Any,
        path: Any,
        *,
        inputs: Any,
        rtol: Any,
        atol: Any,
    ) -> Any:
        self.allclose_calls.append(
            {
                "path": path,
                "value": fn(*inputs),
                "rtol": rtol,
                "atol": atol,
            }
        )
        return True, "ok"


def _install_fake_jax2onnx(monkeypatch: Any) -> Any:
    fake = _FakeJax2Onnx()
    module = types.ModuleType("jax2onnx")
    module.__dict__["to_onnx"] = fake.to_onnx
    module.__dict__["allclose"] = fake.allclose
    monkeypatch.setitem(sys.modules, "jax2onnx", module)
    return fake


def test_save_onnx_vectorizes_preprocesses_and_postprocesses(
    monkeypatch: Any, tmp_path: Any
) -> None:
    fake = _install_fake_jax2onnx(monkeypatch)

    def model(row: Any, *, key: Any = None) -> Any:
        assert key is None
        return jnp.sum(row)

    result = phx.export.save_onnx(
        model,
        tmp_path / "u.onnx",
        inputs=[("B", 2)],
        input_names=["x"],
        output_names=["y"],
        model_name="u",
        vectorize=True,
        preprocess=lambda x: x + 1.0,
        postprocess=lambda y: 2.0 * y,
    )

    assert result.path == tmp_path / "u.onnx"
    call = fake.to_onnx_calls[0]
    assert call["kwargs"]["inputs"] == [("B", 2)]
    assert call["kwargs"]["input_names"] == ["x"]
    assert call["kwargs"]["output_names"] == ["y"]
    assert call["kwargs"]["model_name"] == "u"
    assert jnp.allclose(call["value"], jnp.asarray([10.0, 18.0]))


def test_save_onnx_validates_with_supplied_inputs(
    monkeypatch: Any, tmp_path: Any
) -> None:
    fake = _install_fake_jax2onnx(monkeypatch)

    def model(x: Any, *, key: Any = None) -> Any:
        del key
        return x + 1.0

    result = phx.export.save_onnx(
        model,
        tmp_path / "u.onnx",
        inputs=[("B", 2)],
        validate=True,
        validation_inputs=[jnp.asarray([[0.0, 1.0]])],
        rtol=1e-4,
        atol=1e-6,
    )

    assert result.validation_ok is True
    assert result.validation_message == "ok"
    assert fake.allclose_calls[0]["rtol"] == 1e-4
    assert fake.allclose_calls[0]["atol"] == 1e-6
    assert jnp.allclose(fake.allclose_calls[0]["value"], jnp.asarray([[1.0, 2.0]]))


def test_save_onnx_validate_requires_validation_inputs(tmp_path: Any) -> None:
    def model(x: Any, *, key: Any = None) -> Any:
        del key
        return x

    with pytest.raises(ValueError, match="validation_inputs"):
        phx.export.save_onnx(
            model,
            tmp_path / "u.onnx",
            inputs=[("B", 2)],
            validate=True,
        )


def test_solver_save_onnx_exports_named_ansatz_function(
    monkeypatch: Any, tmp_path: Any
) -> None:
    fake = _install_fake_jax2onnx(monkeypatch)
    geom = phx.domain.Interval1d(0.0, 1.0)

    @geom.Function("x")
    def u(x: Any) -> Any:
        return x + 1.0

    solver = phx.solver.FunctionalSolver(functions={"u": u}, terms=())
    result = solver.save_onnx(
        "u",
        tmp_path / "solver_u.onnx",
        inputs=[("B", 1)],
        vectorize=True,
    )

    assert result.path == tmp_path / "solver_u.onnx"
    assert jnp.allclose(fake.to_onnx_calls[0]["value"], jnp.asarray([[2.0], [3.0]]))


def test_save_onnx_live_jax2onnx_smoke(tmp_path: Path) -> None:
    pytest.importorskip("jax2onnx")
    weight = jnp.asarray([[1.5, -0.5], [0.25, 2.0], [-1.0, 0.75]], dtype=jnp.float64)
    bias = jnp.asarray([0.5, -1.0], dtype=jnp.float64)

    def model(x: jax.Array, *, key: Any = None) -> jax.Array:
        del key
        return x @ weight + bias

    output_path = tmp_path / "affine_live.onnx"
    sample = jnp.asarray([[1.0, 2.0, -1.0], [0.5, -0.5, 3.0]], dtype=jnp.float64)
    result = phx.export.save_onnx(
        model,
        output_path,
        inputs=[jax.ShapeDtypeStruct((2, 3), jnp.float64)],
        input_names=["x"],
        output_names=["y"],
        model_name="affine_live",
        validate=True,
        validation_inputs=[sample],
    )

    assert result.path == output_path
    assert result.validation_ok is True
    assert output_path.is_file()
    payload = output_path.read_bytes()
    assert len(payload) > 0
    assert result.publication is not None
    assert result.publication.size_bytes == len(payload)
    if importlib.util.find_spec("onnxruntime") is not None:
        adapter = phx.export.load_onnx(
            output_path,
            trusted_model_sha256=result.publication.content_sha256,
        )
        np.testing.assert_allclose(adapter(sample), model(sample), rtol=1e-6, atol=1e-6)
