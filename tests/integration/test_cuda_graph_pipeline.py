#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Live CUDA 13 integration tests for the native graph_pipeline component."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from phydrax._cuda_native import (
    cuda_native_resources,
    CudaNativeUnavailableError,
    load_cuda_component,
    release_cuda_component,
)
from phydrax.execution import (
    BufferAddressContract,
    CompiledPipelinePlan,
    execute_compiled_pipeline,
    PipelineStageSpec,
    prepare_compiled_pipeline,
)


def _require_graph_pipeline() -> None:
    try:
        load_cuda_component("graph_pipeline")
    except CudaNativeUnavailableError as error:
        pytest.skip(str(error))


@pytest.mark.cuda_native
def test_cuda_stream_vs_graph_parity_and_child_capture() -> None:
    _require_graph_pipeline()
    fixed_dev = BufferAddressContract(
        provides_fixed_address=True,
        requires_fixed_address=True,
        alignment_bytes=128,
        memory_space="device",
    )
    stages = (
        PipelineStageSpec(
            "stage_a",
            stage_kind="cuda-kernel",
            input_contract=fixed_dev,
            output_contract=fixed_dev,
            static_descriptor_bytes=128,
            dynamic_descriptor_bytes=64,
            device_tensor_bytes=1024,
        ),
        PipelineStageSpec(
            "child_engine",
            stage_kind="captured-child-graph",
            input_contract=fixed_dev,
            output_contract=fixed_dev,
            device_tensor_bytes=1024,
        ),
    )
    payload = jnp.linspace(0.0, 1.0, 128, dtype=jnp.float64)
    dyn_desc = jnp.arange(16, dtype=jnp.int32)

    stream_plan = CompiledPipelinePlan.sequential(
        "parity-stream", stages, execution_mode="cuda-stream"
    )
    graph_plan = CompiledPipelinePlan.sequential(
        "parity-graph",
        stages,
        execution_mode="cuda-graph",
        green_context_sm_count=2,
        enable_gdrcopy_status=True,
    )
    try:
        prepared_stream = prepare_compiled_pipeline(
            stream_plan,
            warmup_inputs={"stage_a": payload},
            warmup_params={"stage_a": dyn_desc},
        )
        prepared_graph = prepare_compiled_pipeline(
            graph_plan,
            warmup_inputs={"stage_a": payload},
            warmup_params={"stage_a": dyn_desc},
        )

        out_stream, ev_stream = execute_compiled_pipeline(
            prepared_stream,
            {"stage_a": payload},
            dynamic_params={"stage_a": dyn_desc},
            step_index=0,
        )
        for step in range(100):
            step_desc = dyn_desc + jnp.asarray(step, dtype=jnp.int32)
            out_graph, ev_graph = execute_compiled_pipeline(
                prepared_graph,
                {"stage_a": payload},
                dynamic_params={"stage_a": step_desc},
                step_index=step,
            )
            np.testing.assert_array_equal(
                np.asarray(out_graph["child_engine"]),
                np.asarray(out_stream["child_engine"]),
            )
            assert ev_graph.graph_replay_count == step + 1
            assert ev_graph.captured_child_graph_count == 1
        assert ev_stream.execution_mode == "cuda-stream"
        assert ev_graph.execution_mode == "cuda-graph"
        assert isinstance(ev_graph.green_context_active, bool)
        assert isinstance(ev_graph.gdrcopy_status_active, bool)
    finally:
        release_cuda_component("graph_pipeline")
        resources = cuda_native_resources()
        live = sum(
            part.live
            for part in resources.partitions
            if part.component == "graph_pipeline"
        )
        assert live == 0
