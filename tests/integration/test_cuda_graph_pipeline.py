#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Live CUDA integration tests for stream copies and captured graph replay."""

from __future__ import annotations

import jax
import numpy as np
import pytest

from phydrax._cuda_native import (
    cuda_native_resources,
    CudaNativeUnavailableError,
    load_cuda_component,
)
from phydrax._execution_device import device_platform
from phydrax.execution import (
    CompiledPipelinePlan,
    execute_compiled_pipeline,
    ExecutionAdmissionError,
    MemoryBudgetError,
    PipelineStageSpec,
    prepare_compiled_pipeline,
    ResourceRequest,
)


def _live_pipelines() -> int:
    return sum(
        part.live
        for part in cuda_native_resources().partitions
        if part.component == "graph_pipeline"
    )


@pytest.mark.cuda_native
def test_cuda_stream_vs_graph_parity_and_child_capture() -> None:
    try:
        load_cuda_component("graph_pipeline")
    except CudaNativeUnavailableError as error:
        pytest.skip(str(error))
    device = next(
        device for device in jax.local_devices() if device_platform(device) == "cuda"
    )
    expected = np.array([3 - 6j, 0, 1 + 4j, -9, 5j], dtype=np.complex64)
    payload = jax.device_put(expected, device)
    baseline = _live_pipelines()
    copy = PipelineStageSpec("copy", stage_kind="cuda-kernel", ffi_target="memcpy")
    sink = PipelineStageSpec("sink", stage_kind="cuda-kernel", ffi_target="memcpy")
    child = PipelineStageSpec(
        "sink", stage_kind="captured-child-graph", ffi_target="memcpy"
    )
    stream_plan = CompiledPipelinePlan.sequential(
        "stream-copies", (copy, sink), execution_mode="cuda-stream"
    )
    graph_plan = CompiledPipelinePlan.sequential(
        "captured-copies", (copy, child), execution_mode="cuda-graph"
    )
    too_small = CompiledPipelinePlan.sequential(
        "budget-copies",
        (copy, child),
        execution_mode="cuda-graph",
        resources=ResourceRequest(
            cpu_cores=1, memory_bytes=1024, maximum_device_bytes=383
        ),
    )
    with pytest.raises(MemoryBudgetError, match="maximum_device_bytes"):
        prepare_compiled_pipeline(too_small, warmup_inputs={"copy": payload})
    assert _live_pipelines() == baseline

    with prepare_compiled_pipeline(
        stream_plan, warmup_inputs={"copy": payload}
    ) as stream:
        with prepare_compiled_pipeline(
            graph_plan, warmup_inputs={"copy": payload}
        ) as graph:
            assert _live_pipelines() == baseline + 2
            assert (
                graph.buffer_plan.total_device_bytes == 384
            )  # Three aligned tensor slots.
            assert graph.warmed_up
            wrong_shape = jax.device_put(expected.reshape(1, -1), device)
            with pytest.raises(ValueError, match="prepared device, shape, and dtype"):
                execute_compiled_pipeline(graph, {"copy": wrong_shape})
            for step in range(1, 4):
                step_value = expected + np.complex64(step * (1 - 2j))
                # A distinct XLA input and output on every replay exercise the arena boundaries.
                step_payload = jax.device_put(step_value, device)
                out_stream, ev_stream = execute_compiled_pipeline(
                    stream, {"copy": step_payload}
                )
                out_graph, ev_graph = execute_compiled_pipeline(
                    graph, {"copy": step_payload}
                )
                assert tuple(out_stream) == tuple(out_graph) == ("sink",)
                np.testing.assert_array_equal(np.asarray(out_stream["sink"]), step_value)
                np.testing.assert_array_equal(np.asarray(out_graph["sink"]), step_value)
                assert ev_stream.graph_replay_count == 0
                assert ev_stream.captured_child_graph_count == 0
                assert ev_graph.graph_replay_count == step
                assert ev_graph.captured_child_graph_count == 1
                assert ev_graph.zero_copy_edge_count == 1
                assert ev_graph.dynamic_upload_bytes == 0
        with pytest.raises(ExecutionAdmissionError, match="closed"):
            execute_compiled_pipeline(graph, {"copy": payload})
        assert _live_pipelines() == baseline + 1
        out_stream, _ = execute_compiled_pipeline(stream, {"copy": payload})
        np.testing.assert_array_equal(np.asarray(out_stream["sink"]), expected)
    assert _live_pipelines() == baseline
