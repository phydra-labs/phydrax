#
# Copyright © 2026 PHYDRA, Inc. All rights reserved.
#

"""Unit tests for 3-tier external GPU/host transport negotiation and admission."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

import phydrax as phx
from phydrax.interchange import (
    ExternalTensorSpec,
    ExternalTransportNegotiationPolicy,
    ExternalTransportSelection,
    negotiate_external_transport,
)


def _dummy_binding() -> Any:
    semantic = phx.SemanticProvenance({"kind": "transport-test"})
    return phx.ArtifactBindingIdentity(
        semantic,
        phx.NumericRevision(semantic, {"scale": 1.0}),
        phx.ExecutableSignature(shapes={"x": (4,)}, dtypes={"x": np.float64}),
    )


def test_negotiate_external_transport_tier1_same_host_gpu_and_cpu() -> None:
    # Same host + same CUDA UUID (cross-process) -> Tier 1 cuda-ipc.
    sel_ipc = negotiate_external_transport(
        local_device_uuid="GPU-1111-aaaa",
        remote_device_uuid="GPU-1111-aaaa",
        same_host=True,
        ucx_available=True,
        managed_spillover_allowed=False,
        cuda_ipc_available=True,
    )
    assert isinstance(sel_ipc, ExternalTransportSelection)
    assert sel_ipc.transport == "cuda-ipc"
    assert sel_ipc.tier == 1
    assert sel_ipc.zero_copy is True
    assert sel_ipc.same_host is True
    assert sel_ipc.managed_spillover_allowed is False
    assert sel_ipc.max_chunk_bytes is None

    # Same host + same CUDA UUID + same process -> Tier 1 dlpack.
    sel_proc = negotiate_external_transport(
        "GPU-1111-aaaa",
        "GPU-1111-aaaa",
        True,
        False,
        False,
        same_process=True,
    )
    assert sel_proc.transport == "dlpack"
    assert sel_proc.tier == 1
    assert sel_proc.zero_copy is True

    # Neither a policy opt-in nor a matching UUID is proof of an IPC provider.
    with pytest.raises(ValueError, match="No admitted external transport"):
        negotiate_external_transport("GPU-1111-aaaa", "GPU-1111-aaaa")
    with pytest.raises(ValueError, match="No admitted external transport"):
        negotiate_external_transport(
            "GPU-1111-aaaa",
            "GPU-1111-aaaa",
            cuda_ipc_available=True,
            policy=ExternalTransportNegotiationPolicy(allow_cuda_ipc=False),
        )
    with pytest.raises(ValueError, match="No admitted external transport"):
        negotiate_external_transport()

    assert negotiate_external_transport(same_process=True).transport == "dlpack"
    sel_cpu_copy = negotiate_external_transport(same_process=True, dlpack_supported=False)
    assert sel_cpu_copy.transport == "copy"
    assert sel_cpu_copy.zero_copy is False
    with pytest.raises(ValueError, match="same process.*same host"):
        negotiate_external_transport(same_host=False, same_process=True)


def test_negotiate_external_transport_tier2_ucx_and_tier3_chunked_stream() -> None:
    # Remote host + UCX available -> Tier 2 ucx.
    sel_ucx = negotiate_external_transport(
        "GPU-1111-aaaa",
        "GPU-2222-bbbb",
        same_host=False,
        ucx_available=True,
        managed_spillover_allowed=False,
    )
    assert sel_ucx.transport == "ucx"
    assert sel_ucx.tier == 2
    assert sel_ucx.zero_copy is False
    assert sel_ucx.same_host is False

    # Same host + distinct GPU UUIDs + UCX available -> Tier 2 ucx.
    sel_p2p = negotiate_external_transport(
        "GPU-1111-aaaa",
        "GPU-2222-bbbb",
        same_host=True,
        ucx_available=True,
        ucx_zero_copy=True,
    )
    assert sel_p2p.transport == "ucx"
    assert sel_p2p.tier == 2
    assert sel_p2p.zero_copy is True

    # Remote host + UCX unavailable -> Tier 3 chunked-stream with explicit spillover evidence.
    policy = ExternalTransportNegotiationPolicy(
        managed_spillover_allowed=True,
        max_chunk_bytes=8 * 1024 * 1024,
    )
    sel_stream = negotiate_external_transport(
        "GPU-1111-aaaa",
        "GPU-2222-bbbb",
        same_host=False,
        ucx_available=False,
        policy=policy,
        chunked_stream_available=True,
    )
    assert sel_stream.transport == "chunked-stream"
    assert sel_stream.tier == 3
    assert sel_stream.zero_copy is False
    assert sel_stream.managed_spillover_allowed is True
    assert sel_stream.max_chunk_bytes == 8 * 1024 * 1024

    # Explicit per-call override of managed_spillover_allowed is preserved in selection evidence.
    sel_no_spill = negotiate_external_transport(
        "GPU-1111-aaaa",
        "GPU-2222-bbbb",
        False,
        False,
        False,
        policy=policy,
        chunked_stream_available=True,
    )
    assert sel_no_spill.transport == "chunked-stream"
    assert sel_no_spill.managed_spillover_allowed is False
    assert sel_no_spill.selection_id != sel_stream.selection_id

    # Fail-closed when UCX unavailable and chunked-stream disallowed.
    strict_policy = ExternalTransportNegotiationPolicy(allow_chunked_stream=False)
    with pytest.raises(ValueError, match="No admitted external transport"):
        negotiate_external_transport(
            "GPU-1111-aaaa",
            "GPU-2222-bbbb",
            same_host=False,
            ucx_available=False,
            chunked_stream_available=True,
            policy=strict_policy,
        )


@pytest.mark.parametrize(
    "remote_transport",
    [
        pytest.param("cuda-ipc", id="cuda-ipc"),
        pytest.param("ucx", id="ucx"),
        pytest.param("chunked-stream", id="chunked-stream"),
    ],
)
def test_host_inference_adapter_refuses_device_and_remote_transports(
    remote_transport: Any,
) -> None:
    with pytest.raises(ValueError, match="host-local 'copy' and 'dlpack'"):
        phx.export.HostInferenceAdapter(
            lambda values: [values[0]],
            (ExternalTensorSpec("x", (4,), np.float64),),
            (ExternalTensorSpec("y", (4,), np.float64),),
            _dummy_binding(),
            transport=remote_transport,
        )
