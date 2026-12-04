# Finance compiled deployment and latency-budgeted pipelines

`phydrax.finance.deployment` is a thin, zero-second-runtime facade over `phydrax.export` and `phydrax._execution_pipeline`. It compiles audited finance kernels into static-ABI artifacts (`"stablehlo"`, `"iree"`, or `"tensorrt"`) with mandatory numerical parity certificates and composes multi-stage finance DAGs onto pre-allocated execution plans (`"eager-jax"`, `"cuda-stream"`, `"cuda-graph"`).

> [!IMPORTANT]
> Compiled deployment artifacts and pipelines are strictly numerical evaluation surfaces. Every specification and support tuple enforces `live_trading=False` and `trade_emission=False` and carries no exchange, OMS, or broker-connectivity claim.

## Static-ABI export with parity certification

```python
from typing import final

import jax
import jax.numpy as jnp

from phydrax import StrictModule
from phydrax.finance.core import FinanceEvidenceBinding, PricingLaw
from phydrax.finance.deployment import (
    FinanceDeploymentSpec,
    export_finance_callable,
    load_finance_artifact,
)

@final
class SVITotalVariance(StrictModule):
    def __call__(self, k: jax.Array, params: jax.Array) -> jax.Array:
        a, b, rho, m, sigma = params[0], params[1], params[2], params[3], params[4]
        diff = k - m
        return a + b * (rho * diff + jnp.sqrt(diff * diff + sigma * sigma))

svi_total_variance = SVITotalVariance()

law = PricingLaw(
    "synthetic-usd-q",
    "synthetic-cc0",
    "svi-k",
    "spot-filtration",
    "risk-neutral",
    "usd-money-market",
    "synthetic-ois",
)
evidence = FinanceEvidenceBinding(
    ("synthetic-data",), ("synthetic-svi",), ("iree-static-abi",), ("candidate-only",)
)
spec = FinanceDeploymentSpec(
    deployment_id="synthetic-svi-kernel",
    target="iree",
    law=law,
    evidence=evidence,
    input_names=("log_moneyness", "svi_params"),
    output_names=("total_variance",),
    atol=1.0e-10,
    rtol=1.0e-10,
)
artifact = export_finance_callable(
    svi_total_variance,
    (
        jnp.linspace(-0.3, 0.3, 16, dtype=jnp.float64),
        jnp.asarray([0.04, 0.2, -0.4, 0.0, 0.15], dtype=jnp.float64),
    ),
    spec,
    path="svi_kernel.vmfb",
)
assert bool(artifact.parity.passed)
loaded = load_finance_artifact(artifact)
```

- `"stablehlo"` serializes canonical StableHLO MLIR with SHA-256 manifest verification.
- `"iree"` compiles a portable `.vmfb` runtime artifact and validates reload replay parity against native JAX.
- `"tensorrt"` requires the optional TensorRT provider and fails closed with `BackendUnavailableError` when absent.

## Multi-stage latency-budgeted pipelines

`prepare_finance_pipeline` and `execute_finance_pipeline` lower ordered `PipelineStageSpec` stages onto `CompiledPipelinePlan`, reporting per-stage execution status, `estimated_latency_ns`, and `"ok" | "overrun"` latency-budget telemetry without hiding host synchronization inside compiled loops.
