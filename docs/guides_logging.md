# Structured logging and observability

PhydraX uses Python's standard-library `logging` module to transport bounded,
structured host-side events. Logging is silent by default because PhydraX is a
library: importing the package adds no sink, removes no application handler, and
collects no runtime information.

Logging is not the authoritative store for scientific state:

- `phydrax.logging` (backed by Python's `logging` module) records execution events.
- TensorBoard records scalar histories.
- `Diagnostic` values and result statuses record numerical validity.
- lifecycle archives and provenance records preserve reproducibility evidence.
- service `AuditRecord` values preserve the hash-chained security history.
- `HostTelemetrySnapshot` preserves explicitly collected runtime facts.

Events correlate these substrates by their existing IDs rather than duplicating their
payloads.

## Enable event emission

```python
from pathlib import Path

import phydrax as phx

phx.config.configure(phx.config.LoggingConfig(enabled=True))
handler_id = phx.logging.add_json_sink(Path("run.events.jsonl"))
try:
    with phx.logging.context(run_id="run-42", execution_plan_id="plan-7"):
        phx.logging.emit(
            "INFO",
            "application.run.started",
            "Application run started",
            worker_count=4,
        )
        # Invoke PhydraX operations here.
finally:
    phx.logging.remove_sink(handler_id)
    phx.config.configure(phx.config.LoggingConfig(enabled=False))
```

`add_text_sink()` provides a one-line human view. `add_json_sink()` emits canonical
JSON Lines suitable for local indexing. Both use the dedicated non-propagating
`logging.getLogger("phydrax")` logger and return an integer ID. Removing a sink
never removes an application-owned handler, even on the same logger.

Applications that attach their own standard-library `logging.Handler` to
`logging.getLogger("phydrax")` only need to call
`phx.config.configure(phx.config.LoggingConfig(enabled=True))`.
This setting gates PhydraX events, not ordinary messages an application logs
directly through the standard library.

### Local files

A file sink appends to its active file and creates missing parent directories
when it first writes. Newly created files use private permissions; permissions
on an existing file are not changed. Use one sink per local file and do not
replace or externally rotate its active file while the sink is registered.

- `rotation` accepts a positive byte count, a size such as `"10 MiB"`, an
  interval such as `"1 day"`, or a UTC time of day such as `"00:00"`. Rotation
  happens before writing a record that would cross the byte limit or after the
  time deadline. A single record larger than the byte limit is kept intact.
- A rotated file gets a unique sibling name. `retention` accepts an archive
  count or a maximum age such as `"7 days"` and applies at rotation. `None`
  keeps all; `0` discards rotated contents. Files from earlier registrations
  are not pruned. If an archive cannot be pruned, further rotation pauses
  until cleanup succeeds so files do not accumulate.
- `compression` accepts `"gz"`, `"bz2"`, `"xz"`, or `"zip"`. With rotation,
  it applies to rotated files and leaves the active file in place when the sink
  is removed. Without rotation, it archives the active file on removal.

## Correlation context

`phydrax.logging.context()` uses context-local state. Nested scopes restore their
parent values, and asynchronous tasks retain independent contexts.

Prefer existing content-addressed identities:

```python
with phx.logging.context(
    run_id=run.run_id,
    analysis_plan_id=analysis.analysis_plan_id,
    execution_plan_id=execution.execution_plan_id,
    environment_snapshot_id=snapshot.snapshot_id,
):
    ...
```

Context does not automatically cross a newly submitted thread or a spawned process.
PhydraX asynchronous publishers explicitly copy it into their worker. Applications
must bind it independently in each process.

## Event contract

Event names use lowercase dotted names: `<subsystem>.<object>.<action>`. State
transitions use consistent actions such as `started`, `completed`, `failed`,
`canceled`, `selected`, and `committed`.

Field names use lowercase underscores. Unit-bearing values name the unit explicitly,
for example `elapsed_seconds`, `byte_count`, and `iteration_count`.

Levels have fixed meanings:

- `TRACE`: explicitly enabled high-frequency details.
- `DEBUG`: probes, preparation, cache decisions, and bounded I/O summaries.
- `INFO`: run lifecycle, sampled training progress, selected backends, and commits.
- `WARNING`: explicit fallback, degraded results, cancellation, or resource pressure.
- `ERROR`: a terminal operation failure handled at its owning boundary.
- `CRITICAL`: an integrity, audit-chain, privacy, or security invariant failure.

PhydraX does not emit a `SUCCESS` level in its canonical event contract.

## Training

Functional solvers emit `training.step.completed` when `log_every` is positive and
logging is enabled. `log_every` defaults to zero. `log_terms=True` adds per-term and
model-loss metrics to the same bounded event.

```python
phx.config.configure(phx.config.LoggingConfig(enabled=True))
handler_id = phx.logging.add_text_sink("training.log")
try:
    trained = solver.solve(num_iter=100, log_every=10)
finally:
    phx.logging.remove_sink(handler_id)
```

File ownership is process-level; functional solvers no longer accept `log_path`.
TensorBoard remains independent:

```python
trained = solver.solve(
    num_iter=100,
    log_every=10,
    tensorboard_log_dir="runs/example",
    tensorboard_every=5,
)
```

When structured event logging and TensorBoard are due on the same step, PhydraX materializes the shared
scalar report once and sends it to both sinks. No event is emitted from JIT, `vmap`,
`pmap`, or a signal handler.

Shared training frontends map `TrainingIterationKind` records to the same
default-silent logging events before optional `IterationSession` delivery.
Logging remains observational: only a separately configured
`IterationHostControl` can stop a training loop.

### Weights & Biases

Weights & Biases is an optional outbound observation target. Install `wandb`
separately in your application environment (PhydraX does not bundle a `wandb`
extra); the base package never imports the provider, initializes a run,
authenticates, or configures a network connection.

Existing TensorBoard output can be synchronized without changing a solver:

```python
from pathlib import Path

import wandb

root = Path("runs")
with wandb.init(
    project="phydrax-experiments",
    mode="offline",
    save_code=False,
    sync_tensorboard=True,
    settings=wandb.Settings(
        console="off",
        disable_git=True,
        x_disable_stats=True,
    ),
) as run:
    trained = solver.solve(
        num_iter=100,
        tensorboard_log_dir=root / run.id,
        tensorboard_every=10,
    )
```

`sync_tensorboard=True` installs W&B's process-global TensorBoard patch; PhydraX
never applies it automatically. For multiple log roots, configure W&B's explicit
`tensorboard.patch(root_logdir=...)` before initialization instead. W&B currently
documents `x_disable_stats`, but `x_*` settings are provider-preview APIs.

Typed lifecycle delivery uses an application-owned run:

```python
with wandb.init(
    project="phydrax-experiments",
    mode="offline",
    save_code=False,
) as run:
    sink = phx.service.WandbTrainingSink(run, update_every=10)
    session = phx.execution.IterationSession(
        f"tracking:{run.id}",
        sinks=(sink,),
    )
    trained = solver.solve(
        num_iter=100,
        session=session,
        session_every=10,
    )
```

`session_every` controls functional scalar materialization; align it with
`update_every` to avoid computing reports the sink will discard. W&B's internal
history step remains provider-owned. Charts use the custom
`phydrax/update_step` axis, so validation, checkpoint, and terminal records may
share one accepted scientific update.

The sink sends bounded typed scalars, lifecycle coordinates, and stable
non-sensitive IDs. It does not send the session ID, arrays, parameters, model
inputs, environment variables, console output, code, checkpoints, or artifacts.
Nonfinite metrics become missing values. A provider failure disables the sink
and emits one bounded local warning; it does not change scientific success.
History delivery is at-least-once around a crash and is not lifecycle evidence.

For multihost coordinator delivery, every process must construct the same
coordinator-scoped `IterationSession`; only the coordinator attaches
`WandbTrainingSink`. W&B run resume is application-owned and independent of the
persisted PhydraX session cursor.

## Runtime environment snapshots

Collection is explicit:

```python
policy = phx.service.HostTelemetryPolicy(
    include_host_identity=False,
    include_jax_runtime=True,
    include_jax_devices=True,
)
snapshot = phx.service.HostTelemetryCollector(policy=policy).collect()
record = snapshot.to_record(phx.service.PrivacyClassification.INTERNAL)

with phx.logging.context(environment_snapshot_id=snapshot.snapshot_id):
    ...
```

Device discovery occurs only when `include_jax_devices=True`. Host names are
sensitive and omitted unless explicitly requested. PhydraX never captures all of
`os.environ`; installed-package state remains build provenance rather than repeated
log data.

## Privacy and failure semantics

Canonical events admit JSON scalars and bounded mappings/sequences. Unsupported
objects, arrays, and oversized values are omitted without calling `repr()` and are
listed in `omitted_fields`. Non-finite floating-point values become `null` and are
listed in `nonfinite_fields`.

Never pass model inputs, arrays, mesh contents, credentials, tokens, raw environment,
command arguments, stdout, stderr, or unrestricted exception text. Provider events
contain IDs, return codes, durations, and byte counts. PhydraX-owned sinks never
format local variables or raw tracebacks into log records.

Python warnings remain warnings. PhydraX does not replace `warnings.showwarning` or
intercept the standard root logger. Fallback events provide structured correlation
without changing warning-filter semantics.

Sink failures do not define scientific success. Audit records, diagnostics,
checkpoints, lifecycle records, and provider results remain authoritative.

## Processes and multihost execution

Use one JSONL file per independently launched process or JAX process index. A human
console sink should normally be configured only on the primary process. Passing
`enqueue=True` serializes records through a standard-library queue listener
within one process; it is not a multihost collector and must not be used to make
independent ranks write one file.

Call `remove_sink()` before process shutdown. It waits for accepted queued
records to finish writing before closing the file. Stream and callable writers
must not emit PhydraX events or remove sinks from inside a write callback.
PhydraX never configures a network sink; any remote sink is application-owned and
outside the qualified local evidence boundary.

## Support bundles

Raw logs are not included automatically. Support bundles retain their explicit field
allowlist, privacy ceiling, and structural redaction. Export only selected structured
fields or reference lifecycle, diagnostic, audit, and environment snapshot IDs.
