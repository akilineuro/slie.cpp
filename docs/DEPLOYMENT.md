# Local version routing and learning controls

The opt-in [learning runtime](LEARNING_RUNTIME.md) connects authorized local completion responses to a trusted background worker. Chat and authenticated multi-tenant traffic remain excluded.

Per-format Metal replay is available for explicitly configured final-down fits. Learning remains off by default.

Both CPU and Metal can serve a frozen Qwen2 checkpoint and immutable output-head adapters in the same batch. The [Python controller](../python/slie_cpp/deployment.py) governs one engine or a local replica group in one data scope. The command-line server defaults to off and accepts [operator proof intake](LEARNING_MODES.md#local-proof-intake). HTTP clients cannot choose a version, mode, scope, training input, evaluator or approval. Keep this controller on a trusted machine. The separate [authenticated serving path](ACCESS.md) only accepts frozen base engines.

Last-block corrections use a separate CPU trainer and explicit replay. Both CPU and Metal engines can run them during serving.

## Embed the controller

The optional project constant store attaches one reviewed integer fact at admission through an explicit Python call.

For a restricted operator-only alternative to supplying Repair tokens, see synthetic bitwise repairs.

Run with the project's `python` directory on PYTHONPATH. This example starts a loopback server without collection or a trainer. Keep the engine open until the HTTP server and any operator threads have closed.

```python
from aiohttp import web
from slie_cpp import Engine
from slie_cpp.deployment import Deployment
from slie_cpp.server import create_app

with Engine("models/qwen.gguf", concurrency=32, kv_bytes=1 << 30) as engine:
    deployment = Deployment(engine, "local", mode="off")
    web.run_app(create_app(deployment), host="127.0.0.1", port=8080,
                handler_cancellation=True, access_log=None)
```

Use a separate engine and controller for each private scope. All clients on the same endpoint are in one scope. A host serving a genuinely shared population must construct the controller with `shared=True` and obtain explicit shared consent. Do not expose the Python objects, native control functions or local filesystem to request authors.

The application supplies a trusted verifier, identity and consent policy, independent evaluator, latency and memory measurements and incident monitor. SLIE checks those inputs at its control boundary. The flags on a Repair or Evidence object are assertions from trusted code. They do not prove that a test was protected or that a user consented. No authorization, redaction, general code sandbox, durable policy store or autonomous verifier is provided here. The assisted operator trial supplies measured evidence for a bounded synthetic task. Its separate shadow engine has no external traffic. Rejected candidates remain out of live serving.

## Control flow

- `configure(mode, paused=False)` is an in-process operator call. A change invalidates pending candidates and stops any canary. It preserves the current serving version. Switching from automatic starts to a mode without them clears pending automatic starts. Previously observed records are never silently queued on increasing automation.
- `collect(repair)` accepts only verified, reproduced, redacted and authorized records in the deployment scope with future expiry. Duplicate token sequences are rejected. The default limit is 128 records. Expiry is checked on controller operations including polling, submission, processing and metrics. There is no idle deletion daemon. `forget(key)` removes a record and invalidates pending work. Previously issued files and prior training effects require separate handling.
- In manual mode, call `fit(executable, model, new_path, keys, requested=True)` from a trusted operator thread. For a continuation supply the active adapter file as `parent`. The native trainer uses a separate process with one CPU thread by default. By default it starts only on an idle scheduler. It has a 300-second default deadline and writes to a temporary directory. New traffic may arrive during training. The controller checks permissions at most 100 ms apart while waiting on the child, stops it on invalidation and rechecks eligibility before linking a new file. Stopping discards in-flight progress. The original checkpoint stays read-only.
- In assisted and automatic modes construct `LearningWorker(deployment, executable, model, directory, evaluate)` on the trusted host. The host calls `on_verified(repair)` from a worker thread to ingest and trigger an eligible batch. Call `poll()` to retry work deferred for insufficient records, pauses or busy serving. There is no hidden background daemon. The independent evaluator callback takes a Candidate and returns Evidence. The worker returns a candidate and measurements in assisted mode for review. In automatic mode it requests staging if the measurements pass. A failed evaluation never stages that candidate.
- `stage(candidate, evidence, approved=True)` requires operator approval in manual and assisted modes. Evidence must match the exact candidate, parent and scope. The checks require a positive net held-out win count, at least 0.01 nats mean target gain, zero prior-skill losses, at most 0.02 nats mean retention loss increase, valid resource measurements and successful independent confirmation and shadow evaluation. Missing, stale and nonfinite measurements fail. Approval cannot override the checks. Default measured ceilings are 2,000 ms first-token p95 and 4 GiB peak memory. These are operator-supplied evaluation limits, separate from the engine's KV allocation ceiling.
- `audit()` returns up to 1,024 recent in-memory control events with timestamps, revision, mode, action and version identity. No prompt or token IDs enter this log. Approved configuration, consent records, routing state and audit history are not restored on restart. A new deployment defaults to the frozen base and learning off.

## Serving a change

The native loader checks the GGUF digest, adapter identity and parent outside the scheduler mutex. One additional version can stage at a time. CPU versions attach distinct output heads to the same KV pool. Staging an output head does not reprocess the public prefix or reduce available slots. The allocator counts public pages once across base, staged and draining versions. Adapter weights and temporary buffers are additional. Each request pins its version at native submission, including while waiting in the queue. There is no multi-request chat session pinning.

Metal staging uploads immutable output factors without duplicating the public prefix. These adapters change only vocabulary scores. They leave the hidden states and attention keys and values unchanged. Versions in the same engine therefore use the same operator-authorized prefix. Every request still has private suffix pages. This optimization requires an unchanged backbone, cache format and trust scope. Future changes to layers that produce KV need a new cache namespace. Metal factors and temporary buffers count separately from the KV payload limit.

By default the first request and every tenth request thereafter use the canary. The others stay on the approved version. After ten completed native canary generations without a breach, new traffic switches to the candidate. Cancellations do not count toward the minimum. The controller checks first-token latency including queueing at each tick. A single observed first-token latency above the configured ceiling triggers rollback, a stricter rule than the offline p95 check. A native batch failure rolls back affected tracked versions. A trusted monitor can also call `incident(digest)` to report a quality, memory or latency breach. The controller does not infer answer quality from completion alone. There is no built-in runtime RSS watchdog.

On rollback, new requests return to the preceding version while already submitted requests retain their weights and pages. An inference error itself may fail the affected batch. On `select_base()`, new work goes directly to the original checkpoint. The engine defaults to two adapter versions plus base, including versions that are draining. The trusted host can enable a third slot before staging. The controller keeps its existing rollback policy. Starting another stage retires the older fallback to make room. If this happens the base is the fallback until the next successful promotion. Retirement frees the adapter after the last queued or active request releases its pin. No checkpoint is rewritten.
