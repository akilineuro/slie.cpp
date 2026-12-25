# Local runtime monitor

Add `--dashboard` to the [HTTP server](SERVING.md) and open [the console](http://127.0.0.1:8097/dashboard) on the same machine. For example, the following command uses the local Metal build from the dashboard test.

```sh
PYTHONPATH=python SLIE_THREADS=4 SLIE_LIBRARY="$PWD/build-pool/libslie_engine.dylib" \
  .venv/bin/python -m slie_cpp.server models/qwen.gguf \
  --backend metal --kv-format bf16 --slots 8192 --port 8097 \
  --name Qwen2.5-Coder-0.5B --dashboard
```

Omit the flag to remove both dashboard routes. The existing `/metrics` endpoint is independent. Pause freezes this browser's view. Export JSON downloads the displayed sample, including history. Neither action changes serving or learning.

## What the numbers mean

* **Overview** shows dispatcher events delivered to response queues. Output rate counts generated token events per elapsed second, including stop events. First token and completion p95 use the most recent 256 observations each, measured from dispatch submission. They include queue time and exclude network delivery. Use a client benchmark for end-to-end latency. A dash means unavailable. Cache reuse counts positions. Reserved capacity includes promised space for generation.
* **Learning** shows current mode, elapsed fit time while training, record counts, the latest 32 successful fits and their latest matching evaluation results. Initial and final negative log likelihood (NLL) are reported after a fit, without intermediate optimizer steps. Compare a fit with its own starting loss on the same labels. Independent evaluation tracks repairs, net wins, losses, retention drift and resource measurements. A passed evaluation still requires the configured release checks.
* **Versions** shows the serving and fallback versions, trial, per-worker canary progress and most recent rollback. Hover over a shortened adapter ID to see its digest. Already running requests stay pinned to their selected version.
* **Event log** combines up to 128 controller audit events with 128 recent HTTP counter changes. Filter by source. HTTP events aggregate counts per sample. The log omits raw request text, answers, error messages, training records, scope names and file paths.

## Verified retry counters

A trusted Python host can attach a [RetryMonitor](../python/slie_cpp/retry_monitor.py) to the Overview tab. The normal HTTP routes do not initiate retries. Use a dedicated engine for the retry iterator, which owns that engine until exhausted or closed. Keep the serving engine separate.

```python
from slie_cpp.retry_monitor import RetryMonitor
from slie_cpp.server import create_app
from slie_cpp.retries import first_lines

meter = RetryMonitor()
app = create_app(serving_engine, dashboard=True, retry_monitor=meter)

# Run in the dedicated engine's worker thread. Supply trusted callbacks.
def process(prompts, verify, alternative, deliver):
    for result in first_lines(retry_engine, prompts, width=8,
                              verify=verify, alternative=alternative):
        meter.record(result)
        deliver(result.index, result.line)
```

Record each completed result once. The optional `verified_retries` data includes completed answers, answers retried, extra attempts, verified replacements, extra generated tokens and ready-time p95 over the most recent 256 completions. A multi-attempt plan can contribute several extra attempts but at most one repair. The monitor retains only counters and bounded timing samples. It does not retain text, token IDs or version IDs. An unchanged response may be correct, unsupported or wrong. The monitor trusts the host verifier and cannot independently certify correctness. See the measured repeat.

## Connecting a trainer

The CLI keeps learning off. In a trusted Python host, pass the same [Deployment](DEPLOYMENT.md) used for training to the server.

```python
from slie_cpp.server import create_app
from aiohttp import web

app = create_app(deployment, name="qwen", dashboard=True)
web.run_app(app, host="127.0.0.1", port=8097, handler_cancellation=True, access_log=None)
```

The controller keeps bounded fit summaries in memory even before a viewer connects. Separate processes can supply selected measurements through the Research tab. Restarting the host clears the history. A single sampler reads cached worker counters and a controller snapshot once a second. All viewers share the resulting `GET /dashboard/data` response and up to five minutes of chart history. Observing a snapshot does not trigger record expiry, a model tick or evaluation.

Use only on a trusted local machine. Authentication is off by default. With [access controls](ACCESS.md), both dashboard routes require an operator bearer header, including browser data fetches. Keep the model alias public and avoid forwarding these routes. Other local users can see activity, version digests, timing and quality metrics. Exported files retain those details.
