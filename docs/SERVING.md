# Local text serving

On unified-memory Metal devices, read-only GGUF mapping can reduce resident memory. It requires immutable checkpoint files and explicit opt-in.

For frozen authenticated serving, [live credential rotation](ACCESS.md#live-rotation) is available with `--auth-file PATH --reload-auth` on hosts supporting SIGHUP.

The opt-in [learning runtime](LEARNING_RUNTIME.md) connects authorized local completion responses to a trusted background worker. Chat and authenticated multi-tenant traffic remain excluded.

Run from the project root after the [native build with the Python binding](../REFERENCE.md#build-and-inspect). Use a text-enabled build, Python 3.10+ and the pinned Qwen2.5-Coder Instruct GGUF. By default the server uses the CPU scheduler, Q8 activations and a single immutable checkpoint. It binds to 127.0.0.1, accepts unauthenticated local requests unless [access controls](ACCESS.md) are enabled and disables access logging. Use it on a trusted local machine. Do not expose it to a network. Learning defaults to off. [Operator proof intake](LEARNING_MODES.md#local-proof-intake) is optional in local mode. The default configuration does not collect prompts for training.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r python/requirements-server.txt
PYTHONPATH=python .venv/bin/python -m slie_cpp.server models/qwen.gguf \
    --name qwen --port 8080 --concurrency 32 --queue 128 --kv-mib 1024 --slots 1000000
```

Add `--dashboard` to enable the [read-only monitor](DASHBOARD.md) at [http://127.0.0.1:8080/dashboard](http://127.0.0.1:8080/dashboard).

Press Ctrl-C to stop. Use another terminal to try streaming from the local model.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen","messages":[{"role":"user","content":"Write a Python add function."}],"max_tokens":48,"stream":true}'
```

The Python SDK is optional. The local placeholder key has no privileges. Always specify the loopback base URL.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local-only")
for chunk in client.completions.create(model="qwen", prompt="def add(a, b):\n    return",
                                       max_tokens=6, stream=True):
    print(chunk.choices[0].text, end="", flush=True)
```

## Apple Metal server

On a supported Apple GPU with a Metal-enabled build, use the same API and model.

```sh
PYTHONPATH=python .venv/bin/python -m slie_cpp.server models/qwen.gguf \
    --backend metal --kv-mib 96 --slots 4096 --concurrency 24 --queue 32
```

The equivalent Python option is `Engine("models/qwen.gguf", backend="metal", slots=4096, kv_bytes=96 << 20)`. This backend eagerly allocates a [shared KV pool](SHARED_CACHE.md). Select `--kv-format bf16` or Python `kv_format="bf16"` to halve the payload per slot. With the settings above, raising `--slots` to 8192 also uses the full 96 MiB with BF16 on the pinned model. C callers use `slie_open_metal` for FP32 or `slie_open_metal_kv` with an explicit format. Use `--kv-format int8`, experimental `--kv-format int4` or [experimental `--kv-format fp8_e4m3fn`](SHARED_CACHE.md) for lower payloads. The same strings work with Python and C. Metal rejects CPU Q8 activation math. The [trusted controller](DEPLOYMENT.md) can stage output adapters on Metal. Ordinary HTTP requests cannot select or install one. A missing backend fails at startup. CPU remains available with `--backend cpu`.

A tick selects up to 64 active Metal requests using [rotation for larger groups](SHARED_CACHE.md). By default each selected request gets up to 64 uncached prompt positions or one decode step. The scheduler combines compatible prompt suffixes and decode rows into groups of up to 256 uncached positions across at most 64 sessions. Groups use the same projection kernels as independent sessions. A prompt with 1–3 uncached tokens can share a dispatch with decoding clients. When that first group has at least four total positions, 4–19 token suffixes can join the same command if they fit the position limit. Packed projections still use their original accumulation order. Suffixes of 20–64 tokens use a separate group. Each position uses its own rotary index, causal limit and page table. Intermediate pages from up to four requests share a dispatch that skips the output head. A bounded worker pool handles unpaired requests. A tick can advance prompt processing without emitting any tokens. All commands for a model use one queue. Metal batch metrics count aggregate positions per scheduler tick. Resident counts track assigned pages inside the arena. Unassigned capacity still consumes GPU memory.

## Supported API subset

| Route | Behavior |
| --- | --- |
| GET /v1/models | Lists the loaded model alias |
| POST /v1/completions | A single nonempty text prompt |
| POST /v1/chat/completions | Qwen2.5 Instruct text messages with system, user and assistant roles |
| GET /metrics | Aggregate scheduler, KV and cancellation counters for this process |

Supply the configured model name. Parameters include `max_tokens` (default 16), `temperature` (default 0), `seed` (default 42), `n=1`, `stop` (one to four strings, up to 256 UTF-8 bytes each), `stream` and `stream_options.include_usage`. Chat also accepts `max_completion_tokens` in place of `max_tokens`. The server rejects unsupported options, tool calls, chat control markers and non-text input. Chat formatting follows the pinned model's no-tools template. Other templates require separate validation. A trusted embedded host can use [versioned adapter routing](DEPLOYMENT.md). The command-line service has no control endpoints, authentication, Responses API or full checkpoint hot reload.

Streaming uses server-sent events. A complete stream ends with `data: [DONE]`. Treat a missing terminator as incomplete. Token bytes are decoded incrementally. Stop strings can span multiple tokens and are omitted from output. Usage counts sampled tokens through the stopping token. Each request has a 64-event output buffer. A stalled consumer can lose its stream without holding up peers. Disconnects cancel queued or active work between native calls.
