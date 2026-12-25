# Access control for shared inference

Track A supports optional HTTP bearer authentication on the frozen Qwen server. A key identifies one user, its tenant and a role. A tenant is an organization or project sharing a concurrency allowance. Each generation has its own private history, even for two users in the same tenant.

## Start a local pilot

Use the [built runtime](../README.md#build-and-inspect) and the [server dependencies](SERVING.md). These commands create a new local directory under ignored run storage. Choose a fresh directory on each run. Provision credentials on a trusted machine. Give the server only the digest file and distribute individual key files privately.

```bash
mkdir -p runs
.venv/bin/python scripts/provision_access.py runs/pilot-keys east:alice east:bob west:alice --operator ops:monitor
export PYTHONPATH=python SLIE_LIBRARY="$PWD/build/libslie_engine.dylib"
.venv/bin/python -m slie_cpp.server models/qwen.gguf --auth-file runs/pilot-keys/access.json \
  --tenant-limit 8 --concurrency 24 --queue 48 --slots 4096 --dashboard
```

Add `--public-system-file PATH` for a reviewed shared chat system message. Requests must include the same message. For text completions use `--public-prefix` instead. Only complete public pages are automatically pinned. See [cache semantics](SHARED_CACHE.md).

Client example with the test SDK installed, from the project root on the trusted pilot machine.

```python
from openai import OpenAI
from pathlib import Path

client = OpenAI(base_url="http://127.0.0.1:8080/v1",
                api_key=Path("runs/pilot-keys/inference-east:alice.key").read_text().strip())
print(client.completions.create(model="qwen", prompt="def add(a, b):", max_tokens=12))
```

Omitting the auth file preserves the original local mode. Missing or malformed configured files stop startup. The listener stays on loopback. For remote access, terminate TLS at a trusted gateway and keep the backend private. A bearer credential grants access to its holder. Keep it out of URLs and logs. See [RFC 6750](https://www.rfc-editor.org/rfc/rfc6750.html#section-5.3).

## Boundaries

| Surface | Access with authentication enabled |
|---|---|
| Models, completions and chat completions | Inference keys only |
| Metrics, dashboard and dashboard data | Operator keys only. Browser use requires a trusted gateway supplying the operator header for both dashboard paths. |
| Training and version changes | Unavailable through this path |
| Missing, unknown or duplicate authorization headers | HTTP 401 before prompt parsing |
| Wrong role or unrecognized route | HTTP 403 for an authenticated caller |
| Tenant at optional generation cap | HTTP 429. Other tenants may use remaining worker capacity. |

The file contains a JSON array of records with `tenant`, `user`, `role` and `sha256` fields. The helper issues random 32-byte URL-safe tokens. The process builds a digest index at startup. The middleware looks up the credential once per request. There is no database call, network lookup or token-by-token check. The key file is an operational trust boundary. Protect its integrity. With the default static policy, an updated file takes effect on restart. For live rotation, opt in at startup.

The optional cap covers active and waiting HTTP generation handlers across replicas in one process, including streaming. It releases on completion, error or cancellation. It is separate from native queue and KV budgets. It is neither a distributed rate limiter nor a per-tenant memory reservation. An enterprise gateway can authenticate its users through its own identity system and forward a provisioned credential for the correct principal. Client identity headers have no effect. A shared gateway key would collapse users into one principal.

For embedded use pass `access=BearerAccess.load(path)` and optionally `tenant_limit=N` to `create_app(engine, ...)`. Use a dedicated frozen base Engine or a serving-only checkpoint pair. The authenticated server excludes learning controllers and prompt observers. New native submissions see the current public checkpoint. Previously admitted jobs finish on their pinned version. Use separate instances for private models, private system prompts or different trust domains.

## Live rotation

On a local CLI with SIGHUP support, add `--reload-auth` alongside `--auth-file`. The server still starts with a validated nonempty policy. There is no remote administration route.

1. Prepare a complete new JSON array in the same trusted directory. Preserve every unchanged credential record. Issue fresh keys for new identities. Reusing a digest gives its previous holder the new permissions.
2. Replace the file atomically, then send `kill -HUP "$SLIE_PID"` to the specific server process started with the flag. A file change alone has no effect. Avoid sending SIGHUP to a static server.
3. Check for `Access reload applied` in the host log. The old index remains active until the event loop installs the validated replacement. A missing, malformed, duplicate or empty configuration logs `Access reload rejected` and leaves existing grants active. If all access must stop, stop the service.

The [host loader](../python/slie_cpp/access.py) reads and validates the file off the event loop. Signals during a read trigger a fresh read. On replacement, a removed digest or a changed tenant, user or role cancels that key's in-flight handlers and aborts their connections. A queued job can disappear without an HTTP response. A streaming client can receive an interrupted response without a final marker. Already delivered bytes cannot be recalled. The dispatcher reclaims native work between ticks. The interruption count in the host log counts handlers, independent of when native cancellation finishes.

Unchanged grants keep running and retain their tenant limits. This applies within one serving event loop. Each process needs its own reload. There is no distributed revocation or automatic expiry.

For embedded use, pass `LiveBearerAccess.load(path)` to `create_app`. On the serving loop, a trusted host can apply a complete validated snapshot as follows.

```python
from slie_cpp.access import BearerAccess, LiveBearerAccess

async def rotate(access: LiveBearerAccess, path):
    import asyncio
    snapshot = await asyncio.to_thread(BearerAccess.load, path)
    return access.replace(snapshot)
```

Serialize replacement calls in the host. The [loopback rotation tests](TENANT_SOAK.md#live-credential-replacement) cover CPU and Metal, including requests waiting in the native queue.

## Cache and privacy

The shared service has no private history lookup API. Each call receives an independent job and native sequence. Only operator-approved prefixes can cross requests. Identical private tails do not extend cache hits. Public system text, short Metal prefixes and public cache snapshots must never contain private material. The middleware prevents HTTP response caching via `private, no-store`. It does not protect a compromised host, erase freed RAM, hide all timing signals or prevent the model from emitting information present in its training data.

## Local measurements

[Repeated pressure and disconnect checks](TENANT_SOAK.md) cover shared prefix reuse, private page boundaries, queue cleanup and admission counters. Operator metrics expose aggregate tenant refusals as `rejected_tenant` and include them in `rejected`.

The CPU (FP32 cache) and Metal (INT4 cache) checks each admitted 24 users across four tenants on one worker. All 48 mixed streaming and non-streaming answers per backend matched separate, uncached serial generations. All 24 reference completions were distinct. Six additional repeated-page probes per backend verified private suffixes stayed private. Only the 64 public positions remained reserved and resident. See the [test](../tests/http_tenants.py) and integration log.

The [benchmark](../benchmarks/http_access.py) measured about 1.58, 1.56 and 1.62 microseconds per lookup with 1, 1,000 and 100,000 configured keys. These are repeated lookups of one valid credential. In three alternating runs on Metal with 24 simultaneous requests and eight generated tokens per request, the pooled median across 12 bursts per setting was 959.39 ms off and 1,000.85 ms on with tenant limits. This 4.3% observed difference includes scheduling and machine variation. The same bearer headers were sent in both conditions. A key count is not a simultaneous user count. See run one, run two and run three.

Repeat the checks with the configured build and local environment.

```bash
ctest --test-dir build -R '^qwen_http_(access_cli|tenants|metal_tenants)$' --output-on-failure
PYTHONPATH=.:python .venv/bin/python -m unittest discover -s tests -p test_access.py
SLIE_THREADS=4 .venv/bin/python benchmarks/http_access.py models/qwen.gguf
```
