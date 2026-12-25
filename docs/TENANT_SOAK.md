# Authenticated serving under repeated pressure

The local [workload](../experiments/tenant_soak.py) replayed synthetic prompts through original Qwen2.5-Coder-0.5B Q4_K_M. It used 24 identities across four tenants, a single frozen engine, eight concurrent HTTP slots, a three-request cap per tenant and a 4,096-position pool. These values are test parameters. The operator pinned one 64-token public prefix. Learning stayed disabled.

## Results

| Measurement | CPU Q8, FP32 KV | Metal, INT4 KV |
|---|---:|---:|
| Rounds | 16 | 128 |
| Time under load | 31.91 s | 46.90 s |
| Requests offered | 192 | 1,536 |
| Completed, exact uncached reference match | 152 | 1,216 |
| Intentional streaming disconnects during decode | 32 | 256 |
| Tenant refusals | 4 | 32 |
| Dispatcher refusals | 4 | 32 |
| Unexpected failures | 0 | 0 |
| Public token hits | 11,264 | 90,112 |
| Largest sampled reservation, positions | 2,368 | 2,624 |
| Largest sampled reservation, KV payload | 55.5 MiB | 11.53 MiB |
| Positions resident and reserved after drain | 64 | 64 |

Every completed response matched an independent single-request generation from the same backend with no pinned prefix. All 24 user outputs were distinct in each reference bank. Repeated private pages across tenants recorded zero hits on their own and exactly 64 hits when appended to the public prefix. After each round the test checked client totals against operator metrics, verified zero queued, active and pending work, and confirmed the original public reservation. Final dashboard totals matched the client and server. No prompt, response text or bearer key is included in the saved measurements.

| Completion latency under eight concurrent requests | CPU, 128 replies | Metal, 1,024 replies |
|---|---:|---:|
| p50 | 1,175.91 ms | 199.47 ms |
| p95 | 1,300.69 ms | 264.80 ms |
| p99 | 1,301.05 ms | 282.16 ms |

Latency covers loopback submission through the final response for ordinary five-token requests, including streaming and non-streaming. The table excludes private page probes, pressure checks, cancellations and refusals. Each pressure cycle admitted another tenant while the first was at quota. All recovery requests completed correctly. The CPU and Metal configurations differ in precision and run length. Use matched benchmarks for speed comparisons.

## Reproduction and correction

A request over quota returned HTTP 429 while the server recorded zero refusals. The [middleware](../python/slie_cpp/access.py) now records tenant refusals once before dispatch. The [metrics endpoint](../python/slie_cpp/server.py) and [dashboard](../python/slie_cpp/dashboard.html) include the new counter. The audit accepts older reports that predate it.

A [separate disconnect test](../tests/tenant_disconnect.py) constrained each backend to one running request and one waiting slot. In each of three cycles a third tenant received a native queue refusal. The waiting and prefilling streams disconnected before output. All three tenants then completed requests matching their uncached reference. Each backend recorded three queued cancellations, three prefill cancellations, zero cancelled output tokens, three queue refusals and nine exact recovery replies. The CPU used a four-position prefill budget. The initial Metal setup rejected four, so its test uses the supported minimum of 64.

Run from the project root using fresh output paths.

```sh
source runs/retention-01/env
.venv/bin/python experiments/tenant_soak.py runs/tenant-cpu.json --rounds 16
.venv/bin/python experiments/tenant_soak.py runs/tenant-metal.json --backend metal --rounds 128
ctest --test-dir build-context -R '^qwen_http_(access_cli|disconnect_cpu|disconnect_metal|limit)$' --output-on-failure
```

Local evidence is in runs/isolation-08. Files cpu.json and metal.json contain per-response timings and aggregate counters. The before.log and after.log probes reproduce the accounting change. See drop-cpu.log and drop-metal64.log for prefill and queue cancellation. All four selected CTest cases and 1,276 Python tests passed.

## Limits

These short repeated bursts establish recovery and bounded KV reservations for the tested schedule. They do not establish long-duration process memory stability, maximum user count, timing isolation, fairness under arbitrary arrivals, private memory erasure or distributed behavior. Only one public model version was served. Cross-version recovery is covered separately by fixture tests. Authentication remains incompatible with learning observers.

See tenant churn and memory after drain for repeated reconnects, delayed consumers and server memory measurements.

## Two authenticated CPU replicas

The two-replica run used the same original GGUF and an isolated reference engine with no pinned prefix. Two workers shared one immutable model and 64 physically identical public KV positions. Each owned its own private cache pool with 4,096 logical slots and four HTTP generation slots. The workload used Q8 CPU activations, FP32 KV, four tenants, 24 users and 16 rounds. These are experiment settings. Tenant admission spans both workers in this process.

| Observed work | First worker | Second worker | Total |
|---|---:|---:|---:|
| Accepted | 88 | 96 | 184 |
| Decode disconnects | 16 | 16 | 32 |
| Completed | 72 | 80 | 152 |
| Batches | 204 | 228 | 432 |
| Processed positions | 3,120 | 3,312 | 6,432 |
| Cached public positions used | 5,632 | 5,632 | 11,264 |
| Logical resident positions after drain | 64 | 64 | 128 |

Every completed response matched isolated inference. The 24 user-specific references produced 24 distinct answers. Long identical private tails returned zero cached tokens without the public header and exactly 64 with it. The three simultaneous streams of one tenant occupied both workers before its fourth request received HTTP 429. A different tenant completed normally. Filling all eight slots then produced a dispatcher refusal. Four pressure cycles gave four tenant refusals and four dispatcher refusals, bringing offered requests to 192. All 32 intentional disconnects were counted as decode cancellations. Both workers released private reservations after each round and the same tenant could submit again.

The measured request phase lasted 28.79 seconds. The 128 ordinary load replies had end-to-end p50, p95 and p99 latencies of 1,034, 1,082 and 1,107 ms. The maximum sampled logical reservation was 2,432 positions. Idle KV payload was 3 MiB summed across the pools. The native page identity check showed that both workers referenced the same 64 positions, so those pages occupied 1.5 MiB of physical payload. This excludes allocator overhead and other process memory. Neither throughput scaling nor multi-host isolation follows from this single-machine check.

The accounting regression showed that the metrics endpoint lacked combined counters. The dashboard and metrics now use the same aggregation rules. Focused tests cover incomplete samples, different per-worker payload costs and inconsistent per-worker drain counters. After drain the client, dashboard and metrics agreed on admission, cancellations, refusals, public hits, processed positions, batches and KV reservations.

```sh
source runs/retention-01/env
.venv/bin/python experiments/tenant_soak.py "$(mktemp -d)/cpu.json" --replicas 2 --rounds 16
.venv/bin/python -m unittest test_tenant_soak test_dashboard test_access test_replicas
```

## Authenticated process restart

The restart regression combines credential replacement, public snapshot restoration and a forced process exit during live decoding. The original Qwen GGUF ran on loopback with learning disabled. Each backend used two replicas, four synthetic tenants, eight inference identities and one operator. These are fixture sizes. Server capacity remains configurable.

CPU and Metal passed after rebuilding the native library. Each backend completed 16 requests, started eight streams and received streaming data from each. Both replicas reported four active requests and private reservations before the test killed its own server process. The test then replaced all credential digests, retained the same tenant and user names, and launched a new process using the unchanged public snapshot.

| Per backend | Observed |
|---|---:|
| Previous credentials denied with HTTP 401 | 9 of 9 |
| Current credentials denied for wrong role with HTTP 403 | 2 of 2 |
| Replies matching isolated inference after restart | 32 of 32 |
| Distinct user-specific reference outputs | 8 of 8 |
| Public hits after restart | 1,536 positions |
| Private hits observed | 0 |
| Resident and reserved positions after drain | 64 per replica |

Repeated private tails returned zero cached positions alone and exactly 64 following the public prefix. The 24 prefixed requests account for all 1,536 hits. Native work, HTTP jobs, buffered events and cancellation queues drained. The 1,572,936-byte snapshot matched its pre-traffic digest after both exits. The GGUF digest was unchanged. Only aggregate results are retained. 18 focused checks also passed.

The interrupted streams were lost. The test covers process-local restart with explicit credential file replacement. Transparent failover, distributed cache isolation and production throughput remain unverified. Live rotation has a separate test below.

```sh
cmake --build build-context --target slie_engine -j4
ctest --test-dir build-context -R '^qwen_http_restart_(cpu|metal)$' -V --no-tests=error
```

## Live credential replacement

Replacing a policy file without restarting originally left the removed key valid. The [opt-in reload](ACCESS.md#live-rotation) now swaps the local index on SIGHUP. The dispatcher also checks whether the handler cancelled its acceptance future while the native submit was in flight, before publishing the accepted ID.

The CLI test uses temporary synthetic credentials, a held generation, two queued requests and one extra same-tenant request. It replaces the active, queued and operator credentials while retaining the other queued credential. The first round also tries an invalid empty policy. All four rounds on each backend stayed in the same server process.

| Observation | CPU FP32 KV | Metal INT4 KV |
|---|---:|---:|
| Old credentials denied | 12 | 12 |
| Cancelled in queue / prefill / decode | 4 / 2 / 2 | 4 / 2 / 2 |
| Correct tenant refusals | 4 | 4 |
| Unaffected and replacement replies matching isolated reference | 12 | 12 |
| Public positions resident and reserved after each drain | 64 | 64 |

The same private tail was repeated across tenants. Only the 64 public tokens counted as hits on each completed response. Dispatcher jobs, native requests and buffered events drained after every round. Native logs also cover ordinary disconnects. Focused tests cover reassignment, operator cancellation, loop ownership, unchanged limits and the native submission race. Discovery ran 1,631 tests with 12 skips covered by 23 optional tests.

In a separate Metal benchmark, four measured bursts of 24 requests per policy had median durations of 900.09 ms for static and 902.81 ms for live tracking. Outputs matched across modes. There was no reload during these bursts. The difference is smaller than the sample variation and does not establish a production overhead bound.

```sh
source runs/retention-01/env
cmake --build build-context --target slie_engine -j4
ctest --test-dir build-context -R '^qwen_http_(disconnect|reload)_(cpu|metal)$' --no-tests=error -V
.venv/bin/python benchmarks/http_access.py models/qwen.gguf --live
```

## Frozen Stories15M

The original Qwen workload failed at model admission. Stories15M requires FP32 and has a 128-token context. The stories workload pins 63 text pieces plus BOS, requests up to 56 generated tokens for pressure streams and uses 24 synthetic subjects across four tenants. The isolated bank produced 19 distinct five-token replies. The standalone private probe spans a complete page. Following the public prefix, the private probe is limited to 40 pieces to fit this model.

| Backend | Rounds | Exact replies | Decode cancellations | Tenant / dispatcher refusals | Load p50 / p95 ms | Elapsed s |
|---|---:|---:|---:|---:|---:|---:|
| CPU | 64 | 608 | 128 | 16 / 16 | 41.21 / 48.51 | 7.34 |
| Metal | 64 | 608 | 128 | 16 / 16 | 17.62 / 24.60 | 3.15 |
| Two CPU replicas | 16 | 152 | 32 | 4 / 4 | 41.85 / 47.74 | 1.83 |

Every pressure cycle verified a neighbor reply at tenant saturation and an exact recovery reply after disconnects. Each round checked the public hit count, zero private hits, empty dispatch queues and 64 remaining positions per worker. The two local CPU replicas shared one physical public prefix. A Qwen Metal control passed four rounds. These are short local stress tests. Distributed isolation and prolonged production traffic remain unverified.

From the project root, use a fresh output file for each backend. Add `--replicas 2` for the two-worker CPU case.

```sh
source runs/retention-01/env
.venv/bin/python experiments/tenant_soak.py runs/recheck-stories.json --workload stories --model runs/pretrained-07/stories15M.gguf --backend cpu --rounds 64
```
