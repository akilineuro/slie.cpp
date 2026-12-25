# SLIE.cpp production readiness

> **Scope of this review.** The baseline below predates the [eight-stream CUDA comparison](CUDA_EIGHT.md) and [Gemma 3 tests](GEMMA3.md). Those runs add matched workload measurements and a locally staged 4B adapter. They leave sustained multi-tenant operation and general learning safety open. See the [research report](RESEARCH.md) for the combined evidence.

## Decision

A **trusted local pilot** is reasonable with a pinned original Qwen model, loopback access, one data scope and learning off. Public multi-tenant serving and autonomous weight promotion remain **no-go**. The local pilot can start independently of the learning research. No deployment was made during this audit.

This review uses the active six-phase roadmap. The schedule in the original proposal describes an earlier design and is unsuitable for forecasting this implementation.

| Phase | Evidence | Open release condition |
|---|---|---|
| Native inference | Dense Qwen2 GGUF generation on CPU and Metal | Pin a supported model, tokenizer and configuration per release. Repeat independent correctness checks on each target. |
| Performance | Local benchmarks cover short and mixed traffic | Establish sustained throughput under declared latency and memory budgets. No matched vLLM or SGLang comparison supports a parity claim. |
| Serving | [Loopback API](SERVING.md), scoped pages, cancellation, bounded admission, monitoring and local version handling | Validate the authenticated gateway, process isolation and recovery across process or device failure. |
| Learning | Offline training, [controller modes](LEARNING_MODES.md), evidence gates and rollback for supported adapters | Provide trusted consent, redaction and isolated evaluation. The full-GGUF journal relies on trusted approval pins. Extend local handoff tests to sustained traffic, durable review and real process failures. |
| Hardware | CPU, Apple Metal and one RTX 4090 tested | Extend CUDA coverage beyond this checkpoint and device. HIP still needs device validation. |
| Research | Adaptive protection and isolated checkpoint discard preserved live test streams | Five earlier plain losses and two catalog losses still block promotion. Test end-to-end service transitions separately. |

## Why the boundary matters

The HTTP entry point binds to loopback. [Optional bearer authentication](ACCESS.md) was added after this baseline audit for frozen serving. The [deployment contract](DEPLOYMENT.md) assumes a trusted host. All clients of a learning controller share one data scope. A deployment serving separate organizations needs separate enforced scopes. Restrict shared cache reuse to reviewed public material. The controller trusts the host's permission and evaluation assertions. Its approval state and audit history are in memory.

The [cache study](SHARED_CACHE.md) demonstrates 24 requests sharing a 32,704-token public prefix with 21 correct retrieval answers. The current file declares 32,768 positions per sequence. A large shared pool cannot extend this limit. [Local replicas](SERVING.md) share a process and trust boundary. A process failure can affect all of them.

The [version controller](../python/slie_cpp/deployment.py) checks for zero lost cases and independent evidence before promoting supported adapters. The new attention-weight experiments produce standalone GGUFs. Replacing a base checkpoint changes attention state and requires a separate compatible cache. A successful local adapter rollback cannot certify a live base-model replacement.

## Suggested release sequence

1. **Local pilot now.** Keep the original frozen checkpoint, use synthetic or approved test data and collect request counts, refusal rate, p95/p99 first token and completion, inter-token gaps and memory peaks. Offer only the tested model and backend.
2. **Private service after operational checks.** Agree on a target workload and deadlines. Repeat on the actual host with realistic coding prompts, long outputs and cancellations. As a proposed minimum, run a 24-hour soak including bursts, overload recovery and a forced restart. Require bounded memory, no output mismatches against serial execution, no cross-scope reuse and a demonstrated rollback. Certify the authenticated path, rate limits and access to logs and metrics before opening access. These are proposed acceptance checks, not completed tests.
3. **Learning pilot separately.** Use shadow evaluation on approved synthetic or redacted examples. Preserve an immutable parent. Require independent positive transfer and zero lost protected cases across contexts, multiple skill orders and seeds. Verify consent and data removal behavior. Start manual approvals only after an end-to-end full-model canary and rollback drill succeeds.
4. **Scale only against measured demand.** Repeat capacity and failure tests on each deployment target. Benchmark the same model, quality, traffic, cache policy and hardware before comparing other engines. Avoid translating one local concurrency test into a user capacity promise.

## Local verification

A clean Release build on Apple M6 passed 1,166 Python tests and ten selected Qwen integration tests. The latter covered cache behavior, serving, overload recovery, loopback HTTP, Metal prefix handling, local deployment, CPU and Metal version routing, and Metal INT4 HTTP. This is a targeted subset of CTest. Synthetic adapter validation and rollback in these tests do not constitute approval to promote the research GGUFs.

### Fresh loopback results

Local load report · Run settings

One Apple M6 Metal worker, BF16 KV, 16 active slots, 16 queue positions, original Qwen2.5-Coder 0.5B, learning off. The same 24 synthetic prompts ran at each rate, with 13–332 input tokens and 64 generated tokens. All 120 responses matched their reference text digests. All met the project's lower-load targets of 750 ms to first event, 3 seconds to completion and no visible gap over 100 ms.

| Scheduled requests per second | On time | First event p95, ms | Completion p95, ms |
|---:|---:|---:|---:|
| 1 reference | 24/24 | 117 | 648 |
| 2, two passes | 48/48 | 120–147 | 688–689 |
| 4, two passes | 48/48 | 211–220 | 1,135–1,143 |

At four scheduled requests per second the slower run delivered 3.68 on time per second including drain. This is a small burst test. The earlier longer runs delivered 44/48 and 40/48 on time at four requests per second. A 96-client test recorded 2.2–2.3 seconds to first event at p95 with all 96 active. These workloads are different. Use two requests per second as a conservative starting point for pilot measurements. No sustained rate or user count is certified.

### Reproduction

Run from the project root using the existing local model and environment. Give a repeat run a new output directory.

```bash
set -e
r=runs/readiness-repeat
mkdir "$r"
cmake -S . -B "$r/build" -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE="$PWD/.venv/bin/python" -DSLIE_METAL=ON -DBUILD_TESTING=ON
cmake --build "$r/build" -j 5 --target slie slie_engine slie-fit slie-fit-down check_cache
SLIE_THREADS=4 ctest --test-dir "$r/build" --output-on-failure -R '^qwen_(cache|serving|http_limit|http|http_metal_int4|http_short_prefix|http_versions|http_metal_versions|deployment|metal_prefix_pool)$'
export PYTHONPATH=.:python SLIE_LIBRARY="$PWD/$r/build/libslie_engine.dylib"
SLIE_THREADS=4 .venv/bin/python -m unittest discover -s tests
SLIE_THREADS=8 .venv/bin/python experiments/worker_sweep.py --out "$r/load" --worker 16 0 --reference-rate 1 --rates 2 4 --repeats 2 --minimum .95 -- --trace-ticks --mixed --requests 24 --max-tokens 64 --slots 4160 --queue 16 --first-ms 750 --complete-ms 3000 --gap-ms 100
```
