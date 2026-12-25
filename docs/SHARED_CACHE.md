# Shared KV cache and long contexts

One loaded model can serve many independent histories. CPU sequences can draw pages from the same pool. Sharing the budget is always possible within that pool. Reusing another sequence's computed attention keys and values requires permission and an exact matching prefix.

The measured Metal retrieval run shared 32,704 public tokens among 24 concurrent requests on the downloaded Qwen GGUF. Their private suffixes brought the pool to 34,240 slots. FP32 and BF16 each answered 21 of 24 probes correctly. A prefix hit saves computation and storage without guaranteeing recall.

The experimental CUDA and HIP implementation shares an eagerly allocated FP32 arena in 16-token pages. The [RTX 4090 tests](CUDA_EIGHT.md) also cover FP16 and BF16 caches on compatible CUDA models. HIP still needs device validation.

## Three limits

- **Request length** includes prompt and generated tokens. Our Qwen2.5-Coder file declares 32,768 positions. A million-token request is rejected. Supporting an individual 1M or 200M request requires a compatible model, position encoding, enough memory and validated long-range quality and latency.
- **Pool size** counts physical slots across all clients. The CPU allocates 16-token pages on demand. Metal allocates its full arena at startup and assigns 64-token pages on demand. A shared prefix counts once. Private tails and partially filled pages count separately. An empty CPU pool configured for 200M slots starts without allocated pages.
- **KV payload budget** limits page data in bytes. Configure it explicitly for a shared service. The effective slot count is the smaller limit rounded down to whole pages. Allow additional memory for weights, activations, cache metadata, allocators, the OS and any training workers. The limit covers KV payload only.

For the pinned checkpoint, each FP32 slot costs 2 × 24 layers × 2 KV heads × 64 values × 4 bytes = 24,576 bytes. The table estimates fully populated pools in decimal units. INT8 and INT4 include scale payloads. The proposed FP8 row is a lower bound without scales.

| KV storage | 1M slots | 200M slots | Status |
|---|---:|---:|---|
| FP32 | 24.576 GB | 4.9152 TB | CPU and Metal paged |
| BF16 | 12.288 GB | 2.4576 TB | CPU and Metal paged |
| INT8 | 6.912 GB | 1.3824 TB | CPU and Metal paged |
| INT4 | 4.608 GB | 0.9216 TB | CPU and Metal paged, experimental |
| FP8 E4M3FN | 6.144 GB | 1.2288 TB | CPU and Metal paged, experimental |

Twenty independent full-length sessions on this model consume 655,360 slots or 16.106 GB with FP32, 8.053 GB with BF16, 4.530 GB with INT8 or 3.020 GB with INT4. The table concerns storage alone. Long prompts also cost attention compute. Weight precision and KV precision are separate choices.

## Plan a GGUF serving pool

Run the planner from the repository root after building the CLI. It reads the validated dense Qwen2 geometry and checks the per-request limit before calculating any slot budget.

```sh
.venv/bin/python experiments/gguf_capacity.py models/qwen.gguf \
  --backend metal --kv-format fp32 --pool-slots 34240 \
  --active 24 --tokens 32768 --shared-prefix 32704
```

This example needs 34,240 slots or 841,482,240 bytes of FP32 KV. Sharing saves 752,192 slots compared with 24 separate copies. With independent histories, omit `--shared-prefix`. Set `--tokens` to the total prompt and output allowance for each request. The final generated token needs no additional forward pass. The planner assumes equal requests with a private prompt suffix, at least one generated token and a successful hit on every complete public page. CPU pages contain 16 tokens and Metal pages contain 64.

The count reflects KV slots alone. Check the server concurrency limit and byte budget separately. Allow space for the model and runtime. Metal allocates the pool up front. A large slot count accepted by the calculator can exceed the memory available to the server.

### Leaving room for 24 private conversations

Sharing 32,704 tokens leaves only 64 positions per request on this checkpoint. For longer conversations, a 24,576-token public prefix leaves 8,192 positions per user for private input, chat formatting and generation combined. With 24 full sessions this needs 221,184 slots, about 2.72 GB of BF16 KV. This planner estimate assumes identical public tokens for every session. A larger Metal arena of one million slots would allocate 12.288 GB for KV even with the same workload.

```sh
.venv/bin/python experiments/gguf_capacity.py models/qwen.gguf \
  --backend metal --kv-format bf16 --pool-slots 221184 \
  --active 24 --tokens 32768 --shared-prefix 24576
```

## CPU storage choices

Use `--kv-format fp32|bf16|int8|int4` with `slie generate`, `slie score` or the local HTTP server. The equivalent Python option is `Engine(..., kv_format="bf16")`. The C API keeps `slie_open` at FP32 and adds `slie_open_kv` for explicit selection. In C++, pass `slie::KVFormat::BF16`, `slie::KVFormat::Int8` or `slie::KVFormat::Int4` after the pool's payload byte limit. A pool fixes its format for its lifetime.

BF16 rounds to nearest with ties to even. INT8 stores a symmetric signed value per element and an FP32 scale per group of up to 32 elements. Each K and V row begins a new group. For Qwen's 128-element rows, that means four scales per row. This is separate from the `--q8` activation option. A 1 GiB payload budget on this model fits 43,680 FP32 slots, 87,376 BF16 slots or 155,344 INT8 slots. Experimental INT4 uses symmetric codes from −7 through 7 with one FP32 scale per 16 values. The low nibble comes first. Odd row widths leave the final high nibble unused. Each 128-value row uses 64 bytes of codes and 32 bytes of scales. That gives 4,608 bytes per slot or 233,008 slots in 1 GiB. Check application accuracy before using INT4. The [calculator](../experiments/capacity.py) accepts the same format names.

CPU attention uses tiles of up to 512 positions. It converts each resident row once per query position across all heads, accumulates weighted values and rescales partial sums when the running maximum changes. The score buffer holds at most 512 floats per query head, 28 KiB for this model. For contexts of at least 16 positions and groups of five through eight query heads, the CPU packs the queries into eight double-precision lanes per KV component. The temporary buffer costs 8 KiB per concurrently evaluated query on this model, independent of prefix length. KV payload still grows with resident tokens. See the format benchmarks for memory, accuracy and speed.

## C++ usage

```cpp
#include "slie/sequence.hpp"

void serve(const slie::Qwen2& model, std::span<const std::uint32_t> public_ids) {
    slie::KVPool pool(model, 1'000'000, slie::Precision::Q8, 1ULL << 30);
    slie::Sequence a(pool, 1), b(pool, 1), private_only(pool);
    a.prefill(public_ids, false);
    b.prefill(public_ids, false);
    auto result = a.step(42);
    auto stats = pool.stats();
}
```

The caller keeps the model alive. Each CPU pool belongs to one immutable backbone, activation precision and KV format. Use `pool.with_output_adapter(adapter)` for a handle with its own output head and the same underlying pages. The adapter must belong to the same model instance. Statistics, eviction and prefix clearing are shared across handles. Independently constructed pools remain separate. Use a new pool when switching checkpoints or changing anything upstream of the output projection. Scope zero disables prefix reuse. Only a trusted host may allocate a nonzero scope. Everyone in that scope can reuse complete pages of the entire initial prefill. For a common system prompt, prefill only the approved public IDs first, then append private tokens separately. Tokenize consistently at boundaries and check the exact token prefix. Never accept a scope from an untrusted request. Never reassign a tenant scope while entries or writers remain.

Only initial prefill publishes pages. An exact page-aligned hit with logits requested recomputes the last page. Cold concurrent misses may duplicate work. A sequence has one writer. Separate sequences may access the pool concurrently. Reset releases its pins. Clearing the prefix index leaves live histories intact. At capacity, allocation scans for the oldest unused leaf. When all pages are pinned the operation throws and restores sequence lengths. The host must queue or decline work. Cache statistics count slots including padding, hits in tokens and evictions in pages.
