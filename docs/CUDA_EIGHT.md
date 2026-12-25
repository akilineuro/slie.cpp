# Eight concurrent Qwen streams on RTX 4090

At 8192 input tokens per stream, FP16 KV increased aggregate Q4 throughput from 80.14 to 103.97 tokens/s and FP16-weight throughput from 104.35 to 127.80 tokens/s relative to the previous SLIE binary. The new FP32 configuration delivered 90.29 and 108.05 respectively. BF16 was slightly faster than FP16 KV at 8K but changed one tested next-token prediction. FP16 KV is the recommended memory-saving option for these two files.

SLIE with FP16 KV exceeded vLLM and SGLang on Q4 aggregate throughput at all three lengths. llama.cpp led Q4 throughout. FP16 weights still lagged all three at 8K. The wider prefill did not improve every result. For example, with FP32 KV at 2K, FP16-weight throughput fell from 515.38 to 477.13 tokens/s. The short synthetic runs do not distinguish small changes from run-to-run variation.

## Running the new build

Build with `-DSLIE_CUDA=ON -DSLIE_CUDA_PACKED=ON -DCMAKE_CUDA_ARCHITECTURES=89` for the tested RTX 4090. The commands include the reference servers and profiler.

```sh
PYTHONPATH=python SLIE_LIBRARY="$PWD/tuned/libslie_engine.so" \
  python -m slie_cpp.server models/qwen.gguf --backend cuda --name qwen \
  --port 18291 --slots 73728 --kv-mib 2048 --concurrency 8 --kv-format fp16
tuned/slie generate models/qwen.gguf "def add(a,b):" --cuda --kv-format bf16
```

The option selects KV storage independently of the GGUF weights. FP32 remains the default. Supported CUDA tensor models can also use FP16 or BF16 via the CLI, HTTP server, Python `Engine(kv_format=...)`, C `slie_open_discrete_kv` and C++ `DiscreteKVFormat`. Selecting an unsupported combination raises an error. Each replica shares the model upload and gets its own cache of the same format.

## What changed

- [Matrix kernels](../src/discrete/cuda_packed.cuh) reuse each weight load across four rows. Fused gate, up and SiLU now also handle five to eight rows by distributing work across two blocks. During prefill, packed weight staging uses paired half stores for both the high and correction planes. FP16 matrices still feed cuBLAS directly. Projection accumulation remains FP32.
- [The packed pipeline](../src/discrete/cuda_tensor.cuh) now batches up to 1024 positions per tick, including decode positions. This doubles the previous width of the prefill group and increases activation workspace. The inner attention tile remains four positions by four heads. KV pages remain 16 tokens. Smaller budgets can reduce how long decoders wait during mixed work.
- [The pool](../src/discrete/sequence.inc) allocates the chosen storage once. Rotary scatter writes typed KV directly. All attention paths read that storage, including split decode and graph replay. There is no full FP32 cache shadow. FP16 KV supplies the high component directly to [tiled attention](../src/discrete/cuda_tiled.cuh). BF16 storage is converted for the existing split FP16 Tensor Core arithmetic. This is not an end-to-end BF16 compute mode.

| Cache | Bytes per token | KV arena at 73,728 slots | Slots in 24 MiB |
|---|---:|---:|---:|
| FP32 | 24,576 | 1,728 MiB | 1,024 |
| FP16 or BF16 | 12,288 | 864 MiB | 2,048 |

These figures cover KV only for this 24-layer model with two 64-channel KV heads. Weights, scratch, graphs and runtime allocations cost additional memory. Slot limits and per-sequence context limits still apply.

## Benchmark design

One engine ran at a time. We used both Qwen2.5-Coder-0.5B-Instruct GGUF files, eight simultaneous HTTP streams, 2048, 4096 or 8192 input tokens per stream and 32 greedy output tokens. Each input length had one warm-up batch and three measured batches. The prompts have distinct starts and repetitive continuations. No public prefix was configured. The baselines use their own cache implementations. These results measure the specified serving configurations and do not establish general model quality or maximum concurrency.

The report checks server identity, prompt file hash, request counts and token usage. First-text latency and generation speed after first text are medians across 24 requests per shape. Aggregate throughput includes prompt work and divides 256 generated tokens by the total time for each batch, taking the median of three batches. A faster stream after first text can still finish later when prompt processing takes longer.

## Accuracy and cache checks

- Eight-stream checks exercised both weight files and all three cache formats. Under a 24 MiB arena budget each 16-bit format held 2048 slots, twice the 1024 FP32 slots. Serial and concurrent generation matched within each format for the tested prompts, including public prefix reuse on a replica. The tests also exercise new arrivals, cancellation, slot replacement and limited prefill budgets.
- The Q4 log and FP16 weight log compare 10 incremental random-token histories per file, ending at 8192 positions. The new FP32 cache path matched all 20 previous top choices. Relative to the new FP32 path, FP16 KV matched 20/20 and BF16 KV matched 19/20. On Q4 at 4096 positions, BF16 changed token 65778 to 1. The maximum absolute logit differences versus FP32 were 0.0683 for FP16 KV and 0.7093 for BF16 KV. This limited sample cannot establish accuracy on real tasks.
- The serving test originally expected the reference scheduler to spend four prompt positions in order (1, 3, 0). Its CUDA tensor case now checks the fair scheduler split (1, 2, 1) explicitly. Both verify outputs, accounting and cleanup.
- All seven final CUDA tests passed. The FP16 weight replay was also checked on the initial wider build.
- The Mac host tests exercise the common discrete code without CUDA hardware.

## GPU activity

For one 8192-token Q4 prompt, CUPTI measured the following average GPU activity per 1024-position prefill group. These numbers omit HTTP, scheduling gaps and CPU time. These profiles came from the initial eight-row decode experiment. Both variants run the same prefill kernels at this shape. The attention column covers the main kernel only. The small split reduction contributes to the total.

| KV | Main attention | Total GPU activity |
|---|---:|---:|
| FP32 | 15.26 ms | 36.40 ms |
| FP16 | 11.53 ms | 32.67 ms |
| BF16 | 11.22 ms | 32.32 ms |

## Choosing the decode tile

The initial eight-row kernel reduced repeated weight reads but carried more live accumulators. The compiled Q5 gate kernel used 64 registers per thread for eight rows and 40 for four rows. We kept four rows per block and extended the fused gate kernel to a second block for batches of five to eight. The [steady decode test](../benchmarks/cuda_decode.py) synchronously submitted equal 2048-token prompts and timed 32 ticks after prompt processing, taking medians over three rounds with FP32 KV.

| Eight simultaneous streams | Previous | Eight-row experiment | Final four-row |
|---|---:|---:|---:|
| Q4 tokens/s per stream | 198.90 | 172.53 | 203.55 |
| FP16 tokens/s per stream | 206.19 | 186.71 | 209.34 |

These decode-only timings exclude prefill and HTTP. Live streams can start decoding at different times, so their measured rate also includes delays while the engine finishes other prompts. The tables below use the final four-row kernel and the original reference runs.


## Q4_K_M

### Time to first visible text in milliseconds

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 521.55 | 435.75 | 424.65 | 424.56 | 181.37 | 643.44 | 487.10 |
| 4096 | 8 | 1178.41 | 1007.44 | 921.71 | 920.44 | 339.52 | 1211.33 | 987.74 |
| 8192 | 8 | 2956.90 | 2598.44 | 2230.72 | 2192.27 | 685.96 | 2268.91 | 2049.03 |

### Per-request tokens per second after first text

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 191.63 | 197.08 | 165.68 | 175.33 | 165.03 | 98.14 | 63.31 |
| 4096 | 8 | 167.21 | 167.79 | 168.48 | 170.66 | 100.51 | 46.35 | 34.94 |
| 8192 | 8 | 131.35 | 130.59 | 134.69 | 134.82 | 54.12 | 21.15 | 18.19 |

### Aggregate generated tokens per second including prefill

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 373.96 | 430.55 | 416.82 | 426.80 | 672.98 | 256.20 | 260.60 |
| 4096 | 8 | 187.59 | 214.55 | 231.31 | 231.99 | 381.45 | 134.31 | 135.36 |
| 8192 | 8 | 80.14 | 90.29 | 103.97 | 105.55 | 196.56 | 67.65 | 67.62 |


## FP16 GGUF

### Time to first visible text in milliseconds

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 340.08 | 336.81 | 306.38 | 304.43 | 162.59 | 105.50 | 85.72 |
| 4096 | 8 | 810.34 | 787.31 | 701.61 | 686.85 | 299.56 | 205.52 | 177.12 |
| 8192 | 8 | 2224.70 | 2140.43 | 1777.34 | 1728.41 | 604.41 | 424.01 | 410.34 |

### Per-request tokens per second after first text

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 199.22 | 156.10 | 189.43 | 205.21 | 108.85 | 260.18 | 217.88 |
| 4096 | 8 | 172.39 | 139.72 | 140.18 | 177.87 | 83.08 | 168.74 | 148.97 |
| 8192 | 8 | 136.19 | 136.64 | 138.54 | 139.94 | 53.18 | 90.10 | 78.97 |

### Aggregate generated tokens per second including prefill

| Input | Clients | Previous SLIE | FP32 KV | FP16 KV | BF16 KV | llama.cpp | vLLM | SGLang |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 8 | 515.38 | 477.13 | 542.00 | 560.46 | 553.36 | 1107.92 | 1150.50 |
| 4096 | 8 | 258.23 | 253.37 | 276.79 | 296.93 | 363.62 | 639.58 | 656.17 |
| 8192 | 8 | 104.35 | 108.05 | 127.80 | 131.22 | 204.75 | 323.26 | 315.91 |


Validated 1344 responses. Unique continuation count was 1.
