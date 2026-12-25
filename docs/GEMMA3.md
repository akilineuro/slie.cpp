# Gemma 3 text inference and protected learning on RTX 4090

SLIE loaded the instruction-tuned [1B](https://huggingface.co/ggml-org/gemma-3-1b-it-GGUF/tree/f9c28bcd85737ffc5aef028638d3341d49869c27) and [4B](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF/tree/d0976223747697cb51e056d85c532013931fe52e) Q8_0 GGUF files. See the [paired measurements](../benchmarks/learning/README.md) for scores and model identities. Weights are distributed separately.

## What is shared

The existing C++ dense engine reads the family, tensor shapes, head dimensions, window and rotary scaling from GGUF. The Gemma 3 family uses scaled embeddings, per-head Q/K normalization, local and global attention, extra residual branch normalization and GEGLU. When metadata omits them, family defaults are a global attention layer every sixth block and a local rotary base of 10,000. Both sizes use one tokenizer implementation, chat template, scheduler, paged KV pool, debugger and learning controller. There are no checkpoint-name branches, preset training layers, weight indices or model-specific lessons.

| Observed property | 1B | 4B |
|---|---:|---:|
| Layers / hidden width | 26 / 1152 | 34 / 2560 |
| Query / KV heads, each 256 wide | 4 / 1 | 8 / 4 |
| Local window | 512 | 1024 |
| Graph nodes / linear projections | 497 / 182 | 649 / 238 |
| Greedy tokens matching llama.cpp | 40/40 | 40/40 |
| Largest relative residual error against CPU | 4.51e-7 | 2.52e-7 or less |
| Selected output coefficients | 594 | 1474 |
| Lesson corrected | 1/1 | 1/1 |
| Held-out rewordings correct | 1/2 | 2/2 |
| Separate confirmation | Failed | Passed |
| Independent retention correct, before → after | 3/4 → 3/4 | 4/4 → 4/4 |
| Mean increase in retention negative log likelihood | 0.00555 | 0.01301 |
| Controller decision | Rejected | Staged for canary |

The independent reference was llama.cpp revision 5090ef2882aa8c665218b633b840ef48afd186c0. Five prompts per checkpoint covered plain text, chat markers, code, Unicode and a 1,087-token input. The discrete trace test ran two packed requests, compared the embedding and every block's final prompt-token residual to independent CPU sequences, and checked final argmax. These tests measure numerical agreement. They do not establish throughput parity or full context coverage.

## Learning and retention

A trusted local HTTP session supplied one authorized fictional correction for “The flag of Nivora is” → “ blue”. Both originals produced “ a”. The fixture also supplies two replay guards, two held-out prompts, one confirmation and four independent retention probes. The worker reproduced the failure, selected weights with debug-select and fit a rank-one output adapter in a CPU subprocess. The capture engine must match the served checkpoint and layout. A separate CUDA replica scored both versions using full-vocabulary log probabilities. Both guards stayed correct and an additional HTTP request returned Paris while the worker ran.

The block traces are a separate validation of the debugger. The automated update uses protected output features. It does not train all the projections in the graph. The base GGUF stays immutable. This test uses short, single-token completions and an explicit trusted answer. It cannot establish general learning from arbitrary conversations or freedom from forgetting.

Initially 4B failed the 4 GiB memory gate. Releasing completed file-backed pages during Linux device upload and chunked SHA-256 verification brought serving-process peak RSS from 4.19 to 0.97 GiB. This metric excludes VRAM and the separate fit process. The adapter digest and scores stayed identical across these two runs. No threshold changed. The 1B candidate failed confirmation both times. Only 4B staged locally. Neither was promoted.

## Restart and cache

A fresh process reloaded the staged 4B file explicitly and reproduced all ten candidate and baseline first tokens. The 1B restart used the original only. With an 80-token public cache resident, all ten prompts matched uncached prefill of identical text for each tested version. The repeated instruction prefix changed 4B answers on both versions. Only one of four retention targets and neither guard matched under that prefix, while the updated 4B still answered all four fictional prompts. Cache correctness and prompt sensitivity are separate findings. An earlier stress check repeated the word “blue” and is excluded from transfer evidence because it supplies the answer.

See 1B evidence, 4B evidence, 1B cache results and 4B cache results.

## Reproduce

Use Linux with CUDA, OpenSSL, the Python server dependencies and the two pinned GGUFs under models/. Supply a local llama-server build for the independent comparison. Run from the project root with fresh output directories.

```sh
cmake -S . -B gem -DCMAKE_CUDA_ARCHITECTURES=89 -DSLIE_CUDA=ON -DSLIE_CUDA_PACKED=ON -DCMAKE_BUILD_TYPE=Release
cmake --build gem --target slie slie-fit slie_engine check_dense_trace -j6
export SLIE_THREADS=12 PYTHONPATH=python:. SLIE_LIBRARY="$PWD/gem/libslie_engine.so"
for n in 1 4
do
    model="models/gemma-3-${n}b-it-Q8_0.gguf"
    out="runs/gemma-test-$n"
    gem/check_dense_trace "$model"
    python benchmarks/gemma_parity.py "$model" gem llama-build/bin/llama-server
    python experiments/dense_transfer.py "$model" "$out" --build gem
    python experiments/dense_restart.py "$model" "$out" --build gem
done
```

The tested CUDA path uses FP32 KV and the general discrete kernels. The specialized 64-wide tensor pipeline is restricted to compatible Qwen2 layouts. The Gemma tests cover text only. Image inputs, Metal, compressed CUDA KV, full-context performance and internal layer training remain outside this result. For chat, pass system content in the messages array. The server folds it into the first user turn. Protected fitting currently requires a prefix-free capture and serving pair. The cache test runs separately after fitting.
