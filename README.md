# SLIE.cpp

**Self-Learning Inference Engine** · C++20 · GGUF · Experimental developer preview

[Quick start](#build-and-inspect) · [Learning benchmarks](benchmarks/learning/README.md) · [Research report](docs/RESEARCH.md) · [Documentation](docs/README.md) · [CLI reference](REFERENCE.md)

SLIE runs language models locally and tests whether a verified correction can improve future answers. The serving engine keeps the original checkpoint available while a separate worker prepares a candidate. A neural debugger helps select changes and investigate regressions. The controller can reject an update, stage it for limited traffic or roll it back.

**Learning is off by default.** The learning experiments use approved tasks and independent checks. Ordinary chat does not become training data. Keep the experimental service local.

## What changed after learning?

We taught two Gemma 3 models a fictional fact about the flag of Nivora. Both learned the supplied completion. On the unseen prompt “In Nivora, the flag is…”, the 4B candidate predicted “blue”. The 1B candidate still predicted “a”.

| Experiment | Original | Updated | What happened |
|---|---:|---:|---|
| Gemma 3 1B · two rewordings and one confirmation | 0/3 | 1/3 | Rejected after failed confirmation |
| Gemma 3 4B · same three prompts | 0/3 | 3/3 | Staged locally and reloaded after restart |
| Qwen2.5-Coder 0.5B · previously studied expression trials | 113/320 | 265/320 | R3b gained 153 answers and lost one |
| Qwen2.5-Coder 0.5B · fresh coding tasks | 0/20 | 1/20 | The operation-order candidate was withheld |

The Gemma scores measure the first generated token for **one fact**. The Qwen rows concern separate updates. The expression trials include repeated contexts and previously examined tasks. These scores cannot establish broad reasoning gains or guarantee retention. [Inspect individual answers, compare intermediate versions and recompute all scores](benchmarks/learning/README.md).

## Build and inspect

Use a little-endian POSIX system with CMake 3.20+, a C++20 compiler and PCRE2 8-bit development files. Outside macOS, install the OpenSSL development files too. For a first run, save the [tested Qwen2.5-Coder 0.5B Q4_K_M checkpoint](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/ebb2015119c907b064c512bf053e945850b5875f/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf) as `models/qwen.gguf`. Weights are distributed separately.

```sh
cmake -S . -B build-preview -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build-preview --target slie --parallel 4
build-preview/slie inspect models/qwen.gguf
```

## Native text generation

```sh
build-preview/slie generate models/qwen.gguf 'def add(a, b):' --max-tokens 16
```

For tests, Python bindings and server setup, see [build options](REFERENCE.md#build-and-inspect) and [the local API](docs/SERVING.md). To review learning results without downloading any weights, run `python3 benchmarks/learning/score.py`.

## Tested configurations

| Family | Tested paths | Scope |
|---|---|---|
| Qwen2.5-Coder 0.5B | CPU, Apple Metal, NVIDIA CUDA | [Batching, shared prefixes and cache formats](docs/CUDA_EIGHT.md) |
| Gemma 3 1B and 4B Instruct | CPU and NVIDIA CUDA | [Q8_0 text, FP32 CUDA cache and protected output adapters](docs/GEMMA3.md) |
| Dense Llama subset | CPU and Apple Metal | [Frozen text generation](docs/LLAMA_TEXT.md) |

On an RTX 4090 with eight concurrent 8,192-token inputs and 32 generated tokens per request, SLIE reached **103.97 aggregate generated tokens/s** with Q4 Qwen weights and FP16 KV. The FP16-weight run reached **127.80 tokens/s**. [Compare llama.cpp, vLLM and SGLang on the same workloads](docs/CUDA_EIGHT.md). Throughput includes prompt work. These short tests do not establish production capacity.

## Where to go next

- [Research story](docs/RESEARCH.md) follows the experiments from individual activations to saved weight changes.
- [Learning modes](docs/LEARNING_MODES.md) explains who can collect examples, fit candidates and approve rollout.
- [Deployment and rollback](docs/DEPLOYMENT.md) covers version routing and control boundaries.
- [Readiness review](docs/PRODUCTION_READINESS.md) records limitations for public hosting and autonomous promotion.

## Contributing and license

[Run the test suite](CONTRIBUTING.md) · [Security guidance](SECURITY.md) · [MIT license](LICENSE)

The MIT license covers SLIE.cpp. Model weights, datasets and external dependencies retain their respective terms. The repository includes synthetic benchmark measurements and excludes checkpoints, local credentials and run archives.
