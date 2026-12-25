# SLIE.cpp documentation

Start with the [CLI quick start](../README.md#build-and-inspect) or the [research report](RESEARCH.md). For a direct comparison of the original and modified models, see the [learning benchmarks](../benchmarks/learning/README.md).

| Goal | Guide |
|---|---|
| Inspect a GGUF or run text generation | [Command reference](../REFERENCE.md) |
| Serve local requests | [Local API](SERVING.md) · [Access controls](ACCESS.md) · [Public prefixes](SHARED_CACHE.md) |
| Understand an update | [Learning modes](LEARNING_MODES.md) · [Controller and rollback](DEPLOYMENT.md) |
| Follow a model failure | [Original Qwen debugger](BASE_DEBUGGER.md) · [Interactive recorded replay](debugger.html) |
| Compare Qwen checkpoints | [Automatic weight repair](PHASE_B_REPAIR.md) · [Coding trials](CODING_SESSIONS.md) |
| Compare serving configurations | [Eight CUDA streams](CUDA_EIGHT.md) · [Gemma 3 text](GEMMA3.md) · [Dense Llama](LLAMA_TEXT.md) |
| Contribute or assess readiness | [Test instructions](../CONTRIBUTING.md) · [Deployment limits](PRODUCTION_READINESS.md) |

Open the downloaded HTML replay locally in a browser. It uses recorded measurements and needs no inference server. The historical research notes include paths to previous builds and archived runs. Those files are private to the research workspace. Start with the model-free score check for a reproducible comparison from source.
