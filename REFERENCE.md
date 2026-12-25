# Command reference

[Quick start](README.md) · [Local API](docs/SERVING.md) · [Tests](CONTRIBUTING.md)

## Build and inspect

Use the [build prerequisites](README.md#build-and-inspect). For a build that includes the Python binding, configure with text support, enabled by default.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build build --target slie slie_engine --parallel 4
build/slie inspect models/qwen.gguf
build/slie validate models/qwen.gguf
```

The inspector reads GGUF metadata and tensor layouts. Successful inspection alone does not establish that the architecture can run. The validation example targets the pinned dense Qwen2 model.

## Native text generation

```sh
build/slie tokenize models/qwen.gguf "Hello, world!"
build/slie generate models/qwen.gguf "def add(a, b):" --max-tokens 16
build/slie generate models/qwen.gguf "Hello, world" --max-tokens 4 --q8
```

The Q8 option changes CPU activation precision. The checkpoint remains unchanged. Use `--special` only with trusted control markers. For compatible Apple Silicon builds, add `--metal` to the generation command instead of `--q8`. See the [CUDA measurements](docs/CUDA_EIGHT.md) and [Gemma build instructions](docs/GEMMA3.md#reproduce) for CUDA configurations.

## Full reference tests

[Contributor checks](CONTRIBUTING.md) require no model. Optional checkpoint comparisons require the original files. The tested Qwen2.5-Coder-0.5B-Instruct Q4_K_M SHA-256 is `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32`. The [benchmark manifest](benchmarks/learning/identities.csv) identifies experimental variants.
