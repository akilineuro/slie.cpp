# Contributing to SLIE.cpp

Use a feature branch and describe the behavior you changed, the tests you ran and the backends you verified. Keep changes to serving and learning independently reviewable.

## Run the release checks

Use Python 3.12, Node.js 22 or later, CMake 3.20+, Git and a C++20 compiler. Install PCRE2 development files and, on Linux, OpenSSL development files. Run from a fresh checkout without local models.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r python/requirements-ci.txt
bash scripts/verify.sh -DSLIE_METAL=OFF
```

On a Mac with Apple Silicon and a Metal device, install the additional test dependencies and use a fresh build directory or explicitly enable Metal.

```sh
python -m pip install -r python/requirements-metal.txt
bash scripts/verify.sh -DSLIE_METAL=ON
```

The [workflow](.github/workflows/ci.yml) runs portable checks on Linux and macOS 15 Intel. For Apple Silicon, select `macos-15` when starting a manual run. Native tests use generated fixtures. The host simulation exercises discrete GPU scheduling without a GPU. NumPy tests run on both platforms. MLX tests need the optional environment. Node runs the dashboard and debugger replay checks. The score check recomputes benchmark totals without downloading a model.

CMake discovers extra integrations when model files and reference libraries are already present at configuration time. To use the checkpoint from the [quick start](README.md#build-and-inspect), place it at `models/qwen.gguf`, configure again and run `ctest --test-dir build -N` to list the available tests. Device and model tests are separate from the portable release checks.

## Review expectations

- Keep private prompts, keys, checkpoints, binary adapters, caches and local run logs outside Git. Use synthetic fixtures in regression tests.
- Preserve previous answers and record gains and losses separately. Identify data used for fitting, selection, confirmation and independent evaluation.
- Include checkpoint identity, build configuration, context length, cache format and concurrency when reporting performance. State which runs were skipped.
- Keep learning off by default. A client request must never be able to grant itself permission to train or promote a candidate.
- For security-sensitive issues, avoid posting private details in a public issue. See [security guidance](SECURITY.md).
