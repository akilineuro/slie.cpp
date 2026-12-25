#!/bin/sh
# Optional macOS test fixtures. Run after verifying the pinned archive and checkpoint.
set -eu
cd "$(dirname "$0")/.."
runtime=.cache/runtime/llama-b13578
test -x "$runtime/llama-quantize"
echo '1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32  models/qwen.gguf' | shasum -a 256 -c -
base=https://raw.githubusercontent.com/ggml-org/llama.cpp/b13578
mkdir -p .cache/runtime/include
for path in include/llama.h ggml/include/ggml.h ggml/include/ggml-cpu.h ggml/include/ggml-opt.h ggml/include/ggml-backend.h ggml/include/ggml-alloc.h ggml/include/gguf.h; do
    curl -fsSL "$base/$path" -o ".cache/runtime/include/${path##*/}"
done
if [ ! -e .cache/qwen-f32.gguf ]; then
    "$runtime/llama-quantize" --allow-requantize --pure models/qwen.gguf .cache/qwen-f32.tmp F32
    mv .cache/qwen-f32.tmp .cache/qwen-f32.gguf
fi
