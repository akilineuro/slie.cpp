# Dense Llama text generation

The pinned Stories15M GGUF previously failed to tokenize because the tokenizer required Qwen2 byte-level BPE. Its metadata instead contains a 32,000-entry Llama SentencePiece vocabulary with scores, control IDs and 256 byte tokens.

With text support enabled, the CLI accepts ordinary UTF-8 input on CPU and on a supported Metal build.

```sh
model=runs/pretrained-07/stories15M.gguf
build-context/slie tokenize "$model" 'Once upon a time'
build-context/slie generate "$model" 'Once upon a time' --max-tokens 12
build-context/slie generate "$model" 'Once upon a time' --max-tokens 12 --metal
```

Tokenization returned 9038, 2501, 263 and 931. CPU and Metal each generated the following continuation.

```text
, there was a little girl named Lily. She loved
```

## Token and prompt behavior

- The [score-based tokenizer](../src/llama_spm.cpp) starts from UTF-8 characters, applies the highest-scoring adjacent merge with leftmost tie breaking and falls back to bytes. It checks the dense model layout, score and type arrays, complete byte alphabet, control IDs and supported metadata. Unknown tokenizer policies are rejected. The tested checkpoint uses classic Llama SentencePiece BPE. Other Llama tokenizer families require their own validation.
- The [tokenizer API](../include/slie/tokenizer.hpp), `tokenize` and `tokenize-batch` return IDs without adding BOS. Explicit special markers require `--special`. Llama `generate` adds the declared BOS once unless it is already the first ID. Its context accounting includes this token. It stops on EOS. The explicit ID interface keeps its original behavior.
- `Tokenizer::decode` reconstructs a whole encoded prompt. It strips one synthetic leading space from the first piece. Use `piece` for individual continuation tokens to retain leading spaces and concatenate bytes before decoding UTF-8. Literal U+2581 follows the reference whitespace normalization. Re-encoding the full public text and suffix avoids assuming a stable Qwen token boundary for this tokenizer.
- Generation uses FP32 compute and KV without adapters. The existing Metal constraints still apply. The streaming engine supports plain completions on this model. Chat formatting and learning are disabled.

## Validation

The [reference test](../tests/tokenizer.cpp) compared all 32,000 token pieces and 462 encoding and decoding cases against llama.cpp b13578. Coverage includes repeated runs of letters and spaces, special markers, Unicode, embedded NULs, byte fallback and malformed UTF-8 rejection. Qwen passed 430 cases. [CLI tests](../tests/stories_text.py) check raw and explicit BOS generation, batch framing, context limits, unsupported options and eight malformed metadata variants using a temporary copy.

CPU and Metal matched all winning IDs across 12 and 13 full distributions respectively against both the FP64 source equations and llama.cpp. The maximum absolute differences from llama.cpp were below 0.000033 on CPU and 0.000025 on Metal. The CLI test checks the five generated tokens from the same repeated prompt. The original source and model hashes were checked.

```sh
source runs/retention-01/env
cmake --build build-context --target slie slie_engine check_token_model check_metal_tokens check_tokenizer check_token_prefix reference_logits slie-attention-weights -j 5
ctest --test-dir build-context -R '^(stories_.*|qwen_token.*|qwen_generate.*|qwen_validate|reader|qwen_layout)$' --output-on-failure
"$py" tests/token_parity.py build-context runs/pretrained-07
"$py" tests/token_parity.py build-context runs/pretrained-07 --metal
```

All 13 targeted native tests passed. The Python regression suite ran 1,709 tests with 27 skipped and no failures. The sparse-enabled build passed the ordinary Stories15M CLI check. The text-disabled build retained explicit ID generation.

## Frozen streaming

The previous engine rejected Stories15M. CLI and streaming now share prompt framing, including the initial BOS. Raw tokenization stays unframed. Use a descriptive server name such as `--name stories` and send ordinary text to `/v1/completions`.

Local tests compared 12 distinct prompts against isolated CLI generation and submitted each under two identities. CPU and Metal each matched all 24 responses with 12 active requests at peak. The test also checks cancellation, an altered final public token, and drain to 64 public positions. CPU and Metal parity runs included five greedy streaming tokens checked against independent predictions. Reproduce with `ctest --test-dir build-context -R stories_stream -V` with aiohttp and the pinned model installed.

## Public prefix restart

The initial reproduction exposed two failures. Python forced Q8 for default CPU snapshots and native code rejected Llama snapshots. CPU snapshot loading now resolves the activation default from the architecture, as ordinary loading does. Qwen2 retains Q8 by default. Frozen Stories15M uses FP32 for compute and KV. Both CPU and Metal reuse the existing checked snapshot format.

Supply plain text through `Engine(model, backend=backend, public_prefix=text, public_snapshot=path)`. Use a separate trusted local path for each backend. The prefix includes BOS and caches complete pages of 16 tokens on CPU and 64 on Metal. Leave space inside the 128-token Stories15M context for the private prompt and generation. See [snapshot constraints](SHARED_CACHE.md).

The [restart test](../tests/stories_snapshot.py) compares two prompts with a common private suffix and a third that changes the last public token. It checks generated tokens and raw bytes against uncached generation, then checks four logits per step and the entire event sequence against the creating worker after process restart. The first two prompts reuse exactly 64 positions, the third reuses zero. Only 64 public positions remain after drain. The owner-only file stays byte-identical across requests. Changed model bytes in a disposable copy, a different prefix, short prefixes, unsupported formats and a damaged checksum all fail. This exercises one dense FP32 checkpoint. The model remains frozen.
