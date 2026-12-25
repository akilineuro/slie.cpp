# Debugging the original Qwen

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

The permanent weight experiment follows this activation study.

The [Metal probe](../src/debug_base.cpp) loads the original Qwen2.5-Coder 0.5B Q4_K_M GGUF without adapters. SHA-256 was `1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32`. The [experiment](../experiments/debug_base.py) uses the historical 2,048-token synthetic prefix, INT4 KV and a 32-token greedy limit stopping at the first newline. Each run starts with fresh private KV. This is an offline experiment with no checkpoint writes or serving changes.

## Two decisions

The original prompt asked for folders plus books, multiplied by three after combining them. Rephrasing it as “Return 3 times the sum of books and folders.” elicited a correct answer. The debugger records the difference between successful and failing activations at the last input row. In each trial it adds that difference at one site, then lets Qwen generate freely. Each of 24 blocks exposes the concatenated attention heads before output projection, the residual after attention and the residual after the feed-forward network. Numbers are zero-based.

| Intervention | Compared tokens | Gap in logits | Free expression |
|---|---|---:|---|
| Original | space vs ` folders` | −4.092 | `folders * books * 3` |
| Block 16 after attention on the return token | same | +0.604 | `3 * folders + books` |
| Same run at the fourth answer token | ` (` vs ` folders` | −0.291 | `3 * folders + books` |
| Also add block 15 head 8 difference after three generated tokens | same | +0.268 | `3 * (folders + books)` |

The first token is a space before a digit. It diverges from this successful path but does not by itself prove a mathematical error. No single first-position intervention among 72 solved the full prompt. Block 16 was the earliest post-attention residual swap to change the opening to `3 *`. For the second probe only, calibration aligns both runs on the successful opening's three token IDs. Queries never receive answer IDs. The later change acts on 64 of 896 attention coordinates. Seven of 28 individual heads tested across blocks 14 and 15 sufficed with the first change. The selected head had the largest successful gap in that sweep. These are sufficient interventions under one contrast. They do not uniquely identify the origin of the error, a defective weight or the model's reasoning. Prompt length and wording both differ.

## Transfer and retention

The fixed changes also solved the opposite instruction, producing `3 * books + folders` instead of `folders * 3 + books`. Neither change was fitted on the new set. The 48 new prompts use eight other variable pairs, multipliers other than three and three wording pairs. One wording pair reuses the original template. Archived controls are the 64 direct test prompts from the distillation plan, including subtraction. The two calibration examples are separate.

| Set | Base | Two changes globally | Gains / losses | Verified fallback | Both variants correct, base → guarded |
|---|---:|---:|---:|---:|---:|
| Original | 0/2 | 2/2 | 2 / 0 | 2/2 | 0 → 1 |
| New | 20/48 | 40/48 | 20 / 0 | 40/48 | 5 → 17 of 24 |
| Archived | 26/64 | 24/64 | 9 / 11 | 35/64 | 5 → 11 of 32 |

The guarded replay ran 114 original queries, 68 two-step retries and 37 additional one-step retries using the contrasting task's restatement and block 20 post-attention difference. The last retry added no unique passes. Both a restricted polynomial verifier and an independent grid check must agree. First passes are preserved and unresolved prompts retain their original answer. No generated code executes. The gate needs an independently specified operation, variables and multiplier. No automatic inference of intent from arbitrary user text was tested. The 11 regressions rule out enabling unconditional steering. Preservation here comes from selection, with no evidence of broad knowledge retention under a permanent weight change.

## Reproduce on Apple Silicon

From the project root with the local model, Python environment and historical `runs/distill-01/plan.json` present, use a fresh output directory.

```sh
cmake -S . -B build-base-debug -DCMAKE_BUILD_TYPE=Release -DSLIE_METAL=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-base-debug -j4 --target slie-debug-base slie slie_engine
ctest --test-dir build-base-debug -R '^qwen_metal_debug_base$' --output-on-failure
export PYTHONPATH=.:python:experiments SLIE_THREADS=4 SLIE_LIBRARY="$PWD/build-base-debug/libslie_engine.dylib"
.venv/bin/python experiments/debug_base.py runs/base-replay
.venv/bin/python experiments/base_report.py runs/base-replay
```

Open `replay.html` locally. Each sweep row is a separate experiment. Native input starts with target and rival IDs, quoted public prefix, source and donor, alignment length and initial site. Each following query supplies site, head, scale and a quoted prompt suffix. Site is three times the block plus 0 for attention mix, 1 for post-attention or 2 for post-FFN. Head −1 selects all coordinates. Site −1 skips the queried intervention but retains any configured initial change. The first two rows always contain unmodified calibration outputs. Subsequent rows give the two scores at the queried step and the complete generated token IDs. Missing scores mean generation stopped early.
