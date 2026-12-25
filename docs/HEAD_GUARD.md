# Protecting Qwen attention weights

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

[Phase B](PHASE_B_REPAIR.md) automatically recovered the eight R2 regressions without the saved mask, reproducing the R3b deltas exactly.

Pre-training weight protection kept 51 of 53 earlier skill answers on plain prompts after three stages. Shared-prefix and unrelated Python tests still found regressions.

Local R3b GGUF · Answer comparison · Protection mask · Tensor audit

R3b is an experimental standalone checkpoint derived from [R2](BAKED_HEADS.md). The original model and serving defaults are unchanged. Each checkpoint is loaded into a fresh SLIE.cpp Metal engine with INT4 KV. Only the text and public prefix reach generation. We save the first line with a 32-token limit. Separate processes score the saved answers. No selector, verifier, runtime mask or adapter participates in decoding.

## Which updates caused regressions?

All eight original-to-R2 failures reproduced in isolation. We exported 12 temporary GGUFs that each omitted one R2 matrix update. We reloaded each and replayed all eight failures. Each intervention restores the original tensor including its original storage type. These are conditional effects with the other 11 updates present. Multiple reversions can rescue the same answer.

| Reverted R2 update | Failures rescued out of 8 |
|---|---:|
| Block 17 value | 4 |
| Block 17 query | 3 |
| Block 17 output | 3 |
| Block 18 query | 2 |
| Block 18 output | 2 |
| Block 19 query | 1 |
| Block 20 query | 1 |
| Five remaining matrices, individually | 0 |

Restoring block 17 query fixed both instances of grouping `left - right * 7` incorrectly. Restoring block 18 output stopped generation after `towels - sheets`. Restoring block 19 query rescued the addition of phones and radios. No single reversion fixed the cakes and cookies answer.

## Sparse rollback

The offline debugger aligns the first token where each failed answer diverges from the originally correct answer. It estimates the margin of the original token over all alternatives with an MLX forward pass, approximate INT4 rounding and frozen R2 header caches. For each coordinate it ranks the estimated margin change from undoing its delta using the negative product of the gradient and the current delta. The estimate can disagree with Metal. It identifies candidates for rollback and cannot prove individual weights are responsible.

The initial five rounds reverted 10,250 coordinates and restored six answers on actual GGUF reload. We raised the surrogate target for precedence and termination and limited their gradients to blocks 17 and 18 respectively. The second refinement checkpoint restored all eight answers. It zeroed 16,477 of 6,881,280 deltas (0.239%). Every other R2 delta is unchanged. Reapplying the saved mask reproduced the same tensors. One seeded random rollback with matching counts per matrix rescued zero of eight. This single control is diagnostic, with no statistical significance claim.

## Retention and transfer

| Scored trials | Base | R2 | R3b | Base passes lost by R3b | R2 passes lost by R3b |
|---|---:|---:|---:|---:|---:|
| Earlier panels, 1,334 | 332 | 1,166 | 1,189 | 0 | 12 |
| Fresh relationships, 128 | 2 | 110 | 104 | 0 | 8 |
| Fresh controls, 192 | 111 | 159 | 161 | 1 | 2 |

Earlier panels include all eight repair cases, prior development prompts and historical rehearsal. Fresh evaluation repeats 80 previously unseen prompts under plain, records, shipping and catalog headers. The 32 relationship questions vary multiplier scope. The 48 controls cover explicit precedence, identifiers and subtraction. Fresh correctness fell from 269 to 265 of 320 compared with R2, with six gains and ten losses. Both updates lost the same original pass on removing fences from every order under the shipping prefix. R3b answered `gates * 58 + fences` where `58 * (gates - fences)` was required. Keep R3b experimental. Test for interference with successful R2 answers before accepting any future mask.

Unrelated text completions are displayed separately and excluded from scored totals. No finite test establishes lossless retention.

## Reproduce the protected export

Run from the project root. The saved mask uses flattened indices into little-endian FP32 deltas relative to the exact original Qwen model. Apply it offline after generating new original-relative deltas for the same 12 matrices. The command pins those positions to zero. It does not register a runtime hook or automatically constrain future experiments.

```bash
set -e
r=runs/head-guard-01
s=runs/head-bake-01
tmp=$(mktemp -d)
python3 experiments/head_guard_lock.py apply "$s/SLIE-Qwen-R2" "$r/lock.json" "$tmp/deltas"
build-base-debug/slie-attention-weights models/qwen.gguf "$tmp/deltas" "$tmp/guarded.gguf"
cmp "$tmp/guarded.gguf" "$r/SLIE-Qwen-R3b.gguf"
python3 tests/head_guard_lock.py
python3 tests/bake_heads_weights.py "$r" SLIE-Qwen-R3b
export PYTHONPATH=.:python:experiments SLIE_THREADS=4 SLIE_LIBRARY="$PWD/build-context/libslie_engine.dylib"
.venv/bin/python experiments/head_guard_report.py
```

The probe and training scripts use the fixed experiment paths and expect new output files. To repeat the full study use a separate workspace with the original R2 artifacts and an empty runs/head-guard-01. Run head_guard_probe.py with the project Python, then head_guard_mask.py --int4 with the R2 MLX environment, then repeat with --refine. Export mask5 and refine2 using head_guard_test.py. The final comparison uses refine2 as SLIE-Qwen-R3b. The fresh prompts come from head_guard_fresh.py. See the report for per-prompt comparisons and all 96 single-matrix interventions.
