# Permanent attention updates for Qwen

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

Phase C tests automatic training locations under the same parameter budget.

[Qwen weight protection](HEAD_GUARD.md) recovered eight known regressions. Fresh testing found one lost original answer and ten lost R2 answers. R3b remains experimental.

The experiment writes a standalone Qwen2.5-Coder 0.5B GGUF. It continues the attention head study. Only the new checkpoint contains learned changes. The original model and serving defaults are intact.

## What was trained

The earlier head sweep suggested blocks 17–20 as a place to intervene. We trained full query, value and attention output matrices in those four zero-based blocks. This affects all 14 query heads and both shared value groups per block. Keys, biases, embeddings, feed-forward layers and output vocabulary weights stayed frozen. This experiment measures the combined effect. It cannot assign an individual concept to a particular head.

Examples contrast multiplying both variables with multiplying one and adding the other once. Other examples change the position of a distracting identifier or the scope of subtraction. The model receives the desired expression through teacher forcing. There are no digit pointers, attention labels or extra input fields at inference.

An MLX trainer uses BF16 forward passes, FP32 deltas, a sampled vocabulary including all training tokens, and approximate grouped INT4 KV rounding with straight-through gradients. Each epoch includes both plain and catalog contexts with a frozen base prefix during training. Deployed evaluation rebuilds the cache from each checkpoint. Historical correct responses and unrelated completions provide rehearsal. The first two rehearsal checkpoints were averaged, followed by two epochs of protection training and two epochs with extra subtraction and temperature tasks. The three datasets contain 782, 894 and 1,040 rows respectively, with substantial overlap.

The C++20 exporter adds each delta to the decoded original tensor and stores the result as FP32. All 6,881,280 updated matrix entries were checked against the expected sum. All 279 other tensor payloads match byte for byte. The mixed GGUF retains original metadata, so use the manifest for its exact identity. The file is 514,151,296 bytes.

## Evaluation protocol

A fresh SLIE.cpp Metal engine loads only a GGUF, with INT4 KV, eight concurrent requests and a 3,072-token cache budget. Generation uses ordinary submit calls and stops at the first newline or 32 tokens. There is no selector, adapter, verifier, retry or forced answer prefix. A separate scoring process reads the saved first lines and checks expression coefficients and a 16-point grid. Historical replay also checks slicing tasks with its existing scorer. The debugger separately forces a partial expression to measure digit margins. Those probes do not contribute answers.

## R2 results

The local report compares first answers for R2 against models/qwen.gguf. The manifest records each matrix and its relative change. An independent second export produced identical bytes.

The blind panel contains 48 relationship prompts and 32 controls repeated with four headers. Each of the 24 pairs changes which items repeat. No exact blind prompt occurs in training. The templates remain closely related to training, so these results measure transfer within a narrow family of Python completions.

| Shared header | Relationships / 48 | Both right after / 24 | Controls / 32 | Control losses |
|---|---:|---:|---:|---:|
| None | 1 → 37 | 14 | 14 → 31 | 0 |
| Records, 512 tokens | 2 → 42 | 18 | 16 → 30 | 1 |
| Shipping, 1,792 tokens | 2 → 40 | 17 | 15 → 31 | 0 |
| Catalog, 2,048 tokens | 0 → 41 | 17 | 17 → 29 | 0 |

R2 passed 160/192 relationship trials and 121/128 controls. It preserved all five original relationship passes and 61 of 62 original control passes. With the records prefix, removing sheets from towels produced `towels - sheets * 177 + item`. The 3-digit lane and crate problems scored 62/64. The kit wording scored 44/64. The model still struggles with scope in some phrasings.

Both books-and-folders examples passed plain and with the catalog. The earlier development targets rose from 1 to 30 of 32 plain and 0 to 32 with catalog. In separate aligned probes, the expected digit gained against 1 in all 12 comparisons. For 9 under the catalog the logit gap moved from −0.43 to +17.44.

Historical replay rose from 61 to 149 of 206 with all old passes retained. Some prompts were rehearsed. The earlier panels named novel and final informed development. On final, control losses fell from 14 to five after repair. On a separate 32-question check R2 grouped `left - right * 7` as `(left - right) * 7` under both headers. The 20 plain Python skill completions matched the original exactly. Three catalog completions changed, including a corrected Fahrenheit conversion. Other ungraded prompts changed too. These checks cannot establish retention across the full model.

Keep R2 experimental. The next test should contrast explicit operator precedence, identifiers and irrelevant numbers while penalizing drift from correct original outputs. Reserve fresh wording and unfamiliar code tasks before testing the next candidate.

## Reproduction

Run from the project root with the original local model, prior experiment inputs, the built Metal library and the debug tools. Use a new directory for each run. Training requires MLX and NumPy on Apple Silicon. The local experiment used MLX 0.33.0. Run training stages sequentially to limit peak memory.

```bash
set -e
export PYTHONPATH=.:python:experiments SLIE_THREADS=4 SLIE_LIBRARY="$PWD/build-context/libslie_engine.dylib"
r=runs/head-bake-repeat
mkdir "$r"
mkdir "$r/balanced"
cmake --build build-base-debug --target slie-attention-weights slie slie-number-trace
build-base-debug/slie-attention-weights models/qwen.gguf "$r/weights" > "$r/shapes"
py=runs/head-bake-01/env/bin/python
.venv/bin/python experiments/bake_heads_data.py "$r/balanced" expanded
.venv/bin/python experiments/bake_heads_rehearse.py "$r"
"$py" experiments/bake_heads_train.py "$r/rehearsal" --int4
"$py" experiments/bake_heads_average.py "$r"
bash experiments/bake_heads_run.sh "$r" base other plain catalog
.venv/bin/python experiments/bake_heads_protect.py "$r"
"$py" experiments/bake_heads_train.py "$r/protect" --int4 --resume
ln -s protect/e2 "$r/SLIE-Qwen-Heads"
.venv/bin/python experiments/bake_heads_repair.py "$r"
"$py" experiments/bake_heads_train.py "$r/repair" --int4 --repair
ln -s repair/e2 "$r/SLIE-Qwen-R2"
```

To export the saved R2 deltas again, use a fresh output filename. The exporter rejects an existing destination.

```bash
r=runs/head-bake-01
build-base-debug/slie-attention-weights models/qwen.gguf "$r/SLIE-Qwen-R2" "$r/reexport.gguf"
cmp "$r/SLIE-Qwen-R2.gguf" "$r/reexport.gguf"
python3 tests/bake_heads_weights.py "$r" SLIE-Qwen-R2
.venv/bin/python experiments/bake_heads_report.py "$r" SLIE-Qwen-R2
```

To generate the evaluation files in a new training directory, continue after creating the R2 symlink. The earlier training commands already generated the original unrelated completions.

```bash
n=SLIE-Qwen-R2
for script in panel controls final blind; do
  .venv/bin/python "experiments/bake_heads_$script.py" "$r"
done
for model in base "$n"; do
  for bank in blind final novel; do
    bash experiments/bake_heads_run.sh "$r" "$model" "$bank" plain catalog records shipping
  done
  for bank in dev independent; do
    bash experiments/bake_heads_run.sh "$r" "$model" "$bank" plain catalog
  done
  bash experiments/bake_heads_run.sh "$r" "$model" replay catalog
done
bash experiments/bake_heads_run.sh "$r" "$n" other plain catalog
.venv/bin/python experiments/bake_heads_skills.py "$r" "$n"
.venv/bin/python experiments/bake_heads_diagnose.py "$r" "$n"
"$py" tests/bake_heads_weights.py "$r" "$n"
.venv/bin/python experiments/bake_heads_report.py "$r" "$n"
```
