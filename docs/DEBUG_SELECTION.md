# Automatic output weight selection

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

Internal weight selection improved held-out operators from 6/12 to 9/12 on original Qwen. The offline candidate failed three previous short answers and the confirmation likelihood check. It remains undeployed.

The [learning worker](../python/slie_cpp/deployment.py) supports an opt-in debugger pass with `protect=True, debug_select=True`. A trusted host supplies verified corrections, replay examples and an independent evaluator. The example provider uses synthetic Python operator tasks. Its labels and scoring rules stay outside the native selection code.

## How the choice works

1. Inspect the loaded model and validate the protected fitting requirements. Identify output rows from missed target tokens. Keep the checkpoint immutable.
2. For each row, measure the final normalized activation at each decision in Q8 and FP32 runs. Each coordinate gives the derivative of that row's logit with respect to one output weight. Weight repair observations by their score deficit including the solver margin. Contrast them with protected observations and competing targets.
3. The [native debugger](../src/weight_selection.hpp) ranks coordinates by squared difference of group means divided by the sum of group mean squares. For scores s, it takes the larger of the observation count plus one and ceil((sum s)² / sum(s²)). It rejects missing contrast or a mask requiring the full row. This heuristic reserves room for protection constraints.
4. [Fit](../src/fit.cpp) only inside that mask, enforce protected constraints and write zeros elsewhere. The [adapter audit](../python/slie_cpp/weight_audit.py) checks the saved digest, parent, shapes, approved rows, finite sparse factors and nonzero count before evaluation. Normal release checks still apply.

Selection uses no fixed row IDs or feature indices. The editable layer is still the output projection. The score measures local sensitivity and contrast. It cannot establish which earlier computation caused an error. Even a frozen output row can lose a decision when another row's score rises.

## Original Qwen trial

Runtime report and coordinates · Additional prompts · Paired answers

The worker selected 364 of 896 coordinates in output row 6306 for the XOR operator. The rank-one adapter used 611,480 bytes in the existing dense factor format. Mean training negative log likelihood fell from 5.572 to 1.154. The 14 protected examples produced 28 observations across both precisions with zero measured protected logit drift.

| Panel | Original | Candidate | Gained | Lost |
|---|---:|---:|---:|---:|
| Observed tasks | 4/8 | 8/8 | 4 | 0 |
| Primary unseen | 2/6 | 2/6 | 0 | 0 |
| Confirmation unseen | 4/6 | 4/6 | 0 | 0 |
| Primary retention | 9/10 | 9/10 | 0 | 0 |
| Confirmation retention | 10/10 | 10/10 | 0 | 0 |
| Cross-domain | 27/44 | 27/44 | 0 | 0 |
| Additional XOR prompts | 12/16 | 12/16 | 0 | 0 |
| Additional other operators | 13/16 | 13/16 | 0 | 0 |

**Rejected before live staging.** Neither unseen bank improved on accuracy or met the likelihood threshold. Original Qwen remained active during fitting. The additional diagnostic loaded the frozen candidate in a separate engine and evaluated eight new XOR names and eight controls with two argument pairs each. Those prompts were excluded from fitting and release decisions. Operator generation used one greedy token with correctness checked afterward. The trial used CPU Q8 activations, FP32 KV and no shared prefix.

The smaller edit matched the earlier protected run on the original panels. There is no evidence of transfer here. Retention applies only to the tested cases. A useful next experiment is to measure whether the same coordinates respond consistently across different training phrasings before fitting. Reserve fresh test families for that experiment.

## Reproduce locally

Use the [runtime prerequisites](LEARNING_RUNTIME.md) and the original models/qwen.gguf. The example provider is `experiments.runtime_trial:debugger_provider`.

```sh
cmake --build build --target slie-fit check_margin -j 4
cmake --build build-context --target slie_engine -j 4
export PYTHONPATH=.:python:experiments:tests SLIE_THREADS=4
export SLIE_LIBRARY="$PWD/build-context/libslie_engine.dylib"
.venv/bin/python experiments/runtime_trial.py --debug-select
# Set RUN_DIR to the new directory printed above, once per frozen candidate.
.venv/bin/python experiments/debug_transfer.py "$RUN_DIR"
```
