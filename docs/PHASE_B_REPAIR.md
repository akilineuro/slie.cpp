# Phase B · Automatic rollback on Qwen R2

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

**Scope.** This local experiment starts from Phase A Qwen and R2 outputs, the 12 saved R2 deltas, the original decoded weights, the existing scoring rules and the original public headers. It reuses the historical BF16 debugger with approximate INT4 KV and its rollback thresholds. The repair has no input for a saved rollback mask, historical failure list or R3b. The R2 training procedure already chose the editable matrices. Choosing learning locations on a new model falls outside this phase.

## Discovery and repair

1. [Discovery](../experiments/phase_b_probe.py) paired all 1,334 earlier original and R2 scored trials by task and found eight losses. The original correct completion provides the preferred token at the first mismatch. All eight failures reproduced with ordinary SLIE Metal generation. Seven start at token one and one at token four.
2. The probe reconstructed R2 from the source deltas and verified its digest. It then omitted all updates to each changed block in turn, re-exported and scored eight native answers each time. Omitting blocks 17, 18, 19 and 20 recovered five, two, two and zero cases respectively. Some rescues overlap. These interventions include reverting the storage type and measure effects conditional on the other updates.
3. The [repair code](../python/slie_cpp/regression_repair.py) ranks reversion of a coordinate by the negative product of its current delta and the gradient of the original token's log odds. The [driver](../experiments/phase_b_repair.py) combines beneficial proposals across cases. It allows at most 5,000 per case per step, 1% of the original update overall and 12 steps. The plan records the allocation and attribution.
4. After five steps native replay restored six of eight with 10,250 reversions. Two answers still failed and a third had a correct-versus-wrong token gap under one logit. The debugger increased the target for these three and restricted each to the most helpful block from the new interventions. It prioritizes a recovered answer, then the largest positive margin improvement. This chose 17, 17 and 18 from observed behavior. No task IDs or block numbers drive this selection.
5. Step seven restored all eight after 16,477 reversions. The driver stopped on the first complete native recovery and froze the candidate before comparison. The surrogate thresholds guide search. Native answers decide when to stop.

## Comparison and limits

Post-freeze checks found every derived delta byte equal to the Phase A R3b arrays. Only 16,477 of 6,881,280 R2 deltas changed, all to zero. The current GGUF matches Phase A's current R3b export byte for byte. The historical exporter applied to the newly derived deltas matches the original historical R3b file byte for byte. The two exporter versions differ only in signed zeros as documented in Phase A.

The [comparison driver](../experiments/phase_b_compare.py) loads the frozen candidate separately for each panel and context, with Metal, INT4 KV, 3,072 slots, eight concurrent requests and a 32-token first-line limit. The 320 later trials are excluded from repair. They were previously studied and cannot establish transfer on new data. Matching the earlier checkpoint also reproduces its known limitations. No checkpoint was promoted. The original and R2 files remain intact.

Full comparison found zero differences in 14,321 generated tokens and the raw bytes across 1,654 graded and 104 ungraded completions. Both R3b and the automatic candidate scored 1,189/1,334 earlier and 265/320 later. Relative to R2, this gained 35 and lost 12 earlier successes, then gained six and lost ten later successes. One original control still regressed on the later panel.

## Reproduction

Use the original project layout with the saved Phase A inputs and local MLX environment. Use a separate working copy with an empty output directory to preserve results. The two discovery and repair commands finish before running any comparison. The repair process is offline and is not connected to live traffic.

```sh
source runs/retention-01/env
mkdir runs/phase-b-auto
.venv/bin/python -m experiments.phase_b_probe
"$py" -m experiments.phase_b_repair
.venv/bin/python -m experiments.phase_b_compare
"$py" -m unittest test_regression_repair
```

Focused tests cover missing or unaligned decisions, selection by measured recovery, gradient ranking, duplicate proposals, restrictions and input immutability.
