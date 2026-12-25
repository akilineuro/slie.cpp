# Phase J · Learning which quantities repeat

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

Phase I failed 65 of 128 trials on its new panel. These comprise 35 distinct prompts, 30 failed in both contexts and five only without the prefix. The original panel is now fitting material. Only the new J panel tests transfer.

## What the debugger measured

The probe reproduced every failed completion under native Metal generation. It compared each expression against four operation graders and examined the first token that differed from a validated correction. The diagnosis records the prompt, both expressions, token IDs and measured gap. The correction chosen from several equivalent expressions keeps the longest matching token prefix. Other equivalent expressions are possible.

| Required expression | Failed trials | Produced a × k + b |
| --- | ---: | ---: |
| k × (a + b) | 10 | 8 |
| k × (a − b) | 24 | 10 |
| a × k + b | 7 | 0 |
| a − b × k | 24 | 19 |

The model favored scaling the first quantity and adding the second once in 37 failures. Twelve of 32 matched prompt pairs plain and six with the prefix produced identical tokens despite different required multiplier scope. Among the 65 first divergences, 22 chose multiplication over subtraction and 14 ended the line where the reference continued with multiplication. The median reference token trailed the emitted token by 10.70 logits. This identifies recurring decision errors and does not localize a unique internal cause.

## Change and controls

The [capture](../experiments/phase_j_capture.py) protects all 1,736 graded I successes. Target paths include the 65 corrected answers and [64 contrast prompts](../experiments/phase_j_contrasts.py) each run in two contexts. Each contrast group holds the multiplier and variable names fixed while varying addition, subtraction and which quantities repeat. The debugger captured 14,553 protected positions and 1,923 repair or contrast positions.

The [joint solver](../python/slie_cpp/margin_repair.py) minimizes a quadratic cost on movement of the final down projection under token gap inequalities. Its cost uses the covariance of normalized successful activations plus diagonal regularization. The fitter adds constraints for competing tokens and rechecks the full vocabulary. Target gaps are 1.5 logits. The protected floor is 80% of the old gap bounded to 0.005–0.4, in original RMS units. Actual standalone generation decides retention.

Two incomplete numerical solves stopped before export. The first left 142 threshold misses. We added a 0.15 buffer for active inequalities, used NumPy for the residual update and checked direct constraint slack. A second solve still had two violations at the 12-round limit. The final bound was 32. The single frozen candidate used 15 rounds and 646 constraints. No test outputs informed these changes. Relative to the original projection norm the increment was 23.94%. The audit confirmed 290 byte-identical tensor payloads and one changed matrix relative to I, with unchanged file size.

## New evaluation

The [post-freeze panel](../experiments/phase_j_unseen.py) uses 64 new prompts, each plain and with a 2,048-token catalog. Exact prompt duplicates were excluded against historical, training and contrast inputs. Both checkpoints were reloaded with Metal, INT4 KV, 3,072 slots, concurrency eight and a 32-token first-line cap. Scoring followed generation. Prompt pairs share wording patterns and arithmetic operations with the fitting data. This measures transfer within that task family. The trials are paired by prompt.

| New trials | I | J | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Plain / 64 | 29 | 36 | 9 | 2 |
| Catalog / 64 | 33 | 41 | 9 | 1 |
| Total / 128 | 62 | 77 | 18 | 3 |

The new panel shows the largest gain for a − b × k, from 0/32 to 12/32. Each other operation improved by one net trial. I answered 25 prompts correctly in both contexts, J answered 32. J still lost three previously correct trials. It repeated loose ribbons across parcels, counted scarves once across branches and reversed the subtraction relationship for a shipment. No checkpoint was promoted.

## Reproduction

Start in a clean J output directory with the prior archives and compiled Metal tools.

```sh
source runs/retention-01/env
mkdir runs/phase-j-transfer
.venv/bin/python -m experiments.phase_j_capture
.venv/bin/python -m experiments.phase_j_probe
.venv/bin/python -m experiments.phase_j_contrasts
"$py" -m experiments.phase_j_fit
.venv/bin/python -m experiments.phase_j_compare
.venv/bin/python -m experiments.phase_j_unseen
.venv/bin/python -m experiments.phase_j_decision
"$py" -m unittest test_margin_repair test_phase_i test_constrained_repair test_matrix_selection test_graph test_regression_repair test_phase_d test_phase_e
```

## Retention and decision

| Previously studied panel | I | J | Lost |
| --- | ---: | ---: | ---: |
| Earlier / 1,334 | 1,232 | 1,247 | 0 |
| Later / 320 | 261 | 273 | 0 |
| G / 128 | 86 | 99 | 0 |
| H / 128 | 94 | 101 | 0 |
| I / 128 | 63 | 128 | 0 |
| Total / 2,038 | 1,736 | 1,848 | 0 |

Full replay confirmed 65 targeted repairs plus 47 other gains. The 47 were outside the target list but in previously studied panels. Eight of 104 ungraded completions changed, with unknown quality impact. The paired decision confirms all historical successes survived and the new score improved. The three new losses preclude a broader zero-regression claim. All 35 focused tests passed.
