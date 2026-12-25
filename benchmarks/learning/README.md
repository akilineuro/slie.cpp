# What did the model learn?

[Project](../../README.md) · [Research methods](../../docs/RESEARCH.md) · [Serving speed](../../docs/CUDA_EIGHT.md)

These comparisons use saved responses from controlled SLIE experiments. Each row pairs the same task across model versions. A **gain** means a wrong answer became correct. A **loss** means a correct answer became wrong. Both matter even when the total score improves.

Run this from the repository root with Python 3.10 or newer. It reads three small CSV files, checks case counts and duplicates, and prints the [complete comparison](scores.md). It requires no model, network connection or GPU.

```sh
python3 benchmarks/learning/score.py
```

This recomputes scores from recorded observations. Running inference again requires the corresponding weights and configuration. The Qwen CSVs contain binary grades. The Gemma file contains the first tokens themselves. All examples here are synthetic. No customer conversations or model weights are included in this benchmark directory.

## 1. Did a new fact survive rewording?

The only teaching prompt was “The flag of Nivora is” with the authorized fictional completion “ blue”. The table shows greedy first-token completions. We omit the initial space for display. [The recorded tokens](facts.csv) preserve it.

| Prompt | Original 1B | Updated 1B | Original 4B | Updated 4B |
|---|---|---|---|---|
| The flag of Nivora is | a | blue | a | blue |
| Nivora's flag is | a | a | a | blue |
| The color of Nivora's flag is | a | blue | a | blue |
| In Nivora, the flag is | a | a | a | blue |

Both Gemma 3 Instruct models used Q8_0 checkpoints and an RTX 4090. The CPU worker fit a rank-one output adapter. CUDA evaluated the original and candidate versions. The second and third prompts were held out. The last prompt was a separate confirmation.

| Independent check | 1B original → updated | 4B original → updated |
|---|---:|---:|
| Held-out wording | 0/2 → 1/2 | 0/2 → 2/2 |
| Confirmation | 0/1 → 0/1 | 0/1 → 1/1 |
| Two examples used to protect behavior | 2/2 → 2/2 | 2/2 → 2/2 |
| Separate retention questions | 3/4 → 3/4 | 4/4 → 4/4 |

The 1B candidate failed confirmation and was rejected. A fresh process explicitly reloaded the staged 4B adapter and reproduced all ten recorded candidate tokens. Adding a repeated instruction prefix reduced 4B retention to 1/4 for both versions. The numbers above use no added prefix. Neither update was promoted. [Gemma reproduction instructions](../../docs/GEMMA3.md#reproduce) cover the original checkpoints, CUDA build and restart test.

## 2. Did fixing Qwen's regressions preserve the gains?

We compared Qwen2.5-Coder 0.5B Q4_K_M with two standalone experimental checkpoints. R2 modified attention weights. R3b reverted selected changes to recover eight known failures on an earlier development panel. The results below come from a separate 320-trial panel excluded from the repair. Researchers had examined this panel previously, so it is **historical evaluation**, with repeated tasks under four context configurations.

| Panel | Original | R2 | R3b | Gains / losses from R2 to R3b |
|---|---:|---:|---:|---:|
| Quantity relationships | 2/128 | 110/128 | 104/128 | +2 / −8 |
| Controls | 111/192 | 159/192 | 161/192 | +4 / −2 |
| Combined | 113/320 | 269/320 | 265/320 | +6 / −10 |

Relative to the original, R3b gained 153 and lost one. Relative to R2, R3b lost more than it gained. These different baselines answer different questions. The eight repaired development cases are outside the table.

Each trial used greedy Metal generation with INT4 KV and a 32-token first-line limit. The [grader](../../experiments/head_score.py) compares parsed polynomial coefficients and checks substitutions. [Recorded grades](relations.csv) use the prefix identifier and zero-based trial index. The [automatic repair report](../../docs/PHASE_B_REPAIR.md) describes the artifacts needed for replay.

## 3. Did Qwen learn operation order in code?

This separate experiment starts from the same original Qwen. Prior and ordered are two alternative fits from that original. They are independent of R2 and R3b. The tasks exercise string operations, including cases where switching the order changes the expected answer.

| Coding panel | Original | Prior fit | Ordered fit |
|---|---:|---:|---:|
| Previously evaluated | 4/52 | 15/52 | 13/52 |
| Fresh cases | 0/20 | 0/20 | 1/20 |
| Main total | 4/72 | 15/72 | 14/72 |
| Practiced combinations, separate | 0/4 | 2/4 | 4/4 |

The ordered fit passed all four practiced combinations. Only one fresh case passed and no fresh pair passed in both directions. Against the prior fit it gained two main cases and lost three. The controller withheld the update. [Recorded grades](coding.csv) use panel and case together as the identifier. [Coding session methods](../../docs/CODING_SESSIONS.md) describe the behavioral tests.

## Evidence and limitations

[Checkpoint and adapter identities](identities.csv) distinguish the experimental variants. The [exporter](export.py) derives the public CSVs from the local research archive. It requires the original run files, which are excluded from source control. The [scorer](score.py) operates independently of that archive.

The three experiments have different tasks, scoring rules and model versions. Combining them into a single improvement percentage would hide those differences. None establishes a general intelligence score or guarantees that other skills survived.
