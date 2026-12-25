# Can a language model learn while serving users?

[Original and updated models](../benchmarks/learning/README.md) · [Recompute scores](../benchmarks/learning/score.py)

[Documentation](README.md) · [Release checks](../CONTRIBUTING.md)

SLIE.cpp began with a practical question. When a coding model makes a mistake, tries again and eventually passes the tests, can the next request benefit from that experience after a restart? Can other users keep working safely while the model changes?

We built a C++20 inference engine, a neural debugger and a controller that can propose and evaluate weight updates. **A small Gemma 3 4B experiment completed the path from a verified correction to a staged adapter and successful reload.** The corresponding 1B update failed an independent check. Across the broader Qwen experiments, some edits helped unseen tasks and also broke earlier successes. Reliable continuous learning across arbitrary tasks remains open.

## What would count as learning?

Consider a function that should remove a prefix and then capitalize the result. A test suite can check the output. A second task can rename the function, change its inputs or reverse the order. If the model only succeeds when the name hints at the answer, we have weak evidence that it learned the rule.

We separated four questions throughout the project.

1. **Repair** — Does the model now solve the failure that triggered training?
2. **Transfer** — Does it handle an independently held-out variation on the first attempt?
3. **Retention** — Which individual answers that were correct before the edit became wrong?
4. **Persistence** — Can a fresh process reproduce the behavior using the saved weights or adapter?

A shared prefix can change what the model sees. For cache correctness we compare identical text with reuse enabled and disabled. For robustness we change the text itself. For weight learning we also test without supplying the answer through retrieval, a response selector or a checker at generation time. Verification can still be essential to approve a lesson and grade an experiment.

## How the system evolved

### 1. Build a reference engine we can inspect

We started with a memory-mapped GGUF reader, tensor inspection and a dense Qwen2 CPU implementation. That let us compare embeddings, normalization, query/key/value projections, attention and output scores at individual steps. The original small test model was Qwen2.5-Coder 0.5B. Its size made repeated interventions feasible.

We then added Metal and CUDA execution, batching, streaming and a bounded cache for attention keys and values. Shared pages hold an approved public prefix. Private continuations stay separate. A cache saves repeated computation. A learned adapter changes the model's outputs and can survive a restart. These have different lifetimes and privacy requirements.

See native milestones, [shared cache](SHARED_CACHE.md) and [tenant isolation](TENANT_SOAK.md).

### 2. Find out why a correct answer disappeared

The [books and folders experiment](BASE_DEBUGGER.md) asked Qwen to triple a combined count. It produced `folders * books * 3`. A clearer wording worked. The debugger compared the internal activations on the two prompts and intervened during generation.

| Intervention | Expression generated |
|---|---|
| Original failing prompt | `folders * books * 3` |
| Change the activation after block 16 attention at the return token | `3 * folders + books` |
| Also intervene at block 15, head 8, three generated tokens later | `3 * (folders + books)` |

The first intervention changed the opening decision. The second fixed the grouping. This gave evidence of two sensitive decisions in one generation. It did not locate a unique place where the model stores arithmetic. The successful intervention also depended on a known better example, so the next question was whether a saved edit could work unaided.

### 3. Move from an intervention to a permanent edit

[Qwen R2](BAKED_HEADS.md) was an experimental checkpoint with changes to query, value and attention output matrices in blocks 17–20. [R3b](HEAD_GUARD.md) reverted a small subset of those changes to restore eight known losses. These are experiment labels for variants of the same original Qwen.

| Experiment | What we learned |
|---|---|
| A and [B](PHASE_B_REPAIR.md) | We first replayed saved artifacts. Then the debugger found the eight losses among 1,334 paired trials and independently rediscovered the R3b repair without the saved mask. It reverted 16,477 of 6,881,280 changed coordinates. |
| C and D | We ranked 168 attention and feed-forward matrices across 24 blocks using teaching and retention gradients, then combined automatic selection with repair. This removed the need to prescribe blocks 17–20 in that experiment. |
| E and F | We checked what else relied on a proposed reversion and tested joint corrections that protected complete answer paths. |
| G, H and I | Fresh problems exposed losses hidden by the known checks. We tested whether protecting shared token choices could preserve more gains. |
| [J](PHASE_J_TRANSFER.md) | We used the previous failures as teaching material and created a fresh test to distinguish repair from transfer. |

Phase J gives the clearest example of why we report both gains and losses.

| Qwen evaluation | Before, phase I | After, phase J | Newly correct | Newly wrong |
|---|---:|---:|---:|---:|
| Previously examined trials | 1,736/2,038 | 1,848/2,038 | 112 | 0 |
| Fresh prompts without prefix | 29/64 | 36/64 | 9 | 2 |
| Same fresh prompts with catalog prefix | 33/64 | 41/64 | 9 | 1 |

The fresh evaluation used 64 distinct prompts in two contexts. The net gain of 15 trials hid three lost answers. Once the team used a failure to guide a repair, that prompt became part of development. Only a new panel could measure fresh transfer.

### 4. Bring the experiment closer to normal usage

In [local coding sessions](CODING_SESSIONS.md), a trusted host supplied a behavioral checker. The model generated possible solutions. The controller reproduced a failure, checked candidate solutions on separate cases and retained a bounded set of examples. This path could discover a correction without registering the desired completion in advance.

The operation-order candidate passed all four practiced combinations. On the main 72-case panel it scored 14, compared with 15 for the previous candidate and four for the original. It gained two answers and lost three relative to the previous candidate. No fresh pair passed in both orders. The controller withheld the update.

This result changed what we measure. A model can improve on familiar function names while missing what the operations do. We now need tests that separate the name, the inputs and the order. A similar problem appeared across domains when a coding edit affected translation.

### 5. Test the same controller on another architecture

The [Gemma 3 experiment](GEMMA3.md) ran both instruction-tuned Q8_0 text checkpoints on an RTX 4090. SLIE read their dimensions from GGUF and applied Gemma-specific operations such as head normalization and alternating local and global attention. Both sizes used the same controller and selection method. Supporting a new family still requires implementing and validating its operations.

The lesson supplied a trusted fictional fact, “The flag of Nivora is blue.” Both originals started their answer with “ a”. A CPU worker fit a rank-one output adapter while CUDA handled inference. A separate CUDA replica evaluated it. The layer traces independently checked numerical agreement with CPU. The controller selected output coefficients for this trial.

| Check | Gemma 3 1B | Gemma 3 4B |
|---|---:|---:|
| Greedy tokens matching llama.cpp across five prompts | 40/40 | 40/40 |
| Selected output coefficients | 594 | 1,474 |
| Correct on the original lesson | 1/1 | 1/1 |
| Correct on held-out rewordings | 1/2 | 2/2 |
| Independent confirmation | Failed | Passed |
| Retention before → after | 3/4 → 3/4 | 4/4 → 4/4 |
| Controller decision | Rejected | Staged locally |

The 4B candidate initially exceeded the 4 GiB serving-process memory limit. Releasing completed mapped pages during upload and checksum verification reduced peak resident memory from 4.19 to 0.97 GiB with identical adapter content. This measurement excludes GPU memory and the training subprocess.

After a fresh start, explicitly loading the staged 4B adapter reproduced all ten recorded candidate first tokens. Sharing identical prefix text changed no tested answers. Adding a repeated instruction prefix reduced 4B retention to one correct answer out of four for both the original and the candidate. That distinction matters when diagnosing a failure. Neither candidate was promoted to general service.

The trial covered **one supplied fact, one-token answers and four independent retention questions**. It demonstrated persistence under controlled conditions. The earlier coding experiment asked a different question about discovering a rule from behavior. Combining both capabilities reliably is a remaining research goal.

## What happens while users are being served?

The following diagram shows the trusted local controller. A host application supplies the evidence needed for a decision. Each serving request remains attached to its selected version while it runs.

```mermaid
flowchart TD
    A[Request] --> B[Select a serving version]
    B --> C[Generate and return the response]
    C --> D{Learning enabled and request eligible?}
    D -->|No| E[End with no training]
    D -->|Yes| F[Check scope, consent and evidence]
    F --> G{Failure reproduced and correction verified?}
    G -->|No| H[Withhold]
    G -->|Yes| I[Fit a separate candidate within budget]
    I --> J[Evaluate transfer, retention and resource use]
    J --> K{Checks and required approvals passed?}
    K -->|No| H
    K -->|Yes| L[Stage for limited traffic]
    L --> M{Canary evidence acceptable?}
    M -->|No| N[Roll back]
    M -->|Yes| O[Promote for subsequent requests]
```

[Learning modes](LEARNING_MODES.md) control how far this process can go. The default `off` serves only. `observe` can collect eligible evidence. `manual` requires a person to start fitting and approve deployment. `assisted` can fit automatically and waits for approval. `auto` permits staged rollout after the checks pass. Specific experimental paths implement subsets of these modes.

The [registered-task runtime](LEARNING_RUNTIME.md) excludes ordinary chat and authenticated multi-tenant requests. The [coding session controller](CODING_SESSIONS.md) runs separately on approved public work. A user assertion alone cannot establish a new fact. The fact authority experiment distinguishes temporary permission to use information from permission to change weights. Its narrow integer checks rely on the host to establish source identity and independence. A model's confidence cannot supply that evidence.

## How fast was serving?

We measured prompt processing and generation separately because a fast stream can still take a long time to start. The following numbers measure **aggregate generated tokens per second including prompt work**. On one RTX 4090, eight simultaneous requests each supplied 8,192 input tokens and generated 32 tokens. Each number is the median of three measured batches after warm-up.

| Qwen2.5-Coder 0.5B workload | SLIE with FP16 KV | llama.cpp | vLLM | SGLang |
|---|---:|---:|---:|---:|
| Q4 | 103.97 | 196.56 | 67.65 | 67.62 |
| FP16 | 127.80 | 204.75 | 323.26 | 315.91 |

The ranking changed with weight format. The [full benchmark](CUDA_EIGHT.md) records engine configurations, first-text latency, cache formats and accuracy checks. Inputs were synthetic with repetitive continuations and no configured shared prefix. These measurements do not predict capacity for a production user population.

For this Qwen model, reducing KV storage from FP32 to FP16 halved a 73,728-slot arena from 1,728 to 864 MiB. Model weights and workspace consume additional memory. Total cache slots are a pool across requests. Each sequence still has its own context limit.

## How to read the results

| Claim to check | Evidence and reproduction path | Main limitation |
|---|---|---|
| Did a particular intervention change the answer? | [Base debugger](BASE_DEBUGGER.md) and [probe code](../experiments/debug_base.py) | A sensitive activation can serve several abilities. |
| Could SLIE find the rollback itself? | [Phase B reproduction](PHASE_B_REPAIR.md#reproduction) and [repair algorithm](../python/slie_cpp/regression_repair.py) | Requires historical R2 deltas and earlier scored trials. |
| Did a repair transfer? | [Phase J panel definitions](PHASE_J_TRANSFER.md) and [coding session experiments](CODING_SESSIONS.md) | Inspect the per-example losses and which prompts informed training. |
| Does the second architecture work? | [Gemma build and reproduction](GEMMA3.md#reproduce), [parity test](../benchmarks/gemma_parity.py), [controller run](../experiments/dense_transfer.py) and [restart test](../experiments/dense_restart.py) | Requires the pinned GGUFs, CUDA and an independent llama.cpp build. |
| Can a deployment recover? | Request handoff and restart journal | The failure drills cover specific local paths. |

Record the checkpoint and adapter digests, backend, weight and cache formats, exact inputs, prefix policy and grading rules when comparing runs. Compare matched prompts before and after each update. Report both directions of change and keep rejected candidates in the research record. Historical local artifacts are excluded from the source tree.

## What remains unresolved

1. **Learning from use.** Demonstrate a complete sequence from independently verified coding behavior to an update that passes renamed and reversed tasks after restart. Predeclare the test set and keep it out of training and candidate selection.
2. **Retention over time.** Teach several skills in different orders under fixed storage and replay budgets. Measure regressions across coding, translation, instruction following and unrelated knowledge after every update.
3. **Safe operation.** Validate the boundaries around approved data, tenant isolation, failure recovery and rollback under sustained traffic before enabling broader use.
4. **Portability and performance.** Repeat numerical and serving tests on additional hardware and architectures. Each new family needs its own validation.

The [readiness review](PRODUCTION_READINESS.md) describes the engineering checks. The current evidence supports a local research preview with learning disabled by default. The strongest learning result is a bounded demonstration on a particular model and task.
