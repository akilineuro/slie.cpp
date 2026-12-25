# Learning from a local coding session

> Historical experiment. The [public comparison](../benchmarks/learning/README.md) can be scored independently. Full replay needs local research artifacts.

**Decision — withhold the experimental candidate.** The original Qwen2.5-Coder 0.5B GGUF remains unchanged. Session, fit, evaluation and decision are local artifacts.

## What changed

The Python host can use [SessionController](../python/slie_cpp/session_learning.py) on a dedicated SLIE engine replica for explicitly public work in one scope. The trusted host supplies a prompt and a behavioral checker. There is no canonical completion to register. The existing [registered-task path](LEARNING_RUNTIME.md), HTTP service and serving defaults are unchanged. The local controller supports off, observe and assisted modes. No client can turn it on through this experiment.

The controller checks scope and screens for credential markers, generates a completion, checks it and offers bounded retries on failures. It alternates feedback with independent samples. A proposed repair must pass a separate confirmation suite and the original greedy failure must reproduce before fitting. First-pass successes provide protection. Missing proof, an absent guard or an absent repair prevents fitting. A session keeps at most eight prompt records by default, evicts oldest entries, and clears its evidence on handoff or exit from finish. The worker caps training at 256 token decisions and 32 tokens per continuation. These are session bounds. They do not establish constant lifetime checkpoint storage or protection of all past skills.

The [local Metal worker](../python/slie_cpp/session_fit.py) derives the final feed-forward projection from the loaded Qwen layout. It uses the existing native capture and export tools and constrained solver. The site family is a design choice. The worker uses a temporary decoded checkpoint and captured states, removes temporary files and writes a separate candidate. A trusted host schedules it on a background thread. No historic examples, prior trained models or prior assessment panels enter this trial.

## Coding trial

The [driver](../experiments/coding_session.py) simulates a local Python development session backporting str.removeprefix and str.removesuffix to Python 3.8. It builds signatures and task descriptions from standard library metadata. A [restricted interpreter](../python/slie_cpp/string_compat.py) checks one-line return expressions without executing arbitrary model code. It compares behavior against the installed Python methods on generated short strings and separately seeded inputs. The host specified the task family and checker. No solution, demonstration, prepared input/output pair or manual correction was supplied. Finite checks are evidence, not proof of universal correctness.

An observation preflight exposed repetitive feedback and insufficient Unicode coverage. The final run alternated sampled completions with feedback and broadened the checks. Qwen found a passing prefix expression on attempt three. All ten suffix attempts failed. Four successful string operations from the session provided protection. Two other checks, title and casefold, did not pass. Only the prefix correction and four successes entered the worker, totaling 26 decisions. A foreground request passed while the background job was outstanding. This is a concurrency smoke test only.

The host closed the serving handles and independently loaded original and candidate models. Greedy evaluation used no retries or answer routing. The original passed 4/24 and the candidate passed 5/24. All four earlier passes survived. The exact prefix prompt improved. Neither checkpoint passed any of the eight renamed prefix prompts or eight suffix variants. The gate requires repair, no observed losses and a gain on a renamed version of a repaired task. No promotion occurred. This is evidence of a narrow prompt-specific correction, with no demonstrated transfer.

## Reproduce

Use a new output directory, the original local model and the existing MLX environment and native Metal build.

```sh
source runs/retention-01/env
cmake --build build-context --target slie-phase-f-capture slie-attention-weights slie
"$py" -m experiments.coding_session runs/my-local-session
"$py" -m unittest test_session_learning test_constrained_repair
.venv/bin/python -m unittest test_learning_runtime
```

This path is for trusted public inputs only. Credential screening cannot certify arbitrary private data as safe to learn. No general repository observer, unrestricted program execution, multi-tenant learning or automatic deployment is enabled.

A second clean reload reproduced all paired scores after tightening syntax checks. Only one of 291 tensor payloads changed. Exporting that projection in FP32 increased the file size by 14,981,120 bytes with no new parameters. The session and solver tests and registered runtime tests passed in their respective environments.

## Extracting a conditional rule from a repair

The [second driver](../experiments/principle_session.py) starts from the original GGUF and calls the [rule extractor](../python/slie_cpp/principles.py) inside the assisted session worker. This first implementation supports verified two-argument Python string expressions with a conditional and no literals. It reconstructs the trusted public contract, normalizes a negated condition by exchanging branches, and checks whether either branch alone, reversed branches, or exchanged arguments still pass development tests. If any shortcut passes, it declines extraction. Failing these probes is evidence on finite tests only.

The session produced one successful repair in three attempts. The rule checks whether the first argument starts with the second, slices off its length on a match and otherwise returns the input. SLIE rebound argument roles and generated eight additional signatures, checking each against development and confirmation cases. The fit counts nine repair rows from one solution, four observed guards and 130 token decisions. No hand-written completion, prior checkpoint or holdout entered fitting. The host defines the supported grammar and transformations. The experiment changes both solution normalization and training coverage, so it cannot isolate their effects.

After freezing weights, each model generated one greedy answer per prompt. The checker only scored outputs. Suffix removal was absent from the new session. The earlier direct session attempted it without a verified repair. The twelve new tasks compose either removal with each of six unary methods. These are small generated compatibility problems.

| Tasks | Original | Direct | Rule |
|---|---:|---:|---:|
| Unary operations | 4/6 | 4/6 | 4/6 |
| Original prefix task | 0/1 | 1/1 | 1/1 |
| New receiver name | 0/4 | 0/4 | 4/4 |
| New receiver and function names | 0/4 | 0/4 | 0/4 |
| Suffix including variants | 0/9 | 0/9 | 0/9 |
| Compositions | 0/12 | 0/12 | 0/12 |
| Total | 4/36 | 5/36 | 9/36 |

The gate requires the exact repair, retention of earlier passes and a gain on the canonical suffix task or a composition. It withheld the candidate. Transfer was limited to receiver renaming. Four retained passes are insufficient to assess broad forgetting.

To reproduce with the previous local direct checkpoint present, use the environment above and a fresh destination.

```sh
"$py" -m experiments.principle_session runs/my-rule-session
"$py" -m unittest test_principles test_session_learning test_constrained_repair
```

## Paired function names and composition

The [name probe](../experiments/name_debug.py) changed only the function identifier across four previously tested pairs. After one shared receiver token the previous candidate diverged on slicing versus replacement. In the Metal traces, the mean slice-minus-replacement logit margin was +0.50 versus −3.27 for original Qwen and +2.50 versus −0.94 for the previous candidate. The prior edit helped both groups but left replacement ahead on all four renamed prompts. Global replacement can delete internal occurrences. These two-token comparisons locate a decision in the final readout. They cannot identify the earliest causal layer or account for every other token. Renaming also changes tokenization.

The [session worker](../python/slie_cpp/rule_transfer.py) extracted the conditional from a fresh original-model repair. It generated three sets of three function names and substituted the conditional into two other independently verified session solutions, each with two names. It rechecked every derived expression. The [optional solver mode](../python/slie_cpp/session_fit.py) ties corrections for identical answer sequences at corresponding positions using the weakest current target margin. Four earlier successes remained protected. The fit used 194 decisions and one new standalone GGUF. Both the examples and optimization changed, so this comparison cannot isolate the contribution of each.

All models were reloaded for greedy single attempts, scored afterward. Lowercase and uppercase after removal were practiced and excluded from the panel. Both passed separately on the new candidate. The first five rows reuse prior diagnostic tasks, including the exact repair and guards. The composition rows exclude all practiced pairs. The last two rows are fresh prompts.

| Tasks | Original | Previous | Paired |
|---|---:|---:|---:|
| Unary and exact prefix | 4/7 | 5/7 | 5/7 |
| Receiver renamed | 0/4 | 4/4 | 4/4 |
| Both renamed | 0/4 | 0/4 | 2/4 |
| Suffix and variants | 0/9 | 0/9 | 0/9 |
| Removal then unseen outer operation pairs | 0/10 | 0/10 | 4/10 |
| Unary operation then removal | 0/12 | 0/12 | 0/12 |
| Neutral identifiers, paired descriptions | 0/8 | 0/8 | 0/8 |
| Total | 4/54 | 9/54 | 15/54 |

The four gains combined prefix removal with capitalize, swapcase, title and casefold. All used familiar naming structure. No paired suffix or reversed-order tasks passed. The evidence supports narrow transfer within one pattern. The raw gate marks the candidate ready for review against the original and withholds against the previous model. Its recovery criterion requires a newly corrected exact prefix task that the previous model already passed. Neither comparison lost a pass. No deployment occurred.

To reproduce from the existing environment and previous checkpoint, choose a fresh directory.

```sh
source runs/retention-01/env
mkdir runs/my-transfer
"$py" -m experiments.name_debug runs/my-transfer
"$py" -m experiments.transfer_session runs/my-transfer
"$py" -m unittest test_rule_transfer test_principles test_session_learning test_constrained_repair
```

## Learning both orders from verified code

The [order debugger](../experiments/order_debug.py) compared identifiers independently and held the function name fixed while changing instruction order. It constructed reference paths from verified outputs of the previous candidate. The capture shows target token margins against the best alternative in the final readout. The original and previous models are labeled parent and prior. A negative value on a forced path is a diagnostic signal. Equivalent code and different token endings are possible, so behavioral tests determine success.

With receiver text, changing only prefix to arg caused both function names to switch from a startswith condition to membership anywhere. The first negative target margin moved to the seventh token, −1.21 and −2.02. With the fixed alias fn, three of four reversed transformations began with the right method, then diverged at the third token. For lower the model used global replacement on the transformed string. For upper and capitalize it omitted the slice. Swapcase diverged earlier. This locates output decisions without identifying a causal internal layer.

The [ordered worker](../python/slie_cpp/rule_transfer.py) started from original Qwen and built programs by substituting each verified expression into the other. In reverse order the transformed input feeds the test, slice and fallback. Each pair must pass its own contract and fail the opposite one. The neutral pair has one signature and two instructions. The batch used two available unary successes, lower and upper, in both orders. Four guards and twelve repair rows consumed 201 token decisions. Neither diagnostic outputs nor manually written solutions entered training. This bounded batch changes the mix of name variants relative to the prior run. It cannot isolate the effect of training order alone.

All three GGUFs were loaded separately and evaluated with greedy single attempts. Four named practice combinations are scored separately. Both lower and upper in both directions were excluded from the main combination panel. The first 52 prompts reuse previous evaluations, including the original repair and guards. The final 20 are new. The neutral composition tests use the same function signature in each direction. The whitespace tasks use standard library documentation and default strip, lstrip and rstrip behavior. Evaluation inputs distinguish orders on 18, 14 and 6 cases respectively.

| Tasks | Original | Previous | Ordered |
|---|---:|---:|---:|
| Unary and exact prefix | 4/7 | 5/7 | 5/7 |
| Renamed prefix tasks | 0/8 | 6/8 | 5/8 |
| Suffix and variants | 0/9 | 0/9 | 0/9 |
| Neutral single removals | 0/8 | 0/8 | 1/8 |
| Removal first, named | 0/10 | 4/10 | 2/10 |
| Removal last, named | 0/10 | 0/10 | 0/10 |
| Fresh neutral case transformations | 0/8 | 0/8 | 1/8 |
| Fresh whitespace transformations | 0/12 | 0/12 | 0/12 |
| Main panel | 4/72 | 15/72 | 14/72 |
| Separate practiced combinations | 0/4 | 2/4 | 4/4 |

The decision withheld the candidate. No fresh pair passed both ways. Two new passes came with three regressions relative to the previous candidate. The original checkpoint and serving defaults remain unchanged. This trial tests small local string expressions only.

Reproduce with the existing environment, prior checkpoint and an empty destination.

```sh
source runs/retention-01/env
mkdir runs/my-order
"$py" -m experiments.order_debug runs/my-order
"$py" -m experiments.transfer_session runs/my-order --ordered
"$py" -m unittest test_rule_transfer test_principles test_session_learning test_constrained_repair
```
