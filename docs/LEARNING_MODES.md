# SLIE.cpp learning modes

Public fact authority separates temporary context approval from permission to learn immutable integer facts. The original Qwen test reached training readiness and checked withdrawal before fitting.

Intake audit covers public task authorization, required provider fields and synthetic privacy tests. Private traffic stays excluded.

Model inspection and protected learning preserved the measured earlier answers in the original Qwen trial. The controller rejected the adapter because neither held-out set gained a correct answer.

The opt-in [learning runtime](LEARNING_RUNTIME.md) connects authorized local completion responses to a trusted background worker. Chat and authenticated multi-tenant traffic remain excluded.

The optional per-skill review flags regressions and missing positive controls during offline evaluation. Serving defaults are unchanged.

The [local deployment controller](DEPLOYMENT.md) implements these controls for CPU and Metal output adapters with host-supplied consent, verifier and evaluator data. The current [native engine](../README.md) supports read-only inference and loss diagnostics. Scoring and ordinary HTTP requests do not collect training data or update weights. An offline numerical test fits temporary adapters on synthetic examples without saving or serving them. The local trainer fits operator-supplied inputs offline and writes new candidate files. The controller invokes the trainer in a separate process. Standalone operator commands run outside the serving modes. The operator trial tests verified synthetic repairs and rejects regression. The separate Python repair experiment writes local run logs independently of this design.

Final-block CPU training uses the same controller modes with explicit replay and a separate trainer.

## Choose a mode

All five modes serve the selected model version. Learning is opt-in per deployment and data scope. An ordinary inference request cannot raise the configured permissions.

| Mode | Collect eligible experiences | Train a candidate | Deploy after validation |
|---|---|---|---|
| `off` (default) | No | Disabled | Disabled |
| `observe` | Yes | Disabled | Disabled |
| `manual` | Yes | Operator starts each job | Operator approves each candidate |
| `assisted` | Yes | Automatic within budget | Operator approves each candidate |
| `auto` | Yes | Automatic within budget | Automatic staged rollout |

For example, a coding team could use `observe` to review test failures, switch to `manual` for a first training run, then use `assisted` to review new candidates each morning. A team that wants every release reviewed can stay in `assisted` indefinitely.

## What counts as evidence

Project constants require operator-reviewed observations from two configured sources. Retrieval and updates are disabled in off, observe and paused states.

Synthetic bitwise repairs use fixed examples. The snapshot lesson verifies a counterexample without running generated code. Ordinary HTTP traffic cannot invoke them.

The knowledge intake design separates current checks from proposed secret filtering, source-backed facts and skill trials. The host currently supplies the redaction and verification decisions.

- Collect only permitted examples within the configured domain, tenant and retention period. Remove secrets and duplicates. Shared training requires explicit authorization for that scope.
- Treat user feedback, model confidence and failed tests as signals for investigation. Require independent verification before training. For a coding repair, reproduce the failure and run the fix against protected tests in an isolated worker. Keep final evaluation tasks separate.
- Keep changing facts in source-backed memory with timestamps and expiry. A model-generated assertion alone cannot authorize a weight update.
- Train outside the serving process. Respect memory and compute limits. Defer work when serving needs the resources.
- Require gains on unseen tasks and check prior skills, latency and memory against declared limits. Missing evidence or failed checks block promotion even with operator approval. Use a staged release and roll back if monitored limits are breached. Optional [runtime checks](DEPLOYMENT.md) can withhold canary traffic and roll back live adapters. They do not authorize training or replace independent evaluation.

## Changing modes while serving

Apply changes at the deployment boundary. Recheck current permissions when collecting data, starting a job and promoting a candidate. Record mode changes and decisions without copying private prompts into audit logs.

| Action | Expected behavior |
|---|---|
| Switch to `off` | Stop collection immediately, stop training at a safe boundary, block pending promotions and keep the last approved serving version. |
| Switch to `observe` | Continue permitted collection, stop training at a safe boundary and block promotions. |
| Reduce automation | Cancel queued automatic starts that now need authorization. Require fresh approval for pending releases. |
| Pause training | Keep the selected mode and eligible queue. Suspend training and promotions. Collection follows the mode. |
| Resume training | Recheck mode, consent, expiry and resource limits. Resume only eligible work. |
| Enable more automation | Require explicit operator selection. Revalidate pending candidates before any rollout. Never automatically replay old data without checking its permitted use. |
| Select base or roll back | Route new sessions to the selected checkpoint. Existing sessions keep their pinned version and cache until completion. |
| Delete experiences | Apply the data retention and deletion policy separately. Deleting records does not reverse prior weight updates. |

For a consolidated checkpoint, selecting the original base requires retaining that checkpoint. Consolidation and export remain separate operator actions in every mode.

## Controller acceptance checks

The [test suite](DEPLOYMENT.md) exercises these controls with synthetic approval and verification signals. Independent production verification remains open.

1. Start without a mode setting. Verify no learning records, training workers or learning buffers are created.
2. Submit a verified repair in each mode and check the collection, training and promotion decisions against the table.
3. Disable learning during a training run and during a pending rollout. Confirm no late candidate becomes active and ongoing generations finish on the same version.
4. Attempt cross-tenant reuse, expired data replay and promotion after a failed regression check. Verify each is blocked, including in `auto`.

## Local proof intake

Select the local controller policy when starting the Python server. This example enables observation for an operator-approved file of proposals.

```sh
PYTHONPATH=python .venv/bin/python -m slie_cpp.server models/qwen.gguf \
  --learning-mode observe --proof-cli build-base-debug/slie \
  --consented-claims runs/seal-01/example.json
```

The operator must supply the trusted executable and explicitly consented file. Supplying the file authorizes local use for one hour. The input is limited to 64 KiB and 128 proposals. The server skips duplicates, unknown claims and unproved proposals. It does not add a public training endpoint. Authenticated multi-tenant serving retains its frozen-engine restriction. A host application can call `Deployment.collect_claim` on a separate operator thread with the deployment scope, consent, expiry and separate shared consent. Only the host sets these parameters. Never accept a client-supplied Repair, verifier, model path or command.

All five settings use the same evidence checks. The default off mode declines intake. Observe collects in memory. Manual needs an explicit fit request. Assisted and auto enqueue verified repairs for a host-configured LearningWorker. The standalone HTTP launcher can load an operator-supplied runtime with `--learning-provider MODULE:FACTORY`. This provider path is separate from file claim intake. The host supplies the worker and release evaluator. Selecting auto alone cannot publish a checkpoint or cause training in the launcher. The pre-existing trusted Repair API remains a privileged host interface.

The [first proof checker](../python/slie_cpp/proof_intake.py) accepts a closed JSON proposal like this one.

```json
{"kind":"constant_acceleration","acceleration":6,"velocity":2,"quadratic":3}
```

The claim assumes an initial position of zero and a constant acceleration. For the polynomial x(t) = kt² + vt, the initial velocity is v and the second derivative is 2k. SLIE requires that identity and bounded integer coefficients. Only a canonical prompt and the independently computed coefficient can enter the training queue. Two deterministic runs against the frozen checkpoint must reproduce the same wrong integer. The controller rechecks authorization and checkpoint identity before collection. Prose, asserted verification flags, executable code, arbitrary scientific claims and news do not qualify. A proof under assumptions provides no evidence that a real-world observation or discovery happened.

In the native trial the false rename and incorrectly calculated coefficient were skipped. A correctly proposed coefficient reproduced an error and produced an offline candidate adapter. The first answer changed from 1 to 3 on that exact question. The auxiliary adapter has no broad retention evaluation or deployment approval. It is separate from the fictional knowledge GGUF experiment.
