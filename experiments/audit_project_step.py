"""Verify parent-relative factor invariants and compare generations against prior successes."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

from project_step import settings, payload, PREVIOUS, OLD, SOURCE, SEEDS, b, check, t, read
from audit_replay_swaps import evaluate, extra, compare, outcomes, memory


def factors(parent, child, fit, data, epochs, protection):
    for raw in (parent, child):
        check(raw[:8] == b"SLIEOUT1" and raw[-32:] == sha256(raw[:-32]).digest(), "adapter integrity")
    width, vocab, rank, alpha = struct.unpack_from("<IIIf", parent, 8)
    check(rank == alpha == 4 and parent[:56] == child[:56] and
          len(parent) == len(child) == 152+4*rank*(width+vocab), "factor shape")
    split = 120+4*rank*width
    check(parent[120:split] != child[120:split] and parent[split:-32] == child[split:-32],
          "unexpected factor change")
    check(parent[-32:] == child[88:120] and fit["parent_id"] == parent[-32:].hex()
          and fit["adapter_id"] == child[-32:].hex(), "lineage mismatch")
    desc = f"project-v1/{protection}/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs{epochs}\n"
    original = sha256((desc+data).encode()).hexdigest()
    recipe = f'project-step-v1/freeze-b/1e-5/top1/{fit["parent_id"]}/{original}'
    check(sha256(recipe.encode()).digest() == child[56:88] and child[56:88].hex() == fit["recipe_id"],
          "recipe mismatch")
    check(0 <= float(fit["max_protected_logit_drift"]) <= float(fit["peak_step_drift"]) <= 1e-5
          and int(fit["protected_top1_changes"]) == 0 and 1 <= int(fit["steps"]) <= epochs,
          "step constraints")
    return vocab


def rescore(raw, rows, repairs, fit, vocab):
    lines = iter(raw.splitlines())
    check(next(lines).split() == "row position adapter target predicted nll piece_hex".split(), "header")
    loss = [[], []]
    drift = []
    for i, (start, *tokens) in enumerate(rows):
        for pos in range(start, len(tokens)):
            pair = []
            for key in ("base", fit["parent_id"], fit["adapter_id"]):
                fields = next(lines).split("\t")
                check(len(fields) == 7 and fields[:4] == [str(i), str(pos), key, str(tokens[pos])],
                      "row mismatch")
                winner, nll = int(fields[4]), float(fields[5])
                check(0 <= winner < vocab and 0 <= nll < math.inf, "invalid score")
                if key != "base":
                    pair.append((winner, nll))
            if i < repairs:
                for values, (_, nll) in zip(loss, pair):
                    values.append(nll)
            else:
                check(pair[0][0] == pair[1][0], "replay winner changed")
                drift.append(abs(pair[0][1]-pair[1][1]))
    check(next(lines, None) is None and len(drift) == int(fit["protected_targets"]) and
          0 < int(fit["protected_rank"]) <= len(drift) and len(loss[0]) == int(fit["targets"])
          and len(rows) == int(fit["examples"]), "invalid coverage")
    means = [sum(v)/len(v) for v in loss]
    check(means[1] < means[0] and all(abs(v-float(fit[k])) < 1e-9 for v,k in
          zip(means, ("initial_nll", "training_nll"))), "training loss mismatch")
    check(max(drift) <= 2e-5, "replay loss drift")
    return means, max(drift)


def audit(root, seed):
    folder = root/str(seed)
    spec = settings(seed)
    check(read(folder/"plan.json") == json.loads(json.dumps(spec)), "changed inputs")
    prior = spec["prior"]
    src = prior["source"]
    parent = SOURCE/str(seed)/"redirect.slie"
    child = folder/"child.slie"
    fit = read(folder/"fit.json")
    vocab = factors(parent.read_bytes(), child.read_bytes(), fit, payload(spec), spec["epochs"], 16)
    means, delta = rescore((folder/"scores.tsv").read_text(), b.encode(src), len(src["repairs"]), fit, vocab)
    saved = read(folder/"result.json")
    check(t.digest(child) == saved["digest"], "child mismatch")
    old = read(SOURCE/str(seed)/"result.json")
    check(t.digest(parent) == old["digest"] and old["fit"]["adapter_id"] == fit["parent_id"], "parent mismatch")
    panel = read(b.BLIND/f"{seed}.json")
    previous = dict(old, blind=panel["siblings"], after=read(OLD/str(seed)/"bounded"/"result.json")["before"],
                    probe=read(PREVIOUS/str(seed)/"before.json")["answers"])
    before, swap0 = evaluate(prior, previous)
    after, swap1 = evaluate(prior, saved)
    initial = outcomes(read(b.ROOT/str(seed)/"0.json")["answers"], src["source"]["banks"])
    initial["panel"] = extra(src["prior"]["tasks"], panel["parent"])
    changes = {k: compare(v,after[k]) for k,v in before.items()}
    cpu = extra(src["source"]["banks"]["second"], saved["cpu"])
    held = [extra(spec["held"], saved[k]) for k in ("previous", "held")]
    return dict(seed=seed, steps=int(fit["steps"]), train=means, max_replay_nll_delta=delta,
                second=[sum(before["second"]), sum(after["second"])], cpu=sum(cpu),
                backend_disagreements=sum(a!=v for a,v in zip(cpu, after["second"], strict=True)),
                changes=changes, losses=sum(v[1] for v in changes.values()),
                cumulative=sum(compare(v,after[k])[1] for k,v in initial.items()),
                swaps=compare(swap0,swap1), held=[*map(sum,held), *compare(*held)],
                footprint=memory((folder/"memory.log").read_text())[1])


if __name__ == "__main__":
    for seed in SEEDS:
        print(json.dumps(audit(Path(sys.argv[1]), seed)), flush=True)
