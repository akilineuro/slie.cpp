"""Independent scoring of second-update transfer and retention, including swapped values."""
import json
from pathlib import Path
import sys

import replay_swaps as run
from replay_swaps import ARMS, OLD, SOURCE, SEEDS, check, t, b
from audit_bounded_replay import outcomes, extra, compare, memory


def read(path):
    return json.loads(path.read_text())


def verify_rows(spec, snapshot):
    original = spec["source"]["replay"]
    expected = run.select(spec["source"], spec["swaps"], snapshot["answers"][:8])
    chosen = snapshot["replay"]
    check(chosen == json.loads(json.dumps(expected)), "selection drift")
    known = {(name, i) for name, i, *_ in original if name != "replay"}
    labels = {(name, i) for name, i, *_ in chosen}
    check(len(labels) == len(chosen) == 16 and known <= labels, "missing required replay")
    hits = extra(spec["swaps"], snapshot["answers"][:8])
    swapped = [i for name, i, *_ in chosen if name == "swap"]
    check(len(swapped) == min(16-len(known), sum(hits)) > 0 and all(hits[i] for i in swapped),
          "invalid counterfactual protection")
    for name, i, prompt, answer in chosen:
        if name == "swap":
            old, value = spec["source"]["source"]["banks"]["second"][i]
            q, n = spec["swaps"][i]
            check(q == prompt and answer == f" {n}\n" and value != n and
                  old.replace("926", "TMP").replace("574", "926").replace("TMP", "574") == q,
                  "incorrect swapped assignment")
    return len(swapped)


def evaluate(spec, record):
    source = spec["source"]
    result = outcomes(record["answers"], source["source"]["banks"])
    result["panel"] = extra(source["prior"]["tasks"], record["blind"])
    result["queue"] = extra(source["tasks"], record["after"])
    check(sum(map(len, result.values())) == 341, "old workload shape")
    fresh = extra(spec["fresh"], record["probe"][8:])
    result["cache_familiar"] = [ok for i, ok in enumerate(fresh) if i%4 < 2]
    result["cache_novel"] = [ok for i, ok in enumerate(fresh) if i%4 >= 2]
    check(len(fresh) == 48, "unseen workload shape")
    return result, extra(spec["swaps"], record["probe"][:8])


def audit(root, seed, spec):
    source = spec["source"]
    folder = root/str(seed)
    snapshot = read(folder/"before.json")
    count = verify_rows(spec, snapshot)
    parent = read(SOURCE/str(seed)/"result.json")
    prior = read(OLD/str(seed)/"bounded"/"result.json")
    blind = read(b.BLIND/f"{seed}.json")
    before, old_swaps = evaluate(spec, dict(parent, blind=blind["siblings"], after=prior["before"],
                                             probe=snapshot["answers"]))
    initial = outcomes(read(b.ROOT/str(seed)/"0.json")["answers"], source["source"]["banks"])
    initial["panel"] = extra(source["prior"]["tasks"], blind["parent"])
    check(sum(map(len, initial.values())) == 293, "initial workload shape")
    check(t.digest(SOURCE/str(seed)/"redirect.slie") == parent["digest"], "parent mismatch")
    data = {}
    for arm in ARMS:
        new = folder/arm
        record = read(new/"result.json")
        base = arm == "original-20"
        if base:
            check({k:v for k,v in record.items() if k != "probe"} == prior, "baseline mismatch")
            new = OLD/str(seed)/"bounded"
        path = new/"child.slie"
        fit = record["fit"]
        b.validate_fit(fit, parent["fit"]["adapter_id"], len(source["repairs"]), 16)
        check(int(fit["steps"]) <= int(arm.split("-")[1]) and
              (base or fit["replay_lanes"] == "4"), "training limits")
        check(t.digest(path) == record["digest"] and path.read_bytes()[-32:].hex() == fit["adapter_id"],
              "artifact mismatch")
        rows = snapshot["replay"] if arm.startswith("swap") else source["replay"]
        tokens = sum(len(row)-1 for row in b.encode(dict(source, replay=rows))[-16:])
        check(tokens <= 1024, "replay token cap")
        after, swapped = evaluate(spec, record)
        changes = {k: compare(v, after[k]) for k,v in before.items()}
        losses = sum(pair[1] for pair in changes.values())
        cumulative = sum(compare(v, after[k])[1] for k,v in initial.items())
        correct = sum(after["second"])
        check(len(after["second"]) == 8, "development coverage")
        data[arm] = dict(seed=seed, arm=arm, steps=int(fit["steps"]), tokens=tokens,
                         swaps=count if arm.startswith("swap") else 0,
                         second=[sum(before["second"]), correct],
                         swapped=[sum(old_swaps), sum(swapped), *compare(old_swaps, swapped)],
                         changes=changes, losses=losses, cumulative=cumulative,
                         footprint=memory((new/"memory.log").read_text())[1],
                         fresh=[sum(sum(d[k]) for k in ("cache_familiar","cache_novel")) for d in (before,after)])
    return data


def main(root, seeds=SEEDS):
    plans = read(root/"plans.json")
    check(set(plans) == set(map(str, SEEDS)), "seed coverage")
    for seed in seeds:
        spec = run.plan(seed)
        check(plans[str(seed)] == json.loads(json.dumps(spec)), "plan drift")
        for row in audit(root, seed, spec).values():
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
