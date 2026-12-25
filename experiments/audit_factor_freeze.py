"""Check immutable factors, CPU replay, recipe identities, and per-case Metal outcomes."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

from factor_freeze import ARMS, CONTROL, OLD, PREVIOUS, SOURCE, SEEDS, b, check, payload, plan, read, t
from audit_replay_swaps import compare, evaluate, extra, outcomes


def verify(parent, child, report, arm, data, epochs, count):
    check(arm in ARMS, "unknown factor policy")
    for raw in (parent, child):
        check(raw[:8] == b"SLIEOUT1" and raw[-32:] == sha256(raw[:-32]).digest(), "invalid artifact")
    hidden, vocab, rank, alpha = struct.unpack_from("<IIIf", parent, 8)
    check(rank == alpha == 4 and parent[:56] == child[:56] and
          len(parent) == len(child) == 152 + 4*rank*(hidden+vocab), "bad shape or model")
    check(parent[-32:] == child[88:120] and parent[-32:].hex() == report["parent_id"] and
          child[-32:].hex() == report["adapter_id"], "lineage mismatch")
    offset = 120 + 4*hidden*rank
    changed = (parent[120:offset] != child[120:offset], parent[offset:-32] != child[offset:-32])
    check(changed == (arm != "freeze-a", arm != "freeze-b"), "factor mismatch")
    desc = f"redirect-v1/distill-v1/kl0.02/top1/{count}/slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs{epochs}\n"
    recipe = sha256((desc+data).encode()).digest()
    if arm != "both":
        recipe = sha256(f"{arm}-v1/{parent[-32:].hex()}/{recipe.hex()}".encode()).digest()
    check(report.get("frozen_factor") == (None if arm=="both" else arm[-1])
          and child[56:88] == recipe and report["recipe_id"] == recipe.hex(), "recipe mismatch")
    return vocab


def scores(raw, rows, repairs, reports, vocab):
    lines = iter(raw.splitlines())
    check(next(lines).split() == "row position adapter target predicted nll piece_hex".split(), "header")
    ids = [r["adapter_id"] for r in reports.values()]
    check(len(ids)==len(set(ids)) and next(iter(reports))=="parent", "adapter ordering")
    repair = {name:[] for name in reports}
    changes = {name:[] for name in reports}
    for i, (start, *tokens) in enumerate(rows):
        for pos in range(start, len(tokens)):
            for name, key in [("base","base"), *zip(reports,ids)]:
                fields = next(lines).split("\t")
                check(len(fields)==7 and fields[:4]==[str(i),str(pos),key,str(tokens[pos])], "score alignment")
                pred, loss = int(fields[4]), float(fields[5])
                check(0<=pred<vocab and 0<=loss<math.inf, "score bounds")
                if name=="base":
                    continue
                if name=="parent":
                    winner, previous = pred, loss
                if i < repairs:
                    repair[name].append(loss)
                else:
                    check(pred==winner, "changed replay winner")
                    changes[name].append(abs(loss-previous))
    check(next(lines,None) is None, "trailing scores")
    means = {key:sum(v)/len(v) for key,v in repair.items()}
    for name, fit in reports.items():
        if name != "parent":
            check(abs(means["parent"]-float(fit["initial_nll"]))<1e-9 and
                  abs(means[name]-float(fit["training_nll"]))<1e-9 and
                  len(changes[name])==int(fit["distilled_targets"]), "incorrect NLL or count")
    return {k: max(v) for k,v in changes.items()}


def audit(root, seed):
    folder = root/str(seed)
    spec = plan(seed)
    check(read(folder/"plan.json")==json.loads(json.dumps(spec)), "plan drift")
    prior = spec["prior"]
    old = prior["prior"]
    source = old["source"]
    parent = SOURCE/str(seed)/"redirect.slie"
    first = read(parent.parent/"result.json")
    reports = {"parent":first["fit"]}
    records = {"parent":read(folder/"parent.json")}
    check(first["digest"]==records["parent"]["digest"]==t.digest(parent), "parent drift")
    controls = read(CONTROL/f"{seed}.json")
    check(controls[0]==records["parent"]["held"], "PAGE parent drift")
    historical = read(PREVIOUS/str(seed)/"original-20/result.json")
    panel = read(b.BLIND/f"{seed}.json")
    records["parent"].update(answers=first["answers"], blind=panel["siblings"],
                             after=historical["before"], probe=read(PREVIOUS/str(seed)/"before.json")["answers"])
    for arm in ARMS:
        dest = folder/arm
        path = dest/"child.slie"
        if not path.exists():
            check(arm!="both" and "no training improvement" in (dest/"stderr.log").read_text()
                  and not (folder/f"{arm}.json").exists() and not (dest/"fit.json").exists(), "missing output")
            continue
        fit = reports[arm] = read(dest/"fit.json")
        b.validate_fit(fit,first["fit"]["adapter_id"],len(source["repairs"]),16)
        check(fit["replay_lanes"]=="4", "lane mismatch")
        vocab = verify(parent.read_bytes(), path.read_bytes(), fit, arm, payload(prior), 20, 16)
        record = records[arm] = read(folder/f"{arm}.json")
        check(t.digest(path)==record["digest"], "child drift")
        if arm=="both":
            check(record["digest"]==historical["digest"] and record["held"]==controls[1] and
                  fit==dict(historical["fit"],replay_lanes="4"), "baseline changed")
            record.update(historical)
    drifts = scores((folder/"scores.tsv").read_text(), b.encode(source), len(source["repairs"]), reports, vocab)
    initial = outcomes(read(b.ROOT/str(seed)/"0.json")["answers"], source["source"]["banks"])
    initial["panel"] = extra(source["prior"]["tasks"], panel["parent"])
    summary = {}
    for arm,record in records.items():
        flags, swapped = evaluate(old,record)
        flags["page"] = extra(prior["held"], record["held"])
        flags["task"] = extra(spec["fresh"], record["fresh"])
        check(sum(map(len,flags.values()))==485, "coverage")
        if arm=="parent":
            before, swaps = flags, swapped
        changes = {k:compare(before[k],v) for k,v in flags.items()}
        cpu = extra(source["source"]["banks"]["second"],record["cpu"])
        fit = reports[arm]
        summary[arm] = dict(second=sum(flags["second"]), cpu=sum(cpu), differences=sum(
            x!=y for x,y in zip(cpu,flags["second"],strict=True)), changes=changes,
            page=sum(flags["page"]), task=sum(flags["task"]), swaps=compare(swaps,swapped),
            losses437=sum(v[1] for k,v in changes.items() if k!="task"),
            losses485=sum(v[1] for v in changes.values()), gains485=sum(v[0] for v in changes.values()),
            initial_losses=sum(compare(v,flags[k])[1] for k,v in initial.items()), max_nll_delta=drifts[arm],
            steps=int(fit["steps"]) if arm!="parent" else 0)
    for name in set(ARMS)-set(summary):
        summary[name] = dict(rejected=True)
    return dict(seed=seed, results=summary)


if __name__=="__main__":
    for seed in SEEDS:
        print(json.dumps(audit(Path(sys.argv[1]),seed)), flush=True)
