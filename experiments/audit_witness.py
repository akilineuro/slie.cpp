"""Audit unrestricted direct predictions without edits or model retries."""
from dataclasses import asdict
from collections import Counter
import json
from pathlib import Path
import sys

from witness_transfer import fit,panel,paired_checks,r,transfer,check,PARENT,ROOT,BANK


def summary(spec,before,after):
    check(len(before)==len(after)==864,"grade count")
    selected = [i+128 for i in spec["selected"]]
    opposite = [i^1 for i in selected]
    check(len(set(selected+opposite))==46 and all(128<=i<192 for i in selected),"pair coverage")
    groups = dict(familiar=range(64),changed=range(64,128),live=range(128,192),
                  training=selected,opposite=opposite,history=range(192,864),protected=spec["protected"])
    results = {}
    for name,ids in groups.items():
        a,b = [{i:bank[i] for i in ids} for bank in (before,after)]
        stats = transfer.changes(list(a.values()),list(b.values()))
        for key in ("gains","losses"):
            stats[key] = [ids[j] for j in stats[key]]
        if name in ("familiar","changed","live"):
            pairs = tuple(zip(ids[::2],ids[1::2],strict=True))
            stats["pairs"] = asdict(paired_checks.compare_pairs(pairs,a,b))
            for j,role in enumerate(("keep","remove")):
                stats[role] = [sum(bank[p[j]]=="pass" for p in pairs) for bank in (a,b)]
        results[name] = stats
    results["passed"] = all(results[k]["pairs"]["gained"] for k in ("familiar","changed")) and not any(
                          results[k]["losses"] for k in ("familiar","changed","live","history"))
    return results


def audit(out,spec,formats):
    paths = dict(contrast=PARENT,witness=ROOT/"witness.slie")
    for name,path in paths.items():
        check(r.read(out/name/"plan.json")==dict(spec,adapter=r.t.digest(path)),"plan drift")
    rules = {}
    for t in spec["tasks"]:
        key = tuple(t[:4])
        if key not in rules:
            rules[key] = transfer.specification(t)[1:]
    memo = {}
    def grade(t,line):
        key = tuple(t[:4])
        if (key,line) not in memo:
            a,b = [transfer.verify(*t[2:4],line,fn,limit=64) for fn in rules[key]]
            check(a==b,"specification disagreement")
            memo[key,line] = a.status
        return memo[key,line]
    for fmt in formats:
        check(fmt in spec["formats"],"format")
        banks = {}
        for name in paths:
            fresh,history = [r.read(out/name/f"{fmt}-{group}.json") for group in ("transfer","history")]
            check(len(fresh)==192 and len(history)==672,"coverage")
            banks[name] = fresh+history
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                {x[0] for bank in banks.values() for row in bank for x in row})
        grades = {}
        for name,bank in banks.items():
            grades[name] = [grade(t,transfer.line(row,pieces,n)) for row,n,t in
                            zip(bank,spec["lengths"],spec["tasks"],strict=True)]
        origin = r.read(BANK/f"{fmt}-1.json")["rows"]
        drift = [i for i,(raw,item) in enumerate(zip(banks["contrast"][128:192],origin,strict=True))
                 if [x[0] for x in raw]!=item["ids"][0]]
        stats = summary(spec,grades["contrast"],grades["witness"])
        if fmt in ("fp32","int8"):
            check(not drift and stats["training"]["before"]==0 and stats["opposite"]["before"]==23,
                  "live control mismatch")
        lost = {}
        for group in ("familiar","changed","live","history"):
            first = Counter()
            for i in stats[group]["losses"]:
                a,b = [[x[0] for x in banks[name][i]] for name in paths]
                j = next((k for k,(u,v) in enumerate(zip(a,b),1) if u!=v),None)
                check(j is not None,"no divergent token")
                first[j] += 1
            lost[group] = dict(first)
        yield dict(format=fmt,results=stats,live_drift=drift,loss_position=lost,grades=grades)


if __name__=="__main__":
    fit.run(ROOT,False)
    spec = panel()
    for row in audit(Path(sys.argv[1]),spec,sys.argv[2:] or spec["formats"]):
        print(json.dumps(row),flush=True)
