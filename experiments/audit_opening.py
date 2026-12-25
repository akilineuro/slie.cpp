"""Verify the shifted replay trial with strict slicing and supplemental comprehension checks."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

from opening_transfer import ORIGINAL,PATHS,setup,r,transfer,range_checks,check
from audit_witness import summary,paired_checks
from witness_diagnostics import location


def score(spec,base,child):
    check(len(base)==len(child)==928,"size")
    old = summary(spec,base[:864],child[:864])
    confirmation = {}
    for key,start in (("familiar",864),("changed",896)):
        ids = range(start,start+32)
        a,b = [{i:bank[i] for i in ids} for bank in (base,child)]
        pairs = tuple(zip(ids[::2],ids[1::2],strict=True))
        counts = paired_checks.compare_pairs(pairs,a,b)
        confirmation[key] = dict(transfer.changes(list(a.values()),list(b.values())),pairs=asdict(counts))
    passed = (all(x["pairs"]["gained"] and not x["losses"] for x in confirmation.values())
              and not any(old[k]["losses"] for k in ("familiar","changed","live","history")))
    return dict(original=old,confirmation=confirmation,passed=passed)


def audit(out,spec,formats):
    check(r.read(out/"plan.json")==spec,"plan drift")
    for a,b in zip(spec["tasks"][864::2],spec["tasks"][865::2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep","Remove")==b[-1],"confirmation pair")
    rules,memo = {},{}
    def grade(task,line):
        key = tuple(task[:4])
        if key not in rules:
            rules[key] = transfer.specification(task)[1:]
        if (key,line) not in memo:
            def evaluate(fn):
                a,b = [fn(*task[2:4],line,rule,limit=64) for rule in rules[key]]
                check(a==b,"oracle mismatch")
                return a.status
            status = evaluate(transfer.verify)
            extra = evaluate(range_checks.verify) if status=="unsupported" else status
            memo[key,line] = status,extra
        return memo[key,line]
    for fmt in formats:
        check(fmt in spec["formats"],"precision")
        banks = {}
        for name in PATHS:
            def load(group):
                if name=="opening" or group=="confirmation":
                    return r.read(out/f"{fmt}-{name}-{group}.json")
                return r.read(ORIGINAL/name/f"{fmt}-{group}.json")
            rows = [load(k) for k in ("transfer","history","confirmation")]
            check(list(map(len,rows))==[192,672,64],"coverage")
            banks[name] = sum(rows,[])
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                     {x[0] for bank in banks.values() for row in bank for x in row})
        grades,extras = {},{}
        for name,bank in banks.items():
            labels = [grade(t,transfer.line(row,pieces,n)) for t,n,row in
                      zip(spec["tasks"],spec["lengths"],bank,strict=True)]
            grades[name] = [a for a,b in labels]
            extras[name] = [i for i,(a,b) in enumerate(labels) if a!="pass" and b=="pass"]
        results = {}
        for name in ("witness","opening"):
            info = score(spec,grades["contrast"],grades[name])
            changed = Counter()
            for i in spec["selected"]:
                j = 128+(i^1)
                a,b = [[x[0] for x in banks[k][j]] for k in ("contrast",name)]
                pos = location(a,b,2)
                if name=="opening":
                    pos = "same" if a==b else "inside" if a[:2]!=b[:2] else "after"
                changed[pos] += 1
            results[name] = dict(info,control_changes=changed)
        yield dict(format=fmt,results=results,extra=extras,grades=grades)


if __name__=="__main__":
    spec = setup()
    for row in audit(Path(sys.argv[1]),spec,sys.argv[2:] or spec["formats"]):
        print(json.dumps(row),flush=True)
