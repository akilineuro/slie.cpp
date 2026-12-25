"""Check the direct response at each protected position and classify downstream errors."""
from collections import Counter
import json
from pathlib import Path
import sys

from witness_transfer import r,check,transfer
from slie_cpp.slice_diagnostics import diagnose


def location(before,after,protected):
    for pos,(a,b) in enumerate(zip(before,after),1):
        if a!=b:
            if pos<2:
                return "before"
            return "inside" if pos<=protected+1 else "after"
    check(len(before)==len(after),"inconsistent first line termination")
    return "same"


def review(out,fmt):
    spec = r.read(out/"contrast"/"plan.json")
    banks = [r.read(out/name/f"{fmt}-transfer.json") for name in ("contrast","witness")]
    check(all(len(bank)==192 for bank in banks),"coverage")
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks for row in bank for x in row})
    selected = [128+i for i in spec["selected"]]
    groups = dict(familiar=range(64),changed=range(64,128),training=selected,opposite=[i^1 for i in selected])
    rules,memo = {},{}
    def label(i,row):
        task = spec["tasks"][i]
        key = tuple(task[:4])
        line = transfer.line(row,pieces,spec["lengths"][i])
        if (key,line) not in memo:
            if key not in rules:
                rules[key] = transfer.specification(task)[1:]
            result = diagnose(*key,line)
            expected = result if result in ("pass","unsupported") else "wrong"
            check(all(transfer.verify(*task[2:4],line,rule,limit=64).status==expected for rule in rules[key]),
                  "diagnostic disagreement")
            memo[key,line] = result
        return memo[key,line]
    for name,indices in groups.items():
        counts = [Counter(),Counter()]
        transitions,changes,losses = Counter(),Counter(),Counter()
        for i in indices:
            before,after = [label(i,b[i]) for b in banks]
            counts[0][before] += 1
            counts[1][after] += 1
            if before!=after:
                transitions[before+"->"+after] += 1
            if name=="opposite":
                where = location(*[[x[0] for x in b[i]] for b in banks],2)
                changes[where] += 1
                if before=="pass" and after!="pass":
                    losses[where] += 1
        yield dict(format=fmt,group=name,counts=counts,transitions=transitions,
                   opposite_changes=changes,opposite_losses=losses)


if __name__=="__main__":
    for fmt in sys.argv[2:]:
        for row in review(Path(sys.argv[1]),fmt):
            print(json.dumps(row),flush=True)
