"""Audit operation reversals and conservative fallback on the 128 held prompts."""
from collections import Counter
import json
from pathlib import Path
import sys

from contrast_transfer import check,fit,cross,pair_ids,r,transfer


def summarize(tasks,states):
    check(len(tasks)==len(states)==128,"factorial size")
    pairs = {}
    by_args = {}
    for start in range(0,128,16):
        name = tasks[start][-1].split("(")[0][4:]
        arg = tasks[start][2]
        check((name,arg) not in pairs,"duplicate name and arguments")
        pairs[name,arg] = {tasks[i][1] for i,j in pair_ids(tasks,start)
                           if states[i]==states[j]=="pass"}
        by_args[arg] = by_args.get(arg,Counter())+Counter(states[start:start+16])
    check(set(pairs)=={(name,a) for name in fit.NAMES for a in ("samples","series")},"panel")
    stable = {a:sorted(set.intersection(*(pairs[n,a] for n in fit.NAMES))) for a in by_args}
    return dict(counts=by_args,pairs=sum(map(len,pairs.values())),all_names=stable,
                both_parameters=sum(len(pairs[n,"samples"]&pairs[n,"series"]) for n in fit.NAMES),
                all_cells=sorted(set.intersection(*pairs.values())))


def select(parent,child):
    return ["pass" if a in ("wrong","opposite") and b=="pass" else a
            for a,b in zip(parent,child,strict=True)]


def review(out,formats):
    spec = r.read(out/"plan.json")
    tasks = spec["tasks"][400:]
    check(tasks==list(fit.held())+list(cross(fit.held())),"panel drift")
    rules = [transfer.specification(t)[1:] for t in tasks]
    for fmt in formats:
        banks = {}
        for arm,start in (("parent",32),("compact",32),("contrast",400)):
            data = r.read(out/f"{fmt}-{arm}.json")
            check(len(data)==start+128,"trace count")
            banks[arm] = data[start:]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for bank in banks.values() for row in bank for x in row})
        states = {}
        for name,bank in banks.items():
            state = []
            for i,(row,n,t) in enumerate(zip(bank,spec["lengths"][400:],tasks,strict=True)):
                line = transfer.line(row,pieces,n)
                def grade(index):
                    a,b = [transfer.verify(*t[2:4],line,fn,limit=64) for fn in rules[index]]
                    check(a==b,"oracle disagreement")
                    return a.status
                verdict = grade(i)
                if verdict=="wrong" and grade(i^8)=="pass":
                    verdict = "opposite"
                state.append(verdict)
            states[name] = state
        for arm in ("contrast","compact"):
            states["retry_"+arm] = select(states["parent"],states[arm])
        yield dict(format=fmt,arms={k:summarize(tasks,v) for k,v in states.items()})


if __name__=="__main__":
    for row in review(Path(sys.argv[1]),sys.argv[2:]):
        print(json.dumps(row),flush=True)
