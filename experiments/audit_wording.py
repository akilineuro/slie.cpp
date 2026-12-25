"""Check each trace against both oracles and compare matched changes one factor at a time."""
from collections import Counter
import json
from pathlib import Path
import sys

from wording_factorial import SOURCE,MASKS,setup,r,transfer,range_checks,check

FACTORS = {1:"verb",2:"preposition",4:"stride_sentence"}


def summarize(states):
    check(len(states)==64,"panel size")
    return dict(head=states[::2].count("pass"),drop=states[1::2].count("pass"),
                pairs=sum(a==b=="pass" for a,b in zip(states[::2],states[1::2])),
                opposite=states.count("opposite"),unsupported=states.count("unsupported"))


def effects(panels):
    check(len(panels)==8 and all(len(p)==64 for p in panels),"incomplete design")
    result = {}
    for bit,name in FACTORS.items():
        counts = {}
        for side,mode in enumerate(("head","drop")):
            pairs = [(panels[m][i]=="pass",panels[m|bit][i]=="pass")
                     for m in MASKS if not m&bit for i in range(side,64,2)]
            counts[mode] = dict(gain=pairs.count((False,True)),loss=pairs.count((True,False)),
                                kept=pairs.count((True,True)),neither=pairs.count((False,False)))
        result[name] = counts
    return result


def audit(out,spec,paths,formats):
    from wording_archive import matches
    check(matches(spec,r.read(out/"plan.json"),Path(__file__).with_name("wording_factorial.py")),"plan drift")
    rules = {tuple(t[:4]):None for t in spec["tasks"]}
    for t in spec["tasks"]:
        key = tuple(t[:4])
        if rules[key] is None:
            rules[key] = transfer.specification(t)[1:]
    memo = {}
    def grade(t,line,extra=False):
        key = tuple(t[:4])
        if (key,line,extra) not in memo:
            fn = range_checks.verify if extra else transfer.verify
            a,b = [fn(*t[2:4],line,rule,limit=64) for rule in rules[key]]
            check(a==b,"disagreement")
            memo[key,line,extra] = a.status
        return memo[key,line,extra]
    for fmt in formats:
        check(fmt in spec["formats"],"format")
        refs = r.read(SOURCE/f"{fmt}-0.json")["rows"]
        for arm in paths:
            bank = r.read(out/f"{fmt}-{arm}.json")
            pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for row in bank for x in row})
            states,extra_passes,drift = [],[],[]
            for i,(task,row,n) in enumerate(zip(spec["tasks"],bank,spec["lengths"],strict=True)):
                line = transfer.line(row,pieces,n)
                if i<64:
                    j = int(arm=="contrast")
                    if len(refs[i]["ids"])>j and [x[0] for x in row]!=refs[i]["ids"][j]:
                        drift.append(i)
                state = grade(task,line)
                if state=="unsupported" and grade(task,line,True)=="pass":
                    extra_passes.append(i)
                if state=="wrong" and grade(spec["tasks"][i^1],line)=="pass":
                    state = "opposite"
                states.append(state)
            panels = [states[m*64:(m+1)*64] for m in MASKS]
            yield dict(format=fmt,arm=arm,changes=effects(panels),cells=list(map(summarize,panels)),
                       extra_passes=extra_passes,reference_drift=drift,grades=panels)


if __name__=="__main__":
    spec,paths = setup()
    for row in audit(Path(sys.argv[1]),spec,paths,sys.argv[2:] or spec["formats"]):
        print(json.dumps(row),flush=True)
