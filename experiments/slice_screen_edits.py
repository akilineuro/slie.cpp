"""Exploratory first-matching host edits from base traces only."""
import sys
from pathlib import Path
import json

from audit_slice_screen import run, r, h, check, SCREENS, decode, vocabulary, slice_checks, screen
from slie_cpp.slice_repair import edits


def search(left,right,raw,examples):
    if screen(left,right,raw,examples)!="wrong":
        return None,0
    tried = set()
    for line in edits(left,right,raw):
        if line in tried:
            continue
        tried.add(line)
        if screen(left,right,line,examples)=="match":
            return line,len(tried)
        if len(tried)==256:
            break
    return None,len(tried)


def audit(root):
    spec = run.plan()
    check(r.read(root/"plan.json")==spec,"changed inputs")
    base = r.read(root/"base.json")
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{t for row in base for t,_,_ in row})
    refs = {name:(a,b) for name,_,a,b in h.OPERATIONS}
    for label,inputs in SCREENS.items():
        trials = []
        count = 0
        for i,((name,left,right,_),row) in enumerate(zip(spec["tasks"],base,strict=True)):
            public,private = refs[name]
            examples = tuple((n,k,tuple(public(list(range(n)),k))) for n,k in inputs)
            raw = decode(row,pieces)
            line,tried = search(left,right,raw,examples)
            count += tried
            if line is not None:
                trials.append((i,name,left,right,raw,line))
        failures = []
        wins = []
        for i,name,left,right,raw,line in trials:
            def oracle(n,k):
                return tuple(refs[name][1](n,k))
            check(slice_checks.verify(left,right,raw,oracle,limit=64).status=="wrong","baseline")
            verdict = slice_checks.verify(left,right,line,oracle,limit=64)
            if verdict.status=="pass":
                wins.append(i)
            else:
                check(verdict.status=="wrong" and verdict.witness[:2] not in inputs,"screen disagreement")
                failures.append((i,name,line.decode().strip(),verdict.witness[:2]))
        print(json.dumps(dict(screen=label,edits=count,accepted=len(trials),correct=len(wins),
                              wins=wins,failures=failures)))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
