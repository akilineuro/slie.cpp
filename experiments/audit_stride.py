"""Audit every trace and compare both stages to the base and each other."""
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from stride_transfer import main, NEW, r, h, check, decode, vocabulary, slice_checks, SOURCE, run


def grade(task,raw):
    op,left,right,_ = task
    if type(op) is int:
        t = h.CONTROLS[op]
        return h.bitcheck(t,raw).status=="equivalent" if type(t[0]) is str else h.exact(left,right,t[0],raw)
    _,_,_,ref = next(row for row in (*h.OPERATIONS,*NEW) if row[0]==op)
    return slice_checks.verify(left,right,raw,lambda n,k:tuple(ref(n,k)),limit=64).status=="pass"


def compare(before,after):
    return {name:dict(before=len(old),after=len(after[name]),gained=sorted(after[name]-old),
                      lost=sorted(old-after[name])) for name,old in before.items()}


def gate(row):
    return bool(row["renamed"]["gained"] and row["new"]["gained"] and
                not any(panel["lost"] for panel in row.values()))


def screened(groups,base,child,pieces):
    from slie_cpp.slice_screen import replacement
    rows = iter(zip(base,child,strict=True))
    summary = {}
    for name,tasks in groups.items():
        if name=="controls":
            continue
        accepted,incorrect = [],[]
        for i,t in enumerate(tasks):
            op,left,right,_ = t
            _,_,public,_ = next(row for row in (*h.OPERATIONS,*NEW) if row[0]==op)
            cases = tuple((n,k,tuple(public(list(range(n)),k))) for n,k in run.SCREENS["edges"])
            old,new = (decode(seq,pieces) for seq in next(rows))
            line = replacement(left,right,old,new,cases)
            if line:
                check(not grade(t,old),"lost baseline")
                accepted.append(i)
                if not grade(t,line):
                    incorrect.append(i)
        summary[name] = dict(accepted=accepted,incorrect=incorrect)
    return summary


def audit(root):
    with redirect_stdout(sys.stderr):
        groups = main(root,False)
    tasks = [t for bank in groups.values() for t in bank]
    keys = ["base"]+[f"{s}-{v}" for s in h.SEEDS for v in (1,2,"restored")]
    banks = {k:r.read(root/f"{k}-trace.json") for k in keys}
    original = {q:seq for (*_,q),seq in zip(run.tasks(),r.read(SOURCE/"base.json"),strict=True)}
    check(all(original[q]==seq for (*_,q),seq in zip(tasks,banks["base"],strict=True)
              if q in original),"base drift since screening")
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{v for rows in banks.values() for row in rows for v,_,_ in row})
    results = {}
    for key,rows in banks.items():
        check(len(rows)==len(tasks),"missing rows")
        raw = iter([decode(seq,pieces) for seq in rows])
        results[key] = {name:{i for i,t in enumerate(bank) if grade(t,next(raw))}
                        for name,bank in groups.items()}
    final = []
    for seed in h.SEEDS:
        check(banks[f"{seed}-restored"]==banks["base"],"retirement drift")
        a,b = (results[f"{seed}-{stage}"] for stage in (1,2))
        row = compare(results["base"],b)
        final.append(gate(row))
        print(json.dumps(dict(seed=seed,first=compare(results["base"],a),second=row,
                              incremental=compare(a,b),passed=final[-1],
                              changed=sum(x!=y for x,y in zip(banks[f"{seed}-1"],banks[f"{seed}-2"],strict=True)),
                              screened=screened(groups,banks["base"],banks[f"{seed}-2"],pieces))))
    print(json.dumps(dict(traces=sum(map(len,banks.values())),tokens=sum(len(t) for b in banks.values() for t in b),
                          passed=all(final))))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
