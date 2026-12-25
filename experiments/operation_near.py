"""Follow-up controls varying a function name or one instruction clause."""
import json
from pathlib import Path
import sys

import operation_transfer as trial
from operation_transfer import r,check,transfer,fit
from slie_cpp.retention import compare
from dataclasses import asdict

SOURCE = Path("runs/operation-transfer-01")


def variants():
    for old,new in [("def thin(","def downsample("),("Assume 0 <=", "Given 0 <=")]:
        for mode,step,left,right,text in fit.previous.fresh():
            if mode in ("head","drop"):
                check(text.count(old)==1,"missing substitution")
                yield [mode,step,left,right,text.replace(old,new)]


def setup():
    spec,paths = trial.setup()
    check(spec==r.read(SOURCE/"plan.json"),"controls")
    tasks = list(variants())
    check(len({t[-1] for t in tasks+spec["tasks"]})==368,"overlap")
    prefix = spec["prefix"]
    head,*rows = r.encode([prefix]+[prefix+t[-1] for t in tasks])
    check(len(rows)==32 and len(head)==2048 and
          all(x[:2048]==head and 2048<len(x)<=2144 for x in rows),"tokens")
    inputs = dict(spec["inputs"])
    for path in (__file__,SOURCE/"plan.json",transfer.__file__,sys.modules[compare.__module__].__file__):
        inputs[str(path)] = r.t.digest(path)
    return dict(tasks=tasks,lengths=list(map(len,rows)),prefix=prefix,formats=spec["formats"],
                inputs=inputs,criterion="gain head, keep all, require positive drop per variant"),paths


def audit(out,spec,paths):
    check(spec==r.read(out/"plan.json"),"drift")
    checks = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {k:r.read(out/f"{fmt}-{k}.json") for k in paths}
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for bank in banks.values() for row in bank for x in row})
        grades = {}
        for name,bank in banks.items():
            results = {}
            for i,(row,n,t,rules) in enumerate(zip(bank,spec["lengths"],spec["tasks"],checks,strict=True)):
                line = transfer.line(row,pieces,n)
                a,b = [transfer.verify(*t[2:4],line,fn,limit=64) for fn in rules]
                check(a==b,"disagreement")
                results[i] = a.status
            grades[name] = results
        for label,start in (("function",0),("condition",16)):
            cases = {i:spec["tasks"][i][0] for i in range(start,start+16)}
            parent = {i:grades["parent"][i] for i in cases}
            for name in ("digit","guarded"):
                candidate = {i:grades[name][i] for i in cases}
                result = compare(cases,parent,candidate,acquire=("head",),retain=("drop",))
                yield dict(format=fmt,variant=label,arm=name,passed=result.passed,**asdict(result))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    spec,paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1]=="run":
        transfer.generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
