"""Test replay diversity on old controls, diagnostics and two fresh phrasings."""
import json
import os
from pathlib import Path
import sys

import varied_fit as fit
from precision_bank import plan, check, r, PREFIX
from varied_fit import transfer

ROOT = Path("runs/varied-fit-01")
PANELS = {"source":(0,48),"diagnostic":(48,112),"ordinal":(112,144),"numeric":(144,176)}


def setup():
    recipe = fit.run(ROOT,False)
    source = plan()
    paths = dict(parent=fit.previous.prior.old.PARENT,uniform=fit.CONTROL/"uniform.slie",
                 varied=ROOT/"varied.slie")
    tasks = source["tasks"]+[t for d in fit.DIAGNOSTICS for t in r.read(d/"plan.json")["tasks"][48:]]+recipe["tests"]
    prefix = source["prefix"]
    lengths = []
    head, = r.encode([prefix])
    for start in range(0,len(tasks),32):
        for row in r.encode([prefix+t[-1] for t in tasks[start:start+32]]):
            check(row[:PREFIX]==head and PREFIX<len(row)<=PREFIX+96,"prompt")
            lengths.append(len(row))
    check(len(lengths)==len(tasks)==176,"bank size")
    files = [__file__,transfer.__file__,ROOT/"plan.json",*paths.values(),os.environ["SLIE_LIBRARY"],
             *(d/f"{fmt}-parent.json" for d in fit.DIAGNOSTICS for fmt in source["formats"]),
             *(fit.DIAGNOSTICS[1]/f"{fmt}-uniform.json" for fmt in source["formats"])]
    return dict(tasks=tasks,prefix=prefix,lengths=lengths,formats=source["formats"],
                inputs={str(p):r.t.digest(p) for p in files}),paths


def compare(original,control,varied):
    check(len(original)==len(control)==len(varied),"unaligned grades")
    return dict(uniform=transfer.changes(original,control),varied=transfer.changes(original,varied),
                paired=transfer.changes(control,varied))


def audit(out,spec,paths):
    check(r.read(out/"plan.json")==spec,"transfer plan drift")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {k:r.read(out/f"{fmt}-{k}.json") for k in paths}
        old,new = [r.read(d/f"{fmt}-parent.json") for d in fit.DIAGNOSTICS]
        check(banks["parent"][:112]==old+new[48:],"parent drift")
        check(banks["uniform"][:48]+banks["uniform"][80:112]==
              r.read(fit.DIAGNOSTICS[1]/f"{fmt}-uniform.json"),"control drift")
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values()
                                     for row in bank for x in row})
        grades = []
        for bank in banks.values():
            results = []
            for row,size,task,oracles in zip(bank,spec["lengths"],spec["tasks"],rules,strict=True):
                answer = transfer.line(row,pieces,size)
                a,b = [transfer.verify(*task[2:4],answer,fn,limit=64) for fn in oracles]
                check(a==b,"oracle mismatch")
                results.append(a.status)
            grades.append(results)
        for panel,(start,end) in PANELS.items():
            yield dict(format=fmt,panel=panel,**compare(*(g[start:end] for g in grades)))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    out = Path(sys.argv[2])
    spec,paths = setup()
    if sys.argv[1]=="run":
        transfer.generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
