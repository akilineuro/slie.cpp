"""Evaluate skip-first retention separately from acquisition on 64 unseen prompts."""
from pathlib import Path
import json
import os
import sys

import operation_fit as fit
from closing_transfer import PANELS as OLD, SOURCE as NUMERIC
from numeric_fit import PARENT,r,check,transfer

ROOT = Path("runs/operation-fit-01")
PANELS = dict(OLD,unseen=(272,336))
MODES = ("head","tail","drop","clip")


def setup():
    recipe = fit.run(ROOT,False)
    old = r.read(fit.SOURCE/"plan.json")
    for path,digest in old["inputs"].items():
        check(r.t.digest(path)==digest,"prior input drift")
    paths = dict(parent=PARENT,digit=fit.previous.CONTROL/"digit.slie",guarded=ROOT/"guarded.slie")
    prefix = old["prefix"]
    head, = r.encode([prefix])
    lengths = []
    for start in (0,32):
        for row in r.encode([prefix+t[-1] for t in recipe["tests"][start:start+32]]):
            check(row[:2048]==head and 2048<len(row)<=2144,"boundary")
            lengths.append(len(row))
    check(len(lengths)==64 and len(head)==2048,"coverage")
    files = [__file__,transfer.__file__,ROOT/"plan.json",fit.SOURCE/"plan.json",*paths.values(),
             os.environ["SLIE_LIBRARY"],*(fit.SOURCE/f"{fmt}-{arm}.json" for fmt in old["formats"]
                                         for arm in ("parent","digit"))]
    return dict(tasks=old["tasks"]+recipe["tests"],lengths=old["lengths"]+lengths,
                prefix=prefix,formats=old["formats"],selected=recipe["selected"],
                inputs={str(p):r.t.digest(p) for p in files}),paths


def generate(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in paths.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    start = 0 if name=="guarded" else 240
                    rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][start:]))
                    (out/f"{fmt}-{name}.json").write_text(json.dumps(rows))
                    print(fmt,name,len(rows),file=sys.stderr,flush=True)
                finally:
                    check(e._retire(slot),"retire")


def groups(tasks,selected):
    result = {name:list(range(lo,hi)) for name,(lo,hi) in PANELS.items()}
    result["protected"] = [240+i for i in selected]
    for mode in MODES:
        ids = [i for i in result["unseen"] if tasks[i][0]==mode]
        check(len(ids)==16,"operation coverage")
        result["unseen_"+mode] = ids
    return result


def gate(rows,arm):
    return bool(rows["unseen_head"][arm]["gains"]) and all(
        not rows[k][arm]["losses"] for k in PANELS)


def audit(out,spec,paths):
    check(r.read(out/"plan.json")==spec,"transfer drift")
    checks = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {name:r.read(out/f"{fmt}-{name}.json") for name in paths}
        for name in ("parent","digit"):
            old = r.read(fit.SOURCE/f"{fmt}-{name}.json")
            earlier = r.read(NUMERIC/f"{fmt}-{name}.json")
            check(old[:96]==earlier[144:] and banks[name][:32]==old[96:],"control drift")
            banks[name] = earlier+banks[name]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                  {x[0] for bank in banks.values() for row in bank for x in row})
        statuses = {}
        for name,bank in banks.items():
            grades = []
            for row,size,task,oracles in zip(bank,spec["lengths"],spec["tasks"],checks,strict=True):
                answer = transfer.line(row,pieces,size)
                a,b = [transfer.verify(*task[2:4],answer,fn,limit=64) for fn in oracles]
                check(a==b,"disagreement")
                grades.append(a.status)
            statuses[name] = grades
        panels = {}
        for label,ids in groups(spec["tasks"],spec["selected"]).items():
            base,digit,guard = [[statuses[k][i] for i in ids] for k in ("parent","digit","guarded")]
            panels[label] = dict(digit=transfer.changes(base,digit),guarded=transfer.changes(base,guard),
                                 paired=transfer.changes(digit,guard))
        yield dict(format=fmt,panels=panels,eligible={k:gate(panels,k) for k in ("digit","guarded")})


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    spec,paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1]=="run":
        generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
