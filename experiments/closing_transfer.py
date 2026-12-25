"""Matched numeric controls with a reserved panel for closing-token transfer."""
import json
import os
from pathlib import Path
import sys

import closing_fit as fit
import numeric_transfer as prior
from numeric_fit import PARENT, r, check, transfer

ROOT = Path("runs/closing-fit-01")
SOURCE = Path("runs/numeric-transfer-01")
PANELS = dict(prior.PANELS,fresh=(240,272))


def setup():
    recipe = fit.run(ROOT,False)
    old = r.read(SOURCE/"plan.json")
    for path,digest in old["inputs"].items():
        check(r.t.digest(path)==digest,"prior inputs")
    paths = dict(parent=PARENT,digit=fit.CONTROL/"digit.slie",close=ROOT/"close.slie")
    prefix = old["prefix"]
    head,*rows = r.encode([prefix]+[prefix+t[-1] for t in recipe["tests"]])
    check(len(head)==2048 and len(rows)==32 and all(t[:2048]==head and 2048<len(t)<=2144
          for t in rows),"new prompt boundaries")
    files = [__file__,transfer.__file__,SOURCE/"plan.json",*paths.values(),os.environ["SLIE_LIBRARY"],
             *(SOURCE/f"{fmt}-{arm}.json" for fmt in old["formats"] for arm in ("parent","digit"))]
    return dict(tasks=old["tasks"]+recipe["tests"],lengths=old["lengths"]+list(map(len,rows)),
                prefix=prefix,formats=old["formats"],inputs={str(p):r.t.digest(p) for p in files}),paths


def generate(out,spec,paths):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=2048+128*8,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as engine:
            check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in paths.items():
                raw = path.read_bytes()
                slot = engine._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    start = 0 if name=="close" else 144
                    rows = transfer.collect(engine,slot,dict(spec,tasks=spec["tasks"][start:]))
                    (out/f"{fmt}-{name}.json").write_text(json.dumps(rows))
                    print(fmt,name,len(rows),file=sys.stderr,flush=True)
                finally:
                    check(engine._retire(slot),"retire")


def audit(out,spec,paths):
    check(r.read(out/"plan.json")==spec,"transfer input drift")
    rules = [transfer.specification(t)[1:] for t in spec["tasks"]]
    for fmt in spec["formats"]:
        banks = {name:r.read(out/f"{fmt}-{name}.json") for name in paths}
        for name in ("parent","digit"):
            old = r.read(SOURCE/f"{fmt}-{name}.json")
            check(banks[name][:96]==old[144:],"historical control drift")
            banks[name] = old[:144]+banks[name]
        pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,
                 {x[0] for bank in banks.values() for row in bank for x in row})
        statuses = {}
        for name,bank in banks.items():
            results = []
            for row,size,task,oracles in zip(bank,spec["lengths"],spec["tasks"],rules,strict=True):
                line = transfer.line(row,pieces,size)
                a,b = [transfer.verify(*task[2:4],line,fn,limit=64) for fn in oracles]
                check(a==b,"disagreement")
                results.append(a.status)
            statuses[name] = results
        for panel,(lo,hi) in PANELS.items():
            base,a,b = [statuses[k][lo:hi] for k in ("parent","digit","close")]
            yield dict(format=fmt,panel=panel,digit=transfer.changes(base,a),
                       close=transfer.changes(base,b),paired=transfer.changes(a,b))


if __name__=="__main__":
    check(sys.argv[1] in ("run","audit"),"mode")
    spec,paths = setup()
    out = Path(sys.argv[2])
    if sys.argv[1]=="run":
        generate(out,spec,paths)
    for row in audit(out,spec,paths):
        print(json.dumps(row),flush=True)
