"""Test the window shift against an independent confirmation panel and the original tasks."""
from pathlib import Path
import json
import os
import sys

import opening_guard as fit
from witness_transfer import panel,PARENT,ROOT,r,transfer,check
from slie_cpp import range_checks

ORIGINAL = Path("runs/witness-transfer-01")
PATHS = dict(contrast=PARENT,witness=ROOT/"witness.slie",opening=fit.OUT/"opening.slie")


def setup():
    plan = fit.run(False)
    spec = panel()
    for name in ("contrast","witness"):
        check(r.read(ORIGINAL/name/"plan.json")==dict(spec,adapter=r.t.digest(PATHS[name])),"old inputs")
    prompts = [spec["prefix"]+t[-1] for t in plan["tests"]]
    head, = r.encode([spec["prefix"]])
    ids = r.encode(prompts[:32])+r.encode(prompts[32:])
    check(len(ids)==64 and all(x[:2048]==head and 2048<len(x)<=2144 for x in ids),"prompt")
    files = [__file__,fit.OUT/"plan.json",*PATHS.values(),range_checks.__file__]
    return dict(spec,tasks=spec["tasks"]+plan["tests"],lengths=spec["lengths"]+list(map(len,ids)),
                trial={str(p):r.t.digest(p) for p in files})


def generate(out,spec):
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name,path in PATHS.items():
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                try:
                    sections = [("confirmation",864,928)]
                    if name=="opening":
                        sections += [("transfer",0,192),("history",192,864)]
                    for group,lo,hi in sections:
                        before = e.stats()
                        rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                        cost = e.stats()["processed"]-before["processed"]
                        check(cost==sum(n-2048+len(row)-1 for n,row in
                              zip(spec["lengths"][lo:hi],rows,strict=True)),"cost")
                        (out/f"{fmt}-{name}-{group}.json").write_text(json.dumps(rows))
                        print(fmt,name,group,len(rows),cost,flush=True)
                finally:
                    check(e._retire(slot),"retire")


if __name__=="__main__":
    generate(Path(sys.argv[1]),setup())
