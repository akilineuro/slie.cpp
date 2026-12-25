"""Measure a child of Full and its direct parent with identical fresh prompts."""
from pathlib import Path
import json
import os
import sys

import cumulative_fit as fit
from cumulative_fit import OUT,PARENT,CHILD,prior,encode,r,check,transfer

TARGET = Path("runs/cumulative-transfer-01")
PATHS = dict(full=PARENT,child=CHILD)


def panel():
    plan = r.read(OUT/"plan.json")
    spec = prior.panel()
    tests = plan["tests"]
    check(tests==list(fit.fresh()) and len({t[-1] for t in tests+spec["tasks"]})==1312,"fresh")
    ids = encode([spec["prefix"]+t[-1] for t in tests])
    head, = encode([spec["prefix"]])
    check(len(ids)==128 and len(head)==2048 and all(p[:2048]==head and 2048<len(p)<=2144 for p in ids),"prefix")
    paths = [__file__,OUT/"plan.json",fit.REPORT,PARENT,transfer.__file__,os.environ["SLIE_LIBRARY"]]
    return dict(spec,tasks=spec["tasks"]+tests,lengths=spec["lengths"]+list(map(len,ids)),
                update={str(p):r.t.digest(p) for p in paths})


def generate(name):
    spec = panel()
    path = PATHS[name]
    if name=="child":
        fit.validate(r.read(OUT/"plan.json"))
    folder = TARGET/name
    folder.mkdir(mode=0o700,exist_ok=False,parents=True)
    (folder/"plan.json").write_text(json.dumps(dict(spec,adapter=r.t.digest(path))))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            raw = path.read_bytes()
            slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            try:
                sections = [("fresh",1184,1312)]
                if name=="child":
                    sections.extend([("transfer",0,192),("history",192,864),("confirmation",864,928),
                                     ("wording",928,1056),("extract",1056,1184)])
                for group,lo,hi in sections:
                    start = e.stats()["processed"]
                    bank = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                    cost = e.stats()["processed"]-start
                    check(cost==sum(n-2048+len(row)-1 for row,n in
                          zip(bank,spec["lengths"][lo:hi],strict=True)),"cost")
                    (folder/f"{fmt}-{group}.json").write_text(json.dumps(bank))
                    print(fmt,name,group,len(bank),cost,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    check(sys.argv[1:] in (["full"],["child"]),"arm")
    generate(sys.argv[1])
