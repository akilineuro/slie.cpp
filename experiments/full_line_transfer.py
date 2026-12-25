"""Regenerate new questions on both arms and evaluate the full-line update on prior tasks."""
import json
import os
from pathlib import Path
import sys

import full_line_fit as fit
from full_line_fit import OLD,OUT,PARENT,ORIGINAL,encode,r,check,transfer
from slie_cpp import paired_checks,slice_checks,range_checks

PATHS = dict(contrast=PARENT,full=OUT/"full.slie")
TARGET = Path("runs/full-line-transfer-01")


def prior(fmt):
    files = [ORIGINAL/"contrast"/f"{fmt}-{panel}.json" for panel in ("transfer","history")]
    return files+[OLD/f"{fmt}-contrast-confirmation.json"]


def setup():
    source = r.read(OUT/"plan.json")
    old = r.read(OLD/"plan.json")
    check(source["tests"]==list(fit.fresh()) and source["inputs"][os.environ["SLIE_LIBRARY"]]==
          r.t.digest(os.environ["SLIE_LIBRARY"]),"frozen plan")
    tasks = old["tasks"]+source["tests"]
    check(len(tasks)==len({t[-1] for t in tasks})==1056,"duplicates")
    prefix = old["prefix"]
    head, = encode([prefix])
    ids = encode([prefix+t[-1] for t in source["tests"]])
    check(len(ids)==128 and len(head)==2048 and all(x[:2048]==head and 2048<len(x)<=2144 for x in ids),"length")
    files = [__file__,OUT/"plan.json",OLD/"plan.json",transfer.__file__,slice_checks.__file__,
             range_checks.__file__,paired_checks.__file__,r.c.__file__,r.MODEL,os.environ["SLIE_LIBRARY"],
             *(p for fmt in old["formats"] for p in prior(fmt))]
    return dict(tasks=tasks,lengths=old["lengths"]+list(map(len,ids)),prefix=prefix,
                formats=old["formats"],groups=source["groups"],selected=old["selected"],
                inputs={str(p):r.t.digest(p) for p in files})


def generate(name):
    spec = setup()
    path = PATHS[name]
    if name=="full":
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
            sections = [("fresh",928,1056)]
            if name=="full":
                sections.extend([("transfer",0,192),("history",192,864),("confirmation",864,928)])
            try:
                for panel,lo,hi in sections:
                    start = e.stats()["processed"]
                    bank = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                    cost = e.stats()["processed"]-start
                    check(cost==sum(n-2048+len(row)-1 for row,n in
                          zip(bank,spec["lengths"][lo:hi],strict=True)),"positions")
                    (folder/f"{fmt}-{panel}.json").write_text(json.dumps(bank))
                    print(name,fmt,panel,len(bank),cost,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    generate(sys.argv[1])
