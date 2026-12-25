"""First-pass full-panel transfer on three KV formats with no edit or retry hooks."""
import json
import os
from pathlib import Path
import sys

import regression_guard_fit as fit
from regression_guard_fit import previous,BASE,OUT,PARENT,CHILD,encode,r,transfer,check

TARGET = Path("runs/regression-guard-transfer-01")
PATHS = dict(contrast=PARENT,full=BASE/"full.slie",guard=CHILD)


def panel():
    plan = r.read(OUT/"plan.json")
    spec = previous.setup()
    check(plan["tests"]==list(fit.fresh()) and spec["tasks"]==r.read(previous.TARGET/"full"/"plan.json")["tasks"],
          "panel drift")
    prompts = [spec["prefix"]+t[-1] for t in plan["tests"]]
    head, = encode([spec["prefix"]])
    ids = encode(prompts)
    check(len(head)==2048 and len(ids)==128 and all(p[:2048]==head and 2048<len(p)<=2144 for p in ids),"coverage")
    paths = [__file__,OUT/"plan.json",transfer.__file__,os.environ["SLIE_LIBRARY"],r.c.__file__,r.MODEL]
    return dict(spec,tasks=spec["tasks"]+plan["tests"],lengths=spec["lengths"]+list(map(len,ids)),
                guards=plan["guards"],trial={str(p):r.t.digest(p) for p in paths})


def generate(names):
    spec = panel()
    for name in names:
        path = PATHS[name]
        if name=="guard":
            fit.validate(r.read(OUT/"plan.json"))
        folder = TARGET/name
        folder.mkdir(mode=0o700,exist_ok=False,parents=True)
        (folder/"plan.json").write_text(json.dumps(dict(spec,adapter=r.t.digest(path))))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            for name in names:
                path = PATHS[name]
                raw = path.read_bytes()
                slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
                sections = [("fresh",1056,1184)]
                if name=="guard":
                    sections.extend([("transfer",0,192),("history",192,864),("confirmation",864,928),("wording",928,1056)])
                try:
                    for group,lo,hi in sections:
                        start = e.stats()["processed"]
                        bank = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                        cost = e.stats()["processed"]-start
                        check(cost==sum(n-2048+len(row)-1 for row,n in
                              zip(bank,spec["lengths"][lo:hi],strict=True)),"cost")
                        (TARGET/name/f"{fmt}-{group}.json").write_text(json.dumps(bank))
                        print(fmt,name,group,len(bank),cost,flush=True)
                finally:
                    check(e._retire(slot),"retire")


if __name__=="__main__":
    check(sys.argv[1] in ("controls","guard"),"arm")
    generate(("contrast","full") if sys.argv[1]=="controls" else ("guard",))
