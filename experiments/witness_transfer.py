"""Matched fresh generation for the Contrast and Witness adapters."""
import json
import os
from pathlib import Path
import sys

import witness_fit as fit
from witness_fit import SOURCE,PARENT,BANK,ROOT,r,transfer,check
from slie_cpp import slice_checks,paired_checks


def panel():
    spec = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==v for p,v in spec["inputs"].items()),"frozen inputs")
    old,live = r.read(SOURCE),r.read(BANK/"plan.json")
    prefix = live["prefix"]
    check(prefix==old["prefix"] and spec["tests"]==list(fit.held()),"panel")
    tasks = spec["tests"]+live["tasks"]+old["tasks"]
    check(len({t[-1] for t in tasks})==len(tasks)==864,"coverage")
    for a,b in zip(tasks[:192:2],tasks[1:192:2],strict=True):
        check(a[0]=="head" and b[0]=="drop" and a[1:4]==b[1:4] and
              a[-1].replace("Keep","Remove")==b[-1],"opposite mismatch")
    head, = r.encode([prefix])
    lengths = []
    for start in range(0,len(tasks),32):
        ids = r.encode([prefix+t[-1] for t in tasks[start:start+32]])
        check(len(head)==2048 and all(x[:2048]==head and 2048<len(x)<=2144 for x in ids),"boundaries")
        lengths.extend(map(len,ids))
    check(len(lengths)==864 and lengths[128:]==live["lengths"]+old["lengths"],"length drift")
    lib = os.environ["SLIE_LIBRARY"]
    check(spec["inputs"][lib]==r.t.digest(lib),"library")
    files = [__file__,ROOT/"plan.json",r.c.__file__,transfer.__file__,slice_checks.__file__,paired_checks.__file__]
    return dict(tasks=tasks,prefix=prefix,lengths=lengths,formats=live["formats"],selected=spec["selected"],
                protected=[336+i for i in old["protected"]],inputs={str(p):r.t.digest(p) for p in files})


def run(out,name):
    check(name in ("contrast","witness"),"arm")
    if name=="witness":
        fit.run(ROOT,False)
    path = PARENT if name=="contrast" else ROOT/"witness.slie"
    spec = panel()
    folder = out/name
    folder.mkdir(mode=0o700,exist_ok=False,parents=True)
    (folder/"plan.json").write_text(json.dumps(dict(spec,adapter=r.t.digest(path))))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            raw = path.read_bytes()
            slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            try:
                for group,lo,hi in (("transfer",0,192),("history",192,864)):
                    before = e.stats()
                    rows = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][lo:hi]))
                    work = e.stats()["processed"]-before["processed"]
                    check(work==sum(n-2048+len(row)-1 for n,row in
                          zip(spec["lengths"][lo:hi],rows,strict=True)),"accounting")
                    (folder/f"{fmt}-{group}.json").write_text(json.dumps(rows))
                    print(name,fmt,group,len(rows),work,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2])
