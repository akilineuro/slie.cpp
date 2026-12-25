"""Unassisted generation with the shared Metal execution settings of the baseline."""
from pathlib import Path
import json
import os
import sys

import zero_fit as fit
from zero_fit import BASE,OUT,ARMS,PARENT,encode,check,r,transfer

DEST = Path("runs/zero-transfer-01")
PATHS = {"parent":PARENT,**{arm:OUT/f"{arm}.slie" for arm in ARMS}}


def panel():
    plan = r.read(OUT/"plan.json")
    source = r.read(BASE/"plan.json")
    tests = plan["tests"]
    check(tests==list(fit.fresh()) and len({x[-1] for x in source["tasks"]+tests})==1440,"collision")
    prefix = source["prefix"]
    head, = encode([prefix])
    ids = encode([prefix+t[-1] for t in tests])
    check(len(head)==2048 and len(ids)==128 and all(p[:2048]==head and 2048<len(p)<=2144 for p in ids),"length")
    paths = [__file__,OUT/"plan.json",os.environ["SLIE_LIBRARY"],transfer.__file__,r.c.__file__,r.MODEL]
    return dict(tasks=source["tasks"]+tests,prefix=prefix,lengths=source["lengths"]+list(map(len,ids)),
                formats=source["formats"],inputs={str(p):r.t.digest(p) for p in paths},pairs=plan["pairs"])


def generate(arm,mode):
    spec = panel()
    path = PATHS[arm]
    if arm in ARMS:
        fit.validate(r.read(OUT/"plan.json"),arm)
    folder = DEST/arm
    manifest = dict(spec,adapter=r.t.digest(path))
    if mode=="fresh":
        folder.mkdir(mode=0o700,exist_ok=False,parents=True)
        (folder/"plan.json").write_text(json.dumps(manifest))
    else:
        check(mode=="history" and arm in ARMS and manifest==r.read(folder/"plan.json"),"history")
    for fmt in reversed(spec["formats"]):
        dest = folder/f"{fmt}-{mode}.json"
        check(not dest.exists(),"output exists")
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                        public_prefix=spec["prefix"],kv_format=fmt) as e:
            check(Path(e._lib._name).samefile(os.environ["SLIE_LIBRARY"]),"library")
            raw = path.read_bytes()
            slot = e._stage(path,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            try:
                start = e.stats()["processed"]
                ids = slice(1312,1440) if mode=="fresh" else slice(0,1312)
                bank = transfer.collect(e,slot,dict(spec,tasks=spec["tasks"][ids]))
                cost = e.stats()["processed"]-start
                check(cost==sum(n-2048+len(row)-1 for row,n in zip(bank,spec["lengths"][ids],strict=True)),"cost")
                dest.write_text(json.dumps(bank))
                print(arm,fmt,mode,len(bank),cost,flush=True)
            finally:
                check(e._retire(slot),"retire")


if __name__=="__main__":
    for arm in sys.argv[2:]:
        generate(arm,sys.argv[1])
