"""Measure the synchronous verification gap between two live neighbor events."""
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns as clock
import json
import os
import sys

from boundary_fit import r,check,transfer,PARENT
from slie_cpp import slice_bounds,slice_checks

SOURCE = Path("runs/boundary-transfer-01/plan.json")
MODES = ("off","serial","prepared")
TARGETS = (80,81,0,1)
OTHERS = (27,26)


def run_one(engine,slot,spec,index,mode,rules):
    indices = (index,*OTHERS)
    before = engine.stats()
    keys = [engine._submit(slot,spec["prefix"]+spec["tasks"][i][-1],16 if i==index else 20) for i in indices]
    start = clock()
    rows = [[],[],[]]
    counts = None
    for _ in range(256):
        batch = engine.tick()
        stamp = clock()-start
        for x in batch:
            row = rows[keys.index(x.id)]
            check(len(row)+1==x.generated,"order")
            row.append([x.token,x.piece.hex(),x.finish,x.cached_tokens,x.prompt_tokens,stamp])
        if counts is None and rows[0] and (rows[0][-1][2] or b"\n" in bytes.fromhex(rows[0][-1][1])):
            check(all(row and not row[-1][2] for row in rows[1:]),"neighbors")
            if not rows[0][-1][2]:
                check(engine.cancel(keys[0]),"cancel")
            counts = list(map(len,rows))
            raw = b"".join(bytes.fromhex(x[1]) for x in rows[0])
            first,sep,_ = raw.partition(b"\n")
            line = first+sep
            left,right = spec["tasks"][index][2:4]
            expected,a,b,prepared = rules
            t0 = clock()
            edit = None
            if mode=="serial":
                edit = slice_bounds.exchange(left,right,line,a,b)
            elif mode=="prepared":
                edit = prepared(left,right,line)
            elapsed = clock()-t0
            check(edit is None or edit==expected,"unexpected edit")
        if counts and all(row[-1][2] for row in rows[1:]):
            break
    stats = engine.stats()
    check(counts and stats["active"]==stats["queued"]==0 and
          stats["resident"]==stats["reserved"]==2048,"drain")
    return dict(index=index,mode=mode,rows=rows,counts=counts,ns=elapsed,
                edit=edit.hex() if edit else None,work=stats["processed"]-before["processed"])


def run(out):
    spec = r.read(SOURCE)
    lib = os.environ["SLIE_LIBRARY"]
    files = [PARENT,lib,r.MODEL,__file__,SOURCE,slice_bounds.__file__,slice_checks.__file__,
             r.c.__file__,transfer.__file__]
    inputs = {str(p):r.t.digest(p) for p in files}
    check(all(inputs[str(p)]==spec["inputs"][str(p)] for p in (PARENT,lib,r.MODEL,transfer.__file__)),"drift")
    out.mkdir(mode=0o700,exist_ok=False)
    rules = {}
    costs = []
    for i in TARGETS:
        ref,a,b = transfer.specification(spec["tasks"][i])
        t0 = clock()
        prepared = slice_bounds.prepare(a,b)
        costs.append(clock()-t0)
        rules[i] = ref,a,b,prepared
    orders = list(permutations(MODES))
    (out/"plan.json").write_text(json.dumps(dict(inputs=inputs,targets=TARGETS,others=OTHERS,
                    orders=orders,setup_ns=costs,formats=spec["formats"])))
    for fmt in spec["formats"]:
        with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=3,
                        public_prefix=spec["prefix"],kv_format=fmt) as engine:
            check(Path(engine._lib._name).samefile(lib),"library")
            raw = PARENT.read_bytes()
            slot = engine._stage(PARENT,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
            for mode in MODES:
                run_one(engine,slot,spec,81,mode,rules[81])
            with (out/f"{fmt}.jsonl").open("x") as log:
                for order in orders:
                    for i in TARGETS:
                        for mode in order:
                            row = run_one(engine,slot,spec,i,mode,rules[i])
                            print(json.dumps(row),file=log,flush=True)
                    print(fmt,order,flush=True)
            check(engine._retire(slot),"retire")


if __name__=="__main__":
    run(Path(sys.argv[1]))
