"""Choose the first rank-20 strength preserving every full-strength training pass."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from plain_residual_fit import PARENT as FULL, base, fit, r, check
from early_risk import PARENT
from stride_margin import SCALE, identity
from priority_time import subset, save, transfer, grade
from count_replay_eval import grade as reference

ROOT = Path("runs/first-scale-01")
GRID = tuple(range(100,1001,100))


def artifact(n):
    return FULL if n==1000 else ROOT/f"{n}.slie"


def select(results,required):
    check(required and list(results)==list(GRID[:len(results)]),"grid coverage")
    for n,marks in results.items():
        check(len(marks)==16 and all(v in ("pass","wrong","unsupported") for v in marks),"grades")
        if all(marks[i]=="pass" for i in required):
            check(n==next(reversed(results)),"continued past first match")
            return n
    return None


def search(run):
    source = FULL.parent/"answers.json"
    saved = r.read(source)
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    train = subset(spec,list(range(16)))
    parent,full = identity(PARENT),identity(FULL)
    check(FULL.read_bytes()[88:120].hex()==parent and saved["manifest"][str(FULL)]==r.t.digest(FULL),
          "lineage")
    inputs = [__file__,PARENT,FULL,source,base.ROOT/"answers.json",SCALE,r.MODEL,r.BUILD/"slie",
              os.environ["SLIE_LIBRARY"],"experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    grader = grade if run else reference
    marks = grader(train,dict(full=saved["bank"][:16]))[0]["full"]
    required = [i for i,v in enumerate(marks) if v=="pass"]
    check(len(required)==12,"training baseline")
    plan = dict(grid=list(GRID),inputs={str(p):r.t.digest(p) for p in inputs},required=required)
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(plan==r.read(ROOT/"plan.json"),"plan")
    results = {}
    engine = None
    try:
        for n in GRID:
            path = artifact(n)
            dest = ROOT/f"{n}.json"
            if run:
                if n!=1000:
                    subprocess.run([SCALE,r.MODEL,FULL,path,str(n),"--parent",PARENT],
                                   check=True,stdout=subprocess.PIPE,timeout=60)
                if engine is None:
                    engine = r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                                        public_prefix=train["prefix"],kv_format="int4")
                slot = engine._stage(path,identity(path),parent,final_down=True)
                try:
                    bank = transfer.collect(engine,slot,train)
                finally:
                    check(engine._retire(slot),"retire")
                save(dest,dict(adapter=identity(path),bank=bank))
            raw = path.read_bytes()
            if n!=1000:
                recipe = f"scale-down-delta-v1/{parent}/{full}/{n}\n".encode()
                check(raw[:56]==FULL.read_bytes()[:56] and raw[56:88]==sha256(recipe).digest()
                      and raw[88:120].hex()==parent,"scaled lineage")
            data = r.read(dest)
            check(data["adapter"]==identity(path),"identity")
            results[n] = grader(train,dict(sample=data["bank"]))[0]["sample"]
            chosen = select(results,required)
            print(n,results[n].count("pass"),chosen,flush=True)
            if chosen is not None:
                break
    finally:
        if engine is not None:
            engine.close()
    check(chosen is not None,"no match")
    report = dict(strength=chosen,marks={str(k):v for k,v in results.items()})
    if run:
        save(ROOT/"selection.json",report)
    check(report==r.read(ROOT/"selection.json"),"selection")
    return spec,chosen


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    search(sys.argv[1]=="run")
