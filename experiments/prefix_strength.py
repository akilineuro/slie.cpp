"""Training-only diagnostic for a prefix/continuation conflict in the appended delta."""
import sys
import subprocess
from operation_prefix import ROOT, SEEDS, WIDTH, r, check, save, validate, model, prev, identity
from second_scale import SCALE, CLI, score, verify

DEST = ROOT/"strength"
GRID = tuple(range(125,1001,125))


def strength(run):
    plan = r.read(ROOT/"plan.json")
    spec = prev.prior.specs()["train"]["direct"]
    inputs = prev.fit.encode([spec["prefix"]+spec["tasks"][c["index"]][-1] for c in plan["cases"]])
    rows = []
    for c,p in zip(plan["cases"],inputs,strict=True):
        for j,t in enumerate(c["target"]):
            ref = next(k for k in c["target"] if k!=t)
            rows.append([len(p),*p,*c["target"][:j+1],ref])
    parent = model("parent")
    paths = [__file__,SCALE,CLI,r.MODEL,ROOT/"plan.json",parent,"experiments/check_delta_down.py",
             "experiments/second_scale.py",*[model("prefix"+s) for s in SEEDS]]
    manifest = dict(grid=list(GRID),inputs={str(p):r.t.digest(p) for p in paths})
    if run:
        DEST.mkdir(mode=0o700)
        save(DEST/"plan.json",manifest)
    check(r.read(DEST/"plan.json")==manifest,"inputs")
    result = {}
    for seed in SEEDS:
        validate("prefix"+seed)
        full = model("prefix"+seed)
        models = {str(n):DEST/f"{seed}-{n}.slie" for n in GRID[:-1]}
        for amount,path in models.items():
            if run:
                subprocess.run([SCALE,r.MODEL,full,path,amount,"--parent",parent],stdout=subprocess.PIPE,
                               timeout=60,check=True)
            verify(parent,full,path,int(amount),dict(parent_id=identity(parent),source_id=identity(full),
                adapter_id=identity(path),strength=amount,recipe_id=path.read_bytes()[56:88].hex()))
        models["1000"] = full
        correct,_ = score(run,DEST/f"{seed}.tsv",models,rows)
        result[seed] = {}
        for n,hits in correct.items():
            start = 0
            lengths,boundaries,complete = [],[],[]
            for c in plan["cases"]:
                size = len(c["target"])
                section = hits[start:start+size]
                lengths.append(section.index(False) if False in section else size)
                boundaries.append(section[WIDTH])
                if all(section):
                    complete.append(c["index"])
                start += size
            check(start==len(hits),"coverage")
            result[seed][n] = dict(lengths=lengths,boundaries=boundaries,exact=complete)
            print(seed,n,lengths,boundaries[0],complete,flush=True)
    if run:
        save(DEST/"report.json",result)
    check(r.read(DEST/"report.json")==result,"audit")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    strength(sys.argv[1]=="run")
