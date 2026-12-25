"""Select weakest second update retaining every full-strength teacher success."""
import csv
from pathlib import Path
import subprocess
import sys
from first_scale_fit import build, validate, control, ROOT as LOW, identity, check, r, save
from stride_margin import SCALE, read_scores, serialize
from stride_warning_predict import CLI
from check_delta_down import verify

ROOT = Path("runs/second-scale-01")
GRID = tuple(range(50,1001,50))
ARMS = ("original","reduced")


def artifact(arm,n):
    source = control.ROOT if arm=="original" else LOW
    return source/"child.slie" if n==1000 else ROOT/arm/f"{n}.slie"


def score(run,path,models,rows):
    if run:
        data = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",*models.values()],
                                       input=b"".join(map(serialize,rows)),timeout=300)
        with path.open("xb") as f:
            f.write(data)
    names = {identity(p):n for n,p in models.items()}
    check(len(names)==len(models),"duplicate candidates")
    margins = read_scores(path,names,rows)
    passed = {n:[] for n in models}
    with path.open() as f:
        for rec in csv.DictReader(f,delimiter="\t"):
            if rec["adapter"]!="base":
                passed[names[rec["adapter"]]].append(int(rec["rank"])==1)
    check(all(len(passed[n])==len(rows) for n in models),"score coverage")
    return passed,margins


def choose(grid,screened,complete,required):
    check(tuple(screened)==grid and required and len(set(required))==len(required)
          and all(type(i) is int and 0<=i<112 for i in required),"grid or controls")
    tested = []
    for n in grid:
        check(type(screened[n]) is bool,"filter")
        if not screened[n]:
            continue
        tested.append(n)
        row = complete.get(n)
        check(type(row) is list and len(row)==112 and all(type(x) is bool for x in row),"missing scores")
        if all(row[i] for i in required):
            check(list(complete)==tested,"unaccounted scores")
            return n
    raise ValueError("no qualifying strength")


def select(run):
    plan,_,decisions,low = build()
    validate(plan)
    rows = [v for _,_,_,v in decisions]
    repairs = [i for i,(_,_,t,_) in enumerate(decisions) if t]
    check(len(rows)==112 and len(repairs)==6,"training rows")
    parents = dict(original=control.PARENT,reduced=low)
    if run:
        ROOT.mkdir(mode=0o700)
    result = {}
    for arm,parent in parents.items():
        dest = ROOT/arm
        full = artifact(arm,1000)
        paths = [__file__,CLI,SCALE,r.MODEL,parent,full,full.parent/"scores.tsv","experiments/check_delta_down.py"]
        ids = {identity(parent):"parent",identity(full):"full"}
        baseline = full.parent/"scores.tsv"
        read_scores(baseline,ids,rows)
        with baseline.open() as f:
            records = list(csv.DictReader(f,delimiter="\t"))
        def successful(label):
            group = [v for v in records if ids.get(v["adapter"])==label]
            check(len(group)==112,"baseline")
            return [i for i,v in enumerate(group) if int(v["rank"])==1]
        required = successful("full")
        check(len(required)==111 and successful("parent")==[i for i in range(112) if i not in repairs]
              and sum(i in required for i in repairs)==5,"prior repair coverage")
        # The first repaired decision is necessary. Its failure excludes a point.
        probe = next(i for i in repairs if i in required)
        manifest = dict(grid=list(GRID),required=required,probe=probe,
                        inputs={str(p):r.t.digest(p) for p in paths})
        if run:
            dest.mkdir()
            save(dest/"plan.json",manifest)
        check(manifest==r.read(dest/"plan.json"),"selection plan")
        screened,complete,files = {},{},{}
        for offset in range(0,len(GRID),8):
            models = {n:artifact(arm,n) for n in GRID[offset:offset+8]}
            for n,p in models.items():
                if n!=1000:
                    if run:
                        subprocess.run([SCALE,r.MODEL,full,p,str(n),"--parent",parent],
                                       check=True,stdout=subprocess.PIPE,timeout=60)
                    verify(parent,full,p,n,dict(parent_id=identity(parent),source_id=identity(full),
                           adapter_id=identity(p),strength=str(n),recipe_id=p.read_bytes()[56:88].hex()))
            path = dest/f"probe-{offset}.tsv"
            passed,_ = score(run,path,models,[rows[probe]])
            files[path.name] = r.t.digest(path)
            screened.update({n:v[0] for n,v in passed.items()})
        for n in GRID:
            if not screened[n]:
                continue
            path = dest/f"all-{n}.tsv"
            passed,_ = score(run,path,{n:artifact(arm,n)},rows)
            check(passed[n][probe],"filter disagreement")
            files[path.name] = r.t.digest(path)
            complete[n] = passed[n]
            if all(passed[n][i] for i in required):
                break
        chosen = choose(GRID,screened,complete,required)
        print(arm,chosen,"full panels",list(complete),flush=True)
        result[arm] = dict(chosen=chosen,digest=r.t.digest(artifact(arm,chosen)),files=files,
                           eliminated=[n for n,v in screened.items() if not v],
                           failed={str(n):[i for i,v in enumerate(row) if not v] for n,row in complete.items()})
    if run:
        save(ROOT/"selection.json",result)
    check(r.read(ROOT/"selection.json")==result,"selection mismatch")
    return result


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    select(sys.argv[1]=="run")
