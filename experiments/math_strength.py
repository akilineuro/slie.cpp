"""Freeze the weakest arithmetic delta retaining every teacher success of the full fit."""
from pathlib import Path
import subprocess
import sys
from compact_continue import CHILD, ROOT as SOURCE, examples, validate, identity, selected, score, CLI, r, check, save
from second_scale_bench import TOOL
from check_delta_down import verify

ROOT = Path("runs/math-strength-01")
GRID = (250,400,500,600,700,750,800,850,900,925,950,975,990,995,999,1000)


def artifact(n):
    return CHILD if n==1000 else ROOT/"grid"/f"{n}.slie"


def select(run):
    plan = r.read(SOURCE/"fit-plan.json")
    validate(plan)
    check(all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"fit inputs")
    parent = selected()
    *_,rows = examples()
    before,_ = score(False,SOURCE/"before.tsv",dict(parent=parent),rows)
    full,full_gaps = score(False,SOURCE/"after.tsv",dict(full=CHILD),rows)
    required = [i for i,v in enumerate(full["full"]) if v]
    repaired = [i for i in required if not before["parent"][i]]
    check(len(rows)==90 and len(required)==80 and len(repaired)==12,"training coverage")
    files = [__file__,CLI,TOOL,parent,CHILD,r.MODEL,SOURCE/"fit-plan.json",SOURCE/"before.tsv",SOURCE/"after.tsv",
             "experiments/second_scale.py","experiments/check_delta_down.py"]
    manifest = dict(inputs={str(p):r.t.digest(p) for p in files},grid=list(GRID),required=required,repaired=repaired,
                    rule="Lowest share preserving all full-strength teacher wins and 0.1 logit margins on the 12 repairs.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
        subprocess.run([TOOL,r.MODEL,CHILD,ROOT/"grid","--grid",",".join(map(str,GRID[:-1])),"--parent",parent],
                       check=True,capture_output=True,timeout=90)
    check(r.read(ROOT/"plan.json")==manifest,"selection plan")
    stats,eligible,files = [],[],{}
    for start in range(0,len(GRID),8):
        models = {n:artifact(n) for n in GRID[start:start+8]}
        for n,path in models.items():
            if n!=1000:
                verify(parent,CHILD,path,n,dict(parent_id=identity(parent),source_id=identity(CHILD),
                    adapter_id=identity(path),strength=str(n),recipe_id=path.read_bytes()[56:88].hex()))
        file = ROOT/f"scores-{start}.tsv"
        passed,gaps = score(run,file,models,rows)
        files[file.name] = r.t.digest(file)
        for n in models:
            lost = [i for i in required if not passed[n][i]]
            floor = min(gaps[n][i] for i in repaired)
            if not lost and floor>=.1:
                eligible.append(n)
            stats.append(dict(strength=n,lost=lost,margin=floor,correct=sum(passed[n])))
    check(gaps[1000]==full_gaps["full"] and eligible,"baseline reproduction")
    n = min(eligible)
    result = dict(chosen=n,digest=r.t.digest(artifact(n)),stats=stats,files=files)
    if run:
        save(ROOT/"selection.json",result)
    check(r.read(ROOT/"selection.json")==result,"selection audit")
    print(n,[(v["strength"],v["correct"],round(v["margin"],4)) for v in stats])
    return artifact(n)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    select(sys.argv[1]=="run")
