"""Prefer the largest second-fit share preserving training wins and a positive margin floor."""
from pathlib import Path
import subprocess
import sys
from repair_strength import inputs, FIRST, SECOND, CLI, r, check, save, score, identity
from check_mix_down import verify

ROOT = Path("runs/repair-mix-01")
TOOL = Path("build-mix/slie-mix-down")
GRID = (250,500,750,900,950,990)


def artifact(n):
    return ROOT/f"{n}.slie"


def select(run):
    decisions,parent = inputs()
    paths = [__file__,TOOL,CLI,r.MODEL,parent,FIRST,SECOND,"experiments/check_mix_down.py",
             "experiments/repair_strength.py","experiments/second_scale.py"]
    plan = dict(grid=list(GRID),inputs={str(p):r.t.digest(p) for p in paths},
                rule="Highest second share retaining all first-fit training wins with at least 0.001 logit margin on repaired targets.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(plan==r.read(ROOT/"plan.json"),"mix plan")
    models = {0:FIRST,1000:SECOND}
    for n in GRID:
        p = models[n] = artifact(n)
        if run:
            subprocess.run([TOOL,r.MODEL,parent,FIRST,SECOND,p,str(n)],check=True,stdout=subprocess.PIPE,timeout=120)
        verify(parent,FIRST,SECOND,p,n)
    path = ROOT/"scores.tsv"
    passed,margins = score(run,path,models,[v for _,_,_,v in decisions])
    required = [k for k,v in enumerate(passed[0]) if v]
    repaired = [k for k in required if decisions[k][2]]
    check(len(required)==111 and len(repaired)==5 and sum(passed[1000])==110,"endpoint training checks")
    eligible = []
    stats = []
    for n in GRID:
        lost = [k for k in required if not passed[n][k]]
        floor = min(margins[n][k] for k in repaired)
        if not lost and floor>=0.001:
            eligible.append(n)
        stats.append(dict(share=n,lost=lost,minimum=floor,correct=sum(passed[n])))
    result = dict(stats=stats,chosen=max(eligible,default=None),trace=r.t.digest(path),
                  artifacts={str(n):r.t.digest(p) for n,p in models.items()})
    if run:
        save(ROOT/"selection.json",result)
    check(r.read(ROOT/"selection.json")==result,"mix audit")
    print(stats,result["chosen"],flush=True)
    return result


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    select(sys.argv[1]=="run")
