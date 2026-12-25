"""Necessary-condition screen for losing a previously solved training decision."""
from pathlib import Path
import subprocess
import sys
from accumulate_fit import ROOT as SOURCE, previous, prior, check, r, save, validate
from second_scale import score, CLI, verify, identity

ROOT = Path("runs/repair-strength-01")
GRID = (250,500,750,900,950,990,999,1000)
TOOL = Path("build-grid/slie-scale-down")
FIRST = previous.ROOT/"first/child.slie"
SECOND = SOURCE/"second/child.slie"


def inputs():
    old,_,rows,parent = prior.build()
    prior.validate(old)
    for label,model,fn in (("first",FIRST,previous.validate),("second",SECOND,validate)):
        info = fn(label,r.read(model.parent/"plan.json"))
        check(info["parent_id"]==identity(parent),"different parent")
    check(len(rows)==112 and sum(t for _,_,t,_ in rows)==6,"training layout")
    return rows,parent


def trial(run):
    decisions,parent = inputs()
    row, = [v for i,j,t,v in decisions if t and (i,j)==(15,3)]
    paths = [__file__,TOOL,CLI,parent,FIRST,SECOND,r.MODEL,"experiments/check_delta_down.py"]
    plan = dict(grid=list(GRID),probe=[15,3],inputs={str(p):r.t.digest(p) for p in paths})
    folder = ROOT/"scaled"
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        subprocess.run([TOOL,r.MODEL,SECOND,folder,"--grid",",".join(map(str,GRID[:-1])),"--parent",parent],
                       check=True,stdout=subprocess.PIPE,timeout=90)
    check(plan==r.read(ROOT/"plan.json"),"strength plan")
    models = {}
    for n in GRID[:-1]:
        p = models[n] = folder/f"{n}.slie"
        verify(parent,SECOND,p,n,dict(parent_id=identity(parent),source_id=identity(SECOND),
               adapter_id=identity(p),strength=str(n),recipe_id=p.read_bytes()[56:88].hex()))
    models[1000] = SECOND
    path = ROOT/"screen.tsv"
    passed,gaps = score(run,path,models,[row])
    result = dict(eligible=[n for n,v in passed.items() if v[0]],trace=r.t.digest(path),
                  gaps=[v[0] for v in gaps.values()])
    if run:
        save(ROOT/"report.json",result)
    check(r.read(ROOT/"report.json")==result,"strength audit")
    print(result)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    trial(sys.argv[1]=="run")
