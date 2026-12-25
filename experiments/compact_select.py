"""Freeze a training-only rank selection with room for another four components."""
from pathlib import Path
from hashlib import sha256
import subprocess
import sys
from mix_last_fit import ROOT as SOURCE, selected_parent, r, check, save, identity
from repair_strength import inputs
from second_scale import score, CLI

ROOT = Path("runs/compact-01")
TOOL = Path("build-mix/slie-compact-down")
TIP = SOURCE/"grid-0/50.slie"
GRID = tuple(range(21,29))


def artifact(n):
    return ROOT/f"{n}.slie"


def select(run):
    rows,parent = inputs()
    check(r.t.digest(TIP)==r.read(SOURCE/"selection.json")["digest"] and
          identity(selected_parent())==TIP.read_bytes()[88:120].hex(),"tip lineage")
    paths = [__file__,TOOL,CLI,parent,selected_parent(),TIP,r.MODEL,"src/compact_down.cpp","experiments/second_scale.py"]
    plan = dict(grid=list(GRID),inputs={str(p):r.t.digest(p) for p in paths},
                rule="Smallest rank winning all 112 training decisions with minimum margin >= 0.001.")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(r.read(ROOT/"plan.json")==plan,"plan")
    models = {}
    for n in GRID:
        path = models[n] = artifact(n)
        if run:
            subprocess.run([TOOL,r.MODEL,path,str(n),parent,selected_parent(),TIP],check=True,stdout=subprocess.PIPE,timeout=90)
        raw = path.read_bytes()
        tag = sha256(f"compact-down-v1/{identity(parent)}/{identity(TIP)}/{n}\n".encode()).digest()
        check(raw[56:88]==tag and raw[88:120]==parent.read_bytes()[-32:] and
              int.from_bytes(raw[16:20],"little")==n and raw[24:56].hex()==plan["inputs"][str(r.MODEL)],"recipe")
    file = ROOT/"scores.tsv"
    passes,gaps = score(run,file,models,[v for _,_,_,v in rows])
    good = [n for n in GRID if all(passes[n]) and min(gaps[n])>=.001]
    result = dict(chosen=min(good,default=None),trace=r.t.digest(file),stats=[
        dict(rank=n,passed=sum(passes[n]),minimum=min(gaps[n]),digest=r.t.digest(models[n])) for n in GRID])
    if run:
        save(ROOT/"selection.json",result)
    check(r.read(ROOT/"selection.json")==result,"selection audit")
    print(result["chosen"],[(v["rank"],v["passed"],round(v["minimum"],6)) for v in result["stats"]])


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    select(sys.argv[1]=="run")
