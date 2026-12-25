"""Freeze the training-only margin selection for a targeted replay adapter."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from stride_margin import (CLI, PARENT, SCALE, GRID, FLOOR, STEPS, examples, identity,
                           choose, read_scores, check, r, serialize)
from stride_risk import ROOT as SOURCE

ROOT = Path("runs/stride-combined-01")
FULL = SOURCE/"child.slie"


def artifact(amount):
    return FULL if amount==1000 else ROOT/f"{amount}.slie"


def select(run):
    rows = examples()
    payload = b"".join(map(serialize,rows))
    plan = dict(grid=list(GRID),floor=FLOOR,steps=list(STEPS),payload=sha256(payload).hexdigest(),
                inputs={str(p):r.t.digest(p) for p in (__file__,"experiments/stride_margin.py",SOURCE/"fit.json",FULL,PARENT,SCALE,CLI,r.MODEL,r.BUILD/"slie")})
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    parent,full = identity(PARENT),identity(FULL)
    check(FULL.read_bytes()[88:120].hex()==parent,"source lineage")
    check(full==r.read(SOURCE/"fit.json")["info"]["adapter_id"],"targeted source")
    scores = {}
    for offset in range(0,len(GRID),8):
        amounts = GRID[offset:offset+8]
        names = {}
        for amount in amounts:
            model = artifact(amount)
            if amount!=1000:
                if run:
                    subprocess.run([SCALE,r.MODEL,FULL,model,str(amount),"--parent",PARENT],
                                   check=True,stdout=subprocess.PIPE,timeout=60)
                data = model.read_bytes()
                recipe = f"scale-down-delta-v1/{parent}/{full}/{amount}\n".encode()
                check(data[:56]==FULL.read_bytes()[:56] and data[56:88]==sha256(recipe).digest()
                      and data[88:120].hex()==parent,"scaled lineage")
            names[identity(model)] = amount
        path = ROOT/f"batch-{offset}.tsv"
        if run:
            raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",
                                            *map(artifact,amounts)],input=payload,timeout=240)
            with path.open("xb") as f:
                f.write(raw)
        scores.update(read_scores(path,names,rows))
        print(amounts[-1],scores[amounts[-1]],flush=True)
    selected = choose(scores)
    check(selected is not None,"no qualifying update")
    report = dict(selected=selected,digest=r.t.digest(artifact(selected)),scores={str(a):v for a,v in scores.items()})
    if run:
        (ROOT/"selection.json").write_text(json.dumps(report,allow_nan=False))
    check(r.read(ROOT/"selection.json")==report,"selection mismatch")
    return selected


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print("selected",select(sys.argv[1]=="run"))
