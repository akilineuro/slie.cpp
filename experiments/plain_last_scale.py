"""Find the first qualifying strength in increasing order, without development labels."""
import csv
from hashlib import sha256
import json
import math
import subprocess
import sys

from plain_last_fit import ROOT as SOURCE, PARENT, check, r
from stride_margin import CLI,SCALE,GRID,FLOOR,identity,read_scores,examples,serialize

ROOT = SOURCE/"attenuated"
FULL = SOURCE/"child.slie"


def artifact(amount):
    return FULL if amount==1000 else ROOT/f"{amount}.slie"


def first(scores):
    check(len(scores)<=len(GRID) and list(scores)==list(GRID[:len(scores)]),"grid prefix")
    for i,margin in scores.items():
        check(type(margin) in (float,int) and math.isfinite(margin),"bad margin")
        if margin>=FLOOR:
            check(i==next(reversed(scores)),"overshot first crossing")
            return i
    return None


def select(run):
    row = examples()[0]
    row[-1] = 0
    payload = serialize(row)
    paths = [__file__,PARENT,FULL,CLI,SCALE,r.MODEL,r.BUILD/"slie",SOURCE/"fit.json",
             SOURCE/"plan.json","experiments/stride_margin.py"]
    plan = dict(grid=list(GRID),floor=FLOOR,payload=sha256(payload).hexdigest(),
                inputs={str(p):r.t.digest(p) for p in paths})
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    check(plan==r.read(ROOT/"plan.json"),"manifest")
    parent,full = identity(PARENT),identity(FULL)
    check(full==r.read(SOURCE/"fit.json")["info"]["adapter_id"] and FULL.read_bytes()[88:120].hex()==parent
          and r.read(SOURCE/"plan.json")["targets"]==[[3,4]],"single stride source")
    scores = {}
    for amount in GRID:
        path = artifact(amount)
        if amount!=1000:
            if run:
                subprocess.run([SCALE,r.MODEL,FULL,path,str(amount),"--parent",PARENT],
                               check=True,stdout=subprocess.PIPE,timeout=60)
            data = path.read_bytes()
            recipe = f"scale-down-delta-v1/{parent}/{full}/{amount}\n".encode()
            check(data[:56]==FULL.read_bytes()[:56] and data[56:88]==sha256(recipe).digest()
                  and data[88:120].hex()==parent,"scaled lineage")
        digest = identity(path)
        tsv = ROOT/f"{amount}.tsv"
        if run:
            raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",path],
                                          input=payload,timeout=180)
            with tsv.open("xb") as f:
                f.write(raw)
        values = read_scores(tsv,{digest:amount},[row])[amount]
        check(len(values)==1,"missing decision")
        scores[amount] = values[0]
        if first(scores) is not None:
            break
    check(first(scores) is not None,"no qualifying update")
    with tsv.open() as f:
        rec, = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==digest]
    nll = float(rec["nll"])
    check(0<=nll<math.inf,"selected NLL")
    result = dict(selected=amount,scores={str(k):v for k,v in scores.items()},nll=nll,digest=r.t.digest(path))
    if run:
        with (ROOT/"selection.json").open("x") as f:
            json.dump(result,f)
    check(r.read(ROOT/"selection.json")==result,"selection mismatch")
    return result


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(select(sys.argv[1]=="run"))
