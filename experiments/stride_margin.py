"""Select the weakest appended delta meeting a fixed training-only margin on Metal."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

from stride_update import ROOT as SOURCE, PARENT, fit, check, r
from zero_scores import CLI
from paired_start import serialize

ROOT = Path("runs/stride-margin-01")
FULL = SOURCE/"child.slie"
SCALE = Path("build-target-init/slie-scale-down")
GRID = tuple(range(25,1001,25))
FLOOR = .1
STEPS = (9,2,4)


def examples():
    prefix = "".join(f"# Catalog field {i} has integer value {i%17}.\n" for i in range(145))+"# End"
    prefix += " item"*(2048-len(fit.encode([prefix+"\n"])[0]))+"\n"
    prompts = [prefix+f"def sublist(rows, qty):\n"
               f"    # Remove the first qty items of rows. Select indices 0, {s}, {2*s}, {3*s}, ... from the result.\n"
               "    # Use Python slicing with 0 <= qty <= len(rows).\n    return" for s in STEPS]
    head,suffix,*ids = fit.encode([prefix," rows[qty::",*prompts])
    check(len(head)==2048 and suffix==[6978,58,29303,486] and all(p[:2048]==head for p in ids),"tokenization")
    return [[len(p),*p,*suffix,15+s,15] for p,s in zip(ids,STEPS,strict=True)]


def artifact(amount):
    return FULL if amount==1000 else ROOT/f"{amount}.slie"


def identity(path):
    data = path.read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[-32:]==sha256(data[:-32]).digest(),"adapter integrity")
    return data[-32:].hex()


def choose(scores):
    check(set(scores)==set(GRID),"grid coverage")
    for values in scores.values():
        check(len(values)==len(STEPS) and all(type(v) in (int,float) and math.isfinite(v) for v in values),
              "invalid margin")
    return next((a for a in GRID if min(scores[a])>=FLOOR),None)


def read_scores(path,names,rows):
    result = {a:[] for a in names.values()}
    with path.open() as f:
        for row in csv.DictReader(f,delimiter="\t"):
            if row["adapter"]=="base":
                continue
            check(row["adapter"] in names,"unrecognized adapter")
            values = result[names[row["adapter"]]]
            k = int(row["row"])
            check(k==len(values) and k<len(rows),"score index")
            v = rows[k]
            gap = float(row["margin"])
            rank = int(row["rank"])
            check(int(row["position"])==len(v)-3 and int(row["target"])==v[-2]
                  and int(row["reference"])==v[-1] and int(row["rival"])!=v[-2]
                  and rank>=1 and (rank==1)==(int(row["predicted"])==v[-2])
                  and (gap==0 or (gap>0)==(rank==1)) and math.isfinite(gap),"score alignment")
            values.append(gap)
    return result


def select(run):
    rows = examples()
    payload = b"".join(map(serialize,rows))
    plan = dict(grid=list(GRID),floor=FLOOR,steps=list(STEPS),payload=sha256(payload).hexdigest(),
                inputs={str(p):r.t.digest(p) for p in (__file__,FULL,PARENT,SCALE,CLI,r.MODEL,r.BUILD/"slie")})
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    parent,full = identity(PARENT),identity(FULL)
    check(FULL.read_bytes()[88:120].hex()==parent,"source lineage")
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
