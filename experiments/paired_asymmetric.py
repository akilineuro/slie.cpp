"""Two keep labels, four remove labels, replay remaining verified keep choices."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import paired_start as prior
from paired_start import PARENT, TOOL, check, fit, r, serialize

ROOT = Path("runs/paired-asymmetric-01")
SCORES = prior.ROOT/"decisions.tsv"


def replay(i, row, scores):
    n,first,*ids = map(int,row.split()[1:])
    check(i%2==0 and row.startswith(b"span-at ") and first==n+2 and len(ids)==n+6,"keep span")
    for j in range(4,8):
        entry = scores[14*(i//2)+j]
        check(int(entry["position"])==n+j and int(entry["target"])==int(entry["predicted"])
              and int(entry["rank"])==1, "unverified keep suffix")
        if j<6:
            check(ids[n+j]==int(entry["target"]), "wrong suffix")
        else:
            ids.append(int(entry["target"]))
    return serialize(["keep-at-int4",n,n+4,*ids[:-1]])


def build():
    plan,bodies = prior.build()
    check(plan==r.read(prior.ROOT/"plan.json"),"source plan")
    for width in prior.WIDTHS:
        prior.validate(plan,width)
    with SCORES.open() as stream:
        parent = PARENT.read_bytes()[-32:].hex()
        records = [rec for rec in csv.DictReader(stream,delimiter="\t") if rec["adapter"]==parent]
    scores = {int(v["row"]):v for v in records}
    check(len(records)==112 and set(scores)==set(range(112)), "decision coverage")
    short,long = [bodies[w].splitlines(keepends=True) for w in (2,4)]
    check(short[:35]==long[:35] and len(short)==len(long)==51,"guards")
    guards, targets = list(short[:35]), []
    for i in range(16):
        a,b = short[35+i],long[35+i]
        check(b.split()[:-2]==a.split(),"prefix")
        if i%2==0:
            guards.append(replay(i,b,scores))
        targets.append(b if i%2 else a)
    payload = b"".join(guards+targets)
    paths = [__file__,TOOL,SCORES,prior.ROOT/"plan.json",PARENT,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths}, recipe=sha256(fit.HEADER+payload).hexdigest(),
                criterion=plan["criterion"]),payload


def validate(plan):
    check(plan==r.read(ROOT/"plan.json"),"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    expected = dict(rank="20",target_kv="int4",steps="24",targets="48",protected_rows="356",
                    metal_int4_rows="64",metal_int8_rows="54",metal_fp32_rows="60")
    check(all(info[k]==v for k,v in expected.items()) and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
