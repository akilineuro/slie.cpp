"""Protect known-correct decisions surrounding the first-token corrections."""
import csv
import json
from hashlib import sha256
from pathlib import Path
import subprocess
from time import monotonic

import zero_fit as fit
from zero_fit import OUT,PARENT,r,check

TOOL = Path("build-boundary/slie-fit-down")
CHILD = OUT/"boundary.slie"


def split_guards(row,head):
    kind,prompt,first,*tokens = row
    check(kind=="span-at" and first==prompt+(2 if head else 3) and len(tokens)==first+(6 if head else 1),"span")
    # The original unassisted answer establishes the prefix before divergence.
    yield ["keep-at-int4",prompt,prompt,*tokens[:first-1]]
    if head:
        # At the correct zero, five verified predictions follow through newline.
        yield ["keep-at-int4",prompt,first+1,*tokens[:-1]]


def build():
    plan,bodies = fit.build()
    check(plan==r.read(OUT/"plan.json"),"source")
    fit.validate(plan,"first")
    rows = bodies["span"].decode().splitlines()
    training = [line.split() for line in rows if line.startswith("span-at ")]
    check(len(training)==16,"targets")
    with (OUT/"scores.tsv").open() as f:
        scores = {int(x["row"]):x for x in csv.DictReader(f,delimiter="\t")
                  if x["adapter"]==PARENT.read_bytes()[-32:].hex()}
    check(len(scores)==56,"score panel")
    guards = []
    for k,fields in enumerate(training):
        row = [fields[0],*map(int,fields[1:])]
        if k%2==0:
            for j,token in enumerate(row[-5:],1):
                score = scores[7*(k//2)+j]
                check(int(score["rank"])==1 and int(score["target"])==token and
                      int(score["position"])==row[2]+j,"unverified suffix")
        guards.extend(split_guards(row,k%2==0))
    old = bodies["first"].splitlines(keepends=True)
    check(len(old)==35 and all(x.startswith(b"span-at ") for x in old[19:]),"training")
    payload = b"".join(old[:19])+"".join(" ".join(map(str,row))+"\n" for row in guards).encode()+b"".join(old[19:])
    paths = [TOOL,__file__,OUT/"plan.json",OUT/"scores.tsv",PARENT,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(fit.HEADER+payload).hexdigest(),
                criterion="diagnostic only, compare the same 16 training lines and the now-seen 128 probes"),payload


def validate():
    spec = r.read(OUT/"boundary-plan.json")
    check(all(r.t.digest(k)==v for k,v in spec["inputs"].items()),"inputs")
    info = r.read(OUT/"boundary.json")["info"]
    raw = CHILD.read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==spec["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==spec["recipe"]==info["recipe_id"] and
          raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"] and
          raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"lineage")
    check(info["protected_rows"]=="388" and info["metal_int4_rows"]=="80" and info["rank"]=="20"
          and info["target_kv"]=="int4" and info["targets"]=="16" and
          0<float(info["training_nll"])<float(info["initial_nll"])<float("inf") and
          0<=float(info["max_drift"])<1e-4,"training")


if __name__=="__main__":
    spec,payload = build()
    path = OUT/"boundary-plan.json"
    if not path.exists():
        path.write_text(json.dumps(spec))
    check(spec==r.read(path),"plan")
    if not CHILD.exists():
        start = monotonic()
        result = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*fit.FLAGS,"--parent",PARENT],
                                         input=payload,timeout=600)
        info = dict(row.split("\t") for row in result.decode().splitlines())
        print(info,flush=True)
        (OUT/"boundary.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    validate()
