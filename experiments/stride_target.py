"""Repeat the third stride update protecting the first divergent token on each lost calibration answer."""
import json
import subprocess
import sys
from hashlib import sha256
from time import monotonic

import stride_update as control
from stride_update import PARENT, TOOL, fit, check, r
from stride_risk import ROOT, collect
from paired_start import serialize


def targeted(prompts,banks,ids):
    check(ids and ids==sorted(set(ids)) and len(ids)<=289,"risk selection")
    lines,positions = [],[]
    for i in ids:
        check(0<=i<len(prompts) and prompts[i],"prompt")
        a,b = ([t[0] for t in banks[k][i]] for k in ("parent","full"))
        j = next((n for n,(x,y) in enumerate(zip(a,b)) if x!=y),None)
        check(j is not None,"no divergent decision")
        p = prompts[i]
        lines.append(serialize(["keep-at-int4",len(p),len(p)+j,*p,*a[:j]]))
        positions.append([i,j,a[j],b[j]])
    return b"".join(lines),positions


def build(calibration):
    old,body,rows = control.build()
    control.validate(old)
    report,_,banks,prompts = calibration
    ids = report["indexed"]["lost"]
    extra,positions = targeted(prompts,banks,ids)
    count = len(positions)
    cut = body.index(b"span-at ")
    payload = body[:cut]+extra+body[cut:]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    files = [__file__,ROOT/"risk.json",ROOT/"bank.json",control.ROOT/"plan.json",control.ROOT/"child.slie",TOOL,r.MODEL,PARENT]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},ids=ids,count=count,positions=positions,
                recipe=sha256(header+payload).hexdigest(),criterion=old["criterion"]+
                ", no replay line changes, no lost training decisions")
    return plan,payload,rows


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==plan["recipe"]==info["recipe_id"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    expected = dict(rank="28",targets="3",target_init="1",protected_rows=str(446+2*plan["count"]),metal_int4_rows=str(109+plan["count"]),
                    metal_int8_rows="54",metal_fp32_rows="60",target_kv="int4")
    check(all(info[k]==v for k,v in expected.items()) and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body,_ = build(collect(False))
    if sys.argv[1]=="run":
        check(not (ROOT/"plan.json").exists(),"existing run")
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
