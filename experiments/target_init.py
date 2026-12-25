"""Rotate only the initial LoRA input factors, holding seed, rank and replay fixed."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import monotonic

import repair_gap as baseline
from repair_gap import PARENT,fit,check,r

ROOT = Path("runs/target-init-01")
TOOL = Path("build-target-init/slie-fit-down")


def build():
    base,body = baseline.build()
    baseline.validate(base)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    paths = [__file__,TOOL,PARENT,baseline.ROOT/"plan.json",baseline.ROOT/"fit.json",r.MODEL]
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(header+body).hexdigest(),
                masks=base["masks"],criterion=base["criterion"])
    return plan,body


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    control = r.read(baseline.ROOT/"fit.json")["info"]
    for k in ("rank","targets","protected_rows","metal_int4_rows","metal_int8_rows","metal_fp32_rows",
              "target_kv","processed_tokens","initial_nll"):
        check(control[k]==info[k],k)
    check(info["target_init"]=="1" and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,body = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700,exist_ok=True)
        with (ROOT/"plan.json").open("x") as f:
            json.dump(plan,f)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        with (ROOT/"fit.json").open("x") as f:
            json.dump(dict(seconds=monotonic()-start,info=info),f)
    print(validate(plan))
