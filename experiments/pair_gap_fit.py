"""Train the same asymmetric correction with a paired first-decision objective."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import paired_asymmetric as prior
from paired_asymmetric import PARENT,fit,r,check

ROOT = Path("runs/pair-gap-01")
TOOL = Path("build-lens/slie-fit-down")


def build():
    old,body = prior.build()
    prior.validate(old)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"paired-windows-v1\nshared-prefix-v1")
    paths = [__file__,TOOL,prior.ROOT/"plan.json",prior.ROOT/"fit.json",PARENT,r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},recipe=sha256(header+body).hexdigest(),
                criterion=old["criterion"]),body


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    data = (ROOT/"child.slie").read_bytes()
    check(data[:8]==b"SLIEFFN1" and data[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and data[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and data[88:120]==PARENT.read_bytes()[-32:] and data[88:120].hex()==info["parent_id"]
          and data[-32:]==sha256(data[:-32]).digest() and data[-32:].hex()==info["adapter_id"],"lineage")
    control = r.read(prior.ROOT/"fit.json")["info"]
    for key in ("rank","target_kv","initial_nll","targets","protected_rows","metal_int4_rows",
                "metal_int8_rows","metal_fp32_rows","shared_prefix","processed_tokens"):
        check(info[key]==control[key],key)
    check(info["window_pairs"]=="8" and 0<int(info["steps"])<=24
          and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf")
          and float(info["training_nll"])<=float(info["objective"])<float(info["initial_objective"])<float("inf"),
          "fit")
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
                                       "--pair-windows","--parent",PARENT],input=body,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        with (ROOT/"fit.json").open("x") as f:
            json.dump(dict(seconds=monotonic()-start,info=info),f)
    print(validate(plan))
