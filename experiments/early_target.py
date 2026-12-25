"""Repeat the paired update with replay on the first divergent calibration decisions."""
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

import pair_gap_fit as base
from early_risk import ROOT, SOURCE, PARENT, fit, r, check, collect
from stride_target import targeted


def insert(body,extra,n):
    original = body.splitlines(keepends=True)
    guards = extra.splitlines(keepends=True)
    check(len(original)==59 and len(guards)==n and 0<n<=128,"row counts")
    check(all(v.startswith(b"keep-at-int4 ") for v in guards) and
          all(v.startswith(b"span-at ") for v in original[43:]),"role")
    return b"".join(original[:43]+guards+original[43:])


def build(calibration):
    old,body = base.build()
    base.validate(old)
    report,_,banks,prompts = calibration
    guards,positions = targeted(prompts,banks,report["lost"])
    payload = insert(body,guards,len(positions))
    header = fit.HEADER.replace(b"shared-prefix-v1",b"paired-windows-v1\nshared-prefix-v1")
    files = [__file__,base.TOOL,base.__file__,PARENT,r.MODEL,SOURCE/"plan.json",SOURCE/"fit.json",
             ROOT/"plan.json",ROOT/"risk.json",ROOT/"parent.json",ROOT/"full.json","experiments/stride_target.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},recipe=sha256(header+payload).hexdigest(),
                positions=positions,criterion="All eight pairs, no lost passes, exact calibration retention")
    return plan,payload,body


def validate(plan):
    check(r.read(ROOT/"fit-plan.json")==plan,"fit inputs")
    info = r.read(ROOT/"fit.json")["info"]
    ref = r.read(SOURCE/"fit.json")["info"]
    raw = (ROOT/"child.slie").read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"]
          and raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"adapter")
    n = len(plan["positions"])
    check(all(info[k]==ref[k] for k in ("rank","window_pairs","targets","target_kv","initial_nll",
          "initial_objective","metal_int8_rows","metal_fp32_rows","shared_prefix")),"matched conditions")
    check(int(info["protected_rows"])==356+2*n and int(info["metal_int4_rows"])==64+n
          and 0<int(info["steps"])<=24 and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])
          and float(info["training_nll"])<=float(info["objective"])<float(info["initial_objective"]),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,payload,_ = build(collect(False))
    if sys.argv[1]=="run":
        with (ROOT/"fit-plan.json").open("x") as f:
            json.dump(plan,f)
        start = monotonic()
        raw = subprocess.check_output([base.TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--pair-windows","--parent",PARENT],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        with (ROOT/"fit.json").open("x") as f:
            json.dump(dict(seconds=monotonic()-start,info=info),f)
    print(validate(plan))
