"""Accumulate new calibration failures and refit from the original rank-16 parent."""
import json
from hashlib import sha256
import subprocess
import sys
from time import monotonic

from early_target import (ROOT as PREVIOUS, base, collect, build as initial,
                          validate as validate_initial, fit, r, check, insert, PARENT)
from stride_target import targeted
from stride_replay_eval import compare_replay

ROOT = PREVIOUS/"round2"


def extend(existing,extra):
    by_row = {v[0]:v for v in existing}
    check(len(by_row)==len(existing) and extra,"nonempty new positions")
    for row in extra:
        check(row[0] not in by_row,"repeated regression")
        by_row[row[0]] = row
    return [by_row[k] for k in sorted(by_row)]


def build(calibration):
    risk,other,banks,prompts = calibration
    old,_,body = initial(calibration)
    validate_initial(old)
    saved = r.read(PREVIOUS/"answers.json")
    check(all(r.t.digest(p)==v for p,v in saved["manifest"].items()),"first replay inputs")
    tested = dict(parent=banks["parent"],full=saved["probe"])
    losses = compare_replay(other,tested,risk["ids"])["full"]["lost"]
    original,pos = targeted(prompts,banks,risk["lost"])
    additional,new = targeted(prompts,tested,losses)
    positions = extend(pos,new)
    check(pos==old["positions"],"initial selection")
    payload = insert(body,original+additional,len(positions))
    header = fit.HEADER.replace(b"shared-prefix-v1",b"paired-windows-v1\nshared-prefix-v1")
    files = [__file__,PREVIOUS/"fit-plan.json",PREVIOUS/"answers.json",PARENT,r.MODEL,base.TOOL]
    return dict(inputs={str(p):r.t.digest(p) for p in files},positions=positions,
                recipe=sha256(header+payload).hexdigest(),criterion=old["criterion"]),payload,body


def validate(plan):
    check(r.read(ROOT/"fit-plan.json")==plan,"fit inputs")
    info = r.read(ROOT/"fit.json")["info"]
    ref = r.read(base.ROOT/"fit.json")["info"]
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
        ROOT.mkdir(mode=0o700)
        with (ROOT/"fit-plan.json").open("x") as f:
            json.dump(plan,f)
        start = monotonic()
        raw = subprocess.check_output([base.TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--pair-windows","--parent",PARENT],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        with (ROOT/"fit.json").open("x") as f:
            json.dump(dict(seconds=monotonic()-start,info=info),f)
    print(validate(plan))
