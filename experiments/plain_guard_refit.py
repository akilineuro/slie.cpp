"""Refit from rank 20 with the calibration regression protected at its first divergence."""
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

import plain_residual_fit as prior
from plain_residual_fit import PARENT, SOURCE, TOOL, check, fit, r, previous
from plain_risk import EARLY, select
from stride_batch_grade import grade

ROOT = prior.ROOT/"guarded"


def add_replay(payload,guards):
    lines = guards.splitlines(keepends=True)
    check(len(lines)==1 and lines[0].startswith(b"keep-at-int4 ") and guards.endswith(b"\n"),"one guard")
    start = payload.index(b"span-at ")
    check(start and payload[start-1:start]==b"\n" and guards not in payload,"new replay")
    return payload[:start]+guards+payload[start:]


def build():
    plan,payload,rows = prior.build()
    prior.validate(plan)
    traces = r.read(prior.ROOT/"answers.json")
    check(all(r.t.digest(k)==v for k,v in traces["manifest"].items()),"calibration source")
    spec = r.read(EARLY/"plan.json")["spec"]
    banks = dict(parent=r.read(SOURCE/"answers.json")["probe"],child=traces["probe"])
    grades,_,_ = grade(spec,banks)
    existing = tuple(tuple(p) for p in r.read(SOURCE/"plan.json")["positions"])
    selection = select(banks,grades,existing)
    check(len(selection.added)==1 and grades["parent"].count("pass")==72,"calibration coverage")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"]])
    extra = previous.protect(prompts,banks["parent"],selection.added)
    data = add_replay(payload,extra)
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    paths = [__file__,prior.ROOT/"answers.json",prior.ROOT/"plan.json",prior.ROOT/"fit.json",
             "experiments/plain_risk.py","python/slie_cpp/replay_selection.py","experiments/stride_batch_grade.py"]
    updated = dict(plan,positions=[list(p) for p in selection.positions],recipe=sha256(header+data).hexdigest())
    updated["inputs"] = dict(plan["inputs"],**{str(p):r.t.digest(p) for p in paths})
    return updated,data,rows


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"manifest")
    info = r.read(ROOT/"fit.json")["info"]
    old = r.read(prior.ROOT/"fit.json")["info"]
    raw = (ROOT/"child.slie").read_bytes()
    check(raw[:8]==b"SLIEFFN1" and raw[24:56].hex()==plan["inputs"][str(r.MODEL)]
          and raw[56:88].hex()==info["recipe_id"]==plan["recipe"]
          and raw[88:120]==PARENT.read_bytes()[-32:] and raw[88:120].hex()==info["parent_id"]
          and raw[-32:]==sha256(raw[:-32]).digest() and raw[-32:].hex()==info["adapter_id"],"adapter")
    keys = ("rank","targets","metal_int8_rows","metal_fp32_rows","target_kv","target_init","initial_nll","steps")
    check(all(info[k]==old[k] for k in keys) and info["protected_rows"]=="446" and info["metal_int4_rows"]=="109"
          and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"]),"matched refit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,payload,_ = build()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,ROOT/"child.slie","--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",PARENT],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        (ROOT/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
    print(validate(plan))
