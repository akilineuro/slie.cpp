"""Repeat the second update with cumulative verified calibration replay."""
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic
import first_scale_fit as prior
from history_margins import ROOT as SOURCE, collect, r, fit, check, save
from plain_calibration_fit import protect
from slie_cpp.rehearsal import plan_replay

ROOT = SOURCE/"weakest"
CHILD = ROOT/"child.slie"
TOOL = prior.control.TOOL


def build():
    old,body,rows,parent = prior.build()
    info = prior.validate(old)
    marks,gaps,prompts,bank = collect(False)
    existing = tuple(map(tuple,old["positions"]))
    history = [dict(enumerate(marks[k])) for k in ("start","middle")]
    selection = plan_replay(history,gaps,existing,capacity=512-int(info["protected_rows"])//2)
    check(len(selection.weakest)==68 and len(selection.acquired)==3,"control counts")
    guards = body.splitlines(keepends=True)
    inherited = protect(prompts,bank,existing).splitlines(keepends=True)
    check(all(guards.count(v)==1 for v in inherited),"inherited control mismatch")
    extra = protect(prompts,bank,selection.added)
    check(all(v not in guards for v in extra.splitlines(keepends=True)),"repeated guard")
    i = body.index(b"span-at ")
    updated = body[:i]+extra+body[i:]
    check(len(updated)<=2<<20 and updated[updated.index(b"span-at "):]==body[i:],"payload")
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    files = [__file__,prior.__file__,TOOL,r.MODEL,parent,SOURCE/"plan.json",SOURCE/"gaps.json",
             prior.ROOT/"plan.json",prior.ROOT/"fit.json","python/slie_cpp/rehearsal.py",
             "experiments/plain_calibration_fit.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},recipe=sha256(header+updated).hexdigest(),
                positions=asdict(selection),size=len(updated),parent=prior.identity(parent))
    return json.loads(json.dumps(plan)),updated,rows,parent


def validate(plan):
    check(r.read(ROOT/"plan.json")==plan,"changed fit inputs")
    info = r.read(ROOT/"fit.json")["info"]
    old = r.read(prior.ROOT/"fit.json")["info"]
    extra = len(plan["positions"]["added"])
    raw = CHILD.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and
          raw[56:88].hex()==plan["recipe"]==info["recipe_id"] and
          raw[88:120].hex()==plan["parent"]==info["parent_id"] and
          prior.identity(CHILD)==info["adapter_id"],"adapter lineage")
    check(all(info[k]==old[k] for k in ("rank","targets","steps","target_kv","target_init",
          "metal_int8_rows","metal_fp32_rows")) and int(info["metal_int4_rows"])==109+extra
          and int(info["protected_rows"])==446+2*extra and
          abs(float(info["initial_nll"])-float(old["initial_nll"]))<1e-5 and
          0<float(info["training_nll"])<float(info["initial_nll"]) and
          0<=float(info["max_drift"])<1e-4,"matched fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plan,payload,_,path = build()
    print(len(plan["positions"]["added"]),len(payload),flush=True)
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,CHILD,"--seed","101",*fit.FLAGS,
                                       "--target-init","--parent",path],input=payload,timeout=600)
        info = dict(line.split("\t") for line in raw.decode().splitlines())
        save(ROOT/"fit.json",dict(seconds=monotonic()-start,info=info))
    print(validate(plan))
