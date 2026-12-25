"""Matched fits varying only the verified stride decisions selected for replay."""
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

from balanced_bank import ROOT, check, r, save, collect, fit
from plain_calibration_fit import protect
from slie_cpp.balanced_replay import select_groups
import first_scale_fit as prior

TOOL = prior.control.TOOL
ARMS = ("balanced","uniform")


def build():
    old,body,rows,parent = prior.build()
    baseline = prior.validate(old)
    prompts,bank,eligible,source = collect(False)
    check(parent==source,"parent mismatch")
    spec = r.read(ROOT/"plan.json")["spec"]
    groups = {i:f"{mode}-{step}-"+("indices" if "Select indices " in text else "ordinal")
              for i,(mode,step,_,_,text) in enumerate(spec["tasks"])}
    check(len(set(groups.values()))==32 and all(groups[i]=="-".join(map(str,g))
          for i,(_,g) in eligible.items()),"group identity")
    selection = select_groups(groups,list(eligible),capacity=512-int(baseline["protected_rows"])//2)
    check(selection.balanced!=selection.uniform,"identical samples")
    files = [__file__,TOOL,parent,r.MODEL,prior.ROOT/"plan.json",prior.ROOT/"fit.json",ROOT/"plan.json",
             ROOT/"parent.json","python/slie_cpp/balanced_replay.py","experiments/plain_calibration_fit.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    cut = body.index(b"span-at ")
    arms = {}
    for name in ARMS:
        positions = [(i,eligible[i][0]) for i in getattr(selection,name)]
        extra = protect(prompts,bank,positions)
        check(all(v not in body.splitlines(keepends=True) for v in extra.splitlines(keepends=True)),"duplicate replay")
        payload = body[:cut]+extra+body[cut:]
        check(len(payload)<=2<<20 and payload[payload.index(b"span-at "):]==body[cut:],"targets")
        plan = dict(inputs=inputs,selection=asdict(selection),positions=positions,
                    represented=sorted({groups[i] for i,j in positions}),parent=prior.identity(parent),
                    recipe=sha256(header+payload).hexdigest(),size=len(payload))
        arms[name] = json.loads(json.dumps(plan)),payload
    return arms,rows,parent


def validate(name,plan):
    folder = ROOT/name
    check(plan==r.read(folder/"plan.json") and all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"plan")
    info = r.read(folder/"fit.json")["info"]
    path = folder/"child.slie"
    raw = path.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and raw[56:88].hex()==plan["recipe"]==info["recipe_id"]
          and raw[88:120].hex()==plan["parent"]==info["parent_id"] and
          prior.identity(path)==info["adapter_id"],"fit identity")
    n = len(plan["positions"])
    old = r.read(prior.ROOT/"fit.json")["info"]
    check(all(info[k]==old[k] for k in ("rank","targets","steps","target_kv","target_init",
          "metal_int8_rows","metal_fp32_rows")) and int(info["metal_int4_rows"])==109+n
          and int(info["protected_rows"])==446+2*n and
          abs(float(info["initial_nll"])-float(old["initial_nll"]))<1e-5 and
          0<float(info["training_nll"])<float(info["initial_nll"]) and
          0<=float(info["max_drift"])<1e-4,"matched fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    arms,_,parent = build()
    if sys.argv[1]=="run":
        for name,(plan,_) in arms.items():
            (ROOT/name).mkdir(mode=0o700)
            save(ROOT/name/"plan.json",plan)
            print(name,len(plan["positions"]),len(plan["represented"]),plan["selection"]["unrepresented"],flush=True)
    for name,(plan,payload) in arms.items():
        if sys.argv[1]=="run":
            start = monotonic()
            out = subprocess.check_output([TOOL,r.MODEL,ROOT/name/"child.slie","--seed","101",*fit.FLAGS,
                                        "--target-init","--parent",parent],input=payload,timeout=600)
            info = dict(line.split("\t") for line in out.decode().splitlines())
            save(ROOT/name/"fit.json",dict(seconds=monotonic()-start,info=info))
        print(name,validate(name,plan)["training_nll"],flush=True)
