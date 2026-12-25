"""Rebuild a provisional update with matched replay on the bank failures only."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import monotonic

from balanced_fit import ROOT as BANK, prior, check, r, save, fit, TOOL, protect
from balanced_bank import grade, reference
from priority_panel import subset
from slie_cpp.divergence_replay import first_divergence

ROOT = Path("runs/divergence-replay-01")
ARMS = ("first","stride")


def build(audit=False):
    old,body,rows,parent = prior.build()
    prior.validate(old)
    source = r.read(BANK/"plan.json")
    parent_data = r.read(BANK/"parent.json")
    data = r.read(BANK/"retention.json")
    report = r.read(BANK/"retention-report.json")
    check(parent_data["adapter"]==r.t.digest(parent) and report["trace"]==r.t.digest(BANK/"retention.json")
          and all(r.t.digest(k)==v for m in (source,data) for k,v in m["inputs"].items()),"source identity")
    spec = source["spec"]
    bank = parent_data["bank"]
    verify = reference if audit else grade
    marks,_,lines = verify(spec,dict(parent=bank))
    ids = [i for i,v in enumerate(marks["parent"]) if v=="pass"]
    check(ids==data["ids"],"all verified passes")
    candidate = data["banks"]["baseline"]
    marks,_,_ = verify(subset(spec,ids),dict(child=candidate))
    choices = {k:[] for k in ARMS}
    for i,row,status in zip(ids,candidate,marks["child"],strict=True):
        if status=="pass":
            continue
        first = first_divergence([t[0] for t in bank[i]],[t[0] for t in row])
        digit = str(spec["tasks"][i][1]).encode()
        line = lines["parent"][i]
        pieces = [bytes.fromhex(t[1]) for t in bank[i]]
        stride, = [j for j,v in enumerate(pieces) if v==digit and b"".join(pieces[:j])==line[:-3]]
        check(first is not None and line.endswith(b":"+digit+b"]\n"),"matched positions")
        choices["first"].append([i,first])
        choices["stride"].append([i,stride])
    check([i for i,j in choices["first"]]==report["results"]["baseline"]["all"]["losses"]
          and choices["first"]!=choices["stride"] and len(choices["first"])<=289,"failure set")
    prompts = fit.encode([spec["prefix"]+v[-1] for v in spec["tasks"]])
    files = [__file__,TOOL,parent,r.MODEL,prior.ROOT/"plan.json",prior.ROOT/"fit.json",BANK/"plan.json",
             BANK/"parent.json",BANK/"retention.json",BANK/"retention-report.json",
             "python/slie_cpp/divergence_replay.py","experiments/plain_calibration_fit.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    cut = body.index(b"span-at ")
    arms = {}
    for name,positions in choices.items():
        extra = protect(prompts,bank,list(map(tuple,positions)))
        check(all(v not in body.splitlines(keepends=True) for v in extra.splitlines(keepends=True)),"duplicate guard")
        payload = body[:cut]+extra+body[cut:]
        plan = dict(inputs=inputs,positions=positions,parent=prior.identity(parent),
                    recipe=sha256(header+payload).hexdigest(),size=len(payload))
        arms[name] = plan,payload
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
    arms,_,parent = build(sys.argv[1]=="audit")
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        for name,(plan,_) in arms.items():
            (ROOT/name).mkdir(mode=0o700)
            save(ROOT/name/"plan.json",plan)
            print(name,plan["positions"],flush=True)
    for name,(plan,payload) in arms.items():
        if sys.argv[1]=="run":
            start = monotonic()
            out = subprocess.check_output([TOOL,r.MODEL,ROOT/name/"child.slie","--seed","101",*fit.FLAGS,
                                        "--target-init","--parent",parent],input=payload,timeout=600)
            info = dict(line.split("\t") for line in out.decode().splitlines())
            save(ROOT/name/"fit.json",dict(seconds=monotonic()-start,info=info))
        print(name,validate(name,plan)["training_nll"],flush=True)
