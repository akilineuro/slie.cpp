"""Refit from the same parent after verifying failures introduced by the first repair."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from time import monotonic

import divergence_fit as previous
from divergence_fit import prior, r, save, check, fit, TOOL, BANK, grade, reference, subset, protect
from slie_cpp.replay_round import extend_guards

ROOT = Path("runs/accumulate-replay-01")
ARMS = ("second",)


def build(audit=False):
    plans,rows,parent = previous.build(audit)
    old,body,_,_ = prior.build()
    base = prior.validate(old)
    plan = plans["first"][0]
    previous.validate("first",plan)
    folder = previous.ROOT/"first"
    saved = r.read(folder/"answers.json")
    check(all(r.t.digest(p)==v for p,v in saved["inputs"].items()) and
          saved["inputs"][str(folder/"child.slie")]==r.t.digest(folder/"child.slie"),"provisional trace")
    spec = r.read(BANK/"plan.json")["spec"]
    ids = r.read(BANK/"retention.json")["ids"]
    bank = r.read(BANK/"parent.json")["bank"]
    answers = saved["bank"][272:]
    check(len(answers)==len(ids),"bank coverage")
    marks,_,_ = (reference if audit else grade)(subset(spec,ids),dict(child=answers))
    failed = {i:[t[0] for t in row] for i,row,m in zip(ids,answers,marks["child"],strict=True) if m!="pass"}
    tokens = {i:[t[0] for t in bank[i]] for i in ids}
    check(failed,"no further repair needed")
    guards = extend_guards(tuple(map(tuple,plan["positions"])),tokens,failed,
                           capacity=512-int(base["protected_rows"])//2)
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"]])
    cut = body.index(b"span-at ")
    payload = body[:cut]+protect(prompts,bank,guards)+body[cut:]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    files = [__file__,folder/"plan.json",folder/"fit.json",folder/"answers.json","python/slie_cpp/replay_round.py"]
    inputs = {**plan["inputs"],**{str(p):r.t.digest(p) for p in files}}
    result = dict(inputs=inputs,positions=list(map(list,guards)),losses=sorted(failed),parent=prior.identity(parent),
                  recipe=sha256(header+payload).hexdigest(),size=len(payload))
    return {"second":(result,payload)},rows,parent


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
