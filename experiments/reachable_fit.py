"""Fit one verified, generated-prefix decision per wrong arithmetic answer."""
from pathlib import Path
from token_traces import vocabulary
from slie_cpp.reachable import decision
from compact_continue import settings
import subprocess
import sys
from time import monotonic
from hashlib import sha256
import compact_continue as previous
from compact_continue import TOOL, identity, serialize
from wording_panel import OLD, check, save, fit, r, examples

ROOT = Path("runs/reachable-01")
ARMS = ("101","202")


def build():
    original,body,parent = previous.build(False)
    previous.validate(original)
    bank,prompts,_,wrong,answers,_ = examples()
    spec,_,labels = settings()
    variants = {}
    for i in wrong:
        op,k,a,b,_ = spec["tasks"][i]
        variants[i] = [labels[i]]
        if op==2:
            variants[i].append(f" {b} + {k} * {a}\n")
    texts = [t for group in variants.values() for t in group]
    tokens = fit.encode(texts)
    joined = fit.encode([spec["prefix"]+spec["tasks"][i][-1]+t for i in wrong for t in variants[i]])
    ids = {t for row in tokens for t in row}|{v[0] for i in wrong for v in bank[i]}
    pieces = {k:v for k,(stop,v) in vocabulary(r.BUILD/"slie",r.MODEL,ids).items() if not stop}
    guards = [line for line in body.splitlines(keepends=True) if line.startswith(b"keep")]
    targets,positions = [],[]
    cursor = 0
    for i in wrong:
        p = prompts[i]
        choices = tokens[cursor:cursor+len(variants[i])]
        for row in choices:
            check(p+row==joined[cursor],"boundary")
            cursor += 1
        actual = [v[0] for v in bank[i]]
        pick = decision(spec["tasks"][i][:4],actual,choices,pieces)
        if pick is None:
            continue
        j,t = pick
        positions.append([i,j,actual[j],t])
        targets.append(serialize(["span-at",len(p),len(p)+j,*p,*actual[:j],t]))
    check(len(positions)==len(wrong)==12 and cursor==len(tokens),"training coverage")
    payload = b"".join(guards+targets)
    files = [__file__,TOOL,parent,r.MODEL,OLD/"fit-plan.json",OLD/"compact.json",
             "python/slie_cpp/reachable.py","python/slie_cpp/arithmetic_check.py","experiments/compact_continue.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    arms = {}
    for name in ARMS:
        recipe = sha256(header.replace(b"seed101",b"seed"+name.encode())+payload).hexdigest()
        plan = dict(inputs=inputs,arm=name,positions=positions,parent=identity(parent),
                    targets=len(targets),protected=original["protected"],recipe=recipe)
        arms[name] = plan,payload
    return arms,parent


def validate(name,plan):
    folder = ROOT/name
    check(plan==r.read(folder/"fit-plan.json") and name==plan["arm"] and
          all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"fit inputs")
    info = r.read(folder/"fit.json")["info"]
    child = folder/"child.slie"
    raw = child.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and raw[56:88].hex()==plan["recipe"]==info["recipe_id"]
          and raw[88:120].hex()==plan["parent"]==info["parent_id"] and identity(child)==info["adapter_id"],"identity")
    check(int(info["rank"])==28 and int(info["targets"])==plan["targets"] and int(info["steps"])==24
          and int(info["protected_rows"])==plan["protected"]==894 and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    run = sys.argv[1]=="run"
    if run:
        ROOT.mkdir(mode=0o700)
    arms,parent = build()
    if run:
        for name,(plan,_) in arms.items():
            (ROOT/name).mkdir(mode=0o700)
            save(ROOT/name/"fit-plan.json",plan)
    for name,(plan,payload) in arms.items():
        if run:
            start = monotonic()
            out = subprocess.check_output([TOOL,r.MODEL,ROOT/name/"child.slie","--seed",name,*fit.FLAGS,
                                          "--target-init","--parent",parent],input=payload,timeout=600)
            info = dict(line.split("\t") for line in out.decode().splitlines())
            save(ROOT/name/"fit.json",dict(seconds=monotonic()-start,info=info))
        print(name,validate(name,plan),flush=True)
