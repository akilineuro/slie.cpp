"""Matched continuation, varying only the prompt at common failure positions."""
import subprocess
import sys
from time import monotonic
from hashlib import sha256
import compact_continue as previous
from compact_continue import TOOL, identity, serialize
from wording_panel import ROOT, OLD, check, save, fit, r, panel, examples

ARMS = ("repeat","varied")


def build():
    original,body,parent = previous.build(False)
    info = previous.validate(original)
    spec,prompts = panel()
    common = r.read(ROOT/"common.json")
    check(spec==r.read(ROOT/"plan.json")["spec"] and common["trace"]==r.t.digest(ROOT/"parent.json")
          and common["scores"]==r.t.digest(ROOT/"alternate.tsv"),"common trace")
    bank,old,_,wrong,answers,rows = examples()
    check(old[:32]==prompts[:32],"original prompt alignment")
    before,_ = previous.score(False,OLD/"before.tsv",dict(parent=parent),rows)
    alternate,keys = [],[]
    for i,a in zip(wrong,answers,strict=True):
        p = prompts[i+32]
        for j,t in enumerate(a):
            alternate.append([len(p),*p,*a[:j+1],int(t==0)])
            keys.append([i,j])
    other,_ = previous.score(False,ROOT/"alternate.tsv",dict(parent=parent),alternate)
    chosen = [k for k,(pair,a,b) in enumerate(zip(keys,before["parent"],other["parent"],strict=True))
              if not a and not b and common["marks"][pair[0]+32]=="wrong"]
    check([keys[k] for k in chosen]==common["shared"] and 0<len(chosen)<=42,"shared targets")
    files = [__file__,TOOL,parent,r.MODEL,ROOT/"plan.json",ROOT/"common.json",ROOT/"alternate.tsv",
             OLD/"fit-plan.json",OLD/"fit.json","experiments/wording_panel.py","experiments/compact_continue.py"]
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\nshared-prefix-v1")
    inputs = {str(p):r.t.digest(p) for p in files}
    arms = {}
    for name,table in zip(ARMS,(rows,alternate),strict=True):
        extra = []
        for k in chosen:
            p,*v = table[k]
            check(v[-2]==rows[k][-2] and len(v)-2==p+keys[k][1],"same training decision")
            extra.append(serialize(["span-at",p,len(v)-2,*v[:-1]]))
        payload = body+b"".join(extra)
        check(len(payload)<=2<<20,"size")
        plan = dict(inputs=inputs,arm=name,positions=common["shared"],parent=identity(parent),
                    targets=int(info["targets"])+len(chosen),protected=int(info["protected_rows"]),
                    base=sha256(body).hexdigest(),recipe=sha256(header+payload).hexdigest())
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
    arms,parent = build()
    if run:
        for name,(plan,_) in arms.items():
            (ROOT/name).mkdir(mode=0o700)
            save(ROOT/name/"fit-plan.json",plan)
    for name,(plan,payload) in arms.items():
        if run:
            start = monotonic()
            out = subprocess.check_output([TOOL,r.MODEL,ROOT/name/"child.slie","--seed","101",*fit.FLAGS,
                                          "--target-init","--parent",parent],input=payload,timeout=600)
            info = dict(line.split("\t") for line in out.decode().splitlines())
            save(ROOT/name/"fit.json",dict(seconds=monotonic()-start,info=info))
        print(name,validate(name,plan),flush=True)
