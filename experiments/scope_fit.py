"""Same examples, parent, seed and replay. Only the contrast term changes."""
from hashlib import sha256
from time import monotonic
import subprocess
import sys
from scope_panel import ROOT, TOOL, ARMS, TRAIN, freeze, previous, check, save, fit, r
from compact_continue import identity, serialize


def build():
    rows = freeze(False)[:TRAIN]
    base,body,parent = previous.build(False)
    previous.validate(base)
    guards = [line for line in body.splitlines(keepends=True) if line.startswith(b"keep")]
    targets = [serialize(["span-at",row[0],len(row)-3,*row[1:-1]]) for row in rows]
    payload = b"".join(guards+targets)
    check(len(payload)<=2<<20,"size")
    files = [__file__,TOOL,parent,r.MODEL,ROOT/"plan.json",previous.ROOT/"fit-plan.json",
             "experiments/scope_panel.py","experiments/compact_continue.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    plans = {}
    for name in ARMS:
        extra = b"paired-windows-v1\n" if name=="paired" else b""
        header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\n"+extra+b"shared-prefix-v1")
        plans[name] = dict(arm=name,inputs=inputs,parent=identity(parent),targets=len(rows),
                           protected=base["protected"],payload=sha256(payload).hexdigest(),
                           recipe=sha256(header+payload).hexdigest())
    return plans,payload,parent


def validate(name):
    folder = ROOT/name
    plan = r.read(folder/"fit-plan.json")
    info = r.read(folder/"fit.json")["info"]
    check(plan["arm"]==name and all(r.t.digest(p)==d for p,d in plan["inputs"].items()),"inputs")
    path = folder/"child.slie"
    raw = path.read_bytes()
    check(raw[24:56].hex()==plan["inputs"][str(r.MODEL)] and raw[56:88].hex()==plan["recipe"]==info["recipe_id"]
          and raw[88:120].hex()==plan["parent"]==info["parent_id"] and identity(path)==info["adapter_id"],"identity")
    check(int(info["rank"])==28 and int(info["targets"])==plan["targets"]==16 and 0<int(info["steps"])<=24
          and int(info["protected_rows"])==plan["protected"]==894 and 0<=float(info["max_drift"])<1e-4
          and 0<float(info["training_nll"])<float(info["initial_nll"])<float("inf"),"fit")
    if name=="paired":
        check(int(info["window_pairs"])==8 and 0<float(info["objective"])<float(info["initial_objective"]),"pair")
    else:
        check("window_pairs" not in info,"control")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    plans,payload,parent = build()
    for name in ARMS:
        folder = ROOT/name
        if sys.argv[1]=="run":
            folder.mkdir(mode=0o700)
            save(folder/"fit-plan.json",plans[name])
            flags = ["--pair-windows"] if name=="paired" else []
            start = monotonic()
            out = subprocess.check_output([TOOL,r.MODEL,folder/"child.slie","--seed","101",*fit.FLAGS,
                    "--target-init",*flags,"--parent",parent],input=payload,timeout=600)
            info = dict(line.split("\t") for line in out.decode().splitlines())
            save(folder/"fit.json",dict(info=info,seconds=monotonic()-start))
        check(plans[name]==r.read(folder/"fit-plan.json"),"recipe")
        print(name,validate(name),flush=True)
