"""Train on paired decisions that both original generations actually reached."""
from hashlib import sha256
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic
from scope_panel import ROOT as OLD, previous, fit, r, check, save, prior
from compact_continue import serialize, identity
from arithmetic_predict import verify
from token_traces import vocabulary
from slie_cpp.contrast_targets import select

ROOT = Path("runs/natural-scope-01")
TOOL = Path("build-seed-capture/slie-fit-down")
SEEDS = ("101","202")


def alternatives(op,k,a,b):
    if op==0:
        return [f" ({b} + {a}) * {k}",f" {b} * {k} + {a} * {k}",f" ({b} * {k}) + ({a} * {k})"]
    if op==2:
        return [f" {b} + {a} * {k}",f" ({b} + {a} * {k})",f" {a} * {k} + {b}"]
    if op==1:
        return [f" ({a} - {b}) * {k}",f" ({a} * {k}) - ({b} * {k})",f" {a} * {k} - {b} * {k}"]
    return [f" ({a} - {b} * {k})",f" {a} - {b} * {k}",f" ({a} - ({b} * {k}))"]


def training():
    source = r.read(OLD/"plan.json")
    check(all(r.t.digest(p)==v for p,v in source["inputs"].items()),"source plan")
    check(r.t.digest(OLD/"scope.json")==r.read(OLD/"report.json")["reports"]["parent"]["trace"],"source trace")
    spec = source["spec"]
    tasks = spec["tasks"][:16]
    bank = r.read(OLD/"scope.json")["bank"][:16]
    verify(dict(tasks=tasks,lengths=spec["lengths"][:16]),bank)
    prompts = [spec["prefix"]+t[-1] for t in tasks]
    inputs = fit.encode(prompts)
    labels = [[v+"\n" for v in alternatives(*t[:4])] for t in tasks]
    encoded = fit.encode(sum(labels,[]))
    joined = fit.encode([p+label for p,group in zip(prompts,labels,strict=True) for label in group])
    check(all(inputs[i//3]+v==joined[i] for i,v in enumerate(encoded)),"answer boundary")
    traces = [tuple(v[0] for v in row) for row in bank]
    ids = {t for row in encoded+traces for t in row}
    pieces = {k:v for k,(stop,v) in vocabulary(r.BUILD/"slie",r.MODEL,ids).items() if not stop}
    rows,decisions = [],[]
    for i in range(0,16,2):
        options = [[tuple(v) for v in encoded[3*j:3*j+3]] for j in (i,i+1)]
        pick = select([tuple(t[:4]) for t in tasks[i:i+2]],traces[i:i+2],options,pieces)
        check(pick is not None,f"missing balanced contrast {i}")
        stem,x,y = pick
        decisions.append([i,list(stem),x,y])
        for p,target,other in ((inputs[i],x,y),(inputs[i+1],y,x)):
            rows.append([len(p),*p,*stem,target,other])
    return rows,decisions


def blind():
    _,_,old,_ = prior.plan()
    earlier = r.read(OLD/"plan.json")["spec"]
    prefix = earlier["prefix"]
    seen = old["tasks"]+earlier["tasks"]+list(prior.tasks())
    tasks = []
    for a,b in (("score","bonus_points"),("flow","drain"),("savings","payout"),("pages_read","pages_left")):
        for k in (3,7,4,9):
            for op,left,sign,right in ((0,b,"+",a),(1,a,"-",b)):
                for single in (False,True):
                    which = f"only {right}" if single else "the result"
                    text = f"Evaluate {left} {sign} {right} with {which} multiplied by {k}."
                    tasks.append([op+2*int(single),k,a,b,f"def compute({a}, {b}):\n    # Both inputs are integers. {text}\n    return"])
    check(len({tuple(t[:4]) for t in tasks})==64 and {tuple(t[:4]) for t in tasks}.isdisjoint(
        tuple(t[:4]) for t in seen),"blind overlap")
    return dict(prefix=prefix,tasks=tasks,lengths=list(map(len,fit.encode([prefix+t[-1] for t in tasks]))))


def plan():
    rows,decisions = training()
    base,body,parent = previous.build(False)
    previous.validate(base)
    guards = [line for line in body.splitlines(keepends=True) if line.startswith(b"keep")]
    payload = b"".join(guards+[serialize(["span-at",v[0],len(v)-3,*v[1:-1]]) for v in rows])
    header = fit.HEADER.replace(b"shared-prefix-v1",b"target-init-v1\npaired-windows-v1\nshared-prefix-v1")
    recipes = {s:sha256(header.replace(b"seed101",b"seed"+s.encode())+payload).hexdigest() for s in SEEDS}
    files = [__file__,TOOL,parent,r.MODEL,OLD/"plan.json",OLD/"scope.json",OLD/"report.json",prior.ROOT/"report.json",
             "python/slie_cpp/contrast_targets.py","python/slie_cpp/scope_checks.py","python/slie_cpp/arithmetic_check.py",
             os.environ["SLIE_LIBRARY"]]
    return dict(spec=blind(),decisions=decisions,recipes=recipes,inputs={str(p):r.t.digest(p) for p in files},
        rule="Both seeds must gain a common complete free pair on the new panel, with no lost pass or changed control."),payload,parent


def model(seed):
    check(seed in SEEDS,"seed")
    return ROOT/("child.slie" if seed=="101" else "child.slie.seed-202")


def validate(seed):
    manifest = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in manifest["inputs"].items()),"inputs")
    report = r.read(ROOT/"fit.json")["info"]
    tag = "" if seed=="101" else "seed_202_"
    info = {k.removeprefix(tag):v for k,v in report.items() if k.startswith(tag) and not k.removeprefix(tag).startswith("seed_")}
    path = model(seed)
    data = path.read_bytes()
    check(data[24:56].hex()==manifest["inputs"][str(r.MODEL)] and data[56:88].hex()==manifest["recipes"][seed]==info["recipe_id"]
          and data[88:120].hex()==identity(previous.selected())==info["parent_id"] and identity(path)==info["adapter_id"],"identity")
    check(int(info["protected_rows"])==894 and int(info["targets"])==16 and int(info["window_pairs"])==8 and
          0<int(info["steps"])<=24 and int(info["rank"])==28 and 0<=float(info["max_drift"])<1e-4 and
          0<float(info["training_nll"])<float(info["initial_nll"]) and
          0<float(info["objective"])<float(info["initial_objective"]),"fit")
    return info


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    manifest,payload,parent = plan()
    if sys.argv[1]=="run":
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",manifest)
        start = monotonic()
        raw = subprocess.check_output([TOOL,r.MODEL,model("101"),"--seed","101","--also-seed","202",*fit.FLAGS,
            "--target-init","--pair-windows","--phase-times","--parent",parent],input=payload,timeout=600)
        save(ROOT/"fit.json",dict(info=dict(v.split("\t") for v in raw.decode().splitlines()),seconds=monotonic()-start))
    check(r.read(ROOT/"plan.json")==manifest,"plan")
    for seed in SEEDS:
        info = validate(seed)
        print(seed,info["training_nll"],info["steps"])
