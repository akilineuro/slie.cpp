"""Pinned greedy baselines and complete regression traces for the paired steps trial."""
import sys
from paired_steps import ROOT, OLD, ARMS, SEEDS, model, validate, r, check, save, old, SOURCE, prior
from distill_generate import parts, generate, replay, base

NAMES = tuple(arm+seed for arm in ARMS for seed in SEEDS)


def groups():
    manifest,_,_,first = old.prior.plan()
    check(manifest==r.read(old.prior.ROOT/"plan.json"),"prior identity")
    return [first,*[r.read(p/"plan.json")["spec"] for p in (old.OLD,old.ROOT,SOURCE)]]


def collect(name,group,run):
    plan = r.read(ROOT/"plan.json")
    check(all(r.t.digest(k)==v for k,v in plan["inputs"].items()),"plan")
    check(group in ("transfer","current","history"),"group")
    if name=="parent":
        check(group=="transfer","parent group")
        path = prior.previous.selected()
    else:
        check(name in NAMES,"model")
        arm,seed = name[:-3],name[-3:]
        validate(arm,seed)
        path = model(arm,seed)
    panels = ([plan["spec"]] if group=="transfer" else list(parts().values()) if group=="current" else groups())
    prefix = plan["spec"]["prefix"]
    check(all(p["prefix"]==prefix for p in panels),"prefix")
    spec = dict(prefix=prefix,**{k:sum((p[k] for p in panels),[]) for k in ("tasks","lengths")})
    size = dict(transfer=64,current=448,history=1721)[group]
    check(len(spec["tasks"])==len(spec["lengths"])==size,"size")
    folder = ROOT/name
    target = folder/(group+".json")
    files = [__file__,ROOT/"plan.json",OLD/"plan.json",path,"experiments/precision_transfer.py",
             "experiments/distill_generate.py","experiments/paired_start_eval.py",
             *[p/"plan.json" for p in (old.OLD,old.ROOT,SOURCE)]]
    inputs = {str(p):r.t.digest(p) for p in files}
    if run:
        folder.mkdir(mode=0o700,exist_ok=True)
        check(not target.exists(),"already generated")
        save(target,dict(inputs=inputs,bank=generate(path,spec)))
    data = r.read(target)
    check(data["inputs"]==inputs and len(data["bank"])==size,"trace")
    meta = dict(trace=r.t.digest(target))
    if group=="current":
        source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
        controls = replay(folder,source,sum(source["pairs"],[]),run,path)
        check(set(controls)=={"fp32","int8"} and sum(v["protected"] for v in controls.values())==19,"controls")
        meta["controls"] = controls
    return data["bank"],meta


if __name__=="__main__":
    group,name = sys.argv[1:]
    print(group,name,collect(name,group,True)[1],flush=True)
