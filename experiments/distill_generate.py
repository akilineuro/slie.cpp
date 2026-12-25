"""Pin independent free traces, including earlier direct and reworded questions."""
import sys
from distill_fit import ROOT, r, check, save, SEEDS, specs, model, validate
from distill_panel import GROUPS, SOURCE, PREV, old, frozen, generate
from compact_eval import replay, base


def parts():
    current = specs()
    prior = frozen()
    return {**{g+"-"+k:p for g in GROUPS for k,p in current[g].items()},
            **{"previous-"+k:p for k,p in prior.items()}}


def collect(seed,group,run):
    info = validate(seed)
    folder = ROOT/seed
    if group=="current":
        panels = list(parts().values())
    else:
        check(group=="history","group")
        manifest,_,_,history = old.prior.plan()
        check(manifest==r.read(old.prior.ROOT/"plan.json"),"history")
        panels = [history,*[r.read(p/"plan.json")["spec"] for p in (old.OLD,old.ROOT,SOURCE)]]
    prefix = panels[0]["prefix"]
    check(all(p["prefix"]==prefix for p in panels),"prefix")
    panel = dict(prefix=prefix,**{k:sum((p[k] for p in panels),[]) for k in ("tasks","lengths")})
    count = 448 if group=="current" else 1721
    check(len(panel["tasks"])==len(panel["lengths"])==count,"panel dimensions")
    files = [__file__,ROOT/"plan.json",ROOT/"fit-plan.json",ROOT/"fit.json",model(seed),PREV/"plan.json",
             *[p/"plan.json" for p in (old.OLD,old.ROOT,SOURCE)]]
    inputs = {str(p):r.t.digest(p) for p in files}
    target = folder/(group+".json")
    if run:
        folder.mkdir(mode=0o700,exist_ok=True)
        check(not target.exists(),"existing output")
        save(target,dict(inputs=inputs,bank=generate(model(seed),panel)))
    data = r.read(target)
    check(data["inputs"]==inputs and len(data["bank"])==count,"trace")
    controls = {}
    if group=="current":
        source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
        controls = replay(folder,source,sum(source["pairs"],[]),run,model(seed))
        check(set(controls)=={"fp32","int8"} and sum(v["protected"] for v in controls.values())==19,"coverage")
    return data["bank"],dict(trace=r.t.digest(target),controls=controls)


if __name__=="__main__":
    group,seed = sys.argv[1:]
    print(group,seed,collect(seed,group,True)[1],flush=True)
