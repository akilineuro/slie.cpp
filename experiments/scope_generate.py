"""Generate separate guided and unassisted traces, with complete historical replay."""
import os
import sys
from scope_fit import ROOT, ARMS, validate, previous, check, save, r
from scope_panel import prior
from compact_eval import generate, replay, base


def collect(name,run):
    manifest = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==v for p,v in manifest["inputs"].items()),"plan")
    selected = manifest["spec"]
    if name=="parent":
        folder,model = ROOT,previous.selected()
        spec = selected
    else:
        validate(name)
        folder = ROOT/name
        model = folder/"child.slie"
        history,_,_,spec = prior.plan()
        check(history==r.read(prior.ROOT/"plan.json") and spec["prefix"]==selected["prefix"],"history")
        for key in ("tasks","lengths"):
            spec[key] += selected[key]
    path = folder/"scope.json"
    files = [__file__,model,ROOT/"plan.json",os.environ["SLIE_LIBRARY"],"experiments/reachable_eval.py",
             "experiments/paired_start_eval.py","experiments/precision_transfer.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    if run:
        check(not path.exists(),"existing trace")
        save(path,dict(inputs=inputs,bank=generate(model,spec)))
    data = r.read(path)
    check(inputs==data["inputs"] and len(data["bank"])==len(spec["tasks"]),"trace")
    controls = {}
    if name!="parent":
        source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
        controls = replay(folder,source,sum(source["pairs"],[]),run,model)
    return data["bank"],dict(trace=r.t.digest(path),controls=controls)


if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("parent",*ARMS),"mode")
    print(collect(sys.argv[1],True)[1])
