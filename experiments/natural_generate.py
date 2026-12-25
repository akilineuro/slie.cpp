"""Generate full independent traces for natural scope training and prior scope control."""
import os
import sys
from natural_scope import ROOT, OLD, SEEDS, model, validate, previous, r, check, save, prior
from compact_eval import generate, replay, base
from scope_fit import validate as control


def collect(name,run):
    manifest = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==d for p,d in manifest["inputs"].items()),"manifest")
    spec = manifest["spec"]
    if name in SEEDS:
        validate(name)
        path = model(name)
        history,_,_,old = prior.plan()
        scope = r.read(OLD/"plan.json")["spec"]
        check(history==r.read(prior.ROOT/"plan.json") and old["prefix"]==scope["prefix"]==spec["prefix"],"history")
        spec = dict(prefix=spec["prefix"],**{k:old[k]+scope[k]+spec[k] for k in ("tasks","lengths")})
    elif name=="parent":
        path = previous.selected()
    else:
        check(name=="control","model")
        control("paired")
        path = OLD/"paired/child.slie"
    folder = ROOT/name
    dest = folder/"answers.json"
    files = [__file__,ROOT/"plan.json",path,r.MODEL,os.environ["SLIE_LIBRARY"],"experiments/paired_start_eval.py",
             "experiments/precision_transfer.py","experiments/reachable_eval.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    if run:
        folder.mkdir(mode=0o700)
        save(dest,dict(inputs=inputs,bank=generate(path,spec)))
    data = r.read(dest)
    check(data["inputs"]==inputs and len(data["bank"])==len(spec["tasks"]),"trace")
    controls = {}
    if name in SEEDS:
        source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
        controls = replay(folder,source,sum(source["pairs"],[]),run,path)
    return data["bank"],dict(trace=r.t.digest(dest),controls=controls)


if __name__=="__main__":
    check(len(sys.argv)==2,"arguments")
    print(sys.argv[1],collect(sys.argv[1],True)[1],flush=True)
