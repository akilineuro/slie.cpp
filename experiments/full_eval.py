"""Compare free generation with the frozen opening-only fits."""
import json
import sys
from full_scope import ROOT, OLD, SEEDS, old, model, validate, check, r, save, previous
from natural_eval import blind, compare, scope, batch, unique, verify
from compact_eval import generate, replay, base

CONTROLS = ("parent","early101","early202")
NAMES = (*CONTROLS,*SEEDS)


def adapters():
    return dict(parent=previous.selected(),**{"early"+s:old.model(s) for s in SEEDS},
                **{s:model(s) for s in SEEDS})


def collect(name,run):
    manifest = r.read(ROOT/"plan.json")
    check(all(r.t.digest(p)==v for p,v in manifest["inputs"].items()),"input binding")
    spec = manifest["spec"]
    path = adapters()[name]
    if name in SEEDS:
        validate(name)
        history,_,_,earlier = old.prior.plan()
        check(history==r.read(old.prior.ROOT/"plan.json"),"history")
        parts = [earlier,r.read(OLD/"plan.json")["spec"],r.read(old.ROOT/"plan.json")["spec"],spec]
        check(all(p["prefix"]==spec["prefix"] for p in parts),"prefix")
        spec = dict(prefix=spec["prefix"],**{k:sum((p[k] for p in parts),[]) for k in ("tasks","lengths")})
    folder = ROOT/name
    dest = folder/"answers.json"
    files = [__file__,ROOT/"plan.json",path,"experiments/natural_eval.py","experiments/scope_eval.py",
             "experiments/paired_start_eval.py","experiments/precision_transfer.py","experiments/reachable_eval.py"]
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


def evaluate(run):
    spec = r.read(ROOT/"plan.json")["spec"]
    prior = r.read(old.ROOT/"report.json")
    _,slices,math,_ = old.prior.plan()
    reports,banks = {},{}
    for name in NAMES:
        bank,reports[name] = collect(name,False)
        reports[name]["blind"] = blind(spec,bank[-64:])
        if name in SEEDS:
            banks[name] = bank[:-64]
    sample = {k:b[:569] for k,b in banks.items()}
    marks,extra,_ = batch(slices,sample) if run else unique(slices,sample)[0]
    for name,bank in banks.items():
        marks[name].extend(verify(math,bank[569:1433])[1])
        earlier = scope(bank[1433:1593])
        for key in ("train","blind","train_guided","blind_guided"):
            marks[name].extend(earlier[key]["marks"])
        marks[name].extend(blind(r.read(old.ROOT/"plan.json")["spec"],bank[1593:])["marks"])
    for name in CONTROLS:
        key = name.removeprefix("early")
        marks[name] = prior["marks"][key].copy()
        reports[name]["controls"] = prior["reports"][key]["controls"]
    baseline = reports["parent"]["blind"]
    for name in NAMES:
        check(len(marks[name])==1657,"coverage")
        marks[name].extend(reports[name]["blind"]["marks"])
    for name,result in reports.items():
        for label,a,b in (("train",1433,1449),("history",0,1657),("new",1657,1721)):
            result[label] = compare(marks["parent"][a:b],marks[name][a:b])
        result["new_pairs"] = sorted(set(result["blind"]["pairs"])-set(baseline["pairs"]))
        result["passed"] = (bool(result["new_pairs"]) and not result["history"]["losses"] and
            not result["new"]["losses"] and set(result["controls"])=={"fp32","int8"} and
            not any(v["changed"] for v in result["controls"].values()))
        print(name,"train",result["train"]["after"],"history losses",len(result["history"]["losses"]),
              "blind",result["new"]["after"],"pairs",len(result["blind"]["pairs"]),flush=True)
    shared = sorted(set.intersection(*(set(reports[k]["new_pairs"]) for k in SEEDS)))
    out = dict(reports=reports,marks=marks,extra=extra,shared=shared,
               passed=bool(shared) and all(reports[k]["passed"] for k in SEEDS))
    if run:
        save(ROOT/"report.json",out)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(out)),"independent verification")


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode in NAMES:
        print(mode,collect(mode,True)[1])
    else:
        check(mode in ("run","audit"),"mode")
        evaluate(mode=="run")
