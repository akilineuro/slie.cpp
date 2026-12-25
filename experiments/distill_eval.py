"""Independent grading of trained, reworded and historical prompts."""
import json
import sys
from distill_generate import ROOT, SOURCE, PREV, old, r, check, save, parts, collect, SEEDS
from distill_fit import checked, baseline
from full_eval import compare, batch, unique, verify, scope, blind


def pairs(marks):
    return [i//2 for i in range(0,len(marks),2) if marks[i:i+2]==["pass","pass"]]


def current():
    panels = parts()
    marks,reports = {},{}
    parent = {}
    for group in ("train","test"):
        for k,b in baseline(group,False).items():
            parent[group+"-"+k] = b
    archived = r.read(PREV/"report.json")
    for key,name in (("main","parent"),("reword","reword")):
        path = PREV/(name+".json")
        check(archived["inputs"][str(path)]==r.t.digest(path),"previous binding")
        parent["previous-"+key] = r.read(path)["bank"]
    marks["parent"] = {k:checked(panels[k],v) for k,v in parent.items()}
    for seed in SEEDS:
        bank,meta = collect(seed,"current",False)
        start = 0
        marks[seed] = {}
        for k,spec in panels.items():
            end = start+len(spec["tasks"])
            marks[seed][k] = checked(spec,bank[start:end])
            start = end
        check(start==len(bank),"coverage")
        reports[seed] = meta
    reports["parent"] = {}
    for name,result in reports.items():
        for key,values in marks[name].items():
            result[key] = compare(marks["parent"][key],values)
            result[key]["pairs"] = pairs(values)
            result[key]["unsupported"] = values.count("unsupported")
        for group in ("train","test"):
            before = marks[name][group+"-direct"]
            second = marks[name][group+"-restated"]
            final = [b if a=="wrong" and b=="pass" else a for a,b in zip(before,second,strict=True)]
            result[group+"-retry"] = dict(after=final.count("pass"),extra=before.count("wrong"),pairs=pairs(final))
        print(name,[(k,result[k]["after"],len(result[k]["pairs"])) for k in
                    ("train-direct","train-retry","test-direct","test-retry")],flush=True)
    fixes = {row[0] for row in r.read(ROOT/"fit-plan.json")["selected"]}
    for seed in SEEDS:
        report = reports[seed]
        report["transferred"] = sorted(fixes.intersection(report["train-direct"]["gains"]))
        report["lost"] = sum(len(report[k]["losses"]) for k in panels)
        report["new_pairs"] = sorted(set(report["test-direct"]["pairs"])-set(reports["parent"]["test-direct"]["pairs"]))
    return reports,marks


def evaluate(run):
    reports,marks = current()
    _,slices,math,_ = old.prior.plan()
    banks = {}
    for seed in SEEDS:
        banks[seed],meta = collect(seed,"history",False)
        reports[seed]["history_digest"] = meta["trace"]
    samples = {k:v[:569] for k,v in banks.items()}
    history,extra,_ = batch(slices,samples) if run else unique(slices,samples)[0]
    history["parent"] = r.read(SOURCE/"report.json")["marks"]["parent"]
    for name,bank in banks.items():
        history[name].extend(verify(math,bank[569:1433])[1])
        group = scope(bank[1433:1593])
        for label in ("train","blind","train_guided","blind_guided"):
            history[name].extend(group[label]["marks"])
        for folder,start in ((old.ROOT,1593),(SOURCE,1657)):
            history[name].extend(blind(r.read(folder/"plan.json")["spec"],bank[start:start+64])["marks"])
        check(len(history[name])==len(history["parent"])==1721,"history")
        report = reports[name]
        report["history"] = compare(history["parent"],history[name])
        report["passed"] = (bool(report["transferred"] and report["new_pairs"]) and not report["lost"]
            and not report["history"]["losses"] and not any(v["changed"] for v in report["controls"].values()))
        print(name,"transferred",report["transferred"],"lost",report["lost"],"history losses",
              len(report["history"]["losses"]),flush=True)
    shared = sorted(set.intersection(*(set(reports[s]["new_pairs"]) for s in SEEDS)))
    data = dict(reports=reports,marks=marks,history=history,extra=extra,shared=shared,
                passed=bool(shared) and all(reports[s]["passed"] for s in SEEDS))
    path = ROOT/"report.json"
    if run:
        save(path,data)
    check(r.read(path)==json.loads(json.dumps(data)),"independent grading")


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode=="current":
        current()
    else:
        check(mode in ("run","audit"),"mode")
        evaluate(mode=="run")
