"""Grade complete outputs and require retention on every earlier prompt."""
import json
import sys
from steps_generate import ROOT, OLD, SEEDS, NAMES, parts, old, SOURCE, r, check, collect, save
from distill_eval import compare, batch, unique, verify, scope, blind, checked, pairs


def recent():
    plan = r.read(ROOT/"plan.json")
    past = r.read(OLD/"report.json")
    ids = [c["index"] for c in plan["cases"]]
    panels = parts()
    reports,marks = {},{}
    for name in ("parent",*NAMES):
        transfer,meta = collect(name,"transfer",False)
        result = dict(transfer=meta,blind=blind(plan["spec"],transfer))
        check(result["blind"]["marks"]==checked(plan["spec"],transfer),"fresh verifier")
        if name=="parent":
            labels = past["marks"]["parent"]
        else:
            bank,result["current"] = collect(name,"current",False)
            start,labels = 0,{}
            for key,spec in panels.items():
                end = start+len(spec["tasks"])
                labels[key] = checked(spec,bank[start:end])
                start = end
            check(start==len(bank),"current coverage")
        marks[name] = labels
        result["matched"] = [labels["train-direct"][i] for i in ids]
        result["matched_pairs"] = pairs(result["matched"])
        result["recent"] = compare(sum((marks["parent"][k] for k in panels),[]),sum((labels[k] for k in panels),[]))
        if name=="parent":
            initial = result["blind"]
            check(result["matched"]==["wrong"]*4,"baseline")
        result["fresh"] = compare(initial["marks"],result["blind"]["marks"])
        result["new_pairs"] = sorted(set(result["blind"]["pairs"])-set(initial["pairs"]))
        reports[name] = result
        print(name,result["matched"],"new",result["fresh"]["after"],"new pairs",result["new_pairs"],
              "recent losses",len(result["recent"]["losses"]),flush=True)
    return reports,marks


def evaluate(run):
    reports,marks = recent()
    _,slices,math,_ = old.prior.plan()
    banks = {}
    for name in NAMES:
        banks[name],reports[name]["historical"] = collect(name,"history",False)
    sample = {k:b[:569] for k,b in banks.items()}
    history,extra,_ = batch(slices,sample) if run else unique(slices,sample)[0]
    history["parent"] = r.read(OLD/"report.json")["history"]["parent"]
    for name,bank in banks.items():
        history[name].extend(verify(math,bank[569:1433])[1])
        scores = scope(bank[1433:1593])
        for key in ("train","blind","train_guided","blind_guided"):
            history[name].extend(scores[key]["marks"])
        for folder,start in ((old.ROOT,1593),(SOURCE,1657)):
            history[name].extend(blind(r.read(folder/"plan.json")["spec"],bank[start:start+64])["marks"])
        check(len(history[name])==len(history["parent"])==1721,"history")
        report = reports[name]
        report["history"] = compare(history["parent"],history[name])
        report["retained"] = (not any(report[k]["losses"] for k in ("fresh","recent","history"))
            and not any(v["changed"] for v in report["current"]["controls"].values()))
        print(name,"history losses",len(report["history"]["losses"]),flush=True)
    shared = sorted(set.intersection(*(set(reports["later"+s]["new_pairs"]) for s in SEEDS)))
    passed = bool(shared) and all(reports["later"+s]["retained"] and
        reports["later"+s]["matched"].count("pass")>reports["first"+s]["matched"].count("pass") for s in SEEDS)
    result = dict(reports=reports,marks=marks,history=history,extra=extra,shared=shared,passed=passed)
    if run:
        save(ROOT/"report.json",result)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(result)),"audit")


if __name__=="__main__":
    mode, = sys.argv[1:]
    if mode=="recent":
        recent()
    else:
        check(mode in ("run","audit"),"mode")
        evaluate(mode=="run")
