"""Audit full historical retention and paired free generation on four new name pairs."""
import json
import sys
from natural_generate import ROOT, OLD, SEEDS, collect, r, check, save, prior
from scope_eval import scope, compare, verify, batch, unique, contrast
from slie_cpp.replication import review
from dataclasses import asdict


def blind(spec,bank):
    lines,marks = verify(spec,bank)
    both,swaps = [],[]
    for i in range(0,64,2):
        tasks = [tuple(t[:4]) for t in spec["tasks"][i:i+2]]
        result = contrast(*tasks,*[bytes.fromhex(v) for v in lines[i:i+2]])
        check(marks[i:i+2]==[result.whole,result.term],"blind marks")
        if result.both:
            both.append(i//2)
        if result.whole_as_term:
            swaps.append(i)
        if result.term_as_whole:
            swaps.append(i+1)
    return dict(marks=marks,pairs=both,swaps=swaps,whole=marks[::2].count("pass"),
                term=marks[1::2].count("pass"),unsupported=marks.count("unsupported"))


def evaluate(run):
    spec = r.read(ROOT/"plan.json")["spec"]
    source = r.read(OLD/"report.json")
    manifest,slices,math,_ = prior.plan()
    check(manifest==r.read(prior.ROOT/"plan.json"),"history")
    reports,banks = {},{}
    for name in ("parent","control",*SEEDS):
        bank,result = collect(name,False)
        result["blind"] = blind(spec,bank[-64:])
        if name in SEEDS:
            banks[name] = bank[:1433]
            result["scope"] = scope(bank[1433:1593])
        else:
            result["scope"] = source["reports"]["parent" if name=="parent" else "paired"]["new"]
        reports[name] = result
    sample = {k:v[:569] for k,v in banks.items()}
    marks,extra,_ = batch(slices,sample) if run else unique(slices,sample)[0]
    for name,bank in banks.items():
        marks[name].extend(verify(math,bank[569:])[1])
    marks.update(parent=source["marks"]["parent"],control=source["marks"]["paired"])
    baseline = reports["parent"]["blind"]
    for name,result in reports.items():
        older = result["scope"]
        for key in ("train","blind","train_guided","blind_guided"):
            marks[name].extend(older[key]["marks"])
        check(len(marks[name])==1593,"historical coverage")
        marks[name].extend(result["blind"]["marks"])
        result["new_pairs"] = sorted(set(result["blind"]["pairs"])-set(baseline["pairs"]))
    for name,result in reports.items():
        for label,a,b in (("slicing",0,569),("arithmetic",569,1433),("train",1433,1449),("prior_free",1449,1513),
                          ("guided",1513,1593),("history",0,1593),("new",1593,1657)):
            result[label] = compare(marks["parent"][a:b],marks[name][a:b])
        result["passed"] = (bool(result["new_pairs"]) and not result["history"]["losses"] and
            not result["new"]["losses"] and not any(v["changed"] for v in result["controls"].values()))
        print(name,result["new"]["after"],result["new_pairs"],"history losses",len(result["history"]["losses"]),
              "train",result["train"]["after"],"prior free",result["prior_free"]["after"],flush=True)
    shared = sorted(set.intersection(*(set(reports[k]["new_pairs"]) for k in SEEDS)))
    groups = {i:"history" if i<1593 else "blind" for i in range(1657)}
    result = review(groups,dict(enumerate(marks["parent"])),
        {int(k):dict(enumerate(marks[k])) for k in SEEDS},acquire=("blind",))
    passed = bool(shared) and result.passed and all(reports[k]["passed"] for k in SEEDS)
    out = dict(reports=reports,marks=marks,extra=extra,shared=shared,replication=asdict(result),passed=passed)
    if run:
        save(ROOT/"report.json",out)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(out)),"reference verification")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    evaluate(sys.argv[1]=="run")
