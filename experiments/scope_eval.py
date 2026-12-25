"""Separate expression correctness, solving both sides, and answering the opposite instruction."""
import json
import sys
from scope_generate import collect, ROOT, ARMS, prior, r, check, save
from arithmetic_predict import verify, transfer
from compact_eval import batch, unique
from slie_cpp.scope_checks import contrast


def scope(bank):
    data = r.read(ROOT/"plan.json")
    spec = data["spec"]
    check(len(bank)==len(spec["tasks"])==160,"experiment size")
    pieces = transfer.vocabulary(r.BUILD/"slie",r.MODEL,{v[0] for row in bank for v in row})
    lines = [transfer.line(row,pieces,n) for row,n in zip(bank,spec["lengths"],strict=True)]
    results = {}
    for name,lo,hi in (("train",0,16),("blind",16,80),("train_guided",80,96),("blind_guided",96,160)):
        marks,swaps,pairs = [],[],[]
        for i in range(lo,hi,2):
            task,other = spec["tasks"][i:i+2]
            prefix = data["stems"][i%80] if lo>=80 else ""
            check(all(spec["tasks"][j][-1]==spec["tasks"][j%80][-1]+prefix for j in (i,i+1)),"prefix")
            outcome = contrast(tuple(task[:4]),tuple(other[:4]),lines[i],lines[i+1],prefix=prefix.encode())
            marks.extend([outcome.whole,outcome.term])
            if outcome.both:
                pairs.append((i-lo)//2)
            if outcome.whole_as_term:
                swaps.append(i-lo)
            if outcome.term_as_whole:
                swaps.append(i+1-lo)
        results[name] = dict(marks=marks,pairs=pairs,swaps=swaps,whole=marks[::2].count("pass"),
                             term=marks[1::2].count("pass"),unsupported=marks.count("unsupported"))
    return results


def compare(before,after):
    a,b = [{i for i,m in enumerate(row) if m=="pass"} for row in (before,after)]
    check(len(before)==len(after),"coverage")
    return dict(before=len(a),after=len(b),gains=sorted(b-a),losses=sorted(a-b))


def evaluate(run):
    manifest,slices,math,_ = prior.plan()
    check(manifest==r.read(prior.ROOT/"plan.json"),"history")
    old = r.read(prior.ROOT/"report.json")
    check(old["parent"]==r.t.digest(prior.ROOT/"parent.json"),"parent")
    history = dict(parent=prior.old.parent_bank()+r.read(prior.ROOT/"parent.json")["bank"])
    reports = {}
    for name in ("parent",*ARMS):
        bank,result = collect(name,False)
        if name!="parent":
            history[name] = bank[:-160]
        result["new"] = scope(bank[-160:])
        reports[name] = result
    sample = {k:b[:569] for k,b in history.items()}
    marks,extra,_ = batch(slices,sample) if run else unique(slices,sample)[0]
    for name,bank in history.items():
        marks[name].extend(verify(math,bank[569:])[1])
    check(marks["parent"]==old["marks"]["parent"],"historical reproduction")
    for name,result in reports.items():
        parts = {}
        lo = 0
        for label,hi in zip(("slicing","train","held","secondary","cross","alternate","wording","reachable"),
                            (569,601,665,761,1017,1049,1305,1433),strict=True):
            parts[label] = compare(marks["parent"][lo:hi],marks[name][lo:hi])
            lo = hi
        for label,v in result["new"].items():
            baseline = reports["parent"]["new"][label]
            v.update(compare(baseline["marks"],v["marks"]))
            v["gained_pairs"] = sorted(set(v["pairs"])-set(baseline["pairs"]))
            v["lost_pairs"] = sorted(set(baseline["pairs"])-set(v["pairs"]))
        result["history"] = parts
        if name!="parent":
            result["passed"] = (all(result["new"][k]["gained_pairs"] for k in ("blind","blind_guided"))
                and not any(p["losses"] for p in [*parts.values(),*result["new"].values()])
                and not any(v["changed"] for v in result["controls"].values()))
        print(name,[(k,v["after"],len(v["pairs"]),len(v["swaps"]),len(v["losses"]))
                    for k,v in result["new"].items()],sum(len(p["losses"]) for p in parts.values()),result.get("passed"))
    report = dict(reports=reports,marks=marks,extra=extra)
    if run:
        save(ROOT/"report.json",report)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(report)),"verifier disagreement")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    evaluate(sys.argv[1]=="run")
