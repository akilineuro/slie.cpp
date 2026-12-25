"""Compare matched training runs on fresh pairs and every preceding test panel."""
from dataclasses import asdict
import json
import os
import sys
from math_wording_fit import ROOT, ARMS, validate, OLD, panel, r, check, save
from compact_eval import ROOT as COMPACT, generate, batch, unique, replay, base, panel as slices
from arithmetic_predict import verify
from math_cross import ROOT as CROSS
from slie_cpp.paired_transfer import review


def layout():
    previous,ids = slices()
    spec,_ = panel()
    old = r.read(OLD/"plan.json")["spec"]
    secondary = r.read(OLD/"secondary-plan.json")["spec"]
    cross = r.read(CROSS/"cross-plan.json")["spec"]
    def join(*groups):
        check(all(g["prefix"]==spec["prefix"] for g in groups),"shared prefix")
        return dict(prefix=spec["prefix"],**{k:sum((g[k] for g in groups),[]) for k in ("tasks","lengths")})
    check(old["tasks"][:32]==spec["tasks"][:32],"original arithmetic")
    additional = dict(spec,tasks=spec["tasks"][32:],lengths=spec["lengths"][32:])
    math = join(old,secondary,cross,additional)
    all_tasks = join(previous,math)
    check(len(all_tasks["tasks"])==1305,"coverage")
    return previous,math,all_tasks,ids


def parent_bank():
    def read(path,digest):
        check(r.t.digest(path)==digest,"parent trace")
        return r.read(path)["bank"]
    bank = read(COMPACT/"answers.json",r.read(COMPACT/"report.json")["trace"])
    bank += read(OLD/"compact.json",r.read(OLD/"report.json")["compact"]["trace"])
    bank += read(OLD/"secondary-parent.json",r.read(OLD/"secondary-report.json")["parent"]["trace"])
    bank += read(CROSS/"cross-parent.json",r.read(CROSS/"cross.json")["parent"]["trace"])
    bank += read(ROOT/"parent.json",r.read(ROOT/"common.json")["trace"])[32:]
    return bank


def collect(name,spec,run):
    folder = ROOT/name
    path = folder/"child.slie"
    validate(name,r.read(folder/"fit-plan.json"))
    files = [__file__,path,folder/"fit.json",folder/"fit-plan.json",ROOT/"plan.json",r.MODEL,
             os.environ["SLIE_LIBRARY"],"experiments/unique_reference.py","experiments/arithmetic_predict.py",
             "python/slie_cpp/paired_transfer.py","python/slie_cpp/arithmetic_check.py"]
    inputs = {str(p):r.t.digest(p) for p in files}
    dest = folder/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        save(dest,dict(inputs=inputs,bank=generate(path,spec)))
    data = r.read(dest)
    check(data["inputs"]==inputs and len(data["bank"])==1305,"trace coverage")
    original = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    controls = replay(folder,original,sum(original["pairs"],[]),run,path)
    return data["bank"],dict(trace=r.t.digest(dest),controls=controls)


def evaluate(run):
    prior,math,spec,ids = layout()
    banks = dict(parent=parent_bank())
    reports = {}
    for name in ARMS:
        banks[name],reports[name] = collect(name,spec,False)
    sample = {name:b[:569] for name,b in banks.items()}
    marks,extras,_ = batch(prior,sample) if run else unique(prior,sample)[0]
    for name,bank in banks.items():
        marks[name].extend(verify(math,bank[569:])[1])
    check(marks["parent"][:761]==r.read(CROSS/"previous.json")["marks"]["parent"] and
          marks["parent"][761:1017]==r.read(CROSS/"cross.json")["parent"]["marks"],"control reproduction")
    labels = ("slicing","dev","cal","bank","transfer","train","held","secondary","cross","alternate","fresh")
    bounds = (0,16,144,272,441,569,601,665,761,1017,1049,1305)
    def section(before,after,indices):
        a,b = [{i for i in indices if marks[k][i]=="pass"} for k in (before,after)]
        return dict(before=len(a),after=len(b),gains=sorted(b-a),losses=sorted(a-b))
    for name,result in reports.items():
        parts = {label:section("parent",name,range(lo,hi))
            for label,lo,hi in zip(labels,bounds,bounds[1:])}
        pairs = {j:(2*j,2*j+1) for j in range(128)}
        review_result = review(pairs,*[dict(enumerate(marks[k][1049:])) for k in ("parent",name)])
        cells = {}
        for style in (0,1):
            for seen in (False,True):
                indices = [i for i in range(1049,1305) if (i-1049)%2==style and
                           (spec["tasks"][i][1] in (3,7))==seen]
                check(len(indices)==64,"unbalanced cell")
                cells[f"{style}-{seen}"] = section("parent",name,indices)
        result.update(sections=parts,cells=cells,pairs=asdict(review_result),
                      passed=not any(v["losses"] for v in parts.values()) and
                      all(v["gains"] for v in cells.values()) and not any(v["changed"] for v in result["controls"].values()))
        print(name,[(k,v["after"],len(v["gains"]),len(v["losses"])) for k,v in parts.items()],
              review_result.before_both,review_result.after_both,result["passed"],flush=True)
    summary = dict(reports=reports,marks=marks,extras=extras,contrast=section("repeat","varied",range(1049,1305)))
    if run:
        save(ROOT/"report.json",summary)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(summary)),"verifier disagreement")


if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in (*ARMS,"run","audit"),"mode")
    mode = sys.argv[1]
    if mode in ARMS:
        print(mode,collect(mode,layout()[2],True)[1])
    else:
        evaluate(mode=="run")
