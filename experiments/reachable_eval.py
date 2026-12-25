"""Audit all prior cases plus a disjoint arithmetic test for two training seeds."""
import json
import os
import sys
from reachable_fit import ROOT, ARMS, validate, previous, fit, r, check, save
import math_wording_eval as old
from arithmetic_panel import tasks
from compact_eval import generate, batch, unique, replay, base
from arithmetic_predict import verify


def new_panel():
    rows = []
    for a,b in (("principal","interest"),("revenue","refund"),("offset","stride"),("minutes","seconds")):
        for k in (3,7,4,9):
            for op,text in enumerate((
                f"Sum {a} and {b}, then scale by {k}.",
                f"Subtract {b} from {a}, then scale by {k}.",
                f"Scale {a} by {k}, then add {b}.",
                f"Scale {b} by {k}, then subtract that from {a}.",
                f"After multiplying {a} and {b}, add {k}.",
                f"After multiplying {a} and {b}, subtract {k}.",
                f"Add {k} to {a} before multiplying by {b}.",
                f"Subtract {k} from {b} before multiplying by {a}.")):
                rows.append([op,k,a,b,f"def compute({a}, {b}):\n    # Both inputs are integers. {text}\n    return"])
    return rows


def plan():
    slices,math,all_tasks,_ = old.layout()
    rows = new_panel()
    keys = {tuple(t[:4]) for t in rows}
    check(len(keys)==128 and keys.isdisjoint(tuple(t[:4]) for t in math["tasks"]+list(tasks())),"overlap")
    prefix = math["prefix"]
    lengths = list(map(len,fit.encode([prefix+t[-1] for t in rows])))
    spec = dict(prefix=prefix,tasks=rows,lengths=lengths)
    for group in (math,all_tasks):
        group["tasks"] = group["tasks"]+rows
        group["lengths"] = group["lengths"]+lengths
    files = [__file__,r.MODEL,previous.selected(),os.environ["SLIE_LIBRARY"],old.ROOT/"report.json",
             "experiments/math_wording_eval.py","experiments/arithmetic_predict.py",
             "python/slie_cpp/arithmetic_check.py","experiments/unique_reference.py","experiments/reachable_fit.py"]
    manifest = dict(inputs={str(p):r.t.digest(p) for p in files},spec=spec,seeds=list(ARMS),
                    rule="Each seed must gain on new tasks, with no lost passes anywhere or changed controls.")
    return manifest,slices,math,all_tasks


def collect(name,spec,run):
    folder = ROOT/name
    model = folder/"child.slie"
    validate(name,r.read(folder/"fit-plan.json"))
    path = folder/"answers.json"
    digests = [r.t.digest(p) for p in (model,folder/"fit.json",ROOT/"plan.json")]
    if run:
        check(not path.exists(),"existing trace")
        save(path,dict(inputs=digests,bank=generate(model,spec)))
    saved = r.read(path)
    check(digests==saved["inputs"] and len(saved["bank"])==1433,"trace")
    source = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    controls = replay(folder,source,sum(source["pairs"],[]),run,model)
    return saved["bank"],dict(controls=controls,trace=r.t.digest(path))


def evaluate(mode):
    manifest,slices,math,all_tasks = plan()
    if mode=="freeze":
        save(ROOT/"plan.json",manifest)
        save(ROOT/"parent.json",dict(plan=r.t.digest(ROOT/"plan.json"),
             bank=generate(previous.selected(),manifest["spec"])))
        return
    check(manifest==r.read(ROOT/"plan.json"),"experiment inputs")
    if mode in ARMS:
        print(collect(mode,all_tasks,True)[1])
        return
    parent = r.read(ROOT/"parent.json")
    check(parent["plan"]==r.t.digest(ROOT/"plan.json") and len(parent["bank"])==128,"parent")
    banks = dict(parent=old.parent_bank()+parent["bank"])
    reports = {}
    for name in ARMS:
        banks[name],reports[name] = collect(name,all_tasks,False)
    sample = {k:v[:569] for k,v in banks.items()}
    marks,extra,_ = batch(slices,sample) if mode=="run" else unique(slices,sample)[0]
    for name,bank in banks.items():
        marks[name].extend(verify(math,bank[569:])[1])
    check(marks["parent"][:1305]==r.read(old.ROOT/"report.json")["marks"]["parent"],"parent mismatch")
    for name,result in reports.items():
        sections = {}
        lo = 0
        for label,hi in zip(("slicing","dev","cal","bank","transfer","training","held","secondary",
                             "cross","alternate","fresh","new"),(16,144,272,441,569,601,665,761,1017,1049,1305,1433),strict=True):
            a,b = [{i for i in range(lo,hi) if marks[n][i]=="pass"} for n in ("parent",name)]
            sections[label] = dict(before=len(a),after=len(b),gains=sorted(b-a),losses=sorted(a-b))
            lo = hi
        result.update(sections=sections,passed=bool(sections["new"]["gains"]) and
                      not any(s["losses"] for s in sections.values()) and
                      not any(s["changed"] for s in result["controls"].values()))
        print(name,[(k,v["after"],len(v["gains"]),len(v["losses"])) for k,v in sections.items()],result["passed"])
    report = dict(reports=reports,marks=marks,extra=extra,parent=r.t.digest(ROOT/"parent.json"))
    if mode=="run":
        save(ROOT/"report.json",report)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(report)),"independent audit")


if __name__=="__main__":
    check(len(sys.argv)==2 and sys.argv[1] in ("freeze",*ARMS,"run","audit"),"mode")
    evaluate(sys.argv[1])
