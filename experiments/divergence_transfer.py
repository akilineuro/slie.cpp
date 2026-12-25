"""Fresh synthetic transfer check on frozen adapters. Never select guards here."""
from pathlib import Path
import sys
from divergence_fit import ROOT, ARMS, BANK, prior, validate, r, save, check, fit
from balanced_bank import grade, reference, generate
from first_scale_collect import settings, artifact
from stride_replay_bank import disjoint


def panel():
    previous,n,_ = settings()
    template = r.read(BANK/"plan.json")["spec"]
    old = previous["tasks"]+template["tasks"]
    for path in ("stride-warning-01/plan.json","priority-time-01/plan.json","stride-replay-01/replay.json"):
        data = r.read(Path("runs")/path)
        old += data.get("manifest",data)["spec"]["tasks"]
    names = [("tickets","cap"),("invoices","offset"),("sensors","width"),("parcels","quantity")]
    tasks = []
    for start in (0,192):
        group = []
        for x,y in names:
            for mode,step,a,b,text in template["tasks"][start:start+16]:
                prompt = text.replace(a,x).replace(b,y)
                group.append([mode,step,x,y,prompt])
        disjoint(group,old)
        tasks += group
    prompts = fit.encode([template["prefix"]+t[-1] for t in tasks])
    check(len(set(map(tuple,prompts)))==len(tasks)==128,"transfer panel")
    models = dict(parent=artifact(n),baseline=prior.CHILD)
    for name in ARMS:
        plan = r.read(ROOT/name/"plan.json")
        check(plan["parent"]==prior.identity(models["parent"]),"transfer ancestry")
        models[name] = ROOT/name/"child.slie"
    paths = [__file__,BANK/"plan.json",r.MODEL,r.BUILD/"slie",*models.values(),
             "experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    return dict(prefix=template["prefix"],tasks=tasks,lengths=list(map(len,prompts))),models,paths


def evaluate(run):
    spec,models,paths = panel()
    for name in ARMS:
        validate(name,r.read(ROOT/name/"plan.json"))
    plan = dict(inputs={str(p):r.t.digest(p) for p in paths},spec=spec,
                rule="Report all primary passes, losses and gains versus parent and baseline. No selection.")
    dest = ROOT/"transfer-plan.json"
    if run:
        save(dest,plan)
    check(r.read(dest)==plan,"transfer plan")
    banks = {}
    for name,model in models.items():
        path = ROOT/f"transfer-{name}.json"
        if run:
            save(path,dict(plan=r.t.digest(dest),bank=generate(model,spec)))
        data = r.read(path)
        check(data["plan"]==r.t.digest(dest) and len(data["bank"])==128,"transfer traces")
        banks[name] = data["bank"]
    verdicts,extra,lines = (grade if run else reference)(spec,banks)
    passed = {k:{i for i,m in enumerate(v) if m=="pass"} for k,v in verdicts.items()}
    results = {}
    for name,ids in passed.items():
        changes = {k:dict(gains=sorted(ids-passed[k]),losses=sorted(passed[k]-ids)) for k in ("parent","baseline")}
        results[name] = dict(total=len(ids),indices=len(ids & set(range(64))),ordinal=len(ids-set(range(64))),
                             supplemental=extra[name],changes=changes,trace=r.t.digest(ROOT/f"transfer-{name}.json"))
        print(name,len(ids),changes,flush=True)
    if run:
        save(ROOT/"transfer-report.json",results)
    check(r.read(ROOT/"transfer-report.json")==results,"transfer verification")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    evaluate(sys.argv[1]=="run")
