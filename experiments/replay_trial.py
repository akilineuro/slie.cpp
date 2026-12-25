"""Evaluate replay variants against their provisional update and verified bank."""
import csv
import json
from first_scale_collect import settings, generate, base, r, check, save, fit
from priority_panel import subset
from plain_guard_eval import batch, reference, replay, diagnose, token_report, score_rows
from second_scale import score, CLI
from history_eval import compare


def panels(trial):
    spec,_,inputs = settings()
    cold = trial.prior.SOURCE/"cold.json"
    original = r.read(cold)
    check(original["inputs"]==inputs and r.t.digest(cold)==r.read(trial.prior.SOURCE/"report.json")["trace"],
          "ancestor trace")
    baseline = trial.prior.ROOT/"answers.json"
    check(r.t.digest(baseline)==r.read(trial.prior.ROOT/"report.json")["trace"],"baseline trace")
    source = r.read(trial.BANK/"plan.json")["spec"]
    verified = r.read(trial.BANK/"retention.json")
    ids = verified["ids"]
    bank = subset(source,ids)
    check(spec["prefix"]==bank["prefix"] and len(ids)==len(set(ids)),"bank layout")
    combined = dict(spec,**{k:spec[k]+bank[k] for k in ("tasks","lengths")})
    banks = dict(start=original["parent"],parent=original["bank"],baseline=r.read(baseline)["bank"])
    parent = r.read(trial.BANK/"parent.json")["bank"]
    held = dict(parent=[parent[i] for i in ids],baseline=verified["banks"]["baseline"])
    return combined,banks,held,ids


def collect(trial,name,run,panel):
    folder = trial.ROOT/name
    plan = r.read(folder/"plan.json")
    trial.validate(name,plan)
    child = folder/"child.slie"
    original = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    paths = [__file__,trial.__file__,folder/"plan.json",folder/"fit.json",child,CLI,
             "experiments/history_eval.py","experiments/second_scale.py","experiments/plain_guard_eval.py",
             "experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    manifest = {str(p):r.t.digest(p) for p in paths}
    dest = folder/"answers.json"
    if run:
        check(not dest.exists(),"existing answers")
        save(dest,dict(inputs=manifest,bank=generate(child,panel)))
    saved = r.read(dest)
    check(saved["inputs"]==manifest and len(saved["bank"])==len(panel["tasks"]),"answer coverage")
    controls = replay(folder,original,sum(original["pairs"],[]),run,child)
    return saved["bank"],dict(controls=controls,trace=r.t.digest(dest))


def measure(trial,run):
    panel,banks,held,ids = panels(trial)
    plans,rows,parent = trial.build(audit=not run)
    reports = {}
    models = dict(parent=parent)
    for name in trial.ARMS:
        trial.validate(name,plans[name][0])
        answer,reports[name] = collect(trial,name,False,panel)
        banks[name],held[name] = answer[:272],answer[272:]
        models[name] = trial.ROOT/name/"child.slie"
    path = trial.ROOT/"scores.tsv"
    score(run,path,models,[row for _,_,_,row in rows])
    tables = score_rows(path,rows,models,banks,False)
    with path.open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    grade = batch if run else reference
    marks,extra,lines = grade(subset(panel,list(range(272))),banks)
    saved = compare(marks,extra,lines,"baseline")
    control = r.read(trial.prior.ROOT/"report.json")
    check(saved["comparisons"]["start"]==control["reports"]["original"] and
          saved["comparisons"]["parent"]==control["reports"]["parent"],"baseline reproduction")
    review,_,answers = grade(subset(panel,list(range(272,len(panel["tasks"])))),held)
    check(all(v=="pass" for v in review["parent"]),"verified bank")
    for name,report in reports.items():
        info = r.read(trial.ROOT/name/"fit.json")["info"]
        report.update(compare(marks,extra,lines,name))
        report["controls"]["int4"] = report.pop("int4")
        report["scores"] = token_report(rows,dict(parent=tables["parent"],child=tables[name]),info)
        report["diagnosis"] = diagnose(rows,[v for v in records if v["adapter"]==info["adapter_id"]],banks[name][:16])
        lost = [i for i,v in zip(ids,review[name],strict=True) if v!="pass"]
        changed = [i for i,a,b in zip(ids,answers["parent"],answers[name],strict=True) if a!=b]
        selected = {i for i,j in plans[name][0]["positions"]}
        report["retention"] = dict(total=len(ids),lost=lost,changed=changed,
                                   repaired=sorted(selected-set(lost)),new_losses=sorted(set(lost)-selected))
        report["passed"] = (not lost and report["dev"]["passed"] and report["cal"]["passed"] and
            not any(report["cal"]["changed"].values()) and not report["diagnosis"]["failures"] and
            all(v["passed"] for v in report["comparisons"].values()) and
            not any(v["changed"] for v in report["controls"].values()))
        print(name,report["retention"],report["dev"]["passes"],report["cal"]["passes"],report["passed"],flush=True)
    reports["baseline"] = saved
    dest = trial.ROOT/"report.json"
    if run:
        save(dest,reports)
    check(r.read(dest)==json.loads(json.dumps(reports)),"verification disagreement")
