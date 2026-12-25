"""Generate both rehearsal candidates and measure all teacher decisions."""
import csv
import sys
from history_fit import SOURCE, prior, check, r, save
import history_fit
import history_line_fit
from first_scale_collect import settings, generate, base
from second_scale import score, CLI
from plain_guard_eval import replay, diagnose, token_report, score_rows

ARMS = dict(weakest=history_fit,line=history_line_fit)


def collect(run):
    spec,_,inputs = settings()
    cold = prior.SOURCE/"cold.json"
    data = r.read(cold)
    check(data["inputs"]==inputs and r.t.digest(cold)==r.read(prior.SOURCE/"report.json")["trace"],"ancestors")
    plan,_,rows,parent = prior.build()
    prior.validate(plan)
    original = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    baseline = prior.ROOT/"answers.json"
    check(r.t.digest(baseline)==r.read(prior.ROOT/"report.json")["trace"],"matched control")
    banks = dict(start=data["parent"],parent=data["bank"],baseline=r.read(baseline)["bank"])
    models = dict(parent=parent)
    reports = {}
    for name,arm in ARMS.items():
        folder = arm.ROOT
        plan = r.read(folder/"plan.json")
        check(all(r.t.digest(p)==v for p,v in plan["inputs"].items()),"fit inputs")
        info = arm.validate(plan)
        check(prior.identity(parent)==info["parent_id"],"parent identity")
        paths = [__file__,arm.CHILD,folder/"plan.json",folder/"fit.json",cold,baseline,CLI,
                 "experiments/second_scale.py","experiments/plain_guard_eval.py"]
        manifest = {str(p):r.t.digest(p) for p in paths}
        dest = folder/"answers.json"
        if run:
            save(dest,dict(inputs=manifest,bank=generate(arm.CHILD,spec)))
        saved = r.read(dest)
        check(saved["inputs"]==manifest,"answer inputs")
        banks[name] = saved["bank"]
        models[name] = arm.CHILD
        checks = replay(folder,original,sum(original["pairs"],[]),run,arm.CHILD)
        reports[name] = dict(controls=checks,trace=r.t.digest(dest))
        print(name,checks,flush=True)
    path = SOURCE/"scores.tsv"
    score(run,path,models,[row for _,_,_,row in rows])
    tables = score_rows(path,rows,models,banks,False)
    with path.open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    for name,arm in ARMS.items():
        info = r.read(arm.ROOT/"fit.json")["info"]
        digest = info["adapter_id"]
        summaries = token_report(rows,dict(parent=tables["parent"],child=tables[name]),info)
        observed = diagnose(rows,[v for v in records if v["adapter"]==digest],banks[name][:16])
        reports[name].update(scores=summaries,diagnosis=observed)
    if run:
        save(SOURCE/"collection.json",reports)
    check(r.read(SOURCE/"collection.json")==reports,"collection")
    return spec,banks,reports


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
