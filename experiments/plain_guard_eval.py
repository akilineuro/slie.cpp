"""Audit generated lines, selected tokens and cross-version controls for the guarded refit."""
import csv
from dataclasses import asdict
import json
import sys

from plain_guard_refit import ROOT,SOURCE,PARENT,prior,build,validate,fit,r,check
from plain_residual_eval import (base, EARLY, DEST, generate, batch, reference, score_rows,
                                 screen, check_controls, replay, token_report, compare_history)
from plain_residual_diagnose import diagnose


def compare_versions(grades,extras,ancestors,start):
    check(ancestors and len(set(ancestors))==len(ancestors) and "child" not in ancestors,
          "ancestor sequence")
    def panel(k):
        check(len(grades[k])==start+128,"panel size")
        return {i:grades[k][i] for i in range(start,start+128)},tuple(i for i in extras[k] if i>=start)
    now,added = panel("child")
    return compare_history((panel(k) for k in ancestors),now,candidate_extra=added)


def run_panel(root,run,child,spec,other,files):
    paths = [__file__,child,root/"plan.json",root/"fit.json",EARLY/"plan.json",EARLY/"parent.json",
             base.ROOT/"answers.json",DEST/"parent/int4-fresh.json","experiments/plain_residual_eval.py",
             "experiments/stride_batch_grade.py","experiments/count_replay_eval.py",
             "python/slie_cpp/retention.py",*[fit.BASE/f"{k}.json" for k in ("fp32","int8","int4")],*files]
    manifest = {str(p):r.t.digest(p) for p in paths}
    dest = root/"answers.json"
    if run:
        check(not dest.exists(),"existing traces")
        data = dict(manifest=manifest,bank=generate(child,spec),probe=generate(child,other))
        with dest.open("x") as f:
            json.dump(data,f)
    data = r.read(dest)
    check(data["manifest"]==manifest,"trace inputs")
    return data


def compare_lines(grade,spec,banks,ancestors,control):
    verdicts,extra,lines = grade(spec,banks)
    history = compare_versions(verdicts,extra,ancestors,len(spec["tasks"])-128)
    changed = {key:[i for i,v in enumerate(verdicts[key]) if v=="pass" and
                    lines[key][i]!=lines["child"][i]] for key in ancestors}
    def delta(k):
        a,b = verdicts[control],verdicts["child"]
        return [i for i in range(len(a)-128,len(a)) if (a[i]=="pass")!=(b[i]=="pass")
                and (b[i]=="pass")==k]
    return verdicts,extra,lines,history,changed,dict(gains=delta(True),losses=delta(False))


def evaluate(run):
    plan,_,rows = build()
    info = validate(plan)
    grade = batch if run else reference
    child = ROOT/"child.slie"
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    other = r.read(EARLY/"plan.json")["spec"]
    ids = sum(spec["pairs"],[])
    before = r.read(SOURCE/"answers.json")
    unguarded = r.read(prior.ROOT/"answers.json")
    saved = run_panel(ROOT,run,child,spec,other,[SOURCE/"answers.json",prior.ROOT/"answers.json",
                     prior.ROOT/"report.json","experiments/plain_residual_diagnose.py"])
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 parent=before["bank"],control=unguarded["bank"],child=saved["bank"])
    tables = score_rows(ROOT/"scores.tsv",rows,dict(parent=PARENT,child=child),banks,run)
    scores = token_report(rows,tables,info)
    with (ROOT/"scores.tsv").open() as f:
        records = [rec for rec in csv.DictReader(f,delimiter="\t") if rec["adapter"]==info["adapter_id"]]
    diagnosis = diagnose(rows,records,saved["bank"][:16])
    ancestors = ("original","parent")
    grades,extra,lines,dev,_,delta = compare_lines(grade,spec,banks,ancestors,"control")
    reports = {k:screen(grades[k],grades["child"],extra[k],extra["child"]) for k in ancestors}
    old = r.read(prior.ROOT/"report.json")
    for k in ancestors:
        check(screen(grades[k],grades["control"],extra[k],extra["control"])==old["reports"][k],
              "control reproduction")
    probes = dict(original=r.read(EARLY/"parent.json")["bank"],parent=before["probe"],
                  control=unguarded["probe"],child=saved["probe"])
    g,_,_,calibration,changed,probe_delta = compare_lines(grade,other,probes,ancestors,"control")
    check(g["parent"].count("pass")==72 and g["control"].count("pass")==old["probe"],"calibration")
    checks = replay(ROOT,spec,ids,run,child)
    checks["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(checks["int4"]["protected"]==12,"training controls")
    passed = (dev.passed and calibration.passed and not any(changed.values()) and not diagnosis["failures"]
              and all(v["passed"] for v in reports.values()) and not any(v["changed"] for v in checks.values()))
    return dict(scores=scores,diagnosis=diagnosis,reports=reports,controls=checks,
                development=grades["child"][16:].count("pass"),history=asdict(dev),
                calibration=asdict(calibration),probe=g["child"].count("pass"),changed=changed,
                development_delta=delta,calibration_delta=probe_delta,passed=passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"report mismatch")
    print(json.dumps(result))
