"""Audit the next repair against ranks 16, 20 and 24 with exact per-case checks."""
import csv
from dataclasses import asdict
import json
import math
import sys

from plain_last_fit import ROOT,PARENT,build,validate,prev,r,fit,check
from plain_guard_eval import (base,EARLY,DEST,run_panel,score_rows,screen,check_controls,
                              replay,diagnose,compare_lines,reference,batch)


def losses(rows,tables,info):
    selected = [k for k,(_,_,trained,_) in enumerate(rows) if trained]
    check(len(rows)==112 and len(selected)==int(info["targets"])>0,"training coverage")
    result = {}
    for key,field in (("parent","initial_nll"),("child","training_nll")):
        table = tables[key]
        check(set(table)==set(range(len(rows))),"decision coverage")
        value = math.fsum(table[i][1] for i in selected)/len(selected)
        check(abs(value-float(info[field]))<.001,"loss replication")
        result[key] = value
    return result


def evaluate(run):
    plan,_,rows = build()
    info = validate(plan)
    grade = batch if run else reference
    path = ROOT/"child.slie"
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    other = r.read(EARLY/"plan.json")["spec"]
    ids = sum(spec["pairs"],[])
    a,b = prev.SOURCE,prev.ROOT
    saved = run_panel(ROOT,run,path,spec,other,[__file__,a/"answers.json",b/"answers.json",b/"report.json",
                                             "experiments/plain_residual_diagnose.py"])
    earlier,current = (r.read(folder/"answers.json") for folder in (a,b))
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 middle=earlier["bank"],parent=current["bank"],child=saved["bank"])
    tables = score_rows(ROOT/"scores.tsv",rows,dict(parent=PARENT,child=path),banks,run)
    nll = losses(rows,tables,info)
    with (ROOT/"scores.tsv").open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    diagnosis = {}
    for key,digest in (("parent",info["parent_id"]),("child",info["adapter_id"])):
        diagnosis[key] = diagnose(rows,[v for v in records if v["adapter"]==digest],banks[key][:16])
    check(diagnosis["parent"]["failures"]==plan["targets"],"parent targets")
    ancestors = ("original","middle","parent")
    grades,extra,lines,dev,_,delta = compare_lines(grade,spec,banks,ancestors,"parent")
    before = r.read(b/"report.json")
    for name,prior in (("original","original"),("middle","parent")):
        check(screen(grades[name],grades["parent"],extra[name],extra["parent"])==before["reports"][prior],
              "earlier result")
    reports = {k:screen(grades[k],grades["child"],extra[k],extra["child"]) for k in ancestors}
    probes = dict(original=r.read(EARLY/"parent.json")["bank"],middle=earlier["probe"],
                  parent=current["probe"],child=saved["probe"])
    g,_,_,cal,changed,probe_delta = compare_lines(grade,other,probes,ancestors,"parent")
    check(g["parent"].count("pass")==before["probe"],"parent calibration")
    checks = replay(ROOT,spec,ids,run,path)
    checks["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(checks["int4"]["protected"]==15,"direct controls")
    passed = (dev.passed and cal.passed and not any(changed.values()) and not diagnosis["child"]["failures"]
              and all(v["passed"] for v in reports.values()) and not any(v["changed"] for v in checks.values()))
    return dict(nll=nll,diagnosis=diagnosis,reports=reports,controls=checks,
                development=grades["child"][16:].count("pass"),history=asdict(dev),
                calibration=asdict(cal),probe=g["child"].count("pass"),changed=changed,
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
