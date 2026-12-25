"""Check attenuation against the unscaled trial and every direct ancestor."""
import csv
from dataclasses import asdict
import json
import sys

from plain_last_scale import ROOT,SOURCE,FULL,PARENT,select,identity,artifact,examples
from plain_last_fit import build,validate,prev,r,fit,check
from plain_last_eval import losses
from plain_guard_eval import (base,EARLY,DEST,generate,score_rows,screen,check_controls,
                              replay,diagnose,compare_lines,reference,batch)
from slie_cpp.loss_history import attribute_losses


def target_row(rows):
    template = examples()[0]
    template[-1] = 0
    check([(i,j,v) for i,j,t,v in rows if t]==[(3,4,template)],"training decision")


def relative(grades,start):
    parent,child = grades["control"],grades["child"]
    check(len(parent)==len(child)==start+128,"panel length")
    def gains(a,b):
        return [i for i in range(start,len(a)) if a[i]!="pass" and b[i]=="pass"]
    return dict(gains=gains(parent,child),losses=gains(child,parent))


def evaluate(run):
    chosen = select(False)
    amount = chosen["selected"]
    path = artifact(amount)
    plan,_,rows = build()
    info = validate(plan)
    target_row(rows)
    grade = batch if run else reference
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    other = r.read(EARLY/"plan.json")["spec"]
    ids = sum(spec["pairs"],[])
    a,b = prev.SOURCE,prev.ROOT
    earlier,current,control = (r.read(folder/"answers.json") for folder in (a,b,SOURCE))
    check(all(r.t.digest(k)==v for k,v in control["manifest"].items()),"original run inputs")
    files = [__file__,path,ROOT/"selection.json",SOURCE/"answers.json",SOURCE/"report.json",
             "experiments/plain_last_eval.py","experiments/plain_guard_eval.py",
             "python/slie_cpp/loss_history.py"]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing traces")
        data = dict(manifest=manifest,bank=generate(path,spec),probe=generate(path,other))
        with dest.open("x") as f:
            json.dump(data,f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"panel inputs")
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 middle=earlier["bank"],parent=current["bank"],control=control["bank"],child=saved["bank"])
    paths = dict(parent=PARENT,child=path,control=FULL)
    tables = score_rows(ROOT/"scores.tsv",rows,paths,banks,run)
    nll = losses(rows,tables,dict(info,training_nll=chosen["nll"]))
    with (ROOT/"scores.tsv").open() as f:
        records = list(csv.DictReader(f,delimiter="\t"))
    diagnosis = {}
    for key,p in paths.items():
        digest = identity(p)
        diagnosis[key] = diagnose(rows,[v for v in records if v["adapter"]==digest],banks[key][:16])
    old = r.read(SOURCE/"report.json")
    check(diagnosis["control"]==old["diagnosis"]["child"] and diagnosis["parent"]==old["diagnosis"]["parent"],
          "unscaled replication")
    check(diagnosis["child"]["targets"][0]["margin"]==chosen["scores"][str(amount)],"margin replication")
    ancestors = ("original","middle","parent")
    grades,extra,lines,dev,_,delta = compare_lines(grade,spec,banks,ancestors,"parent")
    for k in ancestors:
        check(screen(grades[k],grades["control"],extra[k],extra["control"])==old["reports"][k],
              "development replication")
    reports = {k:screen(grades[k],grades["child"],extra[k],extra["child"]) for k in ancestors}
    attribution = attribute_losses(((reports[k]["losses"],reports[k]["gains"]) for k in ancestors),dev)
    probes = dict(original=r.read(EARLY/"parent.json")["bank"],middle=earlier["probe"],
                  parent=current["probe"],control=control["probe"],child=saved["probe"])
    g,_,_,cal,changed,probe_delta = compare_lines(grade,other,probes,ancestors,"parent")
    check(g["control"].count("pass")==old["probe"],"calibration replication")
    checks = replay(ROOT,spec,ids,run,path)
    checks["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(checks["int4"]["protected"]==15,"direct controls")
    passed = (dev.passed and cal.passed and not any(changed.values()) and not diagnosis["child"]["failures"]
              and all(v["passed"] for v in reports.values()) and not any(v["changed"] for v in checks.values()))
    return dict(strength=amount,nll=nll,diagnosis=diagnosis,reports=reports,controls=checks,
                development=grades["child"][16:].count("pass"),history=asdict(dev),
                calibration=asdict(cal),probe=g["child"].count("pass"),changed=changed,
                development_delta=delta,calibration_delta=probe_delta,attribution=asdict(attribution),
                versus_full=dict(development=relative(grades,16),calibration=relative(g,0)),passed=passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"report mismatch")
    print(json.dumps(result))
