"""Evaluate residual repairs on direct generations and both ancestors."""
from dataclasses import asdict
import json
import math
import sys

from plain_residual_fit import ROOT,SOURCE,PARENT,previous,base,fit,r,check,build,validate
from plain_risk import EARLY
from stride_combined_eval import replay
from stride_update_eval import generate, DEST, score_rows, screen, check_controls
from stride_batch_grade import grade as batch
from count_replay_eval import grade as reference
from slie_cpp.retention import compare_history


def token_report(rows,tables,info):
    ids = [k for k,(_,_,train,_) in enumerate(rows) if train]
    check(len(rows)==112 and len(ids)==6 and set(tables)=={"parent","child"},"coverage")
    result = {}
    for name,table in tables.items():
        check(set(table)==set(range(len(rows))),"score coverage")
        bad = [k for k in range(len(rows)) if table[k][0]!=1]
        if name=="parent":
            check(bad==ids,"unexpected parent errors")
        nll = math.fsum(table[k][1] for k in ids)/len(ids)
        error = abs(nll-float(info["initial_nll" if name=="parent" else "training_nll"]))
        check(error<.001,"NLL mismatch")
        result[name] = dict(nll=nll,error=error,
                            remaining=[[rows[k][0],rows[k][1]] for k in bad if k in ids],
                            lost=[k for k in bad if k not in ids])
    return result


def history(grades,extras,start):
    def bank(k):
        return {i:grades[k][i] for i in range(start,start+128)},tuple(i for i in extras[k] if i>=start)
    current,extra = bank("child")
    return compare_history((bank(k) for k in ("original","parent")),current,candidate_extra=extra)


def evaluate(run):
    plan,_,rows = build()
    info = validate(plan)
    grade = batch if run else reference
    child = ROOT/"child.slie"
    spec = r.read(base.ROOT/"answers.json")["manifest"]["panel"]
    other = r.read(EARLY/"plan.json")["spec"]
    before = r.read(SOURCE/"answers.json")
    ids = sum(spec["pairs"],[])
    files = [__file__,child,ROOT/"plan.json",ROOT/"fit.json",SOURCE/"answers.json",EARLY/"plan.json",
             EARLY/"parent.json",base.ROOT/"answers.json",DEST/"parent/int4-fresh.json",
             "experiments/stride_batch_grade.py","experiments/count_replay_eval.py",
             "python/slie_cpp/retention.py",*[fit.BASE/f"{k}.json" for k in ("fp32","int8","int4")]]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest = ROOT/"answers.json"
    if run:
        check(not dest.exists(),"existing generations")
        data = dict(manifest=manifest,bank=generate(child,spec),probe=generate(child,other))
        with dest.open("x") as f:
            json.dump(data,f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"generation inputs")
    original = r.read(fit.BASE/"int4.json")
    banks = dict(original=[original[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 parent=before["bank"],child=saved["bank"])
    tables = score_rows(ROOT/"scores.tsv",rows,dict(parent=PARENT,child=child),banks,run)
    scores = token_report(rows,tables,info)
    grades,extras,lines = grade(spec,banks)
    old = r.read(previous.ROOT/"crossed.json")
    prior = screen(grades["original"],grades["parent"],extras["original"],extras["parent"])
    check(dict(prior,development=grades["parent"][16:].count("pass"))==old["reports"]["both"],"prior panel")
    reports = {k:screen(grades[k],grades["child"],extras[k],extras["child"]) for k in ("original","parent")}
    dev = history(grades,extras,16)
    probes = dict(original=r.read(EARLY/"parent.json")["bank"],parent=before["probe"],child=saved["probe"])
    g,e,l = grade(other,probes)
    controls = [i for i,v in enumerate(g["parent"]) if v=="pass"]
    check(len(controls)==72 and all(i in controls and l["original"][i]==l["parent"][i]
          for i,v in enumerate(g["original"]) if v=="pass") and g["original"].count("pass")==65,
          "prior calibration")
    calibration = history(g,e,0)
    changed = [i for i in controls if l["parent"][i]!=l["child"][i]]
    replayed = replay(ROOT,spec,ids,run,child)
    replayed["int4"] = check_controls(lines["parent"][:16],lines["child"][:16],grades["parent"][:16])
    check(replayed["int4"]["protected"]==12,"training controls")
    passed = (dev.passed and calibration.passed and not changed and not scores["child"]["lost"]
              and not scores["child"]["remaining"] and all(v["passed"] for v in reports.values())
              and not any(v["changed"] for v in replayed.values()))
    return dict(scores=scores,reports=reports,controls=replayed,development=grades["child"][16:].count("pass"),
                history=asdict(dev),calibration=asdict(calibration),probe=g["child"].count("pass"),
                changed=changed,passed=passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==json.loads(json.dumps(result)),"report mismatch")
    print(json.dumps(result))
