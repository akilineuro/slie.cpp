"""Compare rehearsal policies against the same rank-16 and rank-20 ancestors."""
from dataclasses import asdict
import json
import sys
from history_collect import ARMS, SOURCE, collect, prior, check, r, save
from plain_guard_eval import batch, reference, compare_versions, screen, check_controls
from slie_cpp.loss_history import attribute_losses


def compare(marks,extras,lines,child):
    def section(left,right):
        names = dict(start="start",parent="parent",child=child,control="baseline")
        grades = {k:marks[name][left:right] for k,name in names.items()}
        extra = {k:[i-left for i in extras[name] if left<=i<right] for k,name in names.items()}
        offset = right-left-128
        ancestors = ("start","parent")
        history = compare_versions(grades,extra,ancestors,offset)
        def gains(a,b):
            return [i for i in range(offset,right-left) if grades[a][i]!="pass" and grades[b][i]=="pass"]
        losses = attribute_losses([(gains("child",k),gains(k,"child")) for k in ancestors],history)
        result = dict(history=asdict(history),attribution=asdict(losses),passed=history.passed,
                      gains_vs_baseline=gains("control","child"),losses_vs_baseline=gains("child","control"),
                      passes=grades["child"][offset:].count("pass"))
        return grades,extra,result
    g,e,dev = section(0,144)
    _,_,cal = section(144,272)
    cal["changed"] = {k:[i-144 for i in range(144,272) if marks[k][i]=="pass"
                         and lines[k][i]!=lines[child][i]] for k in ("start","parent")}
    controls = check_controls(lines["parent"][:16],lines[child][:16],g["parent"][:16])
    comparisons = {k:screen(g[k],g["child"],e[k],e["child"]) for k in ("start","parent")}
    return dict(dev=dev,cal=cal,comparisons=comparisons,int4=controls)


def evaluate(run):
    spec,banks,checks = collect(False)
    marks,extras,lines = (batch if run else reference)(spec,banks)
    reports = {k:compare(marks,extras,lines,k) for k in ("baseline",*ARMS)}
    control = r.read(prior.ROOT/"report.json")
    check(reports["baseline"]["comparisons"]["start"]==control["reports"]["original"] and
          reports["baseline"]["comparisons"]["parent"]==control["reports"]["parent"],"baseline reproduction")
    for k in ARMS:
        result = reports[k]
        result.update(checks[k])
        result["controls"]["int4"] = result.pop("int4")
        result["passed"] = (result["dev"]["passed"] and result["cal"]["passed"] and
            not any(result["cal"]["changed"].values()) and not result["diagnosis"]["failures"] and
            all(v["passed"] for v in result["comparisons"].values()) and
            not any(v["changed"] for v in result["controls"].values()))
        print(k,result["diagnosis"]["failures"],result["dev"],result["cal"],result["passed"],flush=True)
    if run:
        save(SOURCE/"report.json",reports)
    check(r.read(SOURCE/"report.json")==json.loads(json.dumps(reports)),"verifier disagreement")


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    evaluate(sys.argv[1]=="run")
