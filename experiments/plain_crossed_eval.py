"""Evaluate the four combinations of two independently selected replay positions."""
from plain_accumulate import prepare, build, validate, ROOT, PARENT, fit, r, check, ARMS
from plain_calibration_fit import base
import csv
import json
import subprocess
import sys

from pair_gap_eval import align, verify_scores, screen, CLI, generate, panel, transfer, DEST, grade, serialize
from early_residuals import classify
from early_target_eval import regression
from stride_combined_eval import replay


def effects(verdicts,lo):
    keys = ("plain","selected","second","both")
    check(all(len(verdicts[k])==lo+128 for k in keys),"comparison coverage")
    result = {}
    for i in range(lo,lo+128):
        values = [verdicts[k][i] for k in keys]
        check(all(v in ("pass","wrong","unsupported") for v in values),"verdict")
        pattern = "".join("1" if v=="pass" else "0" for v in values)
        if pattern not in ("0000","1111"):
            result.setdefault(pattern,[]).append(i)
    return result


def evaluate(run):
    prepared = prepare()
    _,calibration = prepared
    decision,other,_,known,body = calibration
    original = r.read(base.ROOT/"answers.json")
    spec = original["manifest"]["panel"]
    check(all(r.t.digest(k)==v for k,v in original["manifest"]["inputs"].items()),"plain control")
    full = panel()
    ids = sum(full["pairs"],[])
    indices = ids+list(range(1312,1440))
    check(r.read(DEST/"parent/plan.json")==dict(full,adapter=r.t.digest(PARENT)) and
          spec==dict(full,tasks=[full["tasks"][i] for i in indices],
                     lengths=[full["lengths"][i] for i in indices]) and spec["prefix"]==other["prefix"],"panel")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"][:16]])
    refs = [transfer.specification(t)[0].decode() for t in spec["tasks"][:16]]
    answers = fit.encode([v if i%2 else v.replace("[:","[0:",1) for i,v in enumerate(refs)])
    decisions = align(body,prompts,answers)
    previous = r.read(ROOT/"selected/answers.json")
    check(all(r.t.digest(k)==v for k,v in previous["manifest"].items()),"first replay control")
    parent = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[parent[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),
                 plain=original["bank"],selected=previous["bank"])
    probes = dict(parent=known["parent"],plain=known["child"],selected=previous["probe"])
    arms = ARMS
    diagnostics = {}
    for arm in arms:
        folder = ROOT/arm
        plan,_ = build(prepared,arm)
        info = validate(plan)
        child = folder/"child.slie"
        files = [__file__,child,CLI,folder/"plan.json",folder/"fit.json",base.ROOT/"answers.json",
                 base.ROOT/"report.json",ROOT/"selected/answers.json",ROOT/"report.json",
                 "experiments/stride_combined_eval.py","experiments/early_residuals.py",
                 *[fit.BASE/f"{fmt}.json" for fmt in ("int8","fp32","int4")]]
        manifest = {str(p):r.t.digest(p) for p in files}
        dest,tsv = folder/"answers.json",folder/"scores.tsv"
        if run:
            check(not dest.exists() and not tsv.exists(),"existing traces")
            data = dict(manifest=manifest,bank=generate(child,spec),probe=generate(child,other))
            with dest.open("x") as f:
                json.dump(data,f)
            raw = subprocess.check_output([CLI,"margins-down",r.MODEL,"metal","int4","2048",PARENT,child],
                  input=b"".join(serialize(v) for _,_,_,v in decisions),timeout=300)
            with tsv.open("xb") as f:
                f.write(raw)
        saved = r.read(dest)
        check(saved["manifest"]==manifest,"evaluation inputs")
        banks[arm],probes[arm] = saved["bank"],saved["probe"]
        scores = verify_scores(decisions,dict(parent=banks["parent"],child=banks[arm]),info,tsv)
        with tsv.open() as f:
            rows = [v for v in csv.DictReader(f,delimiter="\t") if v["adapter"]==info["adapter_id"]]
        residual = classify(decisions,rows,banks[arm][:16])
        controls = replay(folder,spec,ids,run,child)
        diagnostics[arm] = dict(scores=scores,residual=residual,controls=controls)
        print(arm,residual["errors"],flush=True)
    risk = r.read(ROOT/"risk.json")
    calibration_grades,_,lines = grade(other,probes)
    probe = {k:dict(correct=g.count("pass"),lost=[i for i in risk["ids"] if g[i]!="pass"],
                    changed=[i for i in risk["ids"] if lines[k][i]!=lines["parent"][i]])
             for k,g in calibration_grades.items()}
    check([i for i,v in enumerate(calibration_grades["parent"]) if v=="pass"]==risk["ids"],"probe IDs")
    old = r.read(ROOT/"report.json")
    check(all(probe[k]==old["probe"][k] for k in ("parent","plain","selected")),"calibration controls")
    verdicts,extras,_ = grade(spec,banks)
    reports = {}
    for name in ("plain","selected",*arms):
        report = screen(verdicts["parent"],verdicts[name],extras["parent"],extras[name])
        reports[name] = dict(report,development=verdicts[name][16:].count("pass"))
    check(all(reports[k]==old["reports"][k] for k in ("plain","selected")),"development controls")
    for arm in arms:
        item = diagnostics[arm]
        item["comparisons"] = {k:regression(reports[k],reports[arm]) for k in ("plain","selected")}
        item["passed"] = (reports[arm]["passed"] and not probe[arm]["changed"] and not probe[arm]["lost"]
                          and not any(v["changed"] for v in item["controls"].values()))
    return dict(probe=probe,reports=reports,diagnostics=diagnostics,
                calibration_patterns=effects(calibration_grades,0),development_patterns=effects(verdicts,16))


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    data = evaluate(sys.argv[1]=="run")
    dest = ROOT/"crossed.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(data,f)
    check(r.read(dest)==data,"report mismatch")
    print(json.dumps(data))
