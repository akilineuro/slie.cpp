"""Grade first-update replay and trace regressions on the existing development panel."""
import json
import subprocess
import sys

from early_target import ROOT, SOURCE, PARENT, build, validate, fit, r, check, collect
from pair_gap_eval import (align, verify_scores, objective, screen, CLI, generate,
                           panel, transfer, DEST, grade, serialize)
from stride_combined_eval import replay
from stride_replay_eval import compare_replay


def regression(before,after):
    def ids(row):
        a,b = row["losses"],row["gains"]
        check(all(type(i) is int and 16<=i<144 for i in a+b) and
              len(set(a+b))==len(a+b),"comparison IDs")
        return set(a),set(b)
    a,b = ids(before)
    c,d = ids(after)
    check(not (a & d or b & c),"inconsistent parent")
    return dict(prevented=sorted(a-c),persisted=sorted(a & c),introduced=sorted(c-a),
                gains_kept=sorted(b & d),gains_lost=sorted(b-d),additional=sorted(d-b))


def evaluate(run):
    calibration = collect(False)
    risk,other,known,_ = calibration
    plan,_,body = build(calibration)
    info = validate(plan)
    child = ROOT/"child.slie"
    control = r.read(SOURCE/"answers.json")
    spec = control["manifest"]["panel"]
    check(all(r.t.digest(k)==v for k,v in control["manifest"]["inputs"].items()),"paired control")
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
    for i,j,_,v in decisions:
        if j==2:
            v[-1] = answers[i^1][2]
    files = [__file__,child,CLI,ROOT/"fit-plan.json",SOURCE/"answers.json",SOURCE/"report.json",
             "experiments/stride_combined_eval.py","experiments/pair_gap_eval.py",
             *[fit.BASE/f"{fmt}.json" for fmt in ("int8","fp32","int4")]]
    manifest = {str(p):r.t.digest(p) for p in files}
    dest,tsv = ROOT/"answers.json",ROOT/"scores.tsv"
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
    probe = compare_replay(other,dict(**known,child=saved["probe"]),risk["ids"])
    check(probe["full"]["lost"]==risk["lost"],"replicate probe")
    parent = r.read(fit.BASE/"int4.json")
    banks = dict(parent=[parent[i] for i in ids]+r.read(DEST/"parent/int4-fresh.json"),child=saved["bank"])
    scores = verify_scores(decisions,banks,info,tsv)
    for name,adapter,key in (("parent","parent_id","initial_objective"),("child","adapter_id","objective")):
        scores[name]["paired"] = objective(tsv,info[adapter],float(info[key]))
    banks["full"] = control["bank"]
    verdicts,extras,_ = grade(spec,banks)
    reports = {}
    for name in ("full","child"):
        report = screen(verdicts["parent"],verdicts[name],extras["parent"],extras[name])
        reports[name] = dict(report,development=verdicts[name][16:].count("pass"))
    check(reports["full"]==r.read(SOURCE/"report.json")["results"]["child"],"development control")
    changes = regression(reports["full"],reports["child"])
    controls = replay(ROOT,spec,ids,run,child)
    passed = (reports["child"]["passed"] and not probe["child"]["changed"] and
              not probe["child"]["lost"] and not any(v["changed"] for v in controls.values()))
    return dict(probe=probe,scores=scores,reports=reports,changes=changes,controls=controls,passed=passed)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    result = evaluate(sys.argv[1]=="run")
    dest = ROOT/"report.json"
    if sys.argv[1]=="run":
        with dest.open("x") as f:
            json.dump(result,f)
    check(r.read(dest)==result,"report mismatch")
    print(json.dumps(result))
