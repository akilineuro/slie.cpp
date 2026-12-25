"""Score only verified calibration passes before a second-stage refit."""
import sys
from pathlib import Path
from first_scale_collect import settings, ROOT as SOURCE, artifact, r, fit, check, save
from second_scale import score, CLI
from stride_warning_predict import panels
from stride_batch_grade import grade
from count_replay_eval import grade as independent
from stride_replay_bank import disjoint

ROOT = Path("runs/history-margins-01")


def collect(run=False):
    full,n,inputs = settings()
    spec = dict(prefix=full["prefix"],tasks=full["tasks"][144:],lengths=full["lengths"][144:])
    for start in (0,64):
        disjoint(spec["tasks"][start:start+64],full["tasks"][:144])
    path = SOURCE/"cold.json"
    data = r.read(path)
    check(data["inputs"]==inputs and r.t.digest(path)==r.read(SOURCE/"report.json")["trace"],"trace inputs")
    banks = dict(start=data["parent"][144:],middle=data["bank"][144:])
    marks,extras,lines = (grade if run else independent)(spec,banks)
    check(not any(extras.values()),"supplemental-only answers")
    ids = [i for i in range(128) if any(g[i]=="pass" for g in marks.values())]
    check(all(marks["middle"][i]=="pass" and (marks["start"][i]!="pass" or
              lines["start"][i]==lines["middle"][i]) for i in ids),"missing historical pass")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"]])
    check(list(map(len,prompts))==spec["lengths"] and len(ids)==68,"coverage")
    weights = artifact(n)
    files = [__file__,path,weights,CLI,r.MODEL,"experiments/second_scale.py","experiments/stride_warning_predict.py",
             "experiments/stride_batch_grade.py","experiments/count_replay_eval.py"]
    plan = dict(inputs={str(p):r.t.digest(p) for p in files},ids=ids,marks=marks,
                rule="one weakest greedy decision per previously successful calibration case, earliest tie")
    if run:
        ROOT.mkdir(mode=0o700)
        save(ROOT/"plan.json",plan)
    check(plan==r.read(ROOT/"plan.json"),"plan")
    gaps = {i:[] for i in ids}
    for j,chunk in enumerate(panels(prompts,banks["middle"],ids)):
        accepted,margins = score(run,ROOT/f"{j}.tsv",dict(parent=weights),[v for _,v in chunk])
        check(all(accepted["parent"]),"greedy disagreement")
        for (i,_),margin in zip(chunk,margins["parent"],strict=True):
            gaps[i].append(margin)
        print(j,len(chunk),flush=True)
    check(all(len(gaps[i])==len(banks["middle"][i]) for i in ids),"missing decision")
    report = {str(i):v for i,v in gaps.items()}
    if run:
        save(ROOT/"gaps.json",report)
    check(report==r.read(ROOT/"gaps.json"),"margins")
    return marks,gaps,prompts,banks["middle"]


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    collect(sys.argv[1]=="run")
