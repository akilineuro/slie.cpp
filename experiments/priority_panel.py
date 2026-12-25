"""Freeze fresh parent passes for a paired order comparison."""
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import stride_warning_panel as old
from stride_warning_panel import FULL, PARENT, LOW, fit, generate, r, check, grade

ROOT = Path("runs/priority-time-01")


def subset(spec,ids):
    return dict(spec,**{key:[spec[key][i] for i in ids] for key in ("tasks","lengths")})


def collect(run=False):
    base = old.panel()
    prior = (base["tasks"]+r.read(old.EARLY/"plan.json")["spec"]["tasks"]
             +r.read(old.ROOT/"plan.json")["spec"]["tasks"])
    names = [("events","size"),("scores","amount"),("orders","total")]
    cases = []
    for indexed in (True,False):
        group = []
        for (mode,step,a,b,text), (x,y) in zip(
                list(old.tasks(indexed))[:48],[pair for pair in names for _ in range(16)],strict=True):
            group.append([mode,step,x,y,text.replace(a,x).replace(b,y)])
        old.ordinal.disjoint(group,prior)
        cases.extend(group)
    prompts = fit.encode([base["prefix"]+t[-1] for t in cases])
    spec = dict(prefix=base["prefix"],tasks=cases,lengths=list(map(len,prompts)))
    paths = [__file__,old.__file__,PARENT,FULL,LOW,r.MODEL,r.BUILD/"slie",os.environ["SLIE_LIBRARY"],
             "experiments/stride_batch_grade.py","build-warning/slie","experiments/stride_warning_predict.py",
             "python/slie_cpp/margin_warning.py","python/slie_cpp/warning_review.py"]
    plan = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths},
                order="ascending original ID vs divergent, 5% projected flip, remaining",
                batch=8,arms=["priority","fixed","fixed","priority"],
                metric="time to first completed batch with lost primary pass, including preparation")
    if run:
        ROOT.mkdir(mode=0o700)
        (ROOT/"plan.json").write_text(json.dumps(plan))
        start = perf_counter()
        bank = generate(PARENT,spec)
        with (ROOT/"parent.json").open("x") as f:
            json.dump(dict(bank=bank,seconds=perf_counter()-start),f)
    check(plan==r.read(ROOT/"plan.json"),"plan mismatch")
    bank = r.read(ROOT/"parent.json")["bank"]
    marks = grade(spec,dict(parent=bank))[0]["parent"]
    ids = [i for i,v in enumerate(marks) if v=="pass"]
    check(ids,"no protected answers")
    return plan,ids,prompts,bank


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(collect(sys.argv[1]=="run")[1])
