"""Calibrate plain cross-entropy on the same parent and paired wording bank."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

import paired_asymmetric as base
from paired_asymmetric import PARENT, fit, r, check
from early_risk import ROOT as EARLY, indexed, ordinal, panel, generate, grade
from slie_cpp.replay_selection import select_positions

ROOT = Path("runs/plain-risk-01")
FULL = base.ROOT/"child.slie"


def select(banks,verdicts,previous=()):
    parent,child = (dict(enumerate(verdicts[k])) for k in ("parent","child"))
    check(all(len(banks[k])==len(parent) for k in ("parent","child")),"trace coverage")
    traces = {i:tuple([t[0] for t in banks[k][i]] for k in ("parent","child"))
              for i,v in parent.items() if v=="pass" and child[i]!="pass"}
    return select_positions(parent,child,traces,previous,budget=512-178)


def collect(run):
    spec = r.read(EARLY/"plan.json")["spec"]
    full = panel()
    a,b = list(indexed()),list(ordinal.tasks())
    for tasks in (a,b):
        ordinal.disjoint(tasks,full["tasks"])
    check(spec["prefix"]==full["prefix"] and spec["tasks"]==a+b,"wordings")
    prompts = fit.encode([spec["prefix"]+t[-1] for t in spec["tasks"]])
    check(list(map(len,prompts))==spec["lengths"],"prompt lengths")
    plan,body = base.build()
    base.validate(plan)
    parent = r.read(EARLY/"parent.json")
    check(parent["adapter"]==r.t.digest(PARENT),"parent")
    paths = [__file__,FULL,PARENT,r.MODEL,r.BUILD/"slie",EARLY/"parent.json",EARLY/"plan.json",
             base.ROOT/"plan.json","python/slie_cpp/replay_selection.py"]
    manifest = {str(p):r.t.digest(p) for p in paths}
    if run:
        ROOT.mkdir(mode=0o700)
        with (ROOT/"bank.json").open("x") as f:
            json.dump(dict(manifest=manifest,bank=generate(FULL,spec)),f)
    saved = r.read(ROOT/"bank.json")
    check(saved["manifest"]==manifest,"calibration inputs")
    banks = dict(parent=parent["bank"],child=saved["bank"])
    grades,_,lines = grade(spec,banks)
    decision = select(banks,grades)
    ids = [i for i,v in enumerate(grades["parent"]) if v=="pass"]
    check(ids==r.read(EARLY/"risk.json")["ids"],"same controls")
    report = dict(selection=asdict(decision),ids=ids,correct=grades["child"].count("pass"),
                  changed=[i for i in ids if lines["parent"][i]!=lines["child"][i]])
    if run:
        with (ROOT/"risk.json").open("x") as f:
            json.dump(report,f)
    check(r.read(ROOT/"risk.json")==json.loads(json.dumps(report)),"calibration mismatch")
    return decision,spec,prompts,banks,body


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(collect(sys.argv[1]=="run")[0])
