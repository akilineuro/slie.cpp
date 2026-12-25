"""Locate lost verified answers on a synthetic two-wording calibration bank."""
import json
from pathlib import Path
import sys

import stride_replay_bank as ordinal
from stride_update import PARENT, ROOT as SOURCE, fit, r, check
from stride_update_eval import generate, grade, panel

ROOT = Path("runs/stride-risk-01")
FULL = SOURCE/"child.slie"


def indexed():
    for mode,s,left,right,text in ordinal.tasks():
        start = text.index("From the result")
        end = text.index("\n",start)
        yield [mode,s,left,right,text[:start]+f"Select indices 0, {s}, {2*s}, {3*s}, ... from the result."+text[end:]]


def losses(verdicts,lines):
    a,b = verdicts["parent"],verdicts["full"]
    check(len(a)==len(b)==len(lines["parent"])==len(lines["full"])>0,"bank coverage")
    passed = [i for i,v in enumerate(a) if v=="pass"]
    check(passed and all(lines["parent"][i].endswith(b"\n") for i in passed),"verified answers")
    return dict(ids=passed,lost=[i for i in passed if b[i]!="pass"],
                changed=[i for i in passed if lines["parent"][i]!=lines["full"][i]],
                gained=[i for i,v in enumerate(b) if v=="pass" and a[i]!="pass"])


def collect(run):
    base = panel()
    tasks = list(indexed())
    ordinal.disjoint(tasks,base["tasks"])
    prompts = fit.encode([base["prefix"]+t[-1] for t in tasks])
    spec = dict(prefix=base["prefix"],tasks=tasks,lengths=list(map(len,prompts)))
    paths = [__file__,PARENT,FULL,r.MODEL,r.BUILD/"slie",ordinal.ROOT/"answers.json",
             ordinal.ROOT/"replay.json",ordinal.ROOT/"report.json"]
    manifest = dict(spec=spec,inputs={str(p):r.t.digest(p) for p in paths})
    dest = ROOT/"bank.json"
    if run:
        ROOT.mkdir(mode=0o700)
        with dest.open("x") as f:
            json.dump(dict(manifest=manifest,parent=generate(PARENT,spec),full=generate(FULL,spec)),f)
    saved = r.read(dest)
    check(saved["manifest"]==manifest,"probe inputs")
    parent = r.read(ordinal.ROOT/"replay.json")
    previous = r.read(ordinal.ROOT/"answers.json")
    check(previous["manifest"][str(FULL)]==r.t.digest(FULL) and
          previous["manifest"][str(ordinal.ROOT/"replay.json")]==r.t.digest(ordinal.ROOT/"replay.json")
          and parent["manifest"]["inputs"][str(PARENT)]==r.t.digest(PARENT),"ordinal lineage")
    orig = parent["manifest"]["spec"]
    check(orig["tasks"]==list(ordinal.tasks()) and orig["prefix"]==spec["prefix"],"paired wording")
    n = len(tasks)
    both = dict(prefix=spec["prefix"],tasks=tasks+orig["tasks"],lengths=spec["lengths"]+orig["lengths"])
    banks = dict(parent=saved["parent"]+parent["bank"],full=saved["full"]+previous["unguarded"])
    grades,_,lines = grade(both,banks)
    report = {}
    for label,start in (("indexed",0),("ordinal",n)):
        def subset(d):
            return {k:v[start:start+n] for k,v in d.items()}
        report[label] = losses(subset(grades),subset(lines))
    check(len(report["ordinal"]["ids"])==48 and not report["ordinal"]["changed"],"ordinal replication")
    if run:
        with (ROOT/"risk.json").open("x") as f:
            json.dump(report,f)
    check(r.read(ROOT/"risk.json")==report,"risk mismatch")
    return report,both,banks,prompts


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    print(collect(sys.argv[1]=="run")[0])
