"""Complete the crossed replay comparison using only verified calibration regressions."""
from pathlib import Path
from hashlib import sha256
import json
import subprocess
import sys
from time import monotonic

import plain_calibration_fit as prior
from plain_calibration_fit import ROOT, PARENT, TOOL, fit, r, check, protect, insert, validate
from plain_risk import collect, grade, select

ARMS = ("both","second")
PREVIOUS = ROOT/"selected"


def replay_arms(first,second):
    check(len(first.positions)==len(second.added)==1 and
          second.positions==tuple(sorted(first.positions+second.added)) and
          first.positions[0][0]!=second.added[0][0],"expected distinct losses")
    return dict(both=second.positions,second=second.added)


def prepare():
    calibration = collect(False)
    first,spec,prompts,banks,body = calibration
    old,_ = prior.build(calibration,"selected")
    # Initial plans refer to the name before the trainer relocation.
    recorded = r.read(PREVIOUS/"plan.json")
    old_path = str(Path(prior.__file__).with_name("plain_fit.py"))
    if old_path and old_path in recorded["inputs"]:
        old["inputs"][old_path] = old["inputs"].pop(prior.__file__)
    validate(old)
    saved = r.read(PREVIOUS/"answers.json")
    check(all(r.t.digest(k)==v for k,v in saved["manifest"].items()),"prior inputs")
    trial = dict(parent=banks["parent"],child=saved["probe"])
    grades,_,_ = grade(spec,trial)
    second = select(trial,grades,first.positions)
    return replay_arms(first,second),calibration


def build(prepared,arm):
    arms,(_,_,prompts,banks,body) = prepared
    positions = arms[arm]
    guards = protect(prompts,banks["parent"],positions)
    payload = insert(body,guards,len(positions))
    paths = [__file__,prior.__file__,TOOL,PARENT,r.MODEL,ROOT/"bank.json",ROOT/"risk.json",
             PREVIOUS/"plan.json",PREVIOUS/"answers.json","python/slie_cpp/replay_selection.py"]
    return dict(arm=arm,positions=[list(p) for p in positions],inputs={str(p):r.t.digest(p) for p in paths},
                recipe=sha256(fit.HEADER+payload).hexdigest()),payload


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    prepared = prepare()
    for arm in ARMS:
        plan,payload = build(prepared,arm)
        folder = ROOT/arm
        if sys.argv[1]=="run":
            folder.mkdir(mode=0o700)
            (folder/"plan.json").write_text(json.dumps(plan))
            start = monotonic()
            raw = subprocess.check_output([TOOL,r.MODEL,folder/"child.slie","--seed","101",*fit.FLAGS,
                                           "--parent",PARENT],input=payload,timeout=600)
            info = dict(line.split("\t") for line in raw.decode().splitlines())
            (folder/"fit.json").write_text(json.dumps(dict(seconds=monotonic()-start,info=info)))
        print(arm,validate(plan),flush=True)
