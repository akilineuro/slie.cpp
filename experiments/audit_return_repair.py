"""Recheck literal repairs using complete decimal lines and independent expected assignments."""
import json
import math
from pathlib import Path
import re
import sys

import return_repair as trial
import audit_paired_constants as paired
from return_repair import check, t, r, ARMS, VALUES, KEYS


def literal(text, expected):
    match = re.match(r"[ \t]+(0|[1-9][0-9]{0,9})[ \t]*\n", text)
    return bool(match and int(match[1]) == expected)


def evaluate(rows):
    dev = [literal(answer, value) for answer,(_,value,_) in
           zip(rows["dev"],trial.development(),strict=True)]
    reserve = []
    for pair,answers in zip(VALUES,rows["reserve"],strict=True):
        values = dict(zip(KEYS,pair))
        for (key, value, prompt),answer in zip(trial.reserve(pair),answers,strict=True):
            check(value == values[key] and f"{key} = {value}" in prompt.splitlines()[:2], "binding mismatch")
            reserve.append(literal(answer,value))
    code, counts = paired.controls(rows["controls"])
    prose,_ = paired.scores(rows["prose"],t.PAIRS[1])
    return dict(development=dev, reserve=reserve, code=code, constants=counts, prose=prose)


def audit(prior,short,out):
    read = lambda name: json.loads((out/f"{name}.json").read_text())
    spec = trial.plan(prior,short)
    check(read("plan")==json.loads(json.dumps(spec)), "plan drift")
    old = json.loads((prior/"1.json").read_text())["results"]
    scores = {}
    for arm in ARMS:
        rows = read(arm)
        if arm in old:
            check(rows["controls"] == old[arm]["controls"] and rows["prose"] == old[arm]["context"],
                  "previous controls drifted")
            answers = json.loads((short/"0.json").read_text())[arm]["answers"]
            check(rows["dev"] == [a for (_,j,_),a in zip(r.cases(r.PAIRS[0]),answers,strict=True) if j>=4],
                  "development drift")
        scores[arm] = evaluate(rows)
    report = read("fit")
    check(report["parent_id"] == spec["inputs"]["adapters"][-1] and
          int(report["examples"]) == scores["reader"]["development"].count(False) > 0 and
          int(report["steps"]) == spec["epochs"] and
          0 <= float(report["training_nll"]) < float(report["initial_nll"]) < math.inf,"fit mismatch")
    for arm, result in scores.items():
        print(arm,{k:(sum(v),len(v),paired.compare(scores["reader"][k],v)) for k,v in result.items()})
    for old_arm in ("base","reader"):
        print("losses vs",old_arm,{k:paired.compare(scores[old_arm][k],v)[1]
                                  for k,v in scores["repair"].items()})


if __name__ == "__main__":
    audit(*map(Path,sys.argv[1:]))
