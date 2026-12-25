"""Retrospective comparison of six development-matched trials, stratified by wording."""
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import audit_down_qualification as audits
from experiments.down_generated import DEVELOPMENT,q
from experiments.token_traces import audit_answers

STUDIES = {"centered":("matched_ops","centered"),"assignment":("plain","assignment"),
           "margin":("assignment","margin"),"divergence":("operators","divergence"),
           "paths":("existing","paths"),"generated":("paths","generated")}


def classify(group):
    if ([t[0] for t in group]!=list("^&|") or len({t[1:4] for t in group})!=1 or
            len({t[4] for t in group})!=3):
        raise ValueError("expected matched instructions")
    cue = {"bitwise" in t[4].lower().split() for t in group}
    if len(cue)!=1:
        raise ValueError("inconsistent instruction group")
    return "bitwise" if cue.pop() else "descriptive"


def count(total,group,before,rows):
    score = [q.semantic_hit(t,rows[q.prompt(t)]) for t in group]
    refs = [q.semantic_hit(t,before[q.prompt(t)]) for t in group]
    total["signatures"] += 1
    total["all_three"] += all(score)
    total["identical"] += len({rows[q.prompt(t)]["raw"] for t in group})==1
    for t,old,new in zip(group,refs,score,strict=True):
        p = q.prompt(t)
        total[t[0]] += new
        total["wins"] += new and not old
        total["losses"] += old and not new
        total["lower_loss"] += rows[p]["nll"] < before[p]["nll"]
        total["changed"] += rows[p]["raw"]!=before[p]["raw"]


def audit(build,model,root):
    seen = {t[1:4] for t in DEVELOPMENT}
    totals = {key:{kind:Counter() for kind in ("bitwise","descriptive")}
              for key in ("base","first","second")}
    traces = []
    comparisons = {}
    for study,names in STUDIES.items():
        trial = import_module("experiments.down_"+study)
        if trial.DEVELOPMENT!=DEVELOPMENT:
            raise ValueError("different development bank")
        path = root/("down-"+study+"-01")
        a,b = [json.loads((path/(name+".json")).read_text()) for name in names]
        verify = getattr(audits,"audit_"+("alternative_paths" if study=="paths" else study))
        report = verify(a,b)
        comparisons[study] = {n:report[n]["fresh_bits"] for n in names}
        rows = (a["before"],a["after"],b["after"])
        for group in trial.TRIPLES:
            kind = classify(group)
            signature = group[0][1:4]
            if signature in seen:
                raise ValueError("reused signature")
            seen.add(signature)
            for key,answers in zip(totals,rows,strict=True):
                traces.append({q.prompt(t):answers[q.prompt(t)] for t in group})
                count(totals[key][kind],group,a["before"],answers)
    return dict(traces=audit_answers(build/"slie",model,traces),totals=totals,comparisons=comparisons)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
