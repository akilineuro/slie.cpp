"""Reconstruct verified runs independently from recorded repeat outputs."""
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import down_generated as trial
from experiments.down_generated import q
from experiments.collect_paths import reconstruct, independent_paths, evaluate, audit_answers
from experiments.audit_down_qualification import audit_alternative_paths


def independent_rows(ids,repeat,deadline,labels,guards):
    used = {tuple(r.ids[:i]) for r in labels+guards for i in range(r.first,len(r.ids))}
    rows = []
    for task in trial.DEVELOPMENT:
        p = q.prompt(task)
        answer = repeat[p]
        if trial.check(task,bytes.fromhex(answer["raw"])).status!="equivalent":
            continue
        if q.bit_truth(task,answer) is not True:
            raise ValueError("replay disagreement")
        seq = (*ids[p],*answer["generated"])
        indices = (i for i in range(len(ids[p]),len(seq)) if seq[:i] not in used)
        for _,group in groupby(enumerate(indices),lambda x:x[1]-x[0]):
            positions = [i for _,i in group]
            rows.append(q.Repair(q.SCOPE,deadline,positions[0],seq[:positions[-1]+1],
                                 True,True,True,True,replay_only=True))
    if sum(len(r.ids)-r.first for r in rows)!=46:
        raise ValueError("unexpected independent coverage")
    return rows


def recipe(build,model,previous):
    a,b = [json.loads((previous/(name+".json")).read_text()) for name in ("existing","paths")]
    audit_alternative_paths(a,b)
    cli = build/"slie"
    ids = q.encode(cli,model,sum(trial.BANKS.values(),[]))
    deadline = time.time()+1800
    audit_answers(cli,model,[a["repeat"],{p:a["before"][p] for p in a["repeat"]}])
    _,labels,guards = reconstruct(ids,a["before"],a["repeat"],deadline)[1]
    manual = independent_paths(cli,model,ids,deadline)
    extra = independent_rows(ids,a["repeat"],deadline,labels,guards)
    pivot = len(guards)-len(trial.OBSERVED)
    jobs = [(name,guards[:pivot]+rows+guards[pivot:]) for name,rows in
            (("paths",manual),("generated",extra))]
    return ids,labels,jobs,b["evidence"]["digest"],extra


def collect(build,model,previous,metal=False):
    return evaluate(build,model,metal,trial,*recipe(build,model,previous))


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    metal = sys.argv[1:2]==["--metal"]
    print(json.dumps(collect(*map(Path,sys.argv[2 if metal else 1:]),metal=metal),
                     indent=2,allow_nan=False))
