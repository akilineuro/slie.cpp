"""Refit and separate free decoding from conditional operator predictions."""
from collections import Counter
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_down_qualification import audit_combined
from experiments.down_combined import BANKS, NESTED, OPERATORS, mixed, paired, plan, q


from experiments.down_scores import parse


def measure(cli,model,ids,rows,path=None):
    tasks = sum(BANKS.values(),[])
    starts = [len(ids[q.prompt(t)]) for t in tasks]
    sequences = [ids[q.prompt(t)+q.canonical(t)] for t in tasks]
    payload = "".join(" ".join(map(str,(start,*tokens)))+"\n"
                      for start,tokens in zip(starts,sequences,strict=True))
    extra = ["--final-down",path] if path else []
    text = subprocess.check_output([cli,"score",model,"--batch-ids","--details",*extra],
                                   text=True,input=payload,timeout=300)
    details = parse(text,starts,sequences)
    drift = 0
    observations = {}
    for t,start,seq,info in zip(tasks,starts,sequences,details,strict=True):
        p = q.prompt(t)
        answer = rows[p]
        targets = seq[start:]
        op = len(ids[p+" "+t[2]])-start
        if answer["tokens"]!=len(info) or not 0<op<len(targets):
            raise ValueError("invalid position count")
        drift = max(drift,abs(math.fsum(loss for _,loss in info)/len(info)-answer["nll"]))
        # Reversed operands and alternative valid expressions are successes.
        # Classify only misses by the first difference from the canonical output.
        actual = answer["generated"]
        position = next((i for i,x in enumerate(targets) if i>=len(actual) or actual[i]!=x),len(targets))
        kind = ("correct" if q.semantic_hit(t,answer) else "operand" if position<op
                else "operator" if position==op else "suffix")
        observations[t] = (kind,info[op][0]==targets[op],info[op][1])
    if drift>1e-8:
        raise ValueError("scoring mismatch")
    groups = dict(expression=mixed.REPAIRS,operator=OPERATORS,primary=BANKS["primary"],
                  confirmation=BANKS["confirmation"],retention=BANKS["retention"])
    summary = {}
    for name,group in groups.items():
        values = [observations[t] for t in group]
        summary[name] = dict(free=dict(Counter(v[0] for v in values)),
                             forced_operator_hits=sum(v[1] for v in values),
                             mean_operator_nll=math.fsum(v[2] for v in values)/len(group))
    return dict(groups=summary,targets=sum(map(len,details)),max_mean_error=drift)


def check(build,model,run):
    data = {name:json.loads((run/(name+".json")).read_text()) for name in ("expressions","combined")}
    audit_combined(*data.values())
    cli = build/"slie"
    ids = q.encode(cli,model,sum(BANKS.values(),[]))
    results = {"base":measure(cli,model,ids,data["expressions"]["before"])}
    deadline = time.time()+900

    def record(t,first,end,replay):
        return q.Repair(q.SCOPE,deadline,first,ids[q.prompt(t)+q.canonical(t)][:end],
                        True,True,True,True,replay_only=replay)

    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        for name,records,guards in plan(ids,record):
            sample = data[name]
            guards = guards+[paired.observed_guard(NESTED,ids,sample["before"],sample["repeat"],deadline)]
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/(name+".slie"),
                [d.collect(r) for r in records],replay_keys=[d.collect(r) for r in guards],requested=True,compact=True)
            if c.digest!=sample["evidence"]["digest"] or c.parent!=q.BASE:
                raise ValueError("candidate mismatch")
            results[name] = measure(cli,model,ids,sample["after"],c.path)
    print(json.dumps(results,indent=2,allow_nan=False))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
