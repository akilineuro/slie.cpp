"""Compare repaired punctuation given the correct prefix with actual generation."""
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_endpoint as trial,range_endpoint_eval as evaluation
from experiments.range_continuation_eval import exposure,parse
from experiments.range_retention import BACKENDS,read


def summarize(data,rows):
    statuses=Counter()
    leads=[]
    for (c,k),(_,parent,child) in data.items():
        target=11 if trial.growth.answer(c)[k]=="," else 60
        observed=exposure(c,k,rows[c])
        fixed=child["pred"]==target
        if observed is None:
            status="unreached"
        elif observed!=child["pred"]:
            status="disagreement"
        elif not fixed:
            status="still_wrong"
        elif rows[c]["ok"]:
            status="complete"
        else:
            status="later_error"
        statuses[status]+=1
        lead=child["close"]-child["comma"]
        leads.append(lead if target==60 else -lead)
    if not data:
        raise ValueError("no repair probes")
    metrics={}
    for j,label in enumerate(("base","parent","child")):
        correct=sum(arms[j]["pred"]==(11 if trial.growth.answer(c)[k]=="," else 60)
                    for (c,k),arms in data.items())
        metrics[label]=dict(correct=correct,mean_nll=fmean(arms[j]["nll"] for arms in data.values()))
    return dict(total=len(data),metrics=metrics,generation=dict(statuses),
                minimum_target_over_alternative=min(leads))


def run(a,spec=None):
    if spec is None:
        spec=trial.design(a)
    a.dest=a.destination
    stats=evaluation.check(a,spec)
    records=(a.dest/"input.txt").read_bytes().splitlines(keepends=True)[:len(spec["train"])]
    entries=[]
    for i,((case,k),line) in enumerate(zip(spec["train"],records,strict=True)):
        first,*ids=map(int,line.split())
        target=11 if trial.growth.answer(case)[k]=="," else 60
        if len(ids)!=first+1 or ids[-1]!=target:
            raise ValueError("unexpected repair prefix")
        entries.append((i,first,case,k,target))
    if a.action in BACKENDS:
        flags=["--metal-bf16"] if a.action=="metal" else []
        raw=subprocess.check_output([a.build/"slie","probe-sequences",a.model,*flags,
                "--watch","11","--watch","60",a.growth/"growth.slie",a.dest/"endpoint.slie"],
                input=b"".join(records))
        with (a.dest/f"{a.action}-repair.tsv").open("xb") as f:
            f.write(raw)
        return
    if a.action!="audit":
        raise ValueError("use cpu, metal or audit")
    results={}
    for b in BACKENDS:
        evaluation.verify_manifest(a,spec,b)
        evaluation.score(a,spec,b)
        rows={}
        for j,(panel,_) in enumerate(spec["history"]):
            rows.update(zip(panel,read(a.dest/f"{b}-history{j}.json"),strict=True))
        with (a.dest/f"{b}-repair.tsv").open() as f:
            data=parse(f,["base",stats["parent_id"],stats["adapter_id"]],entries)
        results[b]=summarize(data,rows)
    print(json.dumps(results,indent=2))


if __name__=="__main__":
    run(trial.arguments())
