"""Score identical digit and punctuation inputs under both capture orders."""
import io
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_digits as trial
from experiments.range_continuation_eval import parse
from experiments.range_decisions import DIGITS

WATCH=(11,60,*DIGITS)
NAMES=("base","parent","ninth","replay","ordered")


def summarize(data,entries):
    report={}
    for label,targets in (("digits",DIGITS),("repairs",(11,60))):
        subset=[(want,data[c,k]) for _,_,c,k,want in entries if want in targets]
        if not subset:
            raise ValueError("empty probe class")
        diffs=[max(abs(a[-1][key]-a[-2][key]) for key in ("close","comma")) for _,a in subset]
        report[label]=dict(total=len(subset),max_score_difference=max(diffs),
                           differing_winners=sum(a[-1]["pred"]!=a[-2]["pred"] for _,a in subset),
                           by_arm={name:dict(correct=sum(a[j]["pred"]==want for want,a in subset),
                                             mean_nll=fmean(a[j]["nll"] for _,a in subset))
                                   for j,name in enumerate(NAMES)})
    return report


def run(a):
    root=a.destination
    spec=trial.design(a)
    versions=["base",spec["parent"],spec["ninth"]]
    paths=[a.growth/"growth.slie",a.ninth/"endpoint.slie"]
    for name in ("full","ordered"):
        a.dest=root/name
        protocol=dict(spec,pack_prefixes=True) if name=="ordered" else spec
        versions.append(trial.ev.check(a,protocol)["adapter_id"])
        paths.append(a.dest/"endpoint.slie")
    if len(set(versions))!=len(versions):
        raise ValueError("expected distinct adapter identities")
    inputs=spec["train"]+spec["digits"]
    payload=trial.trial.growth.encode(a,dict(train=spec["train"],guards=spec["digits"]))
    entries=[]
    for i,((c,k),line) in enumerate(zip(inputs,payload.splitlines(),strict=True)):
        start,*ids=map(int,line.split())
        entries.append((i,start,c,k,ids[-1]))
    if a.action in trial.BACKENDS:
        flags=["--metal-bf16"] if a.action=="metal" else []
        watch=[arg for t in WATCH for arg in ("--watch",str(t))]
        raw=subprocess.check_output([a.build/"slie","probe-sequences",a.model,*flags,*watch,*paths],input=payload)
        parse(io.StringIO(raw.decode()),versions,entries,WATCH)
        with (root/f"{a.action}-matched.tsv").open("xb") as f:
            f.write(raw)
    elif a.action=="audit":
        reports={}
        for b in trial.BACKENDS:
            with (root/f"{b}-matched.tsv").open() as f:
                reports[b]=summarize(parse(f,versions,entries,WATCH),entries)
        print(json.dumps(reports,indent=2))
    else:
        raise ValueError("expected cpu, metal or audit")


if __name__=="__main__":
    run(trial.trial.arguments(digits=True))
