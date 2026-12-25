"""Cross-check count failures against supplied-prefix decisions."""
import csv
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_count_fit as fit
from experiments.range_retention import BACKENDS,read

WATCH=(15,16,17,23,24,151645)


def inspect(stream,version,records,cases,actual):
    reader=csv.DictReader(stream,delimiter="\t")
    if reader.fieldnames!=("row position adapter target predicted nll top_score".split()+
                           [f"score_{w}" for w in WATCH]):
        raise ValueError("invalid count probe header")
    failures=[]
    total=reached=0
    losses=[]
    margins=[]
    for i,(line,c) in enumerate(zip(records,cases,strict=True)):
        first,*ids=map(int,line.split())
        for k,target in enumerate(ids[first:]):
            total+=1
            for arm in ("base",version):
                row=next(reader,None)
                if not row or None in row or None in row.values() or (
                        row["row"],row["position"],row["adapter"],row["target"])!=(
                        str(i),str(first+k),arm,str(target)):
                    raise ValueError("probe position or version mismatch")
                scores={w:float(row[f"score_{w}"]) for w in WATCH}
                top=float(row["top_score"])
                pred=int(row["predicted"])
                loss=float(row["nll"])
                gap=top-scores[target]
                if (not all(map(math.isfinite,[loss,top,*scores.values()])) or not 0<=pred<151936
                        or top<max(scores.values()) or scores.get(pred,top)!=top
                        or not gap-1e-8<=loss<=gap+math.log(151936)+1e-8):
                    raise ValueError("invalid probe score")
                tokens=actual[arm][c]
                if tokens[:k]==ids[first:first+k]:
                    if k>=len(tokens) or tokens[k]!=pred:
                        raise ValueError("generation diverged from reached probe")
                    reached+=1
                if k==0 and target==23:
                    lead=scores[23]-scores[16]
                    if arm=="base":
                        baseline=lead
                    else:
                        margins.append(dict(case=c,base=baseline,correction=lead-baseline,lead=lead))
                if arm==version:
                    losses.append(loss)
                    if pred!=target:
                        failures.append(dict(case=c,position=k,target=target,predicted=pred,gap=gap))
    if not losses or next(reader,None) is not None:
        raise ValueError("empty or extra probe records")
    return dict(positions=total,matched_generation_positions=reached,
                mean_nll=fmean(losses),failures=failures,eight_over_one=margins)


def run(a):
    s=fit.design(a)
    stats=fit.check(a,s)
    data=fit.encode(a,s)
    folder=a.dest if a.metal_capture else a.root
    if a.action in BACKENDS:
        flags=["--metal-bf16"] if a.action=="metal" else []
        watch=[word for token in WATCH for word in ("--watch",str(token))]
        raw=subprocess.check_output(["build/slie","probe-sequences",a.model,*flags,*watch,
                                     a.dest/"count.slie"],input=data)
        with (folder/f"{a.action}-count.tsv").open("xb") as f:
            f.write(raw)
        return
    if a.action!="audit":
        raise ValueError("expected backend or audit")
    from experiments.range_count_eval import score
    reports={}
    for b in BACKENDS:
        score(a,s,b)
        actual={}
        for arm,tag in (("base","base"),("learned",stats["adapter_id"])):
            rows=read(a.dest/b/f"{arm}-counts.json")
            actual[tag]={c:row["tokens"] for c,row in zip(fit.t.CASES,rows[:len(fit.t.CASES)],strict=True)}
        with (folder/f"{b}-count.tsv").open() as f:
            reports[b]=inspect(f,stats["adapter_id"],data.splitlines(),s["train"]+s["replay"],actual)
    print(json.dumps(reports,indent=2))


if __name__=="__main__":
    run(fit.args())
