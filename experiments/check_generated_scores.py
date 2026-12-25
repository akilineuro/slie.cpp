"""Reproduce both digests, then check native Metal scoring against CPU records."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.collect_generated import recipe,trial,q
from experiments.collect_operator_choices import inputs,PACKET
from experiments.analyze_operator_choices import parse
from experiments.down_scores import split


def differences(cpu,gpu):
    if not cpu or len(cpu)!=len(gpu):
        raise ValueError("incomplete scoring comparison")
    errors = []
    for left,right in zip(cpu,gpu,strict=True):
        a,b = left.split(),right.split()
        if len(a)!=6 or a[:5]!=b[:5] or len(b)!=6:
            raise ValueError("row, version, target or prediction mismatch")
        x,y = float(a[-1]),float(b[-1])
        if not (0<=x<math.inf and 0<=y<math.inf and abs(x-y)<=.005):
            raise ValueError("invalid or divergent losses")
        errors.append(abs(x-y))
    return dict(scores=len(errors),max_error=max(errors),mean_error=math.fsum(errors)/len(errors))


def check(build,model,previous,directory,*,paired=False):
    cli = build/"slie"
    data = json.loads((directory/"choices.json").read_text())
    ids,labels,jobs,known,_ = recipe(build,model,previous)
    tasks = trial.MATCHED+[t for g in trial.TRIPLES for t in g]+[PACKET]
    prefixes,ops = inputs(ids,tasks)
    names = data["names"]
    if len(names)!=3 or names[:2]!=["base",known] or data["operators"]!=ops:
        raise ValueError("incorrect scoring versions")
    if parse(data["shared"],names,prefixes,ops,False)!=parse(data["separate"],names,prefixes,ops,True):
        raise ValueError("incorrect independent CPU scores")
    starts = [len(ids[q.prompt(t)]) for t in tasks]
    seqs = [ids[q.prompt(t)+q.canonical(t)] for t in tasks]
    split("\n".join(data["canonical"]),names,starts,seqs)
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        adapters = []
        for (key,guards),expected in zip(jobs,names[1:],strict=True):
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/key,
                [d.collect(r) for r in labels],replay_keys=[d.collect(r) for r in guards],
                requested=True,compact=True,fixed_norm=True,training_threads=4)
            if c.digest!=expected or c.parent!=q.BASE:
                raise ValueError("unexpected refit")
            adapters.append(c.path)
        choices = [(len(p),*p,*ops.values()) for p in prefixes]
        full = [(i,*s) for i,s in zip(starts,seqs,strict=True)]
        result = {}
        for key,rows,flags in (("shared",choices,["--choices"]),("canonical",full,[])):
            payload = "".join(" ".join(map(str,row))+"\n" for row in rows)
            timings = {"cpu":[],"metal":[]}
            order = ["cpu","metal"] if flags else ["metal","cpu"]
            if paired:
                order += order[::-1]
            for backend in order:
                args = [cli,"compare-down",model,*(["--metal"] if backend=="metal" else []),*flags,*adapters]
                start = time.monotonic()
                lines = subprocess.check_output(args,input=payload,text=True,timeout=300).splitlines()
                timings[backend].append(time.monotonic()-start)
                if backend=="cpu" and lines!=data[key]:
                    raise ValueError("changed CPU scoring")
                if not lines or lines[0]!=data[key][0]:
                    raise ValueError("wrong header")
                if backend=="metal":
                    metrics = differences(data[key][1:],lines[1:])
                    if key in result and lines!=first_metal:
                        raise ValueError("non-reproducible Metal scores")
                    first_metal = lines
                    result[key] = metrics
            result[key]["seconds"] = timings
            print(key,result[key],file=sys.stderr,flush=True)
        return result


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    paired = sys.argv[1:2]==["--paired"]
    print(json.dumps(check(*map(Path,sys.argv[2 if paired else 1:]),paired=paired),indent=2,allow_nan=False))
