"""Cross-check refit decisions and replay scores using the independent comparison CLI."""
import argparse
import csv
import io
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import refit_trial as trial

WATCH=(481,6306,760)


def compare(events,rows,parent,child):
    iterator=iter(events)
    decisions=[]
    protected=0
    maximum=0.
    for i,ids in enumerate(rows):
        for j in range(ids[0],len(ids)-1):
            triple=[next(iterator,None) for _ in range(3)]
            for arm,event in zip(("base",parent,child),triple,strict=True):
                if (event is None or (event["adapter"],int(event["row"]),int(event["position"]),
                    int(event["target"]))!=(arm,i,j,ids[j+1]) or
                    not all(math.isfinite(float(event[k])) for k in ("nll","target_after","predicted_after",
                                                            *("score_"+str(t) for t in WATCH)))):
                    raise ValueError("invalid position or score")
            _,before,after=triple
            if i<3:
                target=ids[j+1]
                if int(after["predicted"])!=target:
                    raise ValueError("missed repair")
                rival=int(before["predicted"])
                score=lambda token:float(after["score_"+str(token)])
                if rival!=target and score(target)-score(rival)<.24999:
                    raise ValueError("insufficient observed winner margin")
                if any(abs(float(before["score_"+str(t)])-score(t))>1e-5 for t in WATCH if t!=target):
                    raise ValueError("changed competing output")
                decisions.append(dict(target=target,previous=rival,nll_before=float(before["nll"]),
                                      nll_after=float(after["nll"])))
            else:
                if before["predicted"]!=after["predicted"]:
                    raise ValueError("changed protected winner")
                for key in ("target_after","predicted_after","nll",*("score_"+str(t) for t in WATCH)):
                    maximum=max(maximum,abs(float(before[key])-float(after[key])))
                protected+=1
    if next(iterator,None) is not None or maximum>1e-5:
        raise ValueError("extra positions or replay drift")
    return dict(decisions=decisions,protected=protected,maximum=maximum)


def measure(a):
    first=a.source/"head"/"repair.slie"
    second=a.dest/"repair.slie"
    parent,child=trial.lineage(first,second)
    raw=(a.dest/"fit.ids").read_text()
    rows=[list(map(int,line.split())) for line in raw.splitlines()]
    report={}
    for mode,options in (("q8",[]),("float",["--float-body","--float-output"])):
        args=[a.build/"slie","explain-sequences",a.model,*options,
              *(value for t in WATCH for value in ("--watch",str(t))),first,second]
        text=subprocess.check_output(args,text=True,input=raw,timeout=600)
        result=compare(csv.DictReader(io.StringIO(text),delimiter="\t"),rows,parent,child)
        if result["protected"]!=322 or len(result["decisions"])!=3:
            raise ValueError("unmatched repair split")
        report[mode]=result
        print(mode,result,flush=True)
    return dict(parent=parent,child=child,precision=report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--source",type=Path,default=Path("runs/order-replay"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    a=p.parse_args()
    trial.fit.exp.save(a.dest/"scores.json",measure(a))
