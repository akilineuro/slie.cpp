"""Paired length trial using witnessed base failures and verified singleton guards."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_metal_transfer as prior,range_count_eval as scoring
from experiments.range_count_fit import t,ev,prompts,fit,check,ZERO,FRESH

HISTORY=t.CASES+FRESH+prior.CASES
STARTS=(720,731,742,753,764,775,786,797,808,819,990,995)
LENGTHS=(1,8,20,21,7,9)
NEW=tuple((i,n) for i in STARTS for n in LENGTHS)
ARMS=("base","previous","paired")


def pairs(observed):
    train,replay,excluded=[],[],[]
    for i in sorted({i for i,n in HISTORY}):
        one,eight=(i,1),(i,8)
        if all(observed[b][one]==1 and observed[b][eight] not in (None,8) for b in t.BACKENDS):
            train.append(eight)
            replay.append(one)
        else:
            excluded.append(i)
    return train,replay,excluded


def design(a):
    transfer=SimpleNamespace(root=a.root,dest=a.root/"metal-transfer",model=a.model,tenth=a.tenth)
    spec,paths=prior.setup(transfer)
    origins={}
    required={}
    for b in t.BACKENDS:
        prior.audit(transfer,spec,b)
        sources=[]
        for folder in ("learner","metal-learner"):
            opt=SimpleNamespace(model=a.model,dest=a.root/folder)
            scoring.score(opt,dict(replay=[c for c in t.CASES if c[1]==1],
                                   train=[c for c in t.CASES if c[1]!=1]),b)
            for name in ("base","learned"):
                sources.append((t.CASES+FRESH,t.read(opt.dest/b/f"{name}-counts.json")))
        for name in prior.ARMS:
            sources.append((prior.CASES,t.read(transfer.dest/b/f"{name}.json")))
        values=[{c:t.count_value(r) for c,r in zip(cases,rows,strict=True)} for cases,rows in sources]
        if values[0]!=values[2]:
            raise ValueError("inconsistent historical base counts")
        origins[b]={**values[0],**values[4]}
        required[b]=sorted({c for group in values for c,v in group.items() if v==c[1]})
    train,replay,excluded=pairs(origins)
    for c in t.CASES:
        if c[1] in (20,21):
            if any(origins[b][c] in (None,c[1]) for b in t.BACKENDS):
                raise ValueError("unwitnessed long-count target")
            train.append(c)
    if (len(train)!=37 or len(replay)!=21 or excluded!=[998] or len(set(NEW+HISTORY))!=188
            or set(STARTS)&{i for i,n in HISTORY}):
        raise ValueError("unexpected paired split")
    return dict(model=spec["model"],previous=spec["versions"]["triple"],capture="metal-bf16-v1",
                train=train,replay=replay,required=required,excluded=excluded,fresh=NEW,
                rule="Retain prior and fresh successes, complete all fitted pairs, gain complete fresh "
                     "pairs and novel lengths on both devices without losing downstream answers.")


def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--tenth",type=Path,default=Path("runs/digits/full"))
    p.add_argument("--action",choices=("fit","audit",*t.BACKENDS),required=True)
    a=p.parse_args()
    a.metal_capture=True
    a.dest=a.root/"paired"
    return a


if __name__=="__main__":
    a=args()
    s=design(a)
    if a.action=="fit":
        fit(a,s)
    stats=check(a,s)
    if a.action!="fit":
        from experiments.range_pair_eval import run
        run(a,s,stats)
