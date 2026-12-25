"""Replay witnessed synthetic decisions on the serving path with local score collection."""
import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import joint_divergence as diag

trial=diag.trial
fit=trial.fit


def cases(records,fresh):
    cases={}
    for row in diag.probes(records,fresh):
        entry={k:row[k] for k in ("target","other","prefix")}
        name=row["name"]
        if cases.setdefault(name,entry)!=entry:
            raise ValueError("different decision prefix")
    if not cases:
        raise ValueError("no diagnosed decisions")
    return cases


class Observed:
    def __init__(self,engine,ids):
        self.engine=engine
        self.ids=ids
        self.rows={}

    def _submit(self,*args):
        key=self.engine._submit(*args)
        self.rows[key]=[]
        return key

    def cancel(self,key):
        return self.engine.cancel(key)

    def stats(self):
        return self.engine.stats()

    def tick(self):
        events=self.engine.tick(watch=self.ids)
        for e in events:
            if len(e.logits)!=len(self.ids) or not all(map(math.isfinite,e.logits)):
                raise ValueError("invalid event scores")
            if e.token in self.ids and e.logits[self.ids.index(e.token)]<max(e.logits):
                raise ValueError("greedy event contradicts observed logits")
            row=self.rows[e.id]
            if e.generated!=len(row)+1:
                raise ValueError("missing decision")
            row.append((e.token,e.logits))
        return events


def decision(case,rows,ids):
    prefix=case["prefix"]
    if len(rows)<=len(prefix) or [t for t,_ in rows[:len(prefix)]]!=prefix:
        raise ValueError("decision prefix changed")
    winner,values=rows[len(prefix)]
    scores=dict(zip(ids,values,strict=True))
    target,other=case["target"],case["other"]
    if winner not in (target,other) or scores[winner]<max(values):
        raise ValueError("unexpected winner")
    return dict(token=winner,target=scores[target],other=scores[other],margin=scores[target]-scores[other])


def measure(engine,slot,fresh,probes,reference=None,solo=False):
    ids=sorted({c[k] for c in probes.values() for k in ("target","other")})
    result={}
    for group,tasks in fresh.items():
        selected=[t for t in tasks if t.name in probes]
        if not selected:
            continue
        for batch in ([[t] for t in selected] if solo else [tasks]):
            observer=Observed(engine,ids)
            entries=trial.crossed.measure(observer,slot,batch)
            if reference is not None and entries!=reference["fresh_"+group]:
                raise ValueError("generation changed during score collection: "+group)
            for t,rows in zip(batch,observer.rows.values(),strict=True):
                if t.name in probes:
                    result[t.name]=decision(probes[t.name],rows,ids)
    if set(result)!=set(probes):
        raise ValueError("missing decisions")
    return result


def collect(a):
    spec,_,panels,fresh=trial.design(a)
    digest=trial.old.prior.evaluate.check_protocol(spec,a.out,a.model)
    if trial.judge(a.out,spec,digest,panels,fresh)!=fit.read(a.out,"results"):
        raise ValueError("changed release decision")
    records={b:fit.read(a.out,b) for b in fit.BACKENDS}
    probes=cases(records,fresh)
    options={"metal":dict(backend="metal"),"cpu":dict(backend="cpu"),"float":dict(backend="cpu",q8=False)}
    report={}
    for arm in trial.ARMS:
        with fit.exp.Engine(a.model,concurrency=24,kv_bytes=96<<20,**options[a.backend]) as engine:
            slot=0
            if arm!="base":
                root=dict(varied=a.source/"varied",protected=a.replay,joint=a.out)[arm]
                slot=engine._stage(root/"repair.slie",digest if arm=="joint" else spec[arm],fit.exp.BASE)
            old=records[a.backend]["trials"][arm]["entries"] if a.backend in records else None
            report[arm]=dict(batch=measure(engine,slot,fresh,probes,old),
                             solo=measure(engine,slot,fresh,probes,solo=True))
            print(a.backend,arm,report[arm],file=sys.stderr,flush=True)
    return dict(model=spec["model"],joint=digest,backend=a.backend,probes=probes,
                observations=report,release=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("root","source","trial","replay","out"):
        p.add_argument(key,type=Path)
    p.add_argument("backend",choices=("metal","cpu","float"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--build",type=Path,default=Path("build"))
    print(json.dumps(collect(p.parse_args()),indent=2,allow_nan=False))
