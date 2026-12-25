"""Protect intermediate digits in numbers immediately before punctuation repairs."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_early as early, range_endpoint as trial, range_endpoint_eval as ev
from experiments.range_continuation_eval import exposure,answer
from experiments.range_decisions import DIGITS
from experiments.range_retention import BACKENDS,read,results,r


def panels():
    return dict(starts=[(i,1,True) for i in range(256,272)],
                lengths=[(i,n,True) for n in (20,21) for i in range(8)],
                both=[(i,20+i%2,True) for i in range(272,288)])


def digit_guards(train,parents):
    extra=set()
    for case,k in train:
        text=answer(case)
        if not 1<k<len(text) or text[k] not in ",]" or not text[k-1].isdigit():
            raise ValueError("expected punctuation following a number")
        j=k-1
        while j>0 and text[j-1].isdigit():
            if not all(exposure(case,j,parents[b][case])==DIGITS[int(text[j])] for b in BACKENDS):
                raise ValueError("unverified parent digit")
            extra.add((case,j))
            j-=1
    if not extra:
        raise ValueError("missing digit guards")
    return sorted(extra)


def design(a):
    old=early.design(a)
    a.dest=a.ninth
    stats=ev.check(a,old)
    required={}
    parents={}
    latest=sum(old["fresh"].values(),[])
    history=old["history"]+[(latest,old["max_fresh"])]
    for b in BACKENDS:
        ev.verify_manifest(a,old,b)
        report=ev.score(a,old,b)
        keep=set(old["required"][b])
        parents[b]={}
        for i,(cases,_) in enumerate(old["history"]):
            rows=read(ev.parent_record(a,old,b,i))
            parents[b].update(zip(cases,rows,strict=True))
            keep |= results(read(a.ninth/f"{b}-history{i}.json"),cases)
        if len(keep)!=report["history"]+len(report["lost"]):
            raise ValueError("inconsistent prior success union")
        for label in ("base","parent","child"):
            keep |= results(read(a.ninth/f"{b}-{label}.json"),latest)
        required[b]=sorted(keep)
    digits=digit_guards(old["train"],parents)
    guards=sorted(old["guards"]+digits)
    fresh=panels()
    held=sum(fresh.values(),[])
    all_cases=[c for cases,_ in history for c in cases]+held
    if (len({r.prompt(*c) for c in all_cases})!=512 or len(set(guards))!=len(guards)
            or max(len(answer(c)) for c in held)>=128):
        raise ValueError("unexpected split or generation budget")
    return dict(old,guards=guards,history=history,required=required,fresh=fresh,max_fresh=128,
                ninth=stats["adapter_id"],digits=digits)


if __name__=="__main__":
    a=trial.arguments(digits=True)
    spec=design(a)
    if a.pack_prefixes:
        spec["pack_prefixes"]=True
    a.dest=a.destination
    if a.probe:
        from experiments.range_endpoint_probe import run
        run(a,spec)
    elif a.action=="fit":
        trial.fit(a,spec)
    else:
        ev.run(a,spec)
