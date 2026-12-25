"""Refit the seventh adapter with replay extended across early-stop regressions."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_endpoint as trial, range_endpoint_eval as ev
from experiments.range_retention import BACKENDS,read,results,r


def panels():
    return dict(starts=[(i,8,True) for i in range(224,240)],
                lengths=[(i,n,True) for n in (18,19) for i in range(8)],
                both=[(i,18+i%2,True) for i in range(240,256)])


def expand(spec,reports,known):
    losses=set()
    for report in reports.values():
        for row in report["regressions"]:
            c,k=row["case"],row["position"]
            if row["decision"]!="earlier_close" or trial.growth.answer(c)[k]!=",":
                raise ValueError("expected early stop")
            losses.add(c)
    additions={(c,k) for c,k in known if c in losses and trial.growth.answer(c)[k]==","}
    old=set(spec["guards"])
    if not additions-old or additions&set(spec["train"]):
        raise ValueError("missing or conflicting extra replay")
    return sorted(old|additions)


def design(a):
    spec=trial.design(a)
    a.dest=a.eighth
    stats=ev.check(a,spec)
    for b in BACKENDS:
        ev.verify_manifest(a,spec,b)
    reports={b:ev.score(a,spec,b) for b in BACKENDS}
    known=[(tuple(c),k) for c,k in read(a.directory/"audit.json")["preserve"]]
    guards=expand(spec,reports,known)
    latest=sum(spec["fresh"].values(),[])
    history=spec["history"]+[(latest,spec["max_fresh"])]
    required={}
    for b in BACKENDS:
        keep=set(spec["required"][b])
        for i,(cases,_) in enumerate(spec["history"]):
            keep |= results(read(a.eighth/f"{b}-history{i}.json"),cases)
        for label in ("base","parent","child"):
            keep |= results(read(a.eighth/f"{b}-{label}.json"),latest)
        required[b]=sorted(keep)
    fresh=panels()
    held=sum(fresh.values(),[])
    if (len({r.prompt(*c) for c in sum([cases for cases,_ in history],[])+held})!=464
            or max(len(trial.growth.answer(c)) for c in held)>=112):
        raise ValueError("unexpected split or generation budget")
    return dict(spec,guards=guards,history=history,required=required,fresh=fresh,max_fresh=112,
                sibling=stats["adapter_id"],prior_losses={b:v["lost"] for b,v in reports.items()})


if __name__=="__main__":
    a=trial.arguments(early=True)
    spec=design(a)
    a.dest=a.destination
    if a.probe:
        from experiments.range_endpoint_probe import run
        run(a,spec)
    elif a.action=="fit":
        trial.fit(a,spec)
    else:
        ev.run(a,spec)
