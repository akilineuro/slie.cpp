"""Measure deadline tradeoffs and bound prompt overtaking on a single Metal worker."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_arrivals import audit,by_length
from experiments.duration_sweep import windows
from experiments.first_stages import describe,stages
from experiments.traffic import check_build,backlog,misses
from experiments.prefill_pairs import outcomes


def queue_audit(ticks,limit):
    # With no prefill caps every admitted job receives a chunk immediately.
    # Simultaneous admissions may appear in completion order. Count only
    # overtakes visible across ticks, a lower bound on native charges.
    arrivals=sorted((when,i) for t in ticks for i,when,_,_ in t["first"])
    if len({when for when,i in arrivals})!=len(arrivals):
        raise ValueError("ambiguous submission time")
    cursor=0
    waiting=[]
    admitted=set()
    skipped=Counter()
    moves=[]
    for t in ticks:
        while cursor<len(arrivals) and arrivals[cursor][0]<=t["begin"]:
            waiting.append(arrivals[cursor][1])
            cursor+=1
        new=[i for i,_ in t["chunks"] if i not in admitted]
        if len(set(new))!=len(new) or not set(new)<=set(waiting):
            raise ValueError("duplicate or premature admission")
        cohort=set(new)
        earlier=[]
        for i in waiting:
            if i not in cohort:
                earlier.append(i)
            elif earlier:
                skipped.update(earlier)
                moves.append(dict(id=i,ahead_of=earlier.copy()))
        waiting=earlier
        admitted.update(cohort)
    maximum=max(skipped.values(),default=0)
    if maximum>limit or waiting or cursor!=len(arrivals) or len(admitted)!=len(arrivals):
        raise ValueError("admission accounting or bypass limit")
    return dict(moves=moves,max_bypasses=maximum,passed_over=len(skipped))


def summarize(run,size,minimum):
    config=run["config"]
    if (config["backend"]!="metal" or config["replicas"]!=1 or not config["mixed"]
            or config["prefill_budget"] or config["decode_prefill_budget"]
            or not config["trace_delivery"] or not config["trace_ticks"]
            or config["max_bypasses"]<1):
        raise ValueError("need matched, uncapped single-worker mixed traces")
    pending=queue_audit(run["ticks"][0],config["max_bypasses"])
    observations=stages(run)
    groups=windows(run,size)
    classes={}
    worst={}
    for key,long in (("short",False),("long",True)):
        records=[r for r in observations if r["long"]==long]
        if not records or any(r["skipped"] for r in records):
            raise ValueError("missing or skipped prompt steps")
        classes[key]=describe(records,config["first_ms"])
        worst[key]=min(w["classes"][key]["on_time"]/w["classes"][key]["offered"] for w in groups)
    duration=max(run["elapsed"],len(run["rows"])/config["rate"])
    peak,drain=backlog(run)
    return dict(lead=config.get("prompt_lead_us",0),admission=pending,stages=classes,worst=worst,
                passed=min(worst.values())>=minimum,peak_outstanding=peak,drain_ms=drain,
                by_class=by_length(run,latency=True),misses=misses(run),rss=run["peak_rss_bytes"],
                timely_per_second=run["summary"]["on_time"]/duration,on_time=run["summary"]["on_time"])


def compare(reference,runs,size,minimum):
    if not runs or len(runs)%4 or not 0<minimum<=1 or not reference.get("build"):
        raise ValueError("expected complete reversed comparisons")
    audit(reference,reference)
    lead=runs[1]["config"].get("prompt_lead_us",0)
    if type(lead) is not int or not 0<lead<2**32:
        raise ValueError("positive lead required")
    signature=lambda r:tuple(v["elapsed"] for v in r["rows"])
    seen={signature(reference)}
    settings=None
    pairs=[]
    samples=[]
    for i,r in enumerate(runs):
        check_build(r,reference)
        audit(r,reference)
        config=r["config"].copy()
        if (config.pop("prompt_lead_us",0)!=(0,lead,lead,0)[i%4]
                or settings is not None and config!=settings or signature(r) in seen):
            raise ValueError("invalid pair order, repeated timings or changed workload")
        seen.add(signature(r))
        settings=config
        samples.append(summarize(r,size,minimum))
        if i%2:
            a,b=(i-1,i) if i%4==1 else (i,i-1)
            base,candidate=outcomes(runs[a]),outcomes(runs[b])
            changes={k:dict(new=sorted(candidate[k]-base[k]),recovered=sorted(base[k]-candidate[k]))
                     for k in base}
            improved=samples[b]["timely_per_second"]>samples[a]["timely_per_second"]
            pairs.append(dict(changes=changes,passed=improved and samples[b]["passed"]
                              and not any(v["new"] for v in changes.values())))
    return dict(config=settings,build=reference["build"],samples=samples,pairs=pairs,
                passed=all(p["passed"] for p in pairs),window=size,minimum=minimum)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("samples",type=Path,nargs="+")
    p.add_argument("--window-requests",type=int,default=48)
    p.add_argument("--minimum",type=float,default=.95)
    a=p.parse_args()
    print(json.dumps(compare(json.loads(a.reference.read_text()),
                             [json.loads(f.read_text()) for f in a.samples],a.window_requests,a.minimum),
                     indent=2,allow_nan=False))
