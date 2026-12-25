"""Attribute first-event latency using local prompt progress and SSE traces."""
import argparse
from bisect import bisect_right
from collections import Counter
import json
import math
from statistics import median
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.arrival_clock import scheduled
from experiments.audit_arrivals import audit
from experiments.duration_sweep import windows
from experiments.http_load import quantiles
from experiments.traffic import check_build

STAGES=("submission","wait_for_work","prompt_ticks","between_ticks","after_token")
EPS=1e-6


def submission_profiler(ticks):
    """Index disjoint native intervals once per worker, even for long queues."""
    ends=[]
    cumulative=[0.]
    for t in ticks:
        start,end=t["begin"],t["native_return"]
        previous=ends[-1] if ends else 0.
        if not previous<=start<=end or not math.isfinite(end):
            raise ValueError("invalid native interval")
        ends.append(end)
        cumulative.append(cumulative[-1]+(end-start))

    def busy_at(when):
        index=bisect_right(ends,when)
        partial=max(0.,when-ticks[index]["begin"]) if index<len(ticks) else 0.
        return cumulative[index]+partial

    def split(due,lag,submitted):
        launch=due+lag
        if not 0<=lag or not launch<=submitted+EPS:
            raise ValueError("invalid launch clock")
        # Before native submission the request has no queue entry. Report
        # overlap with its assigned worker without assuming a causal delay.
        interval=max(0.,submitted-launch)
        overlap=min(interval,max(0.,busy_at(submitted)-busy_at(launch)))
        return dict(launch_lag=lag,worker_overlap=overlap,other_submission=interval-overlap)
    return split


def stages(data):
    """Call after the general event, tick and write audits."""
    config=data["config"]
    cpu=config.get("backend")=="cpu"
    if not config.get("trace_delivery"):
        raise ValueError("delivery trace required")
    rows={r["id"]:r for r in data["rows"] if r["status"]==200}
    owners={}
    records={}
    offset=0
    for worker,ticks in enumerate(data["ticks"]):
        split=submission_profiler(ticks)
        native=[]
        chunks={}
        for j,tick in enumerate(ticks):
            ids=set()
            total=0
            for i,n in tick["chunks"]:
                if (type(i) is not int or type(n) is not int or n<=0 or i not in rows or
                        i in ids or i in records or owners.setdefault(i,worker)!=worker):
                    raise ValueError("invalid prompt chunk")
                ids.add(i)
                total+=n
                chunks.setdefault(i,[]).append((j,n))
            if total!=tick["prefill"]:
                raise ValueError("unmatched tick work")
            emitted=[i for i,n,_ in tick["events"] if n==1]
            if [entry[0] for entry in tick["first"]]!=emitted:
                raise ValueError("first token mismatch")
            for i,submitted,queue,active in tick["first"]:
                if (i not in ids or type(i) is not int or type(submitted) not in (int,float)
                        or any(type(n) is not int or n<0 for n in (queue,active))):
                    raise ValueError("invalid first token timing")
                r=rows[i]
                steps=chunks.pop(i)
                first=ticks[steps[0][0]]["begin"]
                last=tick["native_return"]
                due=scheduled(i,config)
                received=due+r["first"]
                if (not due+r["lag"]-EPS<=submitted<=first<=last<=received+EPS
                        or (queue+active)/1e9>last-due+EPS
                        or sum(n for _,n in steps)!=r["prompt_tokens"]-r["cached"]):
                    raise ValueError("inconsistent first token path")
                busy=sum(ticks[k]["native_return"]-ticks[k]["begin"] for k,_ in steps)
                timing=dict(submission=submitted-due,wait_for_work=first-submitted,
                            prompt_ticks=busy,between_ticks=last-first-busy,after_token=received-last)
                if any(not math.isfinite(x) or x < -EPS for x in timing.values()):
                    raise ValueError("invalid stage interval")
                direct=bool(r["writes"] and r["writes"][0][0]==1)
                if direct and (not r["visible"] or r["visible"][0]!=r["first"]):
                    raise ValueError("inconsistent first visible event")
                work=[ticks[k] for k,_ in steps]
                gpu=None if cpu or any(t["missing"] for t in work) else sum(t["gpu_ns"] for t in work)/1e9
                native.append((queue/1e9,active/1e9))
                delivery={}
                if direct:
                    write=r["writes"][0][1]
                    delivery=dict(native_to_worker=tick["end"]-last,
                                  worker_to_write=write-tick["end"],write_to_client=received-write)
                records[i]=dict(delivery=delivery,id=i,gpu_seconds=gpu,
                                **split(due,r["lag"],submitted),
                                shared_positions=sum(t["prefill"]+t["decode"] for t in work),
                                invalid_splits=None if cpu else sum(t["invalid"] for t in work),long=r["prompt_tokens"]>=256,first=r["first"],
                                missed=r["first"]*1000>config["first_ms"],steps=len(steps),
                                skipped=j-steps[0][0]+1-len(steps),direct=direct,
                                native_queue=queue/1e9,native_active=active/1e9,**timing)
        count=data["per_worker"][worker]
        expected=data["timing_seconds"][offset:offset+count]
        if Counter(native)!=Counter((q,a) for q,a,_ in expected):
            raise ValueError("unmatched native request timings")
        offset+=count
        if chunks:
            raise ValueError("unfinished prompt trace")
    if offset!=len(data["timing_seconds"]) or records.keys()!=rows.keys():
        raise ValueError("missing prompt")
    return list(records.values())


def describe(records,limit):
    keys=(*STAGES,"first","native_queue","native_active","launch_lag","worker_overlap","other_submission")
    delivery={k:quantiles([r["delivery"][k] for r in records if r["direct"]])
              for k in ("native_to_worker","worker_to_write","write_to_client")} if any(r["direct"] for r in records) else {}
    gpu=[r["gpu_seconds"] for r in records if r["gpu_seconds"] is not None]
    return dict(median_batch_positions=median(r["shared_positions"] for r in records),
                gpu_sum_ms=quantiles(gpu) if len(gpu)==len(records) else None,
                complete_splits=sum(r["invalid_splits"]==0 for r in records),
                delivery_ms=delivery,count=len(records),direct=sum(r["direct"] for r in records),
                max_skipped=max(r["skipped"] for r in records),
                steps=dict(Counter(r["steps"] for r in records)),
                ms={k:quantiles([r[k] for r in records]) for k in keys},
                late_with_worker_overlap=sum(r["missed"] and r["worker_overlap"]>0 for r in records),
                over_before_delivery=sum((r["first"]-r["after_token"])*1000>limit for r in records),
                over_from_prompt_ticks_alone=sum(r["prompt_ticks"]*1000>limit for r in records))


def report(ref,runs,size,request_id=None):
    audit(ref,ref)
    if not ref.get("build"):
        raise ValueError("missing build identity")
    config=None
    results=[]
    seen=set()
    for run in runs:
        check_build(run,ref)
        audit(run,ref)
        c=run["config"].copy()
        traced=c.pop("trace_delivery",False)
        if c.pop("trace_ticks",False)!=traced or (config is not None and c!=config):
            raise ValueError("unmatched workload")
        config=c
        signature=tuple(r["elapsed"] for r in run["rows"])
        if signature in seen or signature==tuple(r["elapsed"] for r in ref["rows"]):
            raise ValueError("duplicated run")
        seen.add(signature)
        groups=windows(run,size)
        result=dict(traced=traced,summary=run["summary"],windows=groups)
        if traced:
            records=stages(run)
            if request_id is not None:
                match=next((r for r in records if r["id"]==request_id),None)
                if match is None:
                    raise ValueError("requested ID has no completed trace")
                result["selected_request"]=match
            result["groups"]={}
            for long in (True,False):
                for missed in (True,False):
                    subset=[r for r in records if r["long"]==long and r["missed"]==missed]
                    label=("long" if long else "short")+("_late" if missed else "_timely")
                    if subset:
                        result["groups"][label]=describe(subset,c["first_ms"])
            result["late"]=[r for r in records if r["missed"]]
        results.append(result)
    if not results or sum(r["traced"] for r in results)*2!=len(results):
        raise ValueError("need equal numbers of traced and untraced runs")
    by_mode={mode:[r["summary"] for r in results if r["traced"]==mode] for mode in (False,True)}
    def delta(metric):
        return [metric(t)-metric(p) for t,p in zip(by_mode[True],by_mode[False],strict=True)]
    changes=dict(first_p95_ms=delta(lambda s:s["first_ms"]["p95"]),
                 completion_p95_ms=delta(lambda s:s["completion_ms"]["p95"]),
                 on_time=delta(lambda s:s["on_time"]))
    return dict(config=config,build=ref["build"],runs=results,traced_minus_plain=changes)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("runs",nargs="+",type=Path)
    parser.add_argument("--window-requests",type=int,required=True)
    parser.add_argument("--request-id",type=int,help="include a completed request even when it met its deadline")
    a=parser.parse_args()
    print(json.dumps(report(json.loads(a.reference.read_text()),
                           [json.loads(p.read_text()) for p in a.runs],a.window_requests,a.request_id),
                     indent=2,allow_nan=False))
