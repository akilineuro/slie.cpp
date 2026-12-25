"""Compare an optional prefill cap in reversed pairs, separating traced runs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.arrival_load import on_time
from experiments.audit_arrivals import audit, by_length
from experiments.duration_sweep import windows
from experiments.first_stages import stages, describe
from experiments.traffic import check_build, backlog, misses


def outcomes(run):
    config=run["config"]
    failures={key:set() for key in ("rejected","first","completion","any")}
    for r in run["rows"]:
        i=r["id"]
        if r["status"]==429:
            failures["rejected"].add(i)
        else:
            if r["first"]*1000>config["first_ms"]:
                failures["first"].add(i)
            if r["elapsed"]*1000>config["complete_ms"]:
                failures["completion"].add(i)
            if on_time(r,config):
                continue
        failures["any"].add(i)
    return failures


def trace_work(run):
    cap=run["config"]["prefill_budget"]
    records=stages(run)
    groups={}
    for name,long in (("long",True),("short",False)):
        subset=[r for r in records if r["long"]==long]
        if subset:
            groups[name]=describe(subset,run["config"]["first_ms"])
            groups[name]["skipped_total"]=sum(r["skipped"] for r in subset)
            groups[name]["skipped_requests"]=sum(r["skipped"]>0 for r in subset)
    steps=[t for worker in run["ticks"] for t in worker]
    peak=max(t["prefill"] for t in steps)
    if cap and peak>cap:
        raise ValueError("observed private work exceeds configured cap")
    return dict(groups=groups,peak_prefill=peak,ticks=len(steps),
                above_candidate=sum(t["prefill"]>128 for t in steps))


def summarize(run,size,minimum):
    s=run["summary"]
    peak,drain=backlog(run)
    groups=windows(run,size)
    worst={k:min(w["classes"][k]["on_time"]/w["classes"][k]["offered"] for w in groups)
           for k in ("short","long")}
    duration=max(run["elapsed"],run["config"]["requests"]/run["config"]["rate"])
    return dict(budget=run["config"]["prefill_budget"],on_time=s["on_time"],
                timely_rate=s["on_time"]/duration,tokens_per_second=s["tokens_per_second"],
                peak_rss_bytes=run["peak_rss_bytes"],peak_outstanding=peak,drain_ms=drain,
                misses=misses(run),classes=by_length(run,latency=True),
                worst_window=worst,windows_pass=min(worst.values())>=minimum,
                trace=trace_work(run) if run["config"]["trace_ticks"] else None)


def pair(before,after,a,b):
    x,y=outcomes(before),outcomes(after)
    delta={k:dict(new=sorted(y[k]-x[k]),recovered=sorted(x[k]-y[k])) for k in x}
    improved=b["timely_rate"]>a["timely_rate"]
    clean=not any(v["new"] for v in delta.values())
    return dict(original=a,candidate=b,changes=delta,improved=improved,
                passed=improved and clean and b["windows_pass"])


def compare(ref,runs,size=48,minimum=.95):
    if not 0<minimum<=1 or not ref.get("build") or not runs or len(runs)%8:
        raise ValueError("need a reference, a valid minimum and complete reversed blocks")
    audit(ref,ref)
    expected=((False,0),(False,128),(True,128),(True,0))
    expected+=expected[::-1]
    signature=lambda r:tuple((v["lag"],v["elapsed"]) for v in r["rows"])
    seen={signature(ref)}
    settings=None
    result={"plain":[],"traced":[]}
    for j,run in enumerate(runs):
        check_build(run,ref)
        audit(run,ref)
        c=run["config"].copy()
        traced,cap=expected[j%8]
        if (c.pop("trace_ticks") is not traced or c.pop("trace_delivery") is not traced
                or c.pop("prefill_budget")!=cap or c["backend"]!="metal" or not c["mixed"]
                or c["decode_prefill_budget"] or c.get("gap_ms") is not None
                or (settings is not None and settings!=c)):
            raise ValueError("unmatched schedule or order")
        if type(run["peak_rss_bytes"]) is not int or run["peak_rss_bytes"]<=0:
            raise ValueError("invalid RSS")
        settings=c
        key=signature(run)
        if key in seen:
            raise ValueError("repeated timing sample")
        seen.add(key)
        if j%2:
            before,after=(run,runs[j-1]) if cap==0 else (runs[j-1],run)
            p=pair(before,after,summarize(before,size,minimum),summarize(after,size,minimum))
            result["traced" if traced else "plain"].append(p)
    return dict(config=settings,build=ref["build"],window=size,minimum=minimum,pairs=result,
                passed=all(p["passed"] for group in result.values() for p in group))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference",type=Path)
    parser.add_argument("runs",type=Path,nargs="+",help="execution order")
    parser.add_argument("--window-requests",type=int,default=48)
    parser.add_argument("--minimum",type=float,default=.95)
    args=parser.parse_args()
    print(json.dumps(compare(json.loads(args.reference.read_text()),
                             [json.loads(p.read_text()) for p in args.runs],
                             args.window_requests,args.minimum),indent=2,allow_nan=False))
