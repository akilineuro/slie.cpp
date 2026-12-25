"""Account for queueing before native admission, producer lag and final drain."""
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.retry_arrivals import prepare,POLICIES,RATES,q
from experiments.audit_rolling import verify,p95,audit_answers


def timings(event,keys,deadlines=None):
    series = []
    previous = -1
    for i,p in enumerate(keys):
        row = event["rows"][p]
        due = (deadlines[i] if deadlines is not None else i*1_000_000_000//event["rate"])/1e6
        arrival,start,end = row["arrival"],row["admitted"],row["ready"]
        if (not max(due,previous)<=arrival<=start<end<=event["ms"]
                or type(row["depth"]) is not int or not 1<=row["depth"]<=i+1):
            raise ValueError("invalid arrival or queue")
        # At most one prompt can be between get() and native submission.
        unsubmitted = 1+sum(event["rows"][k]["admitted"]>arrival for k in keys[:i])
        if not unsubmitted-1<=row["depth"]<=unsubmitted:
            raise ValueError("inconsistent host depth")
        previous = arrival
        series.append(dict(lag=arrival-due,wait=start-arrival,service=end-start,
                           total=end-arrival,scheduled=end-due,depth=row["depth"]))
    return series


def audit(build,model,source,fit,out):
    spec,groups,items,_ = prepare(build,model,source,fit)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("changed plan")
    tasks = {q.prompt(t):t for t in sum(groups.values(),[])}
    events = list(map(json.loads,(out/"events.jsonl").read_text().splitlines()))
    seen,records,totals = {},[],None
    for e,(i,rate,policy) in zip(events,spec["orders"],strict=True):
        if ((e["repeat"],e["rate"],e["policy"])!=(i,rate,policy) or e["mode"]!="checked"
                or e["schedule"]!=("window" if policy=="group" else "rolling")):
            raise ValueError("unexpected condition")
        keys = [q.prompt(t) for t in (items[::-1] if i else items)]
        counts,attempts = verify(e,dict(spec,width=POLICIES[policy][0]),keys,tasks,seen)
        if totals is not None and counts!=totals:
            raise ValueError("different work")
        totals = counts
        records.append(attempts)
        e["times"] = timings(e,keys)
    audited = audit_answers(build/"slie",model,records)
    metrics = {}
    for rate in RATES:
        metrics[rate] = {}
        for policy in POLICIES:
            runs = [e for e in events if (e["rate"],e["policy"])==(rate,policy)]
            rows = [r for e in runs for r in e["times"]]
            percentiles = {k:p95([r[k] for r in rows]) for k in ("total","service","wait","lag","scheduled")}
            metrics[rate][policy] = dict(p95_ms=percentiles,mean_total_ms=mean(r["total"] for r in rows),
                peak_depth=max(r["depth"] for r in rows),throughput=len(rows)*1000/sum(e["ms"] for e in runs),
                last_quarter_wait_ms=mean(r["wait"] for e in runs for r in e["times"][-19:]),
                first_quarter_wait_ms=mean(r["wait"] for e in runs for r in e["times"][:19]),
                individual_p95=[p95([r["total"] for r in e["times"]]) for e in runs])
    return dict(verified=audited,per_run=totals,metrics=metrics,release=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
