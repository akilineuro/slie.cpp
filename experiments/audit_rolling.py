"""Verify every scheduling decision and compare both burst and service timings."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.rolling_retries import setup,REFILLS,q,verdict
from experiments.formula_holdout import judge,audit_answers


def clocks(rows,keys,width,elapsed,schedule):
    if set(rows)!=set(keys) or len(rows)!=len(keys) or not 0<elapsed<math.inf:
        raise ValueError("missing request or invalid sweep")
    admissions = []
    active_ends = []
    for i,p in enumerate(keys):
        row = rows[p]
        start,end = row["admitted"],row["ready"]
        if not 0<=start<end<=elapsed or admissions and start<admissions[-1]:
            raise ValueError("invalid request clock")
        admissions.append(start)
        remaining = [t for t in active_ends if t>start]
        # Only the first submission of a new group requires the threshold.
        if len(remaining)<len(active_ends):
            minimum = {"pair":2,"window":width}.get(schedule,1)
            if width-len(remaining)<minimum:
                raise ValueError("premature refill")
        active_ends = remaining+[end]
        if len(active_ends)>width:
            raise ValueError("request width exceeded")
        if schedule=="barrier":
            first = rows[keys[i-i%width]]
            if (start,end)!=(first["admitted"],first["ready"]):
                raise ValueError("broken group")
        else:
            if row["initial"]["start"]!=start:
                raise ValueError("invalid first submission")
            for attempt in (row["initial"],row["retry"]):
                if attempt is not None:
                    if not start<=attempt["start"]<=attempt["end"]<=end:
                        raise ValueError("invalid attempt clock")
                    start = attempt["end"]


def verify(e,spec,keys,tasks,seen):
    rows = e["rows"]
    clocks(rows,keys,spec["width"],e["ms"],e["schedule"])
    counts = Counter()
    attempts = {}
    for p in keys:
        r = rows[p]
        a,b = r["initial"],r["retry"]
        contract = spec["contracts"][p]
        failed = verdict(contract,a)=="fail"
        needed = failed and (e["mode"]=="adapter" or
                             e["mode"]=="checked" and spec["rendered"][p]!=p)
        if (b is not None)!=needed or r["accepted"] is not (needed and verdict(contract,b)=="pass"):
            raise ValueError("incorrect retry decision")
        counts.update(retries=int(needed),accepted=int(r["accepted"]),
                      correct=int(judge(tasks[p],b if r["accepted"] else a)))
        for kind,attempt in (("direct",a),(e["mode"],b)):
            if attempt is None:
                continue
            text = spec["rendered"][p] if kind=="checked" else p
            if attempt["prompt"]!=spec["lengths"][text] or attempt["hit"]!=spec["hits"][text]:
                raise ValueError("prompt accounting")
            trace = (attempt["raw"],attempt["generated"])
            if seen.setdefault((p,kind),trace)!=trace:
                raise ValueError("token drift "+kind+" "+tasks[p][1])
            status = verdict(contract,attempt)
            if status!="unknown" and (status=="pass")!=judge(tasks[p],attempt):
                raise ValueError("hidden scorer disagreement")
            counts.update(processed=attempt["prompt"]-attempt["hit"]+len(attempt["generated"])-1,
                          hits=attempt["hit"])
            attempts[p,kind] = attempt
    for k in ("processed","hits"):
        if counts[k]!=e["after"][k]-e["before"][k]:
            raise ValueError("work mismatch")
    pin = len(spec["examples"])*64
    for stats in (e["before"],e["after"]):
        if (stats["capacity"]!=spec["slots"] or stats["resident"]!=pin or stats["reserved"]!=pin
                or stats["peak_active"]>spec["width"] or
                any(stats[k] for k in ("active","queued","pending_prefill"))):
            raise ValueError("resource mismatch")
    return counts,attempts


def p95(values):
    return sorted(values)[math.ceil(.95*len(values))-1]


def audit(build,model,source,fit,out,*,refills=False):
    spec,groups,items,_ = setup(build,model,source,fit,refills)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("plan drift")
    tasks = {q.prompt(t):t for t in sum(groups.values(),[])}
    events = list(map(json.loads,(out/"events.jsonl").read_text().splitlines()))
    seen,counts,records = {},{},[]
    order = [(i,*pair) for i,arms in enumerate(spec["orders"]) for pair in arms]
    for e,(i,arm,schedule) in zip(events,order,strict=True):
        if (e["repeat"],e["mode"],e["schedule"])!=(i,arm,schedule):
            raise ValueError("out of order")
        keys = [q.prompt(t) for t in (items[::-1] if i%2 else items)]
        totals,rows = verify(e,spec,keys,tasks,seen)
        if counts.setdefault(arm,totals)!=totals:
            raise ValueError("unequal work")
        records.append(rows)
    checked = audit_answers(build/"slie",model,records)
    reports = {arm:dict(counts=counts[arm]) for arm in counts}
    for arm,schedule in spec["orders"][0]:
        sweeps = [e for e in events if e["mode"]==arm and e["schedule"]==schedule]
        times = [e["ms"] for e in sweeps]
        requests = [r for e in sweeps for r in e["rows"].values()]
        burst = [r["ready"] for r in requests]
        service = [r["ready"]-r["admitted"] for r in requests]
        reports[arm][schedule] = dict(sweeps=times,mean_ms=mean(times),
            burst_p95_ms=p95(burst),burst_mean_ms=mean(burst),service_p95_ms=p95(service),
            service_mean_ms=mean(service),batches=mean(e["after"]["batches"]-e["before"]["batches"] for e in sweeps))
    for arm,row in reports.items():
        old,new = row["barrier"],row["rolling"]
        row["faster"] = sum(a>b for a,b in zip(old["sweeps"],new["sweeps"],strict=True))
        row["saved_percent"] = 100*(1-new["mean_ms"]/old["mean_ms"])
    if refills:
        r = reports["checked"]
        for k in REFILLS[1:]:
            r[k]["faster"] = sum(a>b for a,b in zip(r["barrier"]["sweeps"],r[k]["sweeps"],strict=True))
    return dict(checked=checked,results=reports,release=False)


if __name__=="__main__":
    refills = sys.argv[-1]=="--refills"
    args = list(map(Path,sys.argv[1:-1] if refills else sys.argv[1:]))
    print(json.dumps(audit(*args,refills=refills),indent=2,allow_nan=False))
