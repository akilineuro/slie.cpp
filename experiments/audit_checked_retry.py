"""Replay routing and reconcile measured work with native counters and hidden answers."""
from collections import Counter
from pathlib import Path
from statistics import mean
import json
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.checked_retry import plan,MODES,ORDERS,verdict,q,hold
from experiments.token_traces import audit_answers


def verify_sweep(event,spec,keys,mode,i):
    if (event["mode"]!=mode or event["i"]!=i or not 0<event["ms"]<math.inf or
            len(event["batches"])*4!=len(keys)):
        raise ValueError("invalid sweep")
    totals = Counter()
    selected,all_rows = {},[]
    for j,b in enumerate(event["batches"]):
        direct,retry = b["initial"],b["retry"]
        if list(direct)!=keys[j*4:j*4+4] or not 0<b["ms"]<=event["ms"]:
            raise ValueError("order or clock drift")
        expected,accepted = [],[]
        for p,row in direct.items():
            status = verdict(spec["contracts"][p],row)
            totals[status] += 1
            if status=="fail" and (mode=="adapter" or
                    mode=="checked" and spec["rendered"][p]!=p):
                expected.append(p)
        if list(retry)!=expected:
            raise ValueError("incorrect retry routing")
        for p,row in retry.items():
            if verdict(spec["contracts"][p],row)=="pass":
                accepted.append(p)
        if accepted!=b["selected"]:
            raise ValueError("incorrect selection")
        selected.update({p:retry[p] if p in accepted else row for p,row in direct.items()})
        totals.update(retries=len(retry),switches=len(accepted))
        for rows,cached in ((direct,mode=="cached"),(retry,mode=="checked")):
            if rows:
                all_rows.append(rows)
            for p,row in rows.items():
                text = spec["rendered"][p] if cached else p
                if (row["prompt"]!=spec["lengths"][text] or row["hit"]!=spec["hits"][text]
                        or not 0<row["first"]<=row["end"]<=b["ms"]):
                    raise ValueError("invalid work or timing")
                totals.update(processed=row["prompt"]-row["hit"]+len(row["generated"])-1,hits=row["hit"])
    for k in ("processed","hits"):
        if totals[k]!=event["after"][k]-event["before"][k]:
            raise ValueError("native work mismatch")
    pin = 64*len(spec["examples"])
    for s in (event["before"],event["after"]):
        if (s["capacity"]!=1536 or s["resident"]!=pin or s["reserved"]!=pin or
                any(s[k] for k in ("active","pending_prefill","queued"))):
            raise ValueError("pool drift")
    if sum(b["ms"] for b in event["batches"])>event["ms"]:
        raise ValueError("invalid total time")
    return selected,totals,all_rows


def audit(build,model,source,fit,out):
    spec,groups,items,_ = plan(build,model,source,fit)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(spec)):
        raise ValueError("trial drift")
    events = [json.loads(line) for line in (out/"traces.jsonl").read_text().splitlines()]
    seen,answers,counts = {},{},{}
    tasks = {q.prompt(t):t for t in sum(groups.values(),[])}
    records = []
    for event,(i,mode) in zip(events,[(i,m) for i,o in enumerate(ORDERS) for m in o],strict=True):
        keys = [q.prompt(t) for t in (items if i%2==0 else items[::-1])]
        selected,totals,rows = verify_sweep(event,spec,keys,mode,i)
        records.extend(rows)
        if totals!=counts.setdefault(mode,totals):
            raise ValueError("inconsistent totals")
        answers[mode] = selected
        for b in event["batches"]:
            for name,arm in (("initial","cached" if mode=="cached" else "direct"),
                             ("retry","cached" if mode=="checked" else "adapter")):
                for p,row in b[name].items():
                    token_trace = (row["raw"],row["generated"])
                    if seen.setdefault((arm,p),token_trace)!=token_trace:
                        raise ValueError("different tokens on replay")
                    status = verdict(spec["contracts"][p],row)
                    if status!="unknown" and (status=="pass")!=hold.judge(tasks[p],row):
                        raise ValueError("test oracle disagrees with hidden scorer")
    checked = audit_answers(build/"slie",model,records)
    report = {}
    for mode in MODES:
        sweeps = [e for e in events if e["mode"]==mode]
        times = sorted(b["ms"] for e in sweeps for b in e["batches"])
        scores = {s:hold.compare(g,answers["direct"],answers[mode]) for s,g in groups.items()}
        report[mode] = dict(counts=counts[mode],mean_ms=mean(e["ms"] for e in sweeps),
                            batch_p95_ms=times[math.ceil(.95*len(times))-1],
                            scores=scores,correct=sum(r["fit"] for r in scores.values()),
                            lost=sum(len(r["losses"]) for r in scores.values()))
    return dict(checked=checked,results=report,release=False)


if __name__=="__main__":
    print(json.dumps(audit(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
