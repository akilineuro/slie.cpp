"""Check selective fits, service continuity and paired regressions."""
import json
from pathlib import Path
from statistics import median
import sys

from stride_residual import OLD, WIDTH, setup, f, audit, r, h, check, decode, vocabulary


def bursts(rows,fit,base):
    times = {str(width):{"before":[],"during":[]} for width in WIDTH}
    prev = 0
    for i,row in enumerate(rows):
        width = WIDTH[i%len(WIDTH)]
        check(row["traces"]==base[:width],"burst answer drift")
        start,end = row["start"],row["end"]
        check(prev<=start<end,"invalid timing")
        prev = end
        period = "before" if end<=fit["start"] else "during" if fit["start"]<=start<end<=fit["end"] else None
        if period:
            times[str(width)][period].append((end-start)/1e6)
    result = {}
    for width,periods in times.items():
        result[width] = {}
        for label,values in periods.items():
            check(len(values)>=3,"insufficient burst coverage")
            result[width][label] = dict(n=len(values),median_ms=median(values),max_ms=max(values))
    return result


def assess(out):
    plan,bodies,groups = setup()
    check(plan==r.read(out/"plan.json"),"changed inputs")
    base = r.read(OLD/"base-trace.json")
    tasks = [t for bank in groups.values() for t in bank]
    for seed,body in bodies.items():
        parent = r.read(OLD/f"{seed}-1-trace.json")
        full = r.read(OLD/f"{seed}-2-trace.json")
        check(full==parent,"prior second stage changed")
        details = plan["plans"][str(seed)]
        if not body:
            check(not details["train"] and not list(out.glob(f"{seed}*")),"unexpected fit")
            print(json.dumps(dict(seed=seed,skip=True)))
            continue
        fit = r.read(out/f"{seed}-fit.json")
        pid = r.read(OLD/f"{seed}-1.json")["info"]["adapter_id"]
        f.validate(out/f"{seed}.slie",seed,body,details["counts"],fit["info"],pid,r.t.digest(r.MODEL),2)
        rows = r.read(out/f"{seed}-bursts.json")
        timings = bursts(rows,fit,base)
        check(r.read(out/f"{seed}-restored.json")==base,"retirement drift")
        candidate = r.read(out/f"{seed}-trial.json")
        banks = [base,parent,candidate]
        pieces = vocabulary(r.BUILD/"slie",r.MODEL,{v for bank in banks for row in bank for v,_,_ in row})
        scores = []
        for bank in banks:
            check(len(bank)==len(tasks),"missing traces")
            raw = iter(decode(seq,pieces) for seq in bank)
            scores.append({name:{i for i,t in enumerate(panel) if audit.grade(t,next(raw))}
                           for name,panel in groups.items()})
        delta = audit.compare(scores[1],scores[2])
        against_base = audit.compare(scores[0],scores[2])
        print(json.dumps(dict(seed=seed,seconds=(fit["end"]-fit["start"])/1e9,
                              before=fit["info"]["initial_nll"],after=fit["info"]["training_nll"],
                              total_requests=sum(len(row["traces"]) for row in rows),timings=timings,
                              changed=sum(x!=y for x,y in zip(parent,candidate,strict=True)),
                              incremental=delta,base=against_base,gate=audit.gate(against_base))))


if __name__=="__main__":
    assess(Path(sys.argv[1]))
