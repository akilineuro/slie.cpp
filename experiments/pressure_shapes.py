"""Match mixed CPU or Metal steps by prompt shape and decoder count under admission pressure."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import step_shapes as shapes


def pending_counts(worker,rows,slots):
    """Lower bound on queued jobs at tick entry from submitted, unfinished requests."""
    submitted=sorted((when,i) for t in worker for i,when,_,_ in t["first"])
    cursor=0
    live=set()
    counts=[]
    for t in worker:
        while cursor<len(submitted) and submitted[cursor][0]<=t["begin"]:
            _,i=submitted[cursor]
            if i in live:
                raise ValueError("duplicate admission")
            live.add(i)
            cursor+=1
        if not {i for i,_ in t["chunks"]}<=live or not {i for i,_,_ in t["events"]}<=live:
            raise ValueError("work before submission")
        counts.append(max(0,len(live)-slots))
        for i,n,_ in t["events"]:
            if rows[i]["count"]==n:
                live.remove(i)
    if live or cursor!=len(submitted):
        raise ValueError("unaccounted pressure")
    return counts


def split(run,late):
    rows={r["id"]:r for r in run["rows"] if r["status"]==200}
    result=[]
    for worker in run["ticks"]:
        counts=pending_counts(worker,rows,run["config"]["active"])
        result.extend(zip(worker,counts,strict=True))
    return [shapes.buckets(dict(rows=run["rows"],ticks=[[t for t,n in result if bool(n)==busy]]),late)
            for busy in (False,True)]


def compare(reference,runs):
    report=shapes.compare(reference,runs)
    groups=[]
    for run in runs:
        late={r["id"] for r in run["rows"] if r["status"]==200 and r["first"]*1000>run["config"]["first_ms"]}
        groups.append(split(run,late))
    for row in report["shapes"]:
        shape=row["chunks"],row["decoders"]
        by_mode={}
        for j,k in enumerate(("within_slots","above_slots")):
            batches=[g[j].get(shape,[]) for g in groups]
            by_mode[k]=shapes.stats(sum(batches,[]))
            by_mode[k]["runs"]=sum(bool(batch) for batch in batches)
        row.update(by_mode)
        row["paired_runs"]=sum(all(g[j].get(shape) for j in range(2)) for g in groups)
        if sum(m["steps"] for m in by_mode.values())!=row["overall"]["steps"]:
            raise ValueError("pressure split coverage")
    report["shapes"].sort(key=lambda r:(-r["overall"]["late_long_participations"],
                                         -r["overall"]["late_long_step_ms"]))
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path)
    p.add_argument("samples",type=Path,nargs="+")
    a=p.parse_args()
    print(json.dumps(compare(json.loads(a.reference.read_text()),
                             [json.loads(f.read_text()) for f in a.samples]),indent=2,allow_nan=False))
