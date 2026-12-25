"""Check saved synthetic rollout records without importing the serving engine."""
import argparse
import json
from math import isfinite
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit(r, previous=None):
    length = r["length"]
    require(r["matched"]==27 and r["hits"]==27*length,"hit accounting")
    require(len(r["base"])==len(r["adapted"])==24,"missing controls")
    require(all(1<=len(tokens)<=8 and all(type(x) is int and x>=0 for x in tokens)
                for tokens in r["base"]+r["adapted"]),"invalid control tokens")
    require(all(a[0]!=b[0] for a,b in zip(r["base"],r["adapted"])),"ambiguous control")
    if previous is not None:
        for field in ("model_sha256","adapter","backend","format","length","base","adapted"):
            require(r[field]==previous[field],f"repeat differs in {field}")
    rows,trace = r["requests"],r["trace"]
    frozen = "0"*64
    require(len(rows)==27 and len({row["key"] for row in rows})==27,"request identities")
    require(r["adapter"]!=frozen,"missing adapter")
    promotions = [i for i,tick in enumerate(trace) if tick["version"]!=frozen]
    require(len(promotions)==1,"unexpected promotion history")
    pivot = promotions[0]
    require(0<pivot<len(trace)-1 and trace[pivot]["version"]==r["adapter"],"wrong promoted version")
    require(trace[pivot]["active"]==24 and trace[pivot-1]["active"]==24,"cohort drained early")
    expected = [(i,"adapted" if i%2==0 else "base",8) for i in range(24)]
    expected.extend([(0,"adapted",1),(1,"adapted",8),(0,"base",8)])
    pending = {}
    for row,(task,head,count) in zip(rows,expected):
        require((row["task"],row["head"],row["count"])==(task,head,count),"wrong routing plan")
        want = r[head][task][:count]
        require(row["tokens"]==want,"output drift")
        pending[row["key"]] = len(want)
    require(all(row["submitted_tick"]==0 for row in rows[:24]),"late cohort member")
    require(0<rows[24]["submitted_tick"]<=pivot,"wrong canary timing")
    require(all(row["submitted_tick"]==pivot+1 for row in rows[25:]),"wrong rollback timing")
    canary = rows[24]["submitted_tick"]
    require(r["all_first_s"]==trace[canary-1]["since_start"] and r["total_s"]==trace[-1]["since_start"],
            "timing summary mismatch")
    elapsed = r["submission_s"]
    require(isfinite(elapsed) and elapsed>=0,"invalid submission timing")
    submitted = set()
    started = set()
    for i,tick in enumerate(trace):
        require(isfinite(tick["since_start"]) and 0<tick["seconds"]<=tick["since_start"]-elapsed+1e-8,
                "impossible tick timing")
        elapsed = tick["since_start"]
        require(0<=tick["active"]<=25 and tick["queued"]>=0,"invalid queue depth")
        submitted.update(row["key"] for row in rows if row["submitted_tick"]==i)
        emitted = tick["emitted"]
        require(tick["events"]==len(emitted)==len(set(emitted)),"duplicate emission")
        for key in emitted:
            require(key in submitted and pending[key]>0,"event outside request lifetime")
            pending[key] -= 1
        started.update(emitted)
        if i<canary:
            require((len(started)==24)==(i==canary-1),"incorrect all-first-token tick")
        if i==pivot:
            require(rows[24]["key"] in emitted,"canary did not finish on promotion tick")
        require(sum(pending[k]>0 for k in submitted)==tick["active"]+tick["queued"],"request accounting")
        require(length<=tick["resident"]<=tick["reserved"]<=r["capacity"],"KV accounting")
        if i==pivot:
            require(pending[rows[24]["key"]]==0 and all(pending[x["key"]]>0 for x in rows[:24]),
                    "wrong request completed at promotion")
    require(all(n==0 for n in pending.values()),"missing output")
    require(trace[-1]["reserved"]==length and r["peak_slots"]==max(t["resident"] for t in trace),
            "residual private pages or wrong peak")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--previous",type=Path)
    parser.add_argument("--lengths",type=int,nargs="+",default=[512,8192,32704])
    args = parser.parse_args()
    for length in args.lengths:
        name = f"{length}.json"
        data = json.loads((args.directory/name).read_text())
        require(data["length"]==length,"wrong prefix")
        audit(data,json.loads((args.previous/name).read_text()) if args.previous else None)
        print(length,"verified 27 streams and",len(data["trace"]),"scheduler ticks")
