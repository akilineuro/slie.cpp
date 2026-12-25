"""Verify all attempts, arrivals, adapter bytes and per-tick KV accounting."""
import json
from math import ceil
from pathlib import Path
import sys

import stride_load as trial
from stride_load import N,BURST,PERIOD,ORDER,DELAY,r,check,ARMS,REF


def p95(values):
    return sorted(values)[ceil(len(values)*0.95)-1]


def samples(data):
    start = data["origin"]
    peak = 0
    rss = data["initial"]
    check(start>0 and rss>0 and data["samples"],"empty timing data")
    for when,active,queued,resident,reserved,high in data["samples"]:
        check(when>=start and 0<=active<=16 and not queued and
              0<=resident<=reserved<=2048 and high>=rss,"scheduler or memory bounds")
        start,rss = when,high
        peak = max(peak,resident)
    return peak,rss


def timings(data,expected):
    rows = data["rows"]
    check(len(rows)==N and all(a["end"]<=b["end"] for a,b in zip(rows,rows[1:])),"delivery order")
    late,delay,total,depth = [],[],[],[]
    prior = submitted = data["origin"]
    for i,row in enumerate(sorted(rows,key=lambda x:x["index"])):
        check(row["index"]==i and row["record"]==expected[(i*37)%96],"answer or index drift")
        due = data["origin"]+(i//BURST)*PERIOD
        arrival,size = row["arrival"]
        check(max(due,prior)<=arrival<=row["submitted"]<=row["end"] and 1<=size<=N,"arrival bounds")
        check(row["submitted"]>=submitted,"submission order")
        prior,submitted = arrival,row["submitted"]
        late.append((arrival-due)/1e6)
        delay.append((row["submitted"]-arrival)/1e6)
        total.append((row["end"]-due)/1e6)
        depth.append(size)
    return dict(enqueue_p95=p95(late),queue_p95=p95(delay),latency_p95=p95(total),
                latency_max=max(total),depth=max(depth),over_second=sum(x>1000 for x in total),
                elapsed=(rows[-1]["end"]-data["origin"])/1e9)


def audit(root):
    spec,body = trial.spec()
    check(spec==r.read(root/"plan.json") and body==(root/"payload").read_bytes(),"input drift")
    compare(root,ORDER)


def compare(root,order,threads=False):
    ref = r.read(REF)
    expected = {row["i"]:row for row in ref["rows"]}
    check(set(expected)==set(range(96)) and len(ref["rows"])==96 and ref["processed"]==4729,"reference")
    retries = sum(len(item["attempts"])-1 for item in expected.values())
    cached = sum(attempt[3] for item in expected.values() for attempt in item["attempts"])
    check(retries==68 and cached==2737,"reference reuse")
    for i,fit in enumerate(order):
        out = root/str(i)
        data = r.read(out/"load.json")
        before,after = data["before"],data["after"]
        for state in (before,after):
            check(not any(state[k] for k in ("active","queued","pending_prefill","resident","reserved"))
                  and state["capacity"]==2048 and state["bytes_per_token"]==24576,"drain")
        check(after["processed"]-before["processed"]==ref["processed"]*(N//96),"work drift")
        peak,rss = samples(data)
        result = timings(data,expected)
        job = data["fit"]
        path = out/"17.slie"
        if fit:
            if threads:
                check(job["threads"]==fit,"unexpected worker setting")
            check(job and path.read_bytes()==ARMS[17].read_bytes(),"fit mismatch")
            check(job["info"]==r.read(ARMS[17].parent/"17-fit.json")["info"],"trainer report")
            check(data["origin"]+DELAY<=job["start"]<job["end"] and job["rss"]>0,"fit bounds")
            overlap = [row for row in data["rows"] if job["start"]<=row["submitted"]<=row["end"]<=job["end"]]
            check(overlap,"missing overlap")
            result.update(overlap_p95=p95([(row["end"]-data["origin"]-(row["index"]//BURST)*PERIOD)/1e6
                                          for row in overlap]),overlap=len(overlap),worker_mib=job["rss"]/2**20,fit_s=(job["end"]-job["start"])/1e9)
        else:
            check(job is None and not path.exists(),"unexpected training")
        print(json.dumps(dict(index=i,fit=fit,peak_slots=peak,rss_mib=rss/2**20,
                              growth_mib=(rss-data["initial"])/2**20,**result)),flush=True)


if __name__=="__main__":
    audit(Path(sys.argv[1]))
