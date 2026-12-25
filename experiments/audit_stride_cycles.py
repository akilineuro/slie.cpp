"""Replay each queue transition and verify every delivered answer and training result."""
from collections import deque
import json
from pathlib import Path
import sys

from audit_stride_load import p95
import stride_cycles as trial
from stride_cycles import check,r,ARMS,REF,SECOND


def admission(events,schedule,start,cap):
    fifo = deque()
    admitted,taken,rejected = {},{},set()
    offered = peak = 0
    last = start
    for stamp,op,i in events:
        check(type(i) is int and 0<=i<len(schedule) and stamp>=last,"bad event clock or id")
        last = stamp
        if op=="take":
            check(fifo and i==fifo.popleft(),"FIFO violation")
            taken[i] = stamp
            continue
        check(i==offered and stamp>=start+schedule[i][0],"offer order")
        offered += 1
        if len(fifo)==cap:
            check(op=="reject","queue overflow")
            rejected.add(i)
        else:
            check(op=="admit","spurious rejection")
            admitted[i] = stamp
            fifo.append(i)
            peak = max(peak,len(fifo))
    check(offered==len(schedule) and not fifo and taken.keys()==admitted.keys(),"incomplete admission log")
    return admitted,taken,rejected,peak


def snapshots(path,start,width=16):
    last = start
    high = 0
    rows = []
    for line in path.read_text().splitlines():
        t,active,queued,reserved,resident,rss,peak = map(int,line.split())
        check(t>=last and 0<=active<=width and queued==0 and 0<=resident<=reserved<=2048,
              "invalid scheduler sample")
        check(peak>=high and rss>0,"invalid memory sample")
        last,high = t,peak
        rows.append((t,resident,rss))
    check(rows,"missing scheduler samples")
    return rows,high


def recovery(schedule,done,start,cycle):
    # All work from earlier phases, including waiting and active requests,
    # has been delivered when the last pre-recovery completion returns.
    boundary = start+(cycle*32+22)*SECOND
    previous = [done[i] for i,(_,c,rate) in enumerate(schedule)
                if i in done and c==cycle and rate in (20,40)]
    check(previous,"no pre-recovery observations")
    return round(max(0,max(previous)-boundary)/1e6,2)


def audit(out,training,*,width=16):
    data = r.read(out/"result.json")
    base = {row["i"]:row for row in r.read(REF)["rows"]}
    start = data["start"]
    schedule = list(trial.arrivals())
    admitted,taken,rejected,peak = admission(data["events"],schedule,start,trial.CAP)
    samples,high = snapshots(out/"samples",start,width)
    previous = start
    elapsed,queued,done,starts = {},{},{},{}
    positions = retries = hits = 0
    with (out/"rows").open() as stream:
        for line in stream:
            i,submitted,end,record = json.loads(line)
            check(i in taken and i not in done and taken[i]<=submitted<=end and previous<=end,"delivery order")
            check(record==base[(i*37)%96],"token, cache or verdict drift")
            previous = end
            starts[i],done[i] = submitted,end
            elapsed[i] = (end-start-schedule[i][0])/1e6
            queued[i] = (submitted-admitted[i])/1e6
            retries += len(record["attempts"])-1
            for _,tokens,prompt,cached in record["attempts"]:
                positions += prompt-cached+len(tokens)-1
                hits += cached
    check(done.keys()==taken.keys(),"missing completion")
    sequence = [starts[i] for i in taken]
    check(sequence==sorted(sequence),"out of order admission")
    before,after = data["before"],data["after"]
    for state in (before,after):
        check(not any(state[k] for k in ("resident","reserved","active","queued","pending_prefill"))
              and state["capacity"]==2048 and state["bytes_per_token"]==24576,"capacity or drain")
    check(after["processed"]-before["processed"]==positions,"processed position mismatch")
    jobs = data["jobs"]
    check(len(jobs)==(trial.CYCLES if training else 0),"fit count")
    overlaps = []
    for index,job in enumerate(jobs):
        check(job["threads"]==2 and start+(2+index*32)*SECOND<=job["start"]<job["end"] and
              (not index or jobs[index-1]["end"]<=job["start"]),"job schedule")
        check(job["info"]==r.read(ARMS[17].parent/"17-fit.json")["info"] and
              (out/str(index)/"17.slie").read_bytes()==ARMS[17].read_bytes(),"fit drift")
        overlaps.append(sum(job["start"]<=starts[i]<=done[i]<=job["end"] for i in done))
        check(overlaps[-1]>0,"no requests during training")

    def stats(ids):
        kept = [i for i in ids if i in done]
        check(kept,"empty panel")
        return dict(offered=len(ids),completed=len(kept),refused=len(ids)-len(kept),
                    timely=sum(elapsed[i]<=1000 for i in kept),
                    queue_p95=round(p95([queued[i] for i in kept]),2),
                    p95=round(p95([elapsed[i] for i in kept]),2))

    rates = {rate:stats([i for i,t in enumerate(schedule) if t[2]==rate]) for _,rate in trial.WINDOW}
    phases = []
    for cycle in range(trial.CYCLES):
        ids = [i for i,t in enumerate(schedule) if t[1]==cycle]
        segment = [(resident,rss) for t,resident,rss in samples if (t-start)//(32*SECOND)==cycle]
        check(segment,"no memory samples")
        phases.append(dict(**stats(ids),clear_ms=recovery(schedule,done,start,cycle),peak_slots=max(x for x,_ in segment),
                           last_mib=round(segment[-1][1]/2**20,2)))
    check(len(rejected)+len(done)==len(schedule),"missing offer")
    return dict(training=training,total=stats(range(len(schedule))),peak_depth=peak,
                cycles=phases,rates=rates,retries=retries,hits=hits,overlap=overlaps,
                seconds=[round((j["end"]-j["start"])/1e9,2) for j in jobs],
                worker_peak=max([0]+[j["rss_high"] for j in jobs])/2**20,
                peak_mib=high/2**20,drained_mib=data["rss"]/2**20)


def main(root):
    plan,body = trial.manifest()
    check(plan==r.read(root/"plan.json") and body==(root/"payload").read_bytes(),"input drift")
    for mode in ("fit","control"):
        print(json.dumps(audit(root/mode,mode=="fit")),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]))
