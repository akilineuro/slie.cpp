"""Replay admission bounds and feedback decisions. Grade independently of scheduling."""
from collections import Counter
from bisect import bisect_left,bisect_right
import json
from pathlib import Path
import sys

import stride_adaptive as screen
from stride_adaptive import ORDER,LIMITS,check,r,trial
from stride_width import audit
from stride_goodput import quality,reference


def decisions(observations,rows,events,profile):
    """Check the width in effect at each dequeue, even when shrinking mid-batch."""
    dynamic = profile=="adaptive"
    width = LIMITS["minimum"] if dynamic else profile
    check(len(observations)==(len(rows) if dynamic else 0),"feedback count")
    times = [(stamp,1,i) for stamp,op,i in events if op=="take"]
    offers = [stamp for stamp,op,_ in events if op!="take"]
    puts = [stamp for stamp,op,_ in events if op=="admit"]
    takes = [stamp for stamp,op,_ in events if op=="take"]
    widths = Counter()
    slowest = 0
    demand = False
    for pos,(i,submitted,end,_) in enumerate(rows):
        if dynamic:
            at,index,duration,waiting,reported = observations[pos]
            check(index==i and submitted<=submitted+duration<=at<=end and 0<=waiting<=8,"feedback record")
            # No next batch can dequeue between ready and callback. The
            # producer may add work, including one unlogged final sentinel.
            lo = bisect_left(puts,submitted+duration)-bisect_right(takes,at)
            hi = bisect_right(puts,at)-bisect_left(takes,submitted+duration)+int(at>=offers[-1])
            check(lo<=waiting<=hi,"queue observation inconsistent with producer")
            slowest = max(slowest,duration)
            demand |= waiting>0
            if (pos+1)%LIMITS["window"]==0:
                budget = LIMITS["service_ms"]*10**6
                if slowest>budget:
                    width = max(LIMITS["minimum"],width-max(width//5,1))
                elif demand and slowest<=budget*4//5:
                    width = min(LIMITS["maximum"],width+1)
                slowest = 0
                demand = False
            check(width==reported,"transition mismatch")
        times.append((end,0,(i,width)))
        widths[width] += 1
    pending = set()
    limit = LIMITS["minimum"] if dynamic else profile
    peak = 0
    for _,take,value in sorted(times):
        if take:
            check(len(pending)<limit and value not in pending,"admitted above width")
            pending.add(value)
            peak = max(peak,len(pending))
        else:
            i,limit = value
            check(i in pending,"unmatched delivery")
            pending.remove(i)
    check(not pending,"admission leak")
    return dict(peak=peak,widths=widths)


def report(folder,profile,lines,correct):
    with screen.settings(profile,[]):
        result = audit.audit(folder,True,width=LIMITS["maximum"] if profile=="adaptive" else profile)
        schedule = list(trial.arrivals())
    data = r.read(folder/"result.json")
    with (folder/"rows").open() as stream:
        rows = list(map(json.loads,stream))
    extra = quality(rows,data["start"],schedule,lines,correct)
    trace = decisions(r.read(folder/"observations.json"),rows,data["events"],profile)
    return dict(profile=profile,**trace,**extra,**result)


def main(root):
    plan,body = screen.manifest()
    check(plan==r.read(root/"plan.json") and body==(root/"payload").read_bytes(),"input drift")
    refs = reference()
    rows = []
    for i,profile in enumerate(ORDER):
        row = report(root/str(i),profile,*refs)
        rows.append(row)
        print(json.dumps(row),flush=True)
    passed = []
    for offset in (0,len(screen.FIRST)):
        block = {row["profile"]:row for row in rows[offset:offset+len(screen.FIRST)]}
        passed.append(all(block["adaptive"][name]>block[8][name] for name in ("correct","correct_timely")))
    print(json.dumps(dict(passes=passed,passed=all(passed))))


if __name__=="__main__":
    main(Path(sys.argv[1]))
