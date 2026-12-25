"""Account for the original admission delay using scheduled arrivals and slot reuse."""
import json
from pathlib import Path
import sys

from rollout_paced import check,due,RATES,WIDTH
from audit_rollout_paced import audit


def decompose(arm,rate):
    finishes=sorted(end for _,end,batch,_ in arm["ticks"] for _,_,finish,_ in batch if finish)
    rows=arm["rows"]
    check(len(rows)==len(finishes),"incomplete requests")
    delays=[]
    for i,(_,_,sent,*_) in enumerate(rows):
        arrival=due(i,rate)
        # At most WIDTH active. After the first WIDTH admissions, another
        # completion is necessary before the next request can enter.
        release=finishes[i-WIDTH] if i>=WIDTH else 0
        available=max(arrival,release)
        check(sent>=available,"admission exceeded width")
        delays.append((available-arrival,sent-available))
    return delays


def run(source):
    length=8192
    ref=json.loads((source/f"{length}.json").read_text())
    for i in range(4):
        arm=json.loads((source/f"{length}-{i}.json").read_text())
        stats=audit(ref,arm)
        delays=decompose(arm,RATES[length])
        blocked=sum(a for a,_ in delays)
        total=blocked+sum(b for _,b in delays)
        print(i,arm["mode"],"late",stats["late"],"slot wait share",round(blocked/total,4),
              "over 500 ms before submission",sum(a+b>500_000_000 for a,b in delays),
              "over 500 ms waiting for capacity",sum(a>500_000_000 for a,b in delays))


if __name__=="__main__":
    run(Path(sys.argv[1]))
