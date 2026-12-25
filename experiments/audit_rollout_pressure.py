"""Reconstruct version assignments, KV accounting and client-visible tick latencies."""
from math import ceil
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollout_pressure import check,usable,quota,WIDTH,COUNT,BASE,ORDER


def p95(times):
    return sorted(times)[ceil(.95*len(times))-1]


def verify(data,arm):
    ids=usable(data["base"],data["adapted"])
    length=data["length"]
    rows,ticks,m=arm["rows"],arm["ticks"],arm["marks"]
    mode=arm["mode"]
    first=m["first_canary"] if mode=="async" else WIDTH
    promote,rollback=m["promote"],m["rollback"]
    check(len(rows)==COUNT and WIDTH<=first<COUNT and 1<promote<rollback<len(ticks),"bad schedule")
    check(arm["actions"]==["start","collect","fit-start","fit-finished","canary","promote","live-incident"],
          "controller history")
    check(ticks[0][1]<=m["launch"]<=m["begin"]<m["end"]<=ticks[promote-1][1],"stage clock")
    check(ticks[rollback-1][1]<=m["incident"]<m["restored"]<=ticks[rollback][0],"incident clock")
    if mode=="inline":
        check(m["end"]<=ticks[1][0],"unexpected overlap")
    if mode=="overlap":
        check(ticks[rows[WIDTH][1]-1][1]<=m["join"]<=m["joined"]<=rows[WIDTH][2]
              and m["joined"]>=m["end"],"join clock")
    check(rows[first][3]>=m["begin"] and rows[first-1][2]<=m["end"],"canary admission boundary")
    pending={}
    starts=[]
    durations=[]
    gaps=[]
    routes=[]
    cursor=healthy=live=clock=0
    promoted=False
    canary_seen=False
    for turn,(before,after,batch,state) in enumerate(ticks):
        if turn==rollback:
            clock=m["restored"]
        while cursor<COUNT and len(pending)<WIDTH:
            task,admission,send,accepted=rows[cursor]
            check(admission==turn and task==ids[cursor%len(ids)],"arrival order")
            check(clock<=send<=accepted<=before,"admission clock")
            clock=accepted
            canary=first<=cursor and turn<promote and (cursor-first)%2==0
            current=promote<=turn<rollback
            live+=int(current)
            head="adapted" if canary or current else "base"
            routes.append(head)
            pending[cursor]=[data[head][task],0,canary,None]
            cursor+=1
        check(clock<=before<after and pending and len(batch)==len(pending),"missing dispatch")
        clock=after
        check({row[0] for row in batch}==set(pending),"request identity")
        for i,token,finish,cached in batch:
            want,pos,canary,previous=pending[i]
            check(cached==length and token==want[pos],"wrong version or cache miss")
            check(finish==("length" if pos+1==quota(i) else None),"unexpected finish")
            if previous is None:
                starts.append(after-rows[i][2])
            else:
                gaps.append(after-previous)
            if finish:
                durations.append(after-rows[i][2])
                healthy+=int(canary)
                del pending[i]
            else:
                pending[i][1]+=1
                pending[i][3]=after
        if healthy>=3 and not promoted:
            check(turn+1==promote and pending,"promotion timing")
            promoted=True
        if live>=10 and turn<rollback:
            check(turn+1==rollback and any(routes[i]=="adapted" for i in pending),"rollback timing")
        if turn+1==rollback:
            check(live>=10,"early incident")
        if state["canary"]:
            check(0<turn and turn+1<promote,"invalid canary")
            canary_seen=True
        if turn+1<promote:
            check(not (canary_seen or cursor>first) or state["canary"],"canary disappeared")
        expected=data["adapter"] if promote<=turn+1<=rollback else BASE
        check(state["version"]==expected and state["rollbacks"]==int(turn>=rollback),"version state")
        check(state["queued"]==0 and state["active"]==len(pending),"queue state")
        check(state["hits"]-arm["hits"]==length*cursor,"shared prefix accounting")
        check(state["resident"]==state["reserved"]==length+64*len(pending),"KV page leak")
    check(promoted and canary_seen and cursor==len(durations)==COUNT and not pending,"incomplete drain")
    metrics=dict(stage=m["end"]-m["begin"],wait=m.get("joined",0)-m.get("join",0),
                 rollback=m["restored"]-m["incident"],first95=p95(starts),gap95=p95(gaps),
                 gap_max=max(gaps),initial_gap=ticks[1][1]-ticks[0][1],
                 complete95=p95(durations),total=clock)
    return {**{k:round(v/1e6,3) for k,v in metrics.items()},
            "adapted":routes.count("adapted"),"during":sum(m["begin"]<=t[1]<=m["end"] for t in ticks),
            "admitted":sum(m["begin"]<=row[2]<=m["end"] for row in rows)}


def audit(data,order=ORDER):
    check(tuple(a["mode"] for a in data["arms"])==order,"wrong arm order")
    for arm in data["arms"]:
        print(data["length"],arm["mode"],verify(data,arm))
