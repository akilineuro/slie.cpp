"""Recompute routing and wall-clock delays from saved synthetic controller events."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollout_paced import BASE,WIDTH,COUNT,check,p,quota,due,RATES,LIMIT
from audit_rollout_pressure import p95


def private_checks(ref,arm):
    proof=ref["proof"]
    events=arm["private"]
    check(len(proof)==4 and len(events)==7,"wrong probe lengths")
    check([e[2] for e in proof]==[None,None,None,"length"],"incomplete native reference")
    first,second=events[0][0],events[4][0]
    check(0<first<first+3<second and events[0][1]!=events[4][1],"suite ordering")
    for i,(tick,key,token,raw,observed,finish) in enumerate(events):
        start=4 if i>=4 else 0
        check(tick==events[start][0]+i-start and key==events[start][1],"probe continuity")
        check([token,raw,finish]==proof[i-start],"changed native probe")
        expected=raw if i!=6 else ("21" if raw!="21" else "3f")
        check(raw and expected==observed,"wrong fault")
    return first,second


def audit(ref,arm):
    length=ref["length"]
    rate=RATES[length]
    check(arm["mode"] in ("inline","async") and ref["adapter"]!=BASE,"mode or identity")
    ids=p.usable(ref["base"],ref["adapted"])
    rows,ticks,m=arm["rows"],arm["ticks"],arm["marks"]
    check(len(rows)==COUNT and arm["actions"]==["start","collect","fit-start","fit-finished",
          "quality-start","quality-pass","canary","promote","quality-mismatch"],"controller history")
    first,second=private_checks(ref,arm)
    passed,fault=first+3,second+2
    check(ticks[0][1]<=m["launch"]<=m["begin"]<m["end"]<=ticks[passed][1],"stage clock")
    check(m["begin"]<=ticks[first][1],"check before staging")
    if arm["mode"]=="inline":
        check(m["end"]<=ticks[1][0],"inline overlap")
    check(ticks[fault][0]<=m["fault"]<=ticks[fault][1],"fault clock")
    cursor=clock=healthy=canaries=live=0
    active=False
    pending={}
    waits,starts,service,completions,gaps=[],[],[],[],[]
    pinned=restored=0
    scheduled=None
    for n,(begin,end,batch,state) in enumerate(ticks):
        while cursor<COUNT and rows[cursor][1]==n:
            task,_,send,accepted,adapted=rows[cursor]
            arrival=due(cursor,rate)
            check(len(pending)<WIDTH and task==ids[cursor%len(ids)],"admission order")
            check(max(clock,arrival)<=send<=accepted<=begin,"admission clock")
            clock=accepted
            canary=passed<n and healthy<3
            if canary:
                version=canaries%2==0
                canaries+=1
            elif active:
                version=live<LIMIT
                live+=1
                if live==LIMIT:
                    scheduled=accepted
                    check(n==second,"periodic check not scheduled at limit")
            else:
                version=False
            check(adapted is version,"incorrect route")
            if n>fault:
                restored+=1
            pending[cursor]=[ref["adapted" if version else "base"][task],0,canary and version,None]
            waits.append(send-arrival)
            cursor+=1
        check(clock<=begin<end,"tick clock")
        clock=end
        check(len(batch)==len(pending) and {b[0] for b in batch}==set(pending),"missing dispatch")
        for i,token,finish,cached in batch:
            want,pos,trial,previous=pending[i]
            check(cached==length and token==want[pos],"incorrect public output")
            check(finish==("length" if pos+1==quota(i) else None),"finish")
            if previous is None:
                starts.append(end-due(i,rate))
                service.append(end-rows[i][2])
            else:
                gaps.append(end-previous)
            if finish:
                completions.append(end-due(i,rate))
                healthy+=int(trial)
                del pending[i]
            else:
                pending[i][1]+=1
                pending[i][3]=end
        active=healthy>=3 and n<fault
        if n==fault:
            pinned=sum(rows[i][4] for i in pending)
            check(live>=LIMIT and pinned,"no live stream at rollback")
        check(state["version"]==(ref["adapter"] if active else BASE),"wrong active head")
        check(state["canary"]==(n>=passed and healthy<3),"canary state")
        check(state["quality_passed"]==int(n>=passed) and state["quality_failed"]==state["rollbacks"]==int(n>=fault),
              "wrong rollback state")
        check(state["quality_eligible"]==live and state["quality_diverted"]==max(0,live-LIMIT),"exposure counter")
        probe=int(first<=n<passed or second<=n<fault)
        queued=state["queued"]
        check(queued in (0,1) and (not queued or n==first-1),"unexpected queue")
        check(state["quality_pending"]==bool(probe or queued),"probe state")
        check(state["active"]==len(pending)+probe,"active count")
        check(state["reserved"]==state["resident"]==length+64*state["active"],"KV leak")
        check(state["hits"]-arm["hits"]==length*cursor,"prefix reuse")
    check(len(completions)==cursor==COUNT and not pending and restored>0,"missing recovery")
    check(scheduled is not None and scheduled<=ticks[second][0],"missing exposure window")
    metrics=dict(wait95=p95(waits),wait_max=max(waits),submit95=p95(service),first95=p95(starts),
                 completion95=p95(completions),max_gap=max(gaps),stage=m["end"]-m["begin"],
                 rollback=ticks[fault][1]-m["fault"],probe=ticks[fault][1]-scheduled)
    return {**{k:round(v/1e6,3) for k,v in metrics.items()}, "pinned":pinned,
            "diverted":live-LIMIT,"restored":restored,"late":sum(t>500_000_000 for t in starts)}
