"""Offline check of native events, HTTP delivery, and recurring handoffs."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollout_http import LENGTH,RATE,TOTAL,BASE,TIMES,LIMIT,check,p,quota,due
from audit_rollout_pressure import p95
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.token_traces import vocabulary


def quality(ref,data,*,diagnostic=False):
    count=len(TIMES) if data["arm"]=="update" else 0
    check(data["arm"] in ("base","update"),"unknown trial")
    events=data["private"]
    ticks=data["ticks"]
    actions=["start","collect","fit-start","fit-finished"]
    partial=diagnostic and count==2 and len(events)==11
    check((len(events)==7*count or partial) and len(data["stages"])==count,"quality count")
    passed=set()
    faults=set()
    seen=set()
    for cycle,(begin,stage,end) in enumerate(data["stages"]):
        check(TIMES[cycle]<=begin<=stage<end,"stage timing")
        if cycle:
            check(ticks[max(faults)][1]<begin,"overlapping refit")
            actions.extend(["fit-start","fit-finished"])
        check(any(stage<=t[1]<=end and t[2] for t in ticks),"no public traffic during stage")
        if cycle:
            check(any(begin<=t[1]<=stage and t[2] for t in ticks),"no public traffic during refit")
        actions.extend(["quality-start","quality-pass","canary"])
        if partial and cycle==1:
            if data["actions"][-1]=="promote":
                actions.append("promote")
        else:
            actions.extend(["promote","quality-mismatch"])
        group=events[cycle*7:cycle*7+7]
        for j,(turn,key,token,raw,observed,finish,at) in enumerate(group):
            origin=0 if j<4 else 4
            check(group[origin][1]==key and turn==group[origin][0]+j-origin,"probe sequence")
            if j==origin:
                check(key not in seen,"reused probe ID")
                seen.add(key)
            check([token,raw,finish]==ref["proof"][j-origin],"native probe changed")
            check(observed==("21" if j==6 else raw) and (j!=6 or raw!=observed),"wrong substitution")
            check(ticks[turn][0]<=at<=ticks[turn][1] and stage<=at,"probe timing")
        check(end<group[3][-1],"late stage")
        if len(group)==4:
            passed.add(group[3][0])
            continue
        check(group[3][-1]<group[4][-1],"probe order")
        passed.add(group[3][0])
        faults.add(group[6][0])
    check(actions==data["actions"],"wrong release sequence")
    return passed,faults


def client_times(client,first_submit,events,arrival):
    send=client["sent"]
    usage=client["usage"]
    check(arrival<=send<=first_submit<=events[0][0],"client clock")
    check(usage["prompt_tokens_details"]["cached_tokens"]==LENGTH and
          usage["completion_tokens"]==len(events) and usage["prompt_tokens"]>LENGTH and
          usage["total_tokens"]==usage["prompt_tokens"]+len(events),"usage drift")
    chunks=client["chunks"]
    check(len(chunks)==len(events),"missing content")
    previous=send
    for (at,piece),(ready,raw) in zip(chunks,events,strict=True):
        check(max(ready,previous)<=at and piece.encode().hex()==raw,"wire drift")
        previous=at
    check(previous<=client["end"],"premature end")
    first=chunks[0][0]
    return dict(client=send-arrival,dispatch=first_submit-send,engine=events[0][0]-first_submit,
                delivery=first-events[0][0],first=first-arrival,complete=client["end"]-arrival,
                worst_gap=max(b[0]-a[0] for a,b in zip(chunks,chunks[1:])))


def audit(ref,data,*,diagnostic=False):
    check(ref["length"]==LENGTH and ref["adapter"]!=BASE,"bad reference")
    ids=p.usable(ref["base"],ref["adapted"])
    requests=data["requests"]
    check(len(requests)==len(data["clients"])==TOTAL and
          {r[0] for r in requests}==set(range(TOTAL)),"missing request")
    passed,faults=quality(ref,data,diagnostic=diagnostic)
    pieces=vocabulary("build/slie",p.MODEL,{i for head in ("base","adapted") for row in ref[head] for i in row})
    events=defaultdict(list)
    pending={}
    cursor=clock=canaries=healthy=eligible=diverted=live=0
    active=trial=False
    pinned=[]
    peak=0
    for turn,(before,after,batch,state) in enumerate(data["ticks"]):
        while cursor<TOTAL and requests[cursor][1]<=before:
            i,start,end,version=requests[cursor]
            check(clock<=start<=end<=before,"admission clock")
            clock=end
            if trial:
                expect=canaries%2==0
                canaries+=1
            elif active:
                expect=live<LIMIT
                eligible+=1
                live+=int(expect)
                diverted+=int(not expect)
            else:
                expect=False
            check(version is expect,"wrong assignment")
            pending[i]=(version,version and trial)
            cursor+=1
        peak=max(peak,len(pending))
        check(clock<=before<=after,"tick clock")
        clock=after
        check(len(set(row[0] for row in batch))==len(batch),"duplicate events")
        for i,token,finish,cached,raw in batch:
            check(i in pending and cached==LENGTH,"unexpected public event")
            adapted,canary=pending[i]
            target=ref["adapted" if adapted else "base"][ids[i%len(ids)]]
            check(token==target[len(events[i])] and pieces[token]==(False,bytes.fromhex(raw)),"native drift")
            events[i].append((after,raw))
            check(finish==("length" if len(events[i])==quota(i) else None),"bad finish")
            if finish:
                healthy+=int(canary)
                del pending[i]
        if turn in passed:
            trial=True
            canaries=healthy=live=0
        if trial and healthy>=3:
            active=True
            trial=False
        if turn in faults:
            check(active and live==LIMIT,"wrong exposure")
            pinned.append(sum(v for v,_ in pending.values()))
            active=False
        check(state["version"]==(ref["adapter"] if active else BASE),"version mismatch")
        check(state["quality_passed"]==sum(k<=turn for k in passed) and
              state["rollbacks"]==state["quality_failed"]==len(pinned),"rollback drift")
        check(state["quality_eligible"]==eligible and state["quality_diverted"]==diverted,"budget mismatch")
        check(LENGTH<=state["resident"]<=state["reserved"]<=LENGTH+64*p.chat.N,"KV bounds")
    metrics=data["metrics"]
    check(metrics["version"]==(ref["adapter"] if active else BASE) and metrics["canary"]==trial and
          metrics["rollbacks"]==len(faults) and live<=LIMIT,"final controller state")
    if trial or active:
        check(live<LIMIT and len(faults)<len(passed) and
              data["actions"][-1]==("canary" if trial else "promote"),"unexpected partial cycle")
    recovered=sum(r[1]>data["ticks"][max(faults)][1] for r in requests) if faults else 0
    complete=(not trial and not active and all(pinned) and (not faults or recovered>0))
    if not diagnostic:
        check(complete,"incomplete rollback or no recovery traffic")
    check(not pending and cursor==TOTAL and metrics["accepted"]==TOTAL and metrics["healthy"] and
          all(metrics[k]==0 for k in ("rejected","cancelled","active","queued","quality_pending")) and
          metrics["resident"]==metrics["reserved"]==LENGTH and metrics["hits"]-data["hits"]==LENGTH*TOTAL,
          "incomplete drain")
    starts={r[0]:r[1] for r in requests}
    results=[client_times(c,starts[i],events[i],due(i,RATE)) for i,c in enumerate(data["clients"])]
    return {**{k:round(p95([r[k] for r in results])/1e6,2) for k in results[0]},
            "late":sum(r["first"]>500_000_000 for r in results),"peak":peak,"pinned":pinned,
            "verified_cycles":complete,"diverted":diverted,"max_gap":round(max(r["worst_gap"] for r in results)/1e6,2)}
