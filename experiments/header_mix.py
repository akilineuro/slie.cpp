"""Vary public cache coverage with identical prompt traffic and a fixed branch budget."""
import json
import math
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_queue import q,check,digest,snapshot,percentile,read
from experiments.formula_fit import encode
from experiments.token_traces import vocabulary

ROOT=" hello"*64
BRANCHES=[ROOT+f"\ndef {name}(values, count):\n    "+'"""'+
          "Return a new list without changing the input. Use Python list slicing. "
          "The count is between zero and the length of values."
          for name in ("extract","transform","select","arrange","sample","order","collect","process")]
TASKS=("Keep the first count elements.","Remove the last count values and reverse the rest.",
       "Rotate left by count places.","Return every other element of the first count items.",
       "Reverse only the first count entries.","Return the final count entries in reverse order.")
PROMPTS=[BRANCHES[(i+j)%4]+" "+task+'"""\n    return'
         for j,task in enumerate(TASKS) for i in range(4)]
WIDTH=24
COUNT=96
SLOTS=2048
ORDER=(-1,0,1,2,3,4,4,3,2,1,0,-1)


def branches(level):
    if level==-1:
        return []
    check(0<=level<=4,"invalid coverage")
    return BRANCHES[:level]+BRANCHES[4+level:]


def matched(prompt,roots):
    return max([0]+[len(key) for key in roots if len(key)<len(prompt) and prompt[:len(key)]==key])


def spec(build,model,library):
    tokens=encode(build/"slie",model,[ROOT,*BRANCHES,*PROMPTS])
    check(len(tokens[ROOT])==64 and all(64<len(tokens[b])<128 for b in BRANCHES),"bad header")
    cache={}
    for level in set(ORDER):
        keys=[tokens[k] for k in [ROOT,*branches(level)]]
        hits=[matched(tokens[p],keys) for p in PROMPTS]
        check(min(hits)>=64 and sum(n>64 for n in hits)==6*max(0,level),"unexpected coverage")
        cache[str(level)]=hits
    return dict(driver=digest(__file__),model=digest(model),library=digest(library),cli=digest(build/"slie"),
                prompts=PROMPTS,branches=BRANCHES,cache=cache,lengths=[len(tokens[p]) for p in PROMPTS],
                order=list(ORDER),width=WIDTH,count=COUNT,slots=SLOTS)


def cap(i):
    return 10+i%7


def generate(engine,count,cached,clients):
    rows=[]
    live={}
    ticks=[]
    start=monotonic()
    for _ in range(count*64):
        while len(live)<clients and len(rows)<count:
            i=len(rows)
            j=i%len(PROMPTS)
            before=monotonic()-start
            req=engine.submit(PROMPTS[j],cap(i) if cached else 16)
            check(req not in live,"repeated id")
            live[req]=i
            rows.append(dict(submit=before,times=[],events=[]))
        if not live:
            break
        events=engine.tick()
        now=monotonic()-start
        for e in events:
            i=live[e.id]
            row=rows[i]
            check(e.generated==1+len(row["events"]),"token order")
            row["times"].append(now)
            row["events"].append([e.token,e.piece.hex(),e.finish,e.cached_tokens,e.prompt_tokens])
            if e.finish:
                del live[e.id]
        ticks.append(dict(at=now,admitted=len(rows),**snapshot(engine)))
    check(len(rows)==count and not live,"incomplete workload")
    return dict(rows=rows,ticks=ticks,duration=monotonic()-start)


def references(build,model,plan,record):
    rows=record["rows"]
    check(len(rows)==len(PROMPTS),"missing reference")
    pieces=vocabulary(build/"slie",model,{ev[0] for r in rows for ev in r["events"]})
    for i,r in enumerate(rows):
        check(len(r["events"])==16,"short reference")
        for j,(token,raw,finish,hits,length) in enumerate(r["events"]):
            stop,piece=pieces[token]
            check(not stop and piece.hex()==raw and finish==("length" if j==15 else None)
                  and hits==0 and length==plan["lengths"][i],"incorrect reference")
    return rows


def score(plan,refs,level,record):
    cache=plan["cache"][str(level)]
    pinned=64*(1+len(branches(level)))
    rows,ticks=record["rows"],record["ticks"]
    check(len(rows)==COUNT and ticks and record["level"]==level,"trial mismatch")
    first,gaps,finish=[],[],[]
    done={}
    for i,r in enumerate(rows):
        j=i%len(PROMPTS)
        n=cap(i)
        times=r["times"]
        check(len(times)==len(r["events"])==n and 0<=r["submit"]<times[0] and
              all(a<b for a,b in zip(times,times[1:])),"incorrect times")
        for k,event in enumerate(r["events"]):
            check(event==[*refs[j]["events"][k][:2],"length" if k+1==n else None,
                          cache[j],plan["lengths"][j]],f"changed response {i} at token {k}")
        done[times[-1]]=done.get(times[-1],0)+1
        first.append(times[0]-r["submit"])
        finish.append(times[-1]-r["submit"])
        gaps.extend(b-a for a,b in zip(times,times[1:]))
    completed=last=hits=0
    for t in ticks:
        check(last<t["at"] and t["admitted"]==min(COUNT,completed+WIDTH),"unsaturated")
        completed+=done.get(t["at"],0)
        check(t["queued"]+t["active"]==t["admitted"]-completed and
              pinned<=t["resident"]<=t["reserved"]<=t["capacity"]==SLOTS and
              t["hits"]>=hits,"accounting")
        last=t["at"]
        hits=t["hits"]
    check(completed==COUNT and hits==sum(cache[i%len(cache)] for i in range(COUNT))
          and ticks[-1]["resident"]==ticks[-1]["reserved"]==pinned
          and ticks[-1]["pending_prefill"]==0,"leak or hit mismatch")
    check(last<=record["duration"]<math.inf and 0<=record["warm"]<math.inf,"bad time")
    return dict(rate=round((COUNT+len(gaps))/record["duration"],2),
                first=round(1000*percentile(first,.95),2),gap=round(1000*percentile(gaps,.95),2),
                finish=round(1000*percentile(finish,.95),2),warm=round(1000*record["warm"],2),
                peak=max(t["resident"] for t in ticks))


def run(mode,build,model,library,out):
    check(mode in ("run","audit"),"invalid mode")
    plan=spec(build,model,library)
    def save(name,data):
        with (out/(name+".json")).open("x") as f:
            json.dump(data,f,allow_nan=False)
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        save("plan",plan)
        with q.Engine(model,backend="metal",q8=False,slots=SLOTS,concurrency=1) as e:
            check(Path(e._lib._name).samefile(library),"wrong library")
            save("reference",generate(e,len(PROMPTS),False,1))
    check(read(out,"plan")==plan,"plan mismatch")
    refs=references(build,model,plan,read(out,"reference"))
    for i,level in enumerate(ORDER):
        if mode=="run":
            with q.Engine(model,backend="metal",q8=False,slots=SLOTS,concurrency=WIDTH,
                          public_prefix=ROOT,queue_limit=0) as e:
                start=monotonic()
                for h in branches(level):
                    e.add_metal_prefix(h)
                elapsed=monotonic()-start
                check(e.stats()["hits"]==0,"charged warmup")
                save(str(i),dict(level=level,warm=elapsed,**generate(e,COUNT,True,WIDTH)))
        print(level,score(plan,refs,level,read(out,str(i))),flush=True)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
