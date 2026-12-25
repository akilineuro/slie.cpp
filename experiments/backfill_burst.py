"""Local Metal burst with an independent step-by-step check of prompt scheduling."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

PREFIX=" hello"*64
# All requests fit concurrently. Ordered pairs of full pages and smaller
# final chunks leave gaps where a later complete chunk can make progress.
SIZES=(33,97,97,31,16,128,145,19,64,67,12,27,180,43,129,15)


def prompt(i,n):
    return (PREFIX if i%2==0 else "")+(" test"," blue"," red"," apple")[i%4]*n


def expected(remaining,last,limit,backfill):
    chosen={}
    for i in sorted(remaining,key=lambda i:(last[i],i)):
        n=min(remaining[i],64)
        if n<=limit:
            chosen[i]=n
            limit-=n
        elif not backfill:
            break
    return chosen


def burst(engine,backfill,limit,sizes=SIZES):
    engine.set_metal_backfill(backfill)
    engine.set_prefill_budget(limit)
    initial=engine.stats()
    keys=[engine.submit(prompt(i,n),4)
          for i,n in enumerate(sizes)]
    index={key:i for i,key in enumerate(keys)}
    remaining=dict(enumerate(sizes))
    last=dict.fromkeys(remaining,0)
    decoding=set()
    streams=[[] for _ in sizes]
    first={}
    duration=[]
    ticks=[]
    start=time.monotonic()
    for j in range(1,sum(sizes)+5):
        planned=expected(remaining,last,limit,backfill)
        previous=engine.stats()
        events=engine.tick()
        now=time.monotonic()
        stats=engine.stats()
        if stats["queued"]:
            raise ValueError("burst requires simultaneous admission")
        for i,n in planned.items():
            last[i]=j
            remaining[i]-=n
        finished={i for i,n in remaining.items() if n==0}
        for i in finished:
            del remaining[i]
            first[i]=(now-start)*1000
        progress={index[key]:v for key,v in engine.prompt_progress().items()}
        if progress!={i:sizes[i]-n for i,n in remaining.items()}:
            raise ValueError("unexpected chunk order")
        if stats["processed"]-previous["processed"]!=sum(planned.values())+len(decoding):
            raise ValueError("incorrect charged work")
        if [index[e.id] for e in events]!=sorted(finished|decoding):
            raise ValueError("unexpected first event or missed decode")
        ticks.append(dict(prefill=sum(planned.values()),decode=len(decoding),first=sorted(finished)))
        decoding.update(finished)
        for e in events:
            i=index[e.id]
            if (e.prompt_tokens-e.cached_tokens!=sizes[i] or e.cached_tokens!=64*(i%2==0)
                    or e.generated!=len(streams[i])+1):
                raise ValueError("token or cache accounting")
            streams[i].append((e.token,e.piece,e.finish))
            if e.finish:
                decoding.remove(i)
                duration.append((now-start)*1000)
        if not remaining and not decoding:
            break
    if (len(duration)!=len(sizes) or stats["pending_prefill"] or stats["active"]
            or stats["reserved"]!=64 or stats["resident"]!=64
            or stats["hits"]-initial["hits"]!=64*((len(sizes)+1)//2)):
        raise ValueError("incomplete burst")
    return streams,dict(backfill=backfill,limit=limit,first_ms=[first[i] for i in range(len(sizes))],
                        complete_ms=max(duration),ticks=ticks)


def run(model,limit):
    runs=[]
    with Engine(model,backend="metal",kv_format="bf16",slots=4160,
                concurrency=len(SIZES),public_prefix=PREFIX) as engine:
        baseline=[]
        # A one-at-a-time reference preserves each prompt's prefix and wording.
        for i,n in enumerate(SIZES):
            key=engine.submit(prompt(i,n),4)
            sequence=[]
            for _ in range(n+4):
                for e in engine.tick():
                    if e.id!=key:
                        raise ValueError("unexpected serial event")
                    sequence.append((e.token,e.piece,e.finish))
                if sequence and sequence[-1][-1]:
                    break
            if not sequence or not sequence[-1][-1]:
                raise ValueError("incomplete serial reference")
            baseline.append(sequence)
        # Exclude first-use allocation from the timing pairs.
        for mode in (False,True):
            if burst(engine,mode,limit)[0]!=baseline:
                raise ValueError("warmup changed generation")
        for mode in (False,True,True,False,True,False,False,True):
            streams,stats=burst(engine,mode,limit)
            if streams!=baseline:
                raise ValueError("generation changed")
            runs.append(stats)
    result={}
    for mode in (False,True):
        batch=[r for r in runs if r["backfill"]==mode]
        result["fill" if mode else "strict"]=dict(
            ticks=[len(r["ticks"]) for r in batch],
            all_first_ms=median(max(r["first_ms"]) for r in batch),
            median_first_ms=median(median(r["first_ms"]) for r in batch),
            complete_ms=median(r["complete_ms"] for r in batch))
    return dict(summary=result,sizes=SIZES,runs=runs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("--limit",type=int,default=128)
    a=p.parse_args()
    print(json.dumps(run(a.model,a.limit),indent=2))
