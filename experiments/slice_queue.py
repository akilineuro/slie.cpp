"""Closed-loop scheduler sweep against the frozen uncached GGUF references."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_stream import (q,PREFIX,PROMPTS,CLIENTS,limit,target,read,check,digest,
                                      snapshot,identity,verify_tokens)
from experiments.audit_slice_stream import percentile

CONFIGS={
    "eight":dict(concurrency=8),
    "sixteen":dict(concurrency=16),
    "full":dict(concurrency=24),
    "bounded":dict(concurrency=24,decode_prefill_budget=64,prefill_budget=128),
    "tiled":dict(concurrency=24,metal_tiled_prompts=True),
}
COUNT=144


def measure(engine,refs,count,*,cached=None):
    rows=[]
    live={}
    ticks=[]
    start=time.monotonic()
    for _ in range(64*count):
        while len(rows)<count and len(live)<CLIENTS:
            i=len(rows)
            before=time.monotonic()-start
            req=engine.submit(PROMPTS[i%len(PROMPTS)],limit(i))
            check(req not in live,"repeated key")
            live[req]=i
            rows.append(dict(submit=before,events=[],times=[]))
        if not live:
            break
        events=engine.tick()
        now=time.monotonic()-start
        for e in events:
            row=rows[live[e.id]]
            if not row["events"]:
                row.update(queue=e.queue_ns/1e9,active=e.active_ns/1e9)
            expected=64 if cached is None else cached[live[e.id]%len(PROMPTS)]
            check(e.cached_tokens==expected and e.generated==len(row["times"])+1,"bad cache or index")
            row["events"].append([e.token,e.piece.hex(),e.finish])
            row["times"].append(now)
            if e.finish:
                del live[e.id]
        ticks.append(dict(at=now,admitted=len(rows),**snapshot(engine)))
    check(not live and len(rows)==count,"incomplete drain")
    return dict(rows=rows,ticks=ticks,duration=time.monotonic()-start)


def score(record,refs,count,*,cached=None,pinned=64):
    rows,ticks=record["rows"],record["ticks"]
    hits=count*64 if cached is None else sum(cached[i%len(PROMPTS)] for i in range(count))
    check(len(rows)==count and ticks and ticks[-1]["hits"]==hits,"missing rows or hits")
    check(ticks[-1]["resident"]==ticks[-1]["reserved"]==pinned and
          not any(ticks[-1][k] for k in ("queued","active","pending_prefill")),"leak")
    gaps=[]
    delays={k:[] for k in ("first","queue","active","finish")}
    done={}
    for i,r in enumerate(rows):
        ts=r["times"]
        check(r["events"]==target(refs,i,"baseline") and len(ts)==limit(i),"changed output")
        check(0<=r["submit"]<ts[0] and all(a<b for a,b in zip(ts,ts[1:])),"bad event order")
        first=ts[0]-r["submit"]
        check(0<=r["queue"] and 0<=r["active"] and r["queue"]+r["active"]<=first,"bad native timing")
        for key in ("queue","active"):
            delays[key].append(r[key])
        delays["first"].append(first)
        delays["finish"].append(ts[-1]-r["submit"])
        gaps.extend(b-a for a,b in zip(ts,ts[1:]))
        done[ts[-1]]=done.get(ts[-1],0)+1
    completed=0
    for t in ticks:
        check(t["admitted"]==min(completed+CLIENTS,count),"load mismatch")
        completed+=done.get(t["at"],0)
        check(t["queued"]+t["active"]==t["admitted"]-completed and
              t["resident"]<=t["reserved"]<=t["capacity"]==2048,"bad KV accounting")
    check(completed==count and record["duration"]>=ticks[-1]["at"],"bad duration")
    result={k:round(1000*percentile(v,.95),2) for k,v in dict(**delays,gap=gaps).items()}
    result.update(tokens_s=round((count+len(gaps))/record["duration"],2),
                  peak_kv=max(t["resident"] for t in ticks),worst_gap=round(max(gaps)*1000,2))
    return result


def run(build,model,library,root,source,out):
    ref=read(source,"reference")
    check(identity(build,model,library,root)==ref["spec"],"reference mismatch")
    verify_tokens(build,model,ref["refs"])
    out.mkdir(mode=0o700,exist_ok=False)
    (out/"plan.json").write_text(json.dumps(dict(driver=digest(__file__),configs=CONFIGS,
        reference=digest(source/"reference.json"),count=COUNT)))
    for name,options in CONFIGS.items():
        with q.Engine(model,slots=2048,backend="metal",public_prefix=PREFIX,q8=False,
                      queue_limit=CLIENTS-options["concurrency"],**options) as engine:
            check(Path(engine._lib._name).samefile(library),"wrong library")
            record=measure(engine,ref["refs"],COUNT)
        (out/(name+".json")).write_text(json.dumps(record,allow_nan=False))
        print(name,score(record,ref["refs"],COUNT),flush=True)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
