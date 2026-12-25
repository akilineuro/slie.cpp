"""Saturated synthetic admissions through six private version changes on Metal."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import resource
import sys
from time import monotonic

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.slice_stream_reference import (identity,verify_tokens,read,check,q,digest,
                                                 PREFIX,PROMPTS,KEYS,LIMIT)

CLIENTS=24
ACTIVE=8
CYCLE=144
SWITCH=72
RETIRE=120
TOTAL=len(KEYS)*CYCLE
FIELDS="active queued reserved capacity resident hits pending_prefill bytes_per_token".split()


def route(i,mode):
    return KEYS[i//CYCLE] if mode=="worker" and SWITCH<=i%CYCLE<RETIRE else "base"


def limit(i):
    return LIMIT-i%7


def target(refs,i,mode):
    ref=refs[route(i,mode)][i%len(PROMPTS)]
    check(len(ref)==LIMIT and ref[-1][-1]=="length","expected full reference")
    return ref[:limit(i)-1]+[[*ref[limit(i)-1][:2],"length"]]


def snapshot(engine):
    stats=engine.stats()
    return {k:stats[k] for k in FIELDS}


def run(mode,build,model,library,root,out):
    check(mode in ("worker","baseline"),"unknown workload")
    reference=read(out,"reference")
    check(reference["spec"]==identity(build,model,library,root),"reference mismatch")
    verify_tokens(build,model,reference["refs"])
    spec=dict(mode=mode,driver=digest(__file__),reference=digest(out/"reference.json"),
              clients=CLIENTS,active=ACTIVE,cycle=CYCLE,switch=SWITCH,retire=RETIRE)
    with (out/(mode+"-plan.json")).open("x") as f:
        json.dump(spec,f)
    rows=[]
    ticks=[]
    transitions=[]
    pending={}
    stage=None
    slot=0
    with q.Engine(model,slots=2048,backend="metal",concurrency=ACTIVE,public_prefix=PREFIX,
                  queue_limit=CLIENTS-ACTIVE,q8=False) as engine,ThreadPoolExecutor(1) as worker:
        check(Path(engine._lib._name).samefile(library),"wrong library")
        initial=snapshot(engine)
        check(initial["reserved"]==initial["resident"]==64,"wrong prefix")
        start=monotonic()
        def clock():
            return monotonic()-start
        def load(key):
            before=clock()
            handle=engine._stage(root/(key+".slie"),reference["spec"]["adapters"][key],
                                 q.BASE,final_down=True)
            return handle,before,clock()
        for _ in range(TOTAL*LIMIT*2):
            while len(pending)<CLIENTS and len(rows)<TOTAL:
                i=len(rows)
                offset=i%CYCLE
                key=KEYS[i//CYCLE]
                if mode=="worker":
                    if offset==CLIENTS:
                        check(stage is None and not slot,"overlapping stage")
                        stage=worker.submit(load,key)
                    elif offset==SWITCH:
                        check(stage is not None and stage.done(),"staging exceeded admission window")
                        slot,before,after=stage.result()
                        stage=None
                        transitions.append(dict(key=key,start=before,ready=after,activate=clock(),
                                                activate_stats=snapshot(engine)))
                    elif offset==RETIRE:
                        transitions[-1].update(retire=clock(),retire_stats=snapshot(engine))
                        check(engine._retire(slot),"retirement failed")
                        try:
                            engine._submit(slot,PROMPTS[0],LIMIT)
                        except ValueError as exc:
                            check("inactive model version" in str(exc),"unexpected rejection")
                        else:
                            raise ValueError("retired version admitted")
                        slot=0
                        print(key,"retired",round(clock(),3),flush=True)
                version=route(i,mode)
                check(bool(slot)==(version!="base"),"wrong route")
                prompt=i%len(PROMPTS)
                t=clock()
                request=engine._submit(slot,PROMPTS[prompt],limit(i))
                check(request not in pending,"duplicate request id")
                pending[request]=i
                rows.append(dict(version=version,request=request,prompt=prompt,submit=t,
                                 events=[],times=[]))
            if not pending:
                break
            events=engine.tick()
            now=clock()
            for event in events:
                i=pending[event.id]
                row=rows[i]
                check(event.generated==len(row["events"])+1 and event.cached_tokens==64,
                      "bad generation count or prefix")
                item=[event.token,event.piece.hex(),event.finish]
                expected=target(reference["refs"],i,mode)
                check(item==expected[len(row["events"])],f"divergence at {i} token {event.generated}")
                row["events"].append(item)
                row["times"].append(now)
                if event.finish:
                    del pending[event.id]
            stats=snapshot(engine)
            check(stats["active"]+stats["queued"]==len(pending),"request accounting")
            ticks.append(dict(at=now,admitted=len(rows),**stats))
        check(not pending and len(rows)==TOTAL and not slot and not stage,"incomplete run")
        duration=clock()
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with (out/(mode+".json")).open("x") as f:
            json.dump(dict(spec=spec,initial=initial,rows=rows,ticks=ticks,transitions=transitions,
                           duration=duration,peak_rss_bytes=peak if sys.platform=="darwin" else peak*1024),
                      f,allow_nan=False)
        print(mode,len(rows),duration,peak)


if __name__=="__main__":
    run(sys.argv[1],*map(Path,sys.argv[2:]))
