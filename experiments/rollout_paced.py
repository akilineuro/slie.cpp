"""Open-loop synthetic rollout, with a fault only in the periodic private check."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns, sleep
from unittest.mock import patch

import rollout_pressure as p
from rollout_pressure import BASE, chat, check, COUNT, WIDTH, quota
from slie_cpp.deployment import QualityProbe

RATES={512:20,8192:12}
ORDER=("inline","async","async","inline")
LIMIT=8
PROBE="def add(a, b):\n    return"
FIELDS=p.FIELDS+("quality_pending","quality_failed","quality_passed","quality_diverted","quality_eligible")


def due(i,rate):
    return max(0,i-3)*1_000_000_000//rate


def controller(engine,probes=()):
    return p.Deployment(engine,"simulation",mode="assisted",min_canaries=3,canary_every=2,
                        max_p95_ms=120000,quality_probes=probes,quality_timeout_ms=30000,
                        quality_admission_limit=LIMIT if probes else None)


def reference(engine,tasks,length):
    with TemporaryDirectory() as tmp:
        candidate,_=chat.fixture(controller(engine),Path(tmp))
        base=chat.reference(engine,0,tasks,length)
        slot=engine._stage(candidate.path,candidate.digest,BASE)
        try:
            alt=chat.reference(engine,slot,tasks,length)
            key=engine._submit(slot,PROBE,4)
            proof=[]
            for _ in range(10):
                for e in engine.tick():
                    check(e.id==key,"unexpected event")
                    proof.append([e.token,e.piece.hex(),e.finish])
                if proof and proof[-1][2]:
                    break
            check(len(proof)==4 and proof[-1][2]=="length","short private fixture")
        finally:
            check(engine._retire(slot),"reference retirement")
    return dict(length=length,adapter=candidate.digest,base=base,adapted=alt,proof=proof)


def traffic(engine,d,candidate,evidence,mode,pool,tasks,ref):
    ids=p.usable(ref["base"],ref["adapted"])
    rate=RATES[ref["length"]]
    hits=d.stats()["hits"]
    marks={}
    jobs={}
    ticks=[]
    rows=[]
    private=[]
    orig=engine.tick
    start=perf_counter_ns()

    def now():
        return perf_counter_ns()-start

    def stage():
        marks["begin"]=now()
        d.stage(candidate,evidence,approved=True)
        marks["end"]=now()

    def inject():
        events=orig()
        for j,e in enumerate(events):
            if e.id in jobs:
                continue
            check(any(e.id in suite.running for suite in d._checks.values()),"unexpected private event")
            observed=e.piece
            if d._active[1]==candidate.digest and e.generated==3:
                check("fault" not in marks,"repeated fault")
                observed=b"!" if e.piece!=b"!" else b"?"
                marks["fault"]=now()
                events[j]=replace(e,piece=observed)
            private.append([len(ticks),e.id,e.token,e.piece.hex(),observed.hex(),e.finish])
        return events

    future=None
    with patch.object(engine,"tick",inject):
        while len(rows)<COUNT or jobs or d.stats()["quality_pending"]:
            check(now()<90_000_000_000,"timeout")
            if future and future.done():
                future.result()
                future=None
            while len(rows)<COUNT and len(jobs)<WIDTH and due(len(rows),rate)<=now():
                i=len(rows)
                task=ids[i%len(ids)]
                sent=now()
                key=d.submit(tasks[task],quota(i),special=True)
                accepted=now()
                jobs[key]=i
                rows.append([task,len(ticks),sent,accepted,bool(d.workers[0].requests[key][0])])
            if not jobs and len(rows)<COUNT and not d.stats()["quality_pending"]:
                sleep(max(0,due(len(rows),rate)-now())/1e9)
                continue
            before=now()
            events=d.tick()
            after=now()
            batch=[]
            for e in events:
                batch.append([jobs[e.id],e.token,e.finish,e.cached_tokens])
                if e.finish:
                    del jobs[e.id]
            state=d.stats()
            ticks.append([before,after,batch,{k:state[k] for k in FIELDS}])
            if len(ticks)==1:
                marks["launch"]=now()
                if mode=="async":
                    future=pool.submit(stage)
                else:
                    stage()
        if future:
            future.result()
    return dict(mode=mode,hits=hits,marks=marks,rows=rows,ticks=ticks,private=private,
                actions=[a[3] for a in d.audit()])


def run(length,lib,out):
    public,tasks=chat.prompts(length)
    slots=length+chat.N*64
    with p.Engine(p.MODEL,backend="metal",public_prefix=public,public_prefix_special=True,
                  slots=slots,kv_bytes=slots*p.FORMATS["fp32"],kv_format="fp32",
                  concurrency=chat.N) as engine, ThreadPoolExecutor(1) as pool:
        check(Path(engine._lib._name).samefile(lib),"library mismatch")
        pool.submit(perf_counter_ns).result()
        ref=reference(engine,tasks,length)
        (out/f"{length}.json").write_text(json.dumps(ref))
        probe=QualityProbe(PROBE,4,b"".join(bytes.fromhex(piece) for _,piece,_ in ref["proof"]))
        for i,mode in enumerate(ORDER):
            with TemporaryDirectory() as tmp:
                d=controller(engine,(probe,))
                candidate,evidence=chat.fixture(d,Path(tmp))
                check(candidate.digest==ref["adapter"],"changed adapter")
                arm=traffic(engine,d,candidate,evidence,mode,pool,tasks,ref)
                (out/f"{length}-{i}.json").write_text(json.dumps(arm,allow_nan=False))
                print(length,mode,arm["actions"],arm["ticks"][-1][-1],flush=True)


def main(mode,out):
    lib=Path("build/libslie_engine.dylib")
    spec=dict(rates=list(RATES.items()),order=ORDER,limit=LIMIT,requests=COUNT,width=WIDTH,
              hashes={str(v):p.digest(v) for v in (p.MODEL,lib,"build/slie","build/slie-fit",
                   __file__,p.__file__,chat.__file__,"python/slie_cpp/deployment.py","python/slie_cpp/__init__.py")})
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        for length in RATES:
            run(length,lib,out)
    elif mode=="audit":
        from audit_rollout_paced import audit
        check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),"changed inputs")
        for length in RATES:
            ref=json.loads((out/f"{length}.json").read_text())
            check(ref["length"]==length,"wrong reference")
            for i,arm in enumerate(ORDER):
                record=json.loads((out/f"{length}-{i}.json").read_text())
                check(record["mode"]==arm,"wrong arm")
                print(length,arm,audit(ref,record))
    else:
        raise ValueError("mode")


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))
