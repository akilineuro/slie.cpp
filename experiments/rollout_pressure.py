"""Counterbalanced local controller staging with synthetic traffic and approval."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
import chat_rollout as chat
from chat_rollout import BASE,Deployment,Engine,MODEL,FORMATS,check

WIDTH=8
COUNT=72
ORDER=("inline","overlap","overlap","inline")
FIELDS=("active","queued","reserved","resident","version","canary","rollbacks","hits")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def quota(i):
    return 5+i%4


def traffic(controller,candidate,evidence,mode,indices,executor,chat_tasks):
    d=controller
    jobs={}
    rows=[]
    ticks=[]
    marks={}
    start=perf_counter_ns()
    def now():
        return perf_counter_ns()-start
    def stage():
        marks["begin"]=now()
        d.stage(candidate,evidence,approved=True)
        marks["end"]=now()
    hits=d.stats()["hits"]
    future=None
    live=0
    while len(rows)<COUNT or jobs:
        check(len(ticks)<2048,"traffic timeout")
        if future and len(jobs)<WIDTH:
            # Match admissions across arms, even when the background work takes longer.
            marks["join"]=now()
            future.result(timeout=90)
            marks["joined"]=now()
            future=None
        while len(rows)<COUNT and len(jobs)<WIDTH:
            i=len(rows)
            task=indices[i%len(indices)]
            sent=now()
            key=d.submit(chat_tasks[task],quota(i),special=True)
            jobs[key]=i
            rows.append([task,len(ticks),sent,now()])
            if "promote" in marks and "rollback" not in marks:
                live+=1
        before=now()
        events=d.tick()
        after=now()
        batch=[]
        for e in events:
            i=jobs[e.id]
            batch.append([i,e.token,e.finish,e.cached_tokens])
            if e.finish:
                del jobs[e.id]
        state=d.stats()
        ticks.append([before,after,batch,{k:state[k] for k in FIELDS}])
        if len(ticks)==1:
            marks["launch"]=now()
            if mode=="inline":
                stage()
            elif mode=="overlap":
                future=executor.submit(stage)
        if state["version"]!=BASE and "promote" not in marks:
            marks["promote"]=len(ticks)
        if live>=10 and "rollback" not in marks:
            marks["rollback"]=len(ticks)
            marks["incident"]=now()
            d.incident(candidate.digest)
            marks["restored"]=now()
            check(d.stats()["version"]==BASE,"failed rollback")
    check(future is None,"unfinished staging")
    return dict(mode=mode,rows=rows,ticks=ticks,marks=marks,hits=hits,
                actions=[a[3] for a in d.audit()])


def run(length,lib):
    public,chat_tasks=chat.prompts(length)
    slots=length+64*chat.N
    with Engine(MODEL,backend="metal",kv_format="fp32",public_prefix=public,public_prefix_special=True,
                slots=slots,kv_bytes=slots*FORMATS["fp32"],concurrency=chat.N) as engine, ThreadPoolExecutor(1) as pool:
        check(Path(engine._lib._name).samefile(lib),"library mismatch")
        pool.submit(perf_counter_ns).result()
        base=chat.reference(engine,0,chat_tasks,length)
        result=dict(length=length,base=base,arms=[])
        for mode in ORDER:
            with TemporaryDirectory() as tmp:
                d=Deployment(engine,"simulation",mode="assisted",min_canaries=3,canary_every=2,
                             max_p95_ms=120000)
                candidate,evidence=chat.fixture(d,Path(tmp))
                if not result["arms"]:
                    slot=engine._stage(candidate.path,candidate.digest,BASE)
                    try:
                        alt=chat.reference(engine,slot,chat_tasks,length)
                    finally:
                        check(engine._retire(slot),"reference retirement")
                    indices=usable(base,alt)
                    result.update(adapter=candidate.digest,adapted=alt)
                check(candidate.digest==result["adapter"],"different fixture")
                trial=traffic(d,candidate,evidence,mode,indices,pool,chat_tasks)
                result["arms"].append(trial)
                print(length,mode,len(trial["ticks"]),trial["marks"],flush=True)
    return result


def usable(base,alt):
    check(len(base)==len(alt)==chat.N,"missing references")
    ids=[i for i,(x,y) in enumerate(zip(base,alt)) if len(x)==len(y)==8 and x[0]!=y[0]]
    check(len(ids)>=WIDTH,"insufficient distinguishable full length responses")
    return ids


def main(mode,out,lengths):
    lib=Path("build/libslie_engine.dylib")
    plan=dict(lengths=lengths,order=list(ORDER),width=WIDTH,requests=COUNT,
              hashes={str(p):digest(p) for p in (MODEL,lib,"build/slie","build/slie-fit",__file__,
                        chat.__file__,"python/slie_cpp/deployment.py","python/slie_cpp/__init__.py")})
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(plan))
        for length in lengths:
            data=run(length,lib)
            (out/f"{length}.json").write_text(json.dumps(data,allow_nan=False))
    else:
        check(mode=="audit","invalid mode")
        check(json.loads((out/"plan.json").read_text())==plan,"different run bindings")
        from audit_rollout_pressure import audit
        for length in lengths:
            data=json.loads((out/f"{length}.json").read_text())
            check(data["length"]==length,"length changed")
            audit(data)


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),list(map(int,sys.argv[3:])))
