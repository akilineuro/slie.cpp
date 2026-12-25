"""Bound outstanding HTTP work during recurring controller updates on loopback."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from aiohttp import ClientTimeout, web
from rollout_connections import client
from rollout_http import (p, chat, BASE, check, due, quota, reference, QualityProbe,
                          LIMIT, PROBE, LENGTH, TIMES, read_stream, create_app)

RATE = 16
TOTAL = 256
CONNECTIONS = 24
ORDER = (24, 12, 12, 24)


async def measure(engine,ref,public,tasks,cap,root):
    ids=p.usable(ref["base"],ref["adapted"])
    system=public.removeprefix("<|im_start|>system\n").removesuffix("<|im_end|>\n")
    probe=QualityProbe(PROBE,4,b"".join(bytes.fromhex(piece) for _,piece,_ in ref["proof"]))
    d=p.Deployment(engine,"simulation",mode="assisted",min_canaries=3,canary_every=2,
                   max_p95_ms=120000,quality_probes=(probe,),quality_timeout_ms=30000,
                   quality_admission_limit=LIMIT,max_requests_at_fit=chat.N)
    candidate,evidence=await asyncio.to_thread(chat.fixture,d,root)
    check(candidate.digest==ref["adapter"],"fixture changed")
    worker,=d.workers
    submitted=worker.submit
    native=engine.tick
    dispatch=worker.tick
    requests={}
    ticks=[]
    private=[]
    stages=[]
    hits=d.stats()["hits"]
    def now():
        return perf_counter_ns()-start
    def submit(**args):
        i=args["seed"]-1
        check(args["prompt"]==tasks[ids[i%len(ids)]] and args["max_tokens"]==quota(i),"different chat")
        before=now()
        key=submitted(**args)
        requests[key]=[i,before,now(),bool(worker.requests[key][0])]
        return key
    def inject():
        events=native()
        for j,e in enumerate(events):
            if e.id in requests:
                continue
            check(any(e.id in suite.running for suite in d._checks.values()),"unexpected private ID")
            observed=e.piece
            if d._active[1]!=BASE and e.generated==3:
                observed=b"!"
                events[j]=replace(e,piece=observed)
            private.append([len(ticks),e.id,e.token,e.piece.hex(),observed.hex(),e.finish,now()])
        return events
    def tick():
        before=now()
        events=dispatch()
        after=now()
        batch=[[requests[e.id][0],e.token,e.finish,e.cached_tokens,e.piece.hex()] for e in events]
        state=d.stats()
        ticks.append([before,after,batch,{k:state[k] for k in ("version","rollbacks","quality_passed",
                    "quality_failed","quality_diverted","quality_eligible","active","queued","resident","reserved")}])
        return events
    async def send(i):
        task=ids[i%len(ids)]
        body=dict(model="qwen",temperature=0,seed=i+1,stream=True,stream_options=dict(include_usage=True),
                  max_tokens=quota(i),messages=[dict(role="system",content=system),
                  dict(role="user",content=f"Task {task:02d}. Count from 1 to 50, separated by commas.")])
        await asyncio.sleep(max(0,due(i,RATE)-now())/1e9)
        sent=now()
        async with session.post(url+"/v1/chat/completions",json=body) as response:
            if response.status==429:
                error=await response.json()
                return dict(sent=sent,status=429,error=error,end=now())
            check(response.status==200,("HTTP status",response.status,i))
            return dict(sent=sent,status=200,**await read_stream(response,now))
    async def operate():
        for cycle,at in enumerate(TIMES):
            await asyncio.sleep(max(0,at-now())/1e9)
            began=now()
            current=candidate
            if cycle:
                check(d.stats()["rollbacks"]==cycle,"first cycle incomplete")
                current=await asyncio.to_thread(d.fit,"build/slie-fit",p.MODEL,root/"repeat.slie",candidate.sources)
                check(current.digest==candidate.digest,"different refit")
            staged=now()
            await asyncio.to_thread(d.stage,current,evidence,approved=True)
            stages.append([began,staged,now()])
    records={}
    app=create_app(d,limit=cap)
    runner=web.AppRunner(app,access_log=None)
    await runner.setup()
    try:
        site=web.TCPSite(runner,"127.0.0.1",0)
        await site.start()
        url=f"http://127.0.0.1:{runner.addresses[0][1]}"
        with patch.object(worker,"submit",submit),patch.object(worker,"tick",tick),patch.object(engine,"tick",inject):
            async with client(CONNECTIONS,records)(timeout=ClientTimeout(total=60)) as session:
                start=perf_counter_ns()
                async with asyncio.TaskGroup() as group:
                    clients=[group.create_task(send(i)) for i in range(TOTAL)]
                    group.create_task(operate())
                async with session.get(url+"/metrics") as response:
                    metrics=await response.json()
    finally:
        try:
            await runner.cleanup()
        finally:
            # The deployment owns the version slots even after HTTP stops.
            # Snapshot the observed outcome before releasing this test scope.
            actions=[a[3] for a in d.audit()]
            d.select_base()
    return dict(arm="update",cap=cap,connections=records,stages=stages,private=private,ticks=ticks,requests=list(requests.values()),
                clients=[job.result() for job in clients],hits=hits,metrics=metrics,actions=actions)


async def run(out, lib):
    public, tasks = chat.prompts(LENGTH)
    slots = LENGTH + chat.N * 64
    with p.Engine(p.MODEL, backend="metal", public_prefix=public, public_prefix_special=True,
                  slots=slots, kv_bytes=slots*p.FORMATS["fp32"], kv_format="fp32",
                  concurrency=chat.N) as engine:
        check(Path(engine._lib._name).samefile(lib), "wrong engine")
        ref = reference(engine, tasks, LENGTH)
        (out/"reference.json").write_text(json.dumps(ref))
        for i, cap in enumerate(ORDER):
            with TemporaryDirectory() as tmp:
                data = await measure(engine, ref, public, tasks, cap, Path(tmp))
            (out/f"{i}.json").write_text(json.dumps(data, allow_nan=False))
            print(i, cap, len(data["requests"]), data["metrics"]["rejected_dispatch"], flush=True)


def main(mode, out):
    lib = Path("build/libslie_engine.dylib")
    inputs = [p.MODEL, lib, "build/slie", "build/slie-fit", __file__, p.__file__, chat.__file__]
    inputs.extend(Path(__file__).with_name(name+".py") for name in
                  ("rollout_http", "rollout_connections", "rollout_paced", "audit_rollout_http"))
    inputs.extend(Path("python/slie_cpp")/name for name in ("server.py","deployment.py","__init__.py"))
    plan = dict(order=list(ORDER), rate=RATE, total=TOTAL, connections=CONNECTIONS,
                first_ms=500, completion_ms=2000, hashes={str(v):p.digest(v) for v in inputs})
    if mode == "run":
        out.mkdir(mode=0o700, exist_ok=False)
        (out/"plan.json").write_text(json.dumps(plan))
        asyncio.run(run(out, lib))
    elif mode == "audit":
        from audit_admission_http import audit
        check(json.loads((out/"plan.json").read_text()) == plan, "trial inputs changed")
        ref = json.loads((out/"reference.json").read_text())
        for i, cap in enumerate(ORDER):
            data = json.loads((out/f"{i}.json").read_text())
            check(data["cap"] == cap and data["arm"] == "update", "wrong arm")
            print(i, cap, audit(ref, data, plan), flush=True)
    else:
        raise ValueError("unknown mode")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
