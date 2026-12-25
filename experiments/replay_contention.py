"""Loopback Metal SSE and supervised CPU replay in separate processes. Synthetic only."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from aiohttp import ClientTimeout,web
import rollout_http as h
from rollout_http import chat,due,quota,check,read_stream,create_app
from rollout_connections import client
from bounded_replay import plan,encode,t,SOURCE,MODEL

TRAINER=Path("build-replay/slie-fit")
LIB=Path("build/libslie_engine.dylib")
FIXTURE=Path("runs/bounded-replay-01/42/bounded")
PARENT=SOURCE/"42/redirect.slie"
ORDER=("idle","serial","parallel","parallel","serial","idle")
RATE=12
TOTAL=288
LIMIT=16
LENGTH=8192
SLOTS=LENGTH+64*chat.N
SECOND=1_000_000_000


def spec():
    fixture=plan(42,"bounded")
    check(json.loads((FIXTURE/"plan.json").read_text())==json.loads(json.dumps(fixture)),"training inputs")
    paths=[__file__,TRAINER,LIB,PARENT,FIXTURE/"result.json",FIXTURE/"child.slie",h.__file__,chat.__file__,
           "python/slie_cpp/server.py","python/slie_cpp/__init__.py","src/fit.cpp"]
    paths.extend(Path(__file__).with_name(v+".py") for v in
                 ("rollout_paced","rollout_pressure","rollout_connections","bounded_replay"))
    return dict(order=list(ORDER),rate=RATE,total=TOTAL,limit=LIMIT,length=LENGTH,slots=SLOTS,threads=4,
                connections=24,fit_start=SECOND,window=[2*SECOND,10*SECOND],first_ms=500,completion_ms=2000,
                hashes={str(p):t.digest(p) for p in paths},fixture=fixture)


def train(mode,payload,now):
    with TemporaryDirectory() as tmp:
        child=Path(tmp)/"child.slie"
        cmd=["/usr/bin/time","-l",TRAINER,MODEL,child,"--epochs","20","--parent",PARENT,
             "--distill-last","16","--redirect"]
        if mode=="parallel":
            cmd.append("--parallel-replay")
        begin=now()
        run=subprocess.run(cmd,input=payload,text=True,capture_output=True,env=dict(os.environ,SLIE_THREADS="4"),
                           timeout=240,check=True)
        end=now()
        check(child.read_bytes()==(FIXTURE/"child.slie").read_bytes(),"changed adapter")
        return dict(begin=begin,end=end,report=dict(s.split("\t",1) for s in run.stdout.splitlines()),
                    digest=t.digest(child),memory=run.stderr)


async def measure(engine,public,tasks,ids,mode,payload):
    native=engine.tick
    submit=engine.submit
    connections,keys,starts,ticks={},{},[],[]
    system=public.removeprefix("<|im_start|>system\n").removesuffix("<|im_end|>\n")
    def now():
        return perf_counter_ns()-origin
    def record(**args):
        i=args["seed"]-1
        check(args["prompt"]==tasks[ids[i%len(ids)]] and args["max_tokens"]==quota(i),"wrong request")
        begin=now()
        key=submit(**args)
        keys[key]=i
        starts.append([i,begin,now()])
        return key
    def tick():
        begin=now()
        batch=native()
        end=now()
        state=engine.stats()
        ticks.append([begin,end,[[keys[e.id],e.token,e.piece.hex(),e.finish,e.cached_tokens,e.generated] for e in batch],
                      [state[k] for k in ("active","queued","resident","reserved")]])
        return batch
    async def send(i):
        task=ids[i%len(ids)]
        body=dict(model="qwen",temperature=0,seed=i+1,stream=True,stream_options=dict(include_usage=True),
                  max_tokens=quota(i),messages=[dict(role="system",content=system),
                  dict(role="user",content=f"Task {task:02d}. Count from 1 to 50, separated by commas.")])
        await asyncio.sleep(max(0,due(i,RATE)-now())/SECOND)
        sent=now()
        async with session.post(url+"/v1/chat/completions",json=body) as response:
            if response.status==429:
                error=await response.json()
                return dict(sent=sent,status=429,error=error,end=now())
            check(response.status==200,"unexpected HTTP status")
            return dict(sent=sent,status=200,**await read_stream(response,now))
    async def operate():
        if mode!="idle":
            await asyncio.sleep(max(0,SECOND-now())/SECOND)
            return await asyncio.to_thread(train,mode,payload,now)
    runner=web.AppRunner(create_app(engine,limit=LIMIT),access_log=None)
    await runner.setup()
    hits=engine.stats()["hits"]
    try:
        site=web.TCPSite(runner,"127.0.0.1",0)
        await site.start()
        url=f"http://127.0.0.1:{runner.addresses[0][1]}"
        with patch.object(engine,"submit",record),patch.object(engine,"tick",tick):
            async with client(24,connections)(timeout=ClientTimeout(total=60)) as session:
                origin=perf_counter_ns()
                async with asyncio.TaskGroup() as group:
                    clients=[group.create_task(send(i)) for i in range(TOTAL)]
                    work=group.create_task(operate())
                async with session.get(url+"/metrics") as response:
                    metrics=await response.json()
    finally:
        await runner.cleanup()
    return dict(mode=mode,hits=hits,requests=starts,ticks=ticks,clients=[q.result() for q in clients],
                metrics=metrics,connections=connections,work=work.result())


async def run(out):
    config=spec()
    check(os.environ.get("SLIE_THREADS")=="4","use four threads")
    out.mkdir(exist_ok=False,mode=0o700)
    (out/"plan.json").write_text(json.dumps(config))
    payload="".join(" ".join(map(str,row))+"\n" for row in encode(config["fixture"]))
    public,tasks=chat.prompts(LENGTH)
    with chat.Engine(MODEL,backend="metal",public_prefix=public,public_prefix_special=True,slots=SLOTS,
                     kv_bytes=SLOTS*chat.FORMATS["fp32"],kv_format="fp32",concurrency=chat.N) as engine:
        check(Path(engine._lib._name).samefile(LIB),"wrong engine")
        refs=chat.reference(engine,0,tasks,LENGTH)
        ids=[i for i,row in enumerate(refs) if len(row)==8]
        check(len(ids)>=8,"insufficient controls")
        (out/"reference.json").write_text(json.dumps(refs))
        for i,mode in enumerate(ORDER):
            data=await measure(engine,public,tasks,ids,mode,payload)
            (out/f"{i}.json").write_text(json.dumps(data,allow_nan=False))
            print(i,mode,data["metrics"]["accepted"],data["metrics"]["rejected"],flush=True)


if __name__=="__main__":
    asyncio.run(run(Path(sys.argv[1])))
