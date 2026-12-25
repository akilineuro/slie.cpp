"""Isolate waiting for a client connection during two in-flight controller cycles."""
import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

from aiohttp import ClientSession,TCPConnector,TraceConfig
import rollout_http as h
from rollout_http import check,p,chat,LENGTH,TOTAL

PAIRS=((12,8),(12,24),(16,24),(16,8))
ORDER=PAIRS+PAIRS[::-1]


def client(limit,records):
    config=TraceConfig()
    async def begin(session,ctx,params):
        if params.method=="POST":
            ctx.times=[perf_counter_ns(),None,None,None]
    async def queued(session,ctx,params):
        if hasattr(ctx,"times"):
            ctx.times[1]=perf_counter_ns()
    async def acquired(session,ctx,params):
        if hasattr(ctx,"times"):
            ctx.times[2]=perf_counter_ns()
    async def send(session,ctx,params):
        if hasattr(ctx,"times"):
            ctx.times[3]=perf_counter_ns()
            i=json.loads(params.chunk)["seed"]-1
            check(str(i) not in records,"duplicate upload")
            records[str(i)]=[None if t is None else t-ctx.times[0] for t in ctx.times]
    config.on_request_start.append(begin)
    config.on_connection_queued_start.append(queued)
    config.on_connection_queued_end.append(acquired)
    config.on_request_chunk_sent.append(send)
    return lambda **kwargs:ClientSession(connector=TCPConnector(limit=limit),trace_configs=[config],**kwargs)


async def run(out,lib):
    public,tasks=chat.prompts(LENGTH)
    slots=LENGTH+chat.N*64
    with p.Engine(p.MODEL,backend="metal",public_prefix=public,public_prefix_special=True,
                  slots=slots,kv_bytes=slots*p.FORMATS["fp32"],kv_format="fp32",concurrency=chat.N) as engine:
        check(Path(engine._lib._name).samefile(lib),"wrong library")
        ref=h.reference(engine,tasks,LENGTH)
        (out/"reference.json").write_text(json.dumps(ref))
        for i,(rate,limit) in enumerate(ORDER):
            records={}
            with (TemporaryDirectory() as tmp,patch.object(h,"RATE",rate),
                  patch.object(h,"TOTAL",rate*12),patch.object(h,"ClientSession",client(limit,records))):
                data=await h.measure(engine,ref,public,tasks,"update",Path(tmp))
            data.update(rate=rate,limit=limit,connections=records)
            (out/f"{i}.json").write_text(json.dumps(data,allow_nan=False))
            print(i,rate,limit,len(records),data["actions"],flush=True)


def main(mode,out):
    lib=Path("build/libslie_engine.dylib")
    spec=dict(order=ORDER,length=LENGTH,seconds=12,
        hashes={str(v):p.digest(v) for v in (p.MODEL,lib,"build/slie","build/slie-fit",
            __file__,h.__file__,p.__file__,chat.__file__,Path(__file__).with_name("rollout_paced.py"),
            "python/slie_cpp/server.py","python/slie_cpp/deployment.py","python/slie_cpp/__init__.py")})
    if mode=="run":
        out.mkdir(mode=0o700,exist_ok=False)
        (out/"plan.json").write_text(json.dumps(spec))
        asyncio.run(run(out,lib))
    elif mode=="audit":
        import audit_rollout_http as a
        import audit_rollout_connections as ac
        from audit_rollout_connections import summarize
        check(json.loads((out/"plan.json").read_text())==json.loads(json.dumps(spec)),"input drift")
        ref=json.loads((out/"reference.json").read_text())
        for i,(rate,limit) in enumerate(ORDER):
            result=json.loads((out/f"{i}.json").read_text())
            check((result["rate"],result["limit"],result["arm"])==(rate,limit,"update"),"changed order")
            with (patch.object(a,"RATE",rate),patch.object(a,"TOTAL",rate*12),
                  patch.object(ac,"TOTAL",rate*12)):
                print(i,rate,limit,{**a.audit(ref,result),**summarize(result)},flush=True)
    else:
        raise ValueError("mode")


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]))
