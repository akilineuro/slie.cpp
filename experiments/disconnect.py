"""Local SSE survivors behind a burst of active and queued disconnects."""
import argparse
import asyncio
import hashlib
import json
import statistics
from time import monotonic

import aiohttp
from aiohttp import web
from slie_cpp import Engine
from slie_cpp.server import create_app, DISPATCH

PUBLIC = " hello"*64
LONG = PUBLIC+" count from 1 to 500:\n1, 2, 3,"


async def read_stream(response):
    first = None
    pieces = []
    finish = usage = None
    async for line in response.content:
        if not line.strip():
            continue
        if line == b"data: [DONE]\n":
            if not (first and finish and usage):
                raise ValueError("incomplete stream")
            return first, monotonic(), (''.join(pieces), finish, usage)
        if not line.startswith(b"data: "):
            raise ValueError("malformed SSE")
        row = json.loads(line[6:])
        if row["choices"]:
            choice, = row["choices"]
            if choice["text"]:
                first = first or monotonic()
                pieces.append(choice["text"])
            if choice["finish_reason"]:
                finish = choice["finish_reason"]
        elif row["usage"]:
            usage = row["usage"]
    raise ValueError("missing DONE")


async def run(args,engine):
    cap = args.waiting + args.active + args.survivors
    app = create_app(engine, limit=cap)
    worker = app[DISPATCH]
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner,"127.0.0.1",0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=cap)) as client:
            async def open_stream(prompt,count):
                r = await client.post(url,json=dict(model="qwen",prompt=prompt,max_tokens=count,
                                      stream=True,stream_options=dict(include_usage=True)))
                if r.status != 200:
                    raise RuntimeError(await r.text())
                return r

            async def useful(i):
                prefix = PUBLIC if i%2==0 else " local"
                return await open_stream(prefix+f" {i}\ndef add(a, b):\n    return",6)

            def check_idle():
                stats = engine.stats()
                if (stats["active"] or stats["queued"] or stats["pending_prefill"]
                        or stats["resident"]!=64 or stats["reserved"]!=64 or worker.failed):
                    raise RuntimeError(stats)

            reference = [(await read_stream(await useful(i)))[2] for i in range(args.survivors)]
            check_idle()
            samples = []
            for _ in range(args.rounds):
                before = worker.cancelled
                drop = await asyncio.gather(*(open_stream(LONG,384) for _ in range(args.active)))
                for r in drop:
                    if not (await r.content.readline()).startswith(b"data: {"):
                        raise RuntimeError("expected active generation")
                for start in range(0,args.waiting,64):
                    drop.extend(await asyncio.gather(*(open_stream(LONG,384)
                                for _ in range(min(64,args.waiting-start)))))
                admitted = monotonic()
                keep = await asyncio.gather(*(useful(i) for i in range(args.survivors)))
                peak = await asyncio.to_thread(engine.stats)
                if peak["active"]!=args.active or peak["queued"]!=args.waiting+len(keep):
                    raise RuntimeError(f"unexpected burst shape {peak}")
                start = monotonic()
                for r in reversed(drop):
                    r.close()
                async def reclaimed():
                    while worker.cancelled-before < len(drop):
                        if worker.failed or not worker.running:
                            raise RuntimeError("missing disconnects")
                        await asyncio.sleep(.001)
                    return monotonic()
                released, rows = await asyncio.gather(reclaimed(),asyncio.gather(*(read_stream(r) for r in keep)))
                if [r[2] for r in rows]!=reference or worker.cancelled-before!=len(drop):
                    raise RuntimeError("survivors or cancellations diverged")
                check_idle()
                samples.append(dict(cleanup_ms=(released-start)*1000,
                                    first_ms=(min(r[0] for r in rows)-start)*1000,
                                    last_ms=(max(r[1] for r in rows)-start)*1000,
                                    offered_to_last_ms=(max(r[1] for r in rows)-admitted)*1000))
            return dict(backend=args.backend, active=args.active,waiting=args.waiting,
                        survivors=args.survivors, samples=samples,
                        median={k:statistics.median(s[k] for s in samples) for k in samples[0]},
                        digest=hashlib.sha256(json.dumps(reference,sort_keys=True).encode()).hexdigest())
    finally:
        await runner.cleanup()


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend",choices=["cpu","metal"],default="cpu")
    p.add_argument("--active",type=int,default=4)
    p.add_argument("--waiting",type=int,default=128)
    p.add_argument("--survivors",type=int,default=8)
    p.add_argument("--rounds",type=int,default=5)
    args = p.parse_args()
    if min(args.active,args.waiting,args.survivors,args.rounds)<1:
        p.error("positive sizes and rounds required")
    with Engine(args.model, backend=args.backend, public_prefix=PUBLIC, concurrency=args.active,
                queue_limit=args.waiting+args.survivors,slots=64+args.active*512) as engine:
        print(json.dumps(await asyncio.wait_for(run(args,engine),300)))


if __name__=="__main__":
    asyncio.run(main())
