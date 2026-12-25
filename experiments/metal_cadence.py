"""Fixed-schedule Metal SSE arrivals, including client launch lag in the deadlines."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import aiohttp
from aiohttp import web

from http_load import Engine, Deployment, PUBLIC, TASKS, create_app, quantiles, rss, resource
from metal_wide_http import MODEL, digest

ROOT = Path("runs/metal-cadence-01")
COUNT = 96
SLOTS = 64*193
ORDER = [(0,0),(0,128),(50,128),(50,0)]
ORDER += ORDER[::-1]


async def workload(url, spacing):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=COUNT),
                                     timeout=aiohttp.ClientTimeout(total=90)) as client:
        async with client.post(url,json=dict(model="qwen",prompt="warm up",max_tokens=2)) as r:
            r.raise_for_status()
            await r.read()

        async def stream(i):
            due = start + i*spacing*1_000_000
            prefix = PUBLIC if i%2 == 0 else " example"*(1+(i*7)%32)
            body = dict(model="qwen",prompt=prefix+f" {i}\n{TASKS[i%len(TASKS)]}",
                        max_tokens=(4,8,12)[i%3],stream=True,stream_options={"include_usage":True})
            await asyncio.sleep(max(0,(due-time.monotonic_ns())/1e9))
            sent = time.monotonic_ns()
            tokens, times, pieces, done = None, [], [], False
            async with client.post(url,json=body) as response:
                response.raise_for_status()
                async for line in response.content:
                    if line == b"data: [DONE]\n":
                        done = True
                        break
                    if line.startswith(b"data: "):
                        chunk = json.loads(line[6:])
                        if chunk.get("usage"):
                            tokens = chunk["usage"]["completion_tokens"]
                        for choice in chunk["choices"]:
                            if choice["text"]:
                                times.append(time.monotonic_ns()-due)
                                pieces.append(choice["text"])
            if not done or not times or not tokens:
                raise RuntimeError("incomplete SSE response")
            return dict(index=i, launch=sent-due, visible=times, end=time.monotonic_ns()-due,
                        tokens=tokens, digest=hashlib.sha256("".join(pieces).encode()).hexdigest())

        start = time.monotonic_ns()
        return await asyncio.gather(*(stream(i) for i in range(COUNT)))


async def trial(spacing, budget):
    with Engine(MODEL, backend="metal", kv_format="bf16", public_prefix=PUBLIC,
                slots=SLOTS, concurrency=COUNT, queue_limit=0, prefill_budget=budget) as engine:
        deployment = Deployment(engine,"cadence")
        runner = web.AppRunner(create_app(deployment,limit=COUNT), access_log=None,
                               handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
            records = await workload(url,spacing)
            return dict(spacing=spacing,budget=budget,records=records,stats=deployment.stats(),
                        rss=rss(resource.RUSAGE_SELF))
        finally:
            await runner.cleanup()


def audit(rows):
    reference = None
    for row,(spacing,budget) in zip(rows,ORDER,strict=True):
        stats, records = row["stats"],row["records"]
        if not (row["spacing"]==spacing and row["budget"]==budget and len(records)==COUNT
                and stats["hits"]==COUNT//2*64 and stats["capacity"]==SLOTS
                and stats["resident"]==stats["reserved"]==64 and 0<stats["peak_active"]<=COUNT
                and not any(stats[k] for k in ("active","queued","pending_prefill","cancelled_decode",
                                               "cancelled_prefill","cancelled_queued"))):
            raise ValueError("workload or cache mismatch")
        gaps, first, end, replies = [], [], [], []
        for i,r in enumerate(records):
            times = r["visible"]
            stamps = [r["launch"],*times,r["end"]]
            if not (r["index"]==i and times and all(type(t) is int and t>=0 for t in stamps)
                    and stamps==sorted(stamps) and len(times)<=r["tokens"]<=(4,8,12)[i%3]
                    and len(bytes.fromhex(r["digest"]))==32):
                raise ValueError("invalid stream trace")
            first.append(times[0])
            end.append(r["end"])
            gaps.append(max((b-a for a,b in zip(times,times[1:])),default=0))
            replies.append((r["tokens"],r["digest"]))
        if reference is not None and replies!=reference:
            raise ValueError("changed outputs")
        reference = replies
        timely = [a<=500_000_000 and b<=1_500_000_000 for a,b in zip(first,end)]
        p95 = [quantiles([v/1e9 for v in values])["p95"] for values in
               (first,end,gaps,[r["launch"] for r in records])]
        elapsed = max(i*spacing/1000 + t/1e9 for i,t in enumerate(end))
        yield [spacing,budget,stats["peak_active"],*p95,sum(timely[::2]),sum(timely[1::2]),
               round(sum(n for n,_ in replies)/elapsed,2),round(row["rss"]/2**20,1)]


def inputs():
    paths = [__file__,"experiments/http_load.py","experiments/metal_wide_http.py",MODEL,
             os.environ["SLIE_LIBRARY"],"python/slie_cpp/server.py","python/slie_cpp/deployment.py",
             "python/slie_cpp/__init__.py"]
    return dict(threads=os.environ["SLIE_THREADS"],files={str(p):digest(p) for p in paths})


if __name__=="__main__":
    if sys.argv[1]=="child":
        print(json.dumps(asyncio.run(trial(*map(int,sys.argv[2:])))))
    elif sys.argv[1:] in (["run"],["audit"]):
        source = inputs()
        rows = []
        for i,(s,b) in enumerate(ORDER):
            path = ROOT/f"{i}.json"
            if sys.argv[1]=="run" and not path.exists():
                data = subprocess.check_output([sys.executable,__file__,"child",str(s),str(b)],timeout=120)
                with path.open("x") as f:
                    json.dump(dict(inputs=source,row=json.loads(data)),f,allow_nan=False)
            saved = json.loads(path.read_text())
            if saved["inputs"]!=source:
                raise ValueError("input mismatch")
            rows.append(saved["row"])
            print(*next(v for j,v in enumerate(audit(rows)) if j==i),flush=True)
        list(audit(rows))
    else:
        raise ValueError("expected run or audit")
