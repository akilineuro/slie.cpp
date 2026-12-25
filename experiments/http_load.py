"""Paired local SSE workloads with and without an isolated synthetic training process."""
import argparse
import asyncio
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import Deployment
from slie_cpp.server import create_app

PUBLIC = " hello" * 64
TASKS = ("def absolute(x):\n    return", "a list of squares: 1, 4, 9,", "The answer is",
         "def add(a, b):\n    return", "class Vector:\n    def __init__", "東京, London, Paris,")


def rss(who):
    peak = resource.getrusage(who).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def quantiles(values):
    ordered = sorted(values)
    return {key: round(ordered[math.ceil(len(values)*p)-1]*1000, 2)
            for key, p in (("p50", .5), ("p95", .95), ("p99", .99), ("max", 1.0))}


def fit_input(args):
    # Only fixed synthetic text unrelated to client prompts. Never use service logs.
    lines = []
    for i in range(8):
        text = f"def placeholder_{i}():\n    return False"
        ids = subprocess.check_output([args.build/"slie","tokenize",args.model,text]).split()
        lines.append(b" ".join([str(len(ids)-1).encode(), *ids])+b"\n")
    return b"".join(lines)


async def load(args, endpoint, server, trainer, start):
    results = []
    samples = []
    done = asyncio.Event()
    # Avoid silently queueing at aiohttp's default connection limit.
    connector = aiohttp.TCPConnector(limit=args.clients)
    async with aiohttp.ClientSession(connector=connector, timeout=aiohttp.ClientTimeout(total=180)) as client:
        async def sample():
            while not done.is_set():
                current = await asyncio.to_thread(server.stats)
                if not current["resident"] <= current["reserved"] <= current["capacity"]:
                    raise RuntimeError("KV budget exceeded")
                samples.append((time.monotonic()-start,current))
                await asyncio.sleep(.05)

        async def run_worker(i):
            for turn in range(args.rounds):
                j = turn * args.clients + i
                # Half of requests reuse the trusted prefix. The rest have distinct contexts.
                task = TASKS[(turn+i)%len(TASKS)]
                prompt = (PUBLIC if j%2 == 0 else " example"*(1+(j*7)%32)) + f" {j}\n{task}"
                body = dict(model="qwen", prompt=prompt, max_tokens=(4,8,12)[j%3], stream=True,
                            stream_options={"include_usage":True})
                t0 = time.monotonic()
                first = None
                payload = []
                count = None
                finished = False
                async with client.post(endpoint,json=body) as response:
                    if response.status != 200:
                        raise RuntimeError(f"unexpected HTTP {response.status}")
                    async for line in response.content:
                        if line == b"data: [DONE]\n":
                            finished = True
                            break
                        if not line.startswith(b"data: "):
                            continue
                        chunk = json.loads(line[6:])
                        if chunk.get("usage"):
                            count = chunk["usage"]["completion_tokens"]
                        for choice in chunk["choices"]:
                            if first is None:
                                first = time.monotonic()
                            payload.append(choice["text"])
                if not finished or first is None or not count:
                    raise RuntimeError("incomplete response")
                end = time.monotonic()
                results.append((j,t0-start,first-t0,end-t0,count,"".join(payload)))

        monitor = asyncio.create_task(sample())
        try:
            await asyncio.gather(*(run_worker(i) for i in range(args.clients)))
        finally:
            done.set()
            await monitor
    elapsed = time.monotonic()-start
    train_time, updates = await trainer if trainer else (0, 0)
    s = server.stats()
    if s["active"] or s["queued"] or s["reserved"] != 64 or s["resident"] != 64:
        raise RuntimeError("requests or private pages survived load")
    payload = [(j,n,text) for j,_,_,_,n,text in sorted(results)]
    ttft = [row[2] for row in results]
    overlap = [row[2] for row in results if row[1] < train_time]
    if len(results) != args.clients * args.rounds:
        raise RuntimeError("missing responses")
    qualifying = sum(first*1000 <= args.first_ms and total*1000 <= args.complete_ms
                     for _,_,first,total,_,_ in results)
    return dict(active_limit=args.active, queue_limit=args.queue,
                first_budget_ms=args.first_ms, completion_budget_ms=args.complete_ms,
                within_budget=qualifying, within_budget_per_second=round(qualifying/elapsed,2),
                backend=args.backend, kv_format=args.kv_format, trainer_epochs=args.epochs if trainer else 0,
                requests=len(results), clients=args.clients, seconds=round(elapsed,3),
                training_seconds=round(train_time,3), training_steps=updates, started_during_training=len(overlap),
                completed_during_training=sum(row[1]+row[3] <= train_time for row in results),
                first_event_ms=quantiles(ttft), complete_ms=quantiles([r[3] for r in results]),
                first_event_during_training_ms=quantiles(overlap) if overlap else None,
                decoded_tokens_per_second=round(sum(r[4] for r in results)/elapsed,2),
                response_digest=hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
                sampled_peak_resident=max(s["resident"] for _,s in samples),
                sampled_peak_reserved=max(s["reserved"] for _,s in samples),
                sampled_peak_queued=max(s["queued"] for _,s in samples),
                process_peak_rss_bytes=rss(resource.RUSAGE_SELF),
                child_peak_rss_bytes=rss(resource.RUSAGE_CHILDREN), final=s)


async def trial(args, payload):
    with Engine(args.model, backend=args.backend, kv_format=args.kv_format, public_prefix=PUBLIC,
                slots=args.slots, concurrency=args.active, queue_limit=args.queue) as engine, \
            tempfile.TemporaryDirectory() as tmp:
        server = Deployment(engine, "benchmark")
        runner = web.AppRunner(create_app(server,limit=args.active+args.queue), access_log=None,
                               handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            endpoint = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
            # Warm scheduler and GPU-independent CPU thread pool equally.
            async with aiohttp.ClientSession() as client:
                async with client.post(endpoint,json=dict(model="qwen",prompt="warm up",max_tokens=2)) as r:
                    r.raise_for_status()
                    await r.read()
            start = time.monotonic()
            async def fit():
                proc = await asyncio.create_subprocess_exec(args.build/"slie-fit",args.model,
                    Path(tmp)/"transient.slie","--epochs",str(args.epochs),stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,env={**os.environ,"SLIE_THREADS":"1"})
                try:
                    summary, _ = await proc.communicate(payload)
                    if proc.returncode:
                        raise RuntimeError("training child failed")
                    fields = dict(line.split("\t",1) for line in summary.decode().splitlines())
                    return time.monotonic()-start, int(fields["steps"])
                finally:
                    if proc.returncode is None:
                        proc.kill()
                        await proc.wait()
            child = asyncio.create_task(fit()) if payload else None
            try:
                return await load(args, endpoint, server, child, start)
            finally:
                if child and not child.done():
                    child.cancel()
                    await asyncio.gather(child,return_exceptions=True)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--clients",type=int,default=24)
    parser.add_argument("--active", type=int, help="native concurrent sequences, defaults to min(clients, 64)")
    parser.add_argument("--queue", type=int, default=128, help="native waiting request limit")
    parser.add_argument("--first-ms", type=float, default=500, help="first event latency budget")
    parser.add_argument("--complete-ms", type=float, default=1500, help="completion latency budget")
    parser.add_argument("--rounds",type=int,default=6)
    parser.add_argument("--backend",choices=["cpu","metal"],default="cpu")
    parser.add_argument("--kv-format",choices=["fp32","bf16","int8","int4"],default="fp32")
    parser.add_argument("--slots",type=int,default=1024)
    parser.add_argument("--epochs",type=int,default=48)
    parser.add_argument("--condition",choices=["baseline","training"])
    args = parser.parse_args()
    if args.active is None:
        args.active = min(args.clients,64)
    if not (1 <= args.active < 2**31 and 0 <= args.queue <= 65536):
        parser.error("invalid engine concurrency or queue limit")
    if not (1 <= args.clients <= args.active + args.queue and 1 <= args.rounds <= 100):
        parser.error("clients must fit active + queue and rounds must be in 1..100")
    if not 0 < args.first_ms <= args.complete_ms < math.inf:
        parser.error("require finite positive latency budgets with first <= completion")
    if not 1 <= args.epochs <= 100 or args.slots < 128:
        parser.error("expected 1 to 100 epochs and at least 128 slots")
    if args.condition:
        payload = sys.stdin.buffer.read() if args.condition == "training" else None
        if args.condition == "training" and not payload:
            parser.error("run the paired benchmark without --condition")
        print(json.dumps(asyncio.run(trial(args,payload))))
    else:
        data = fit_input(args)
        rows = {}
        for condition in ("baseline","training"):
            result = subprocess.check_output([sys.executable, __file__, *sys.argv[1:], "--condition",condition],
                                             input=data if condition=="training" else b"")
            rows[condition] = json.loads(result)
            print(json.dumps({condition:rows[condition]}),flush=True)
        if rows["baseline"]["response_digest"] != rows["training"]["response_digest"]:
            raise SystemExit("output changed under load")
        if not rows["training"]["started_during_training"]:
            raise SystemExit("no overlap")
