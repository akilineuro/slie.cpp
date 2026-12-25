"""Open-loop loopback traffic with separately scheduled abandoning clients."""
import argparse
import asyncio
import hashlib
import os
from contextlib import asynccontextmanager
import json
from pathlib import Path
import resource
import sys
from time import monotonic

import aiohttp
from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from experiments.disconnect import PUBLIC, LONG, read_stream
from slie_cpp import Engine
from slie_cpp.server import create_app, DISPATCH

TASKS = ("def add(a, b):\n    return","def absolute(x):\n    return",
         "def square(x):\n    return","def average(items):\n    return")
PREFILL = " document"*256+"\nnext:"


def workload(seconds,rate,extra):
    rows = [(i/rate,"keep",i%8) for i in range(rate*seconds)]
    if extra:
        rows.extend(((i+.5)/extra,("prefill","decode")[i%2],None) for i in range(extra*seconds))
    return sorted(rows)


def prompt(kind,index):
    if kind=="keep":
        return (PUBLIC if index%2==0 else " local")+"\n"+TASKS[index//2],8
    return (PREFILL if kind=="prefill" else LONG),128


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


class Probe:
    """Called only on the engine side of the dispatcher. No client text in logs."""
    def __init__(self,engine):
        self.engine = engine
        self.stats = engine.stats
        self.begin()

    def begin(self):
        self.rows = {}
        self.peak = dict(resident=0,reserved=0,queued=0,active=0,pending_prefill=0)
        self.start = monotonic()

    def sample(self):
        s = self.stats()
        if not 64<=s["resident"]<=s["reserved"]<=s["capacity"]:
            raise RuntimeError(s)
        for k in self.peak:
            self.peak[k] = max(self.peak[k],s[k])

    def submit(self,**args):
        key = self.engine.submit(**args)
        kind = {PREFILL:"prefill",LONG:"decode"}.get(args["prompt"],"keep")
        self.rows[key] = dict(kind=kind,submitted=monotonic()-self.start,generated=0)
        self.sample()
        return key

    def cancel(self,key):
        row = self.rows[key]
        pending = self.engine.prompt_progress()
        phase = "decode" if row["generated"] else "prefill" if key in pending else "queued"
        if not self.engine.cancel(key):
            raise RuntimeError("unknown cancellation")
        row.update(cancelled=monotonic()-self.start,phase=phase,progress=pending.get(key,0))
        return True

    def tick(self):
        events = self.engine.tick()
        for e in events:
            row = self.rows[e.id]
            if row["generated"]+1!=e.generated:
                raise RuntimeError("generation discontinuity")
            row.update(generated=e.generated,queue_ns=e.queue_ns,private=e.prompt_tokens-e.cached_tokens)
            if e.finish:
                row["finished"] = monotonic()-self.start
        self.sample()
        return events


@asynccontextmanager
async def solver_load(a):
    """Start only after reference generation. Bound and reap the synthetic child."""
    if not a.solver_threads:
        yield None
        return
    child = await asyncio.create_subprocess_exec(a.solver,"--load-seconds",str(a.seconds+1),
                stdout=asyncio.subprocess.PIPE,env={**os.environ,"SLIE_THREADS":str(a.solver_threads)})
    try:
        header = await child.stdout.readline()
        if (not header.startswith(f"threads {a.solver_threads},".encode())
                or await child.stdout.readline()!=b"ready\n"):
            raise RuntimeError("solver did not initialize")
        record = {}
        start = monotonic()
        yield record
        record["traffic_end"] = monotonic()-start
        raw,_ = await child.communicate()
        record["child_end"] = monotonic()-start
        times = [float(line.split()[1]) for line in raw.splitlines() if line.startswith(b"shared ")]
        if child.returncode or not times or sum(times)<a.seconds:
            raise RuntimeError("incomplete solver overlap")
        record["solves"] = len(times)
        record["solve_seconds"] = sum(times)
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


async def run(a,engine):
    probe = Probe(engine)
    app = create_app(probe,limit=a.active+a.queue)
    worker = app[DISPATCH]
    runner = web.AppRunner(app,handler_cancellation=True,access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner,"127.0.0.1",0)
        await site.start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as client:
            async def request(offset,kind,index):
                due = probe.start+offset
                await asyncio.sleep(max(0,due-monotonic()))
                text,count = prompt(kind,index)
                row = dict(offset=offset,kind=kind,index=index,sent=monotonic()-probe.start)
                async with client.post(url,json=dict(model="qwen",prompt=text,max_tokens=count,
                        stream=True,stream_options=dict(include_usage=True))) as response:
                    row.update(status=response.status,headers=monotonic()-probe.start)
                    if response.status==429:
                        await response.read()
                    elif response.status!=200:
                        raise RuntimeError(await response.text())
                    elif kind=="keep":
                        first,end,value = await read_stream(response)
                        row.update(first=first-probe.start,digest=digest(value),usage=value[2])
                    else:
                        if kind=="decode":
                            chunks = 0
                            async for line in response.content:
                                if line.startswith(b"data: {") and json.loads(line[6:])["choices"][0]["text"]:
                                    chunks += 1
                                    if chunks==2:
                                        break
                            if chunks!=2:
                                raise RuntimeError("missing decode text")
                        response.close()
                    row["end"] = monotonic()-probe.start
                    return row

            async def drain():
                for _ in range(1000):
                    if worker.failed:
                        raise RuntimeError("failed worker")
                    if not (worker.running or worker.jobs or worker.pending or worker.cancel_keys):
                        s = await asyncio.to_thread(engine.stats)
                        if (s["queued"] or s["active"] or s["pending_prefill"]
                                or s["resident"]!=64 or s["reserved"]!=64):
                            raise RuntimeError(s)
                        return s
                    await asyncio.sleep(.005)
                raise RuntimeError("failed to drain")

            refs = [(await request(0,"keep",i))["digest"] for i in range(8)]
            await drain()
            schedule = workload(a.seconds,a.rate,a.extra)
            async with solver_load(a) as load:
                probe.begin()
                rows = await asyncio.gather(*(request(*item) for item in schedule))
                final = await drain()
                elapsed = monotonic()-probe.start
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return dict(config=vars(a),solver_load=load,refs=refs,rows=rows,native=list(probe.rows.values()),
                        final=final,peak=probe.peak,elapsed=elapsed,
                        rss_bytes=peak if sys.platform=="darwin" else peak*1024)
    finally:
        await runner.cleanup()


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("--backend",choices=("cpu","metal"),default="metal")
    p.add_argument("--seconds",type=int,default=60)
    p.add_argument("--rate",type=int,default=8)
    p.add_argument("--extra",type=int,default=2)
    p.add_argument("--active",type=int,default=8)
    p.add_argument("--queue",type=int,default=16)
    p.add_argument("--solver-threads",type=int,default=0,
                   help="run the synthetic replay solver in a separate process, 0 disables")
    p.add_argument("--solver",default="build/slie-margin-bench")
    a = p.parse_args()
    if not 0<=a.solver_threads<=128 or (a.solver_threads and a.seconds>=600):
        p.error("invalid solver load or duration")
    if min(a.seconds,a.rate,a.active)<1 or min(a.queue,a.extra)<0:
        p.error("invalid traffic or capacity")
    with Engine(a.model,backend=a.backend,kv_format="bf16" if a.backend=="metal" else "fp32",
                slots=2112,concurrency=a.active,queue_limit=a.queue,public_prefix=PUBLIC,
                prefill_budget=64) as engine:
        print(json.dumps(asyncio.run(asyncio.wait_for(run(a,engine),a.seconds+120))))
