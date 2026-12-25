"""Rate-controlled loopback SSE benchmark with explicit overload accounting."""
import argparse
import asyncio
import codecs
import hashlib
import json
import math
import os
import platform
from pathlib import Path
import sys
import time
from contextlib import ExitStack, contextmanager

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.arrival_clock import burst_size, scheduled
from experiments.http_load import Deployment, Engine, PUBLIC, TASKS, quantiles
from slie_cpp.server import _worker_app, local_engines


class WriteTrace:
    """Benchmark-only timestamps for visible SSE writes, indexed by synthetic request."""
    def __init__(self):
        self.indices = None
        self.events = {}

    def __call__(self, prompt):
        if self.indices is None:
            return None
        index = self.indices[prompt]
        if index in self.events:
            raise ValueError("duplicate write stream")
        events = self.events[index] = []
        return lambda token, when: events.append((token, when-self.start))


class TickTrace:
    """Synthetic benchmark only. Store job indices and timings, never text or token IDs."""
    def __init__(self,worker,indices,backend):
        self.indices = indices
        self.jobs = {}
        self.progress = {}
        self.submitted = {}
        self.ticks = []
        self.processed = worker.engine.stats()["processed"]
        self.gpu = worker.engine.metal_command_times(True,detail=True) if backend == "metal" else None

    def submit(self,key,prompt):
        self.submitted[key] = time.monotonic()-self.start
        self.jobs[key] = self.indices[prompt],codecs.getincrementaldecoder("utf-8")("replace")

    def record(self,worker,begin,end,events):
        processed = worker.engine.stats()["processed"]
        counters = {}
        if self.gpu is not None:
            gpu = worker.engine.metal_command_times(True,detail=True)
            keys = ("commands","gpu_ns","missing","submit_ns","wake_ns","invalid","overlap","outside")
            counters = {k:x-y for k,x,y in zip(keys,gpu,self.gpu,strict=True)}
            self.gpu = gpu
        work = processed-self.processed
        self.processed = processed
        progress = worker.engine.prompt_progress()
        first = []
        for e in events:
            if e.generated == 1:
                progress[e.id] = e.prompt_tokens-e.cached_tokens
                first.append((self.jobs[e.id][0], self.submitted.pop(e.id), e.queue_ns, e.active_ns))
        chunks = []
        for key, done in progress.items():
            previous = self.progress.get(key, 0)
            if done < previous:
                raise ValueError("prompt progress regressed")
            if done > previous:
                chunks.append((self.jobs[key][0],done-previous))
        self.progress = {k:v for k,v in progress.items() if k in self.submitted}
        emitted = []
        decode = 0
        for e in events:
            index,decoder = self.jobs[e.id]
            visible = bool(decoder.decode(e.piece, final=bool(e.finish)))
            emitted.append((index,e.generated,visible))
            decode += e.generated > 1
            if e.finish:
                del self.jobs[e.id]
        if sum(n for _,n in chunks) != work-decode:
            raise ValueError("prompt work disagreement")
        self.ticks.append(dict(chunks=chunks,first=first,begin=begin-self.start,end=end-self.start,prefill=work-decode,
                               decode=decode,events=emitted,**counters))
        if worker.engine._tick_return_clock is not None:
            self.ticks[-1]["native_return"] = worker.engine._tick_return_time-self.start


class TimedDeployment(Deployment):
    def __init__(self, engines):
        super().__init__(engines[0], "synthetic-arrivals", replicas=engines[1:])
        for worker in self.workers:
            worker.first = {}
            worker.timings = []
            worker.trace = None

    def _submit_on(self,worker,prompt,*args,**kwargs):
        key = super()._submit_on(worker,prompt,*args,**kwargs)
        if worker.trace is not None:
            worker.trace.submit(key,prompt)
        return key

    def _tick_on(self, worker):
        if worker.trace is not None:
            begin = time.monotonic()
        events = super()._tick_on(worker)
        if worker.trace is not None:
            worker.trace.record(worker,begin,time.monotonic(),events)
        for event in events:
            if event.queue_ns is None or event.active_ns is None:
                raise RuntimeError("rebuild slie_engine for request timings")
            if event.generated == 1:
                worker.first[event.id] = (event.queue_ns, event.active_ns)
            if event.finish:
                queue, first = worker.first.pop(event.id)
                if queue != event.queue_ns or first > event.active_ns:
                    raise RuntimeError("nonmonotonic native timing")
                worker.timings.append((queue/1e9, first/1e9, (event.active_ns-first)/1e9))
        return events


def long_prompt(i):
    # Alternate public and private long prompts, independent of output cap.
    return i%8 in (0,5)


def workload(i, mixed=False, max_tokens=None):
    prefix = PUBLIC if i%2 == 0 else " example"*(1+(i*7)%32)
    if mixed and long_prompt(i):
        prefix += " token"*256
    return dict(model="qwen", prompt=prefix+f" {i}\n"+TASKS[i%len(TASKS)],
                max_tokens=max_tokens if max_tokens is not None else (4,8,12)[i%3], stream=True, stream_options={"include_usage": True})


async def request(client, endpoint, i, due, mixed=False, max_tokens=None):
    lag = time.monotonic()-due
    first = count = finish = None
    text, visible = [], []
    async with client.post(endpoint, json=workload(i,mixed,max_tokens)) as response:
        if response.status == 429:
            if (await response.json())["error"]["type"] != "rate_limit_error":
                raise RuntimeError("unrecognized rejection")
            return dict(id=i, lag=lag, status=429, elapsed=time.monotonic()-due)
        if response.status != 200:
            raise RuntimeError(f"unexpected HTTP {response.status}")
        async for line in response.content:
            if line == b"data: [DONE]\n":
                break
            if line.startswith(b"data: "):
                chunk = json.loads(line[6:])
                if chunk.get("usage"):
                    usage = chunk["usage"]
                    count = usage["completion_tokens"]
                    prompt_tokens = usage["prompt_tokens"]
                    cached = usage["prompt_tokens_details"]["cached_tokens"]
                for choice in chunk["choices"]:
                    now = time.monotonic()-due
                    if first is None:
                        first = now
                    if choice["text"]:
                        visible.append(now)
                    text.append(choice["text"])
                    finish = choice["finish_reason"]
        else:
            raise RuntimeError("missing stream terminator")
    if first is None or not count or finish not in ("length","stop"):
        raise RuntimeError("incomplete generation")
    return dict(id=i, lag=lag, status=200, elapsed=time.monotonic()-due, first=first, visible=visible,
                prompt_tokens=prompt_tokens, cached=cached, count=count, digest=hashlib.sha256("".join(text).encode()).hexdigest())


def gaps(row):
    # The terminal empty SSE choice and usage are not visible output.
    times = row.get("visible")
    if not isinstance(times, list) or any(type(t) not in (int, float) for t in times):
        raise ValueError("missing or malformed visible event times")
    if "digest" in row and (not times) != (row["digest"] == hashlib.sha256(b"").hexdigest()):
        raise ValueError("visible event coverage differs from text")
    if (len(times) > row["count"] or (times and times[0] != row["first"]) or
            any(not row["lag"] <= t <= row["elapsed"] for t in times)):
        raise ValueError("invalid visible event time")
    intervals = [b-a for a,b in zip(times, times[1:])]
    if any(dt < 0 for dt in intervals):
        raise ValueError("out-of-order visible events")
    return intervals


def on_time(row, config):
    return (row["first"]*1000 <= config["first_ms"] and
            row["elapsed"]*1000 <= config["complete_ms"] and
            (config.get("gap_ms") is None or
             max(gaps(row), default=0)*1000 <= config["gap_ms"]))


def summarize(args, rows, timings, elapsed):
    if [r["id"] for r in rows] != list(range(args.requests)) or any(
            r["status"] not in (200,429) for r in rows):
        raise ValueError("request accounting mismatch")
    good = [r for r in rows if r["status"] == 200]
    if not good or len(timings) != len(good):
        raise ValueError("missing completed request timings")
    config = vars(args)
    burst_size(config, len(rows))
    extra = {}
    if "gap_ms" in config:
        limit = args.gap_ms
        if limit is not None and not 0 < limit < math.inf:
            raise ValueError("invalid gap deadline")
        intervals = [gaps(r) for r in good]
        pooled = [dt for group in intervals for dt in group]
        worst = [max(group) for group in intervals if group]
        extra = dict(gaps=len(pooled), streams_with_gaps=len(worst),
                     gap_ms=quantiles(pooled) if pooled else None,
                     worst_gap_ms=quantiles(worst) if worst else None,
                     gap_misses=sum(dt*1000 > limit for dt in worst) if limit is not None else None)
    within = sum(on_time(r, config) for r in good)
    # Charge the full offered window and any backlog left after it.
    duration = max(elapsed, args.requests/args.rate)
    wait, prefill, decode = zip(*timings)
    return dict(offered=args.requests, completed=len(good), rejected=len(rows)-len(good),
                late=len(good)-within, on_time=within, on_time_per_second=round(within/duration,2),
                drain_seconds=round(duration-args.requests/args.rate,3),
                tokens_per_second=round(sum(r["count"] for r in good)/duration,2),
                launch_lag_ms=quantiles([r["lag"] for r in rows]),
                first_ms=quantiles([r["first"] for r in good]),
                completion_ms=quantiles([r["elapsed"] for r in good]),
                queue_ms=quantiles(wait), active_to_first_ms=quantiles(prefill),
                remaining_decode_ms=quantiles(decode), **extra)


async def measure(args, servers, endpoint, writes=None):
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0),
                                     timeout=aiohttp.ClientTimeout(total=120)) as client:
        probes = [await request(client,endpoint,0,time.monotonic()) for _ in servers]
        probe = probes[0]
        if (any(p["status"] != 200 or p["digest"] != probe["digest"] for p in probes)
                or any(len(s.timings) != 1 for s in servers)):
            raise RuntimeError("inconsistent warmup")
        for server in servers:
            server.timings.clear()
        if args.trace_ticks:
            indices = {workload(i,args.mixed,args.max_tokens)["prompt"]:i for i in range(args.requests)}
            for worker in servers:
                worker.trace = TickTrace(worker,indices,args.backend)
        jobs = []
        start = time.monotonic()
        if args.trace_ticks:
            for worker in servers:
                worker.trace.start = start
                if writes is not None:
                    worker.engine._tick_return_clock = time.monotonic
            if writes is not None:
                writes.start, writes.indices = start, indices
        try:
            config = vars(args)
            width = burst_size(config, args.requests)
            for begin in range(0, args.requests, width):
                due = start + scheduled(begin, config)
                await asyncio.sleep(max(0, due-time.monotonic()))
                for i in range(begin, begin+width):
                    jobs.append(asyncio.create_task(request(client, endpoint, i, due, args.mixed, args.max_tokens)))
            rows = await asyncio.gather(*jobs)
            elapsed = time.monotonic()-start
        finally:
            for task in jobs:
                task.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            if writes is not None:
                writes.indices = None
                for worker in servers:
                    worker.engine._tick_return_clock = None
        measured = [t for s in servers for t in s.timings]
        summary = summarize(args, rows, measured, elapsed)
        counts = [len(s.timings) for s in servers]
        extra = {}
        if writes is not None:
            if set(writes.events) != {row["id"] for row in rows if row["status"] == 200}:
                raise ValueError("write trace coverage")
            for row in rows:
                if row["status"] == 200:
                    row["writes"] = writes.events[row["id"]]
        if args.trace_ticks:
            extra["ticks"] = [worker.trace.ticks for worker in servers]
            for worker in servers:
                if worker.trace.jobs or worker.trace.submitted or worker.trace.progress:
                    raise RuntimeError("undrained tick trace")
                worker.trace = None
                if args.backend == "metal":
                    worker.engine.metal_profile(False)
        for _ in servers:
            recovery = await request(client, endpoint, 0, time.monotonic())
            if any(probe[k] != recovery.get(k) for k in ("status","count","digest")):
                raise RuntimeError("recovery probe changed")
        states = [s.stats() for s in servers]
        for server,stats,n in zip(servers,states,counts):
            if (server.first or stats["active"] or stats["queued"] or len(server.timings)!=n+1 or
                    stats["resident"] != 64 or stats["reserved"] != 64):
                raise RuntimeError("worker recovery failed")
        return dict(config=vars(args), summary=summary, final=states[0] if len(states)==1 else states,
                    per_worker=counts, rows=rows, elapsed=elapsed, timing_seconds=measured, **extra)


@contextmanager
def benchmark_workers(args):
    options = dict(backend=args.backend,kv_format=args.kv_format,public_prefix=PUBLIC,
                   slots=args.slots,concurrency=args.active,queue_limit=args.queue, pending_limit=getattr(args,"pending_limit",0),
                   max_bypasses=args.max_bypasses, prompt_lead_us=getattr(args,"prompt_lead_us",0), metal_backfill=getattr(args,"metal_backfill",False),
                   metal_prefill_pages=args.metal_prefill_pages, metal_join_pages=args.metal_join_pages,
                    prefer_short_prompts=getattr(args,"prefer_short_prompts",False),
                    mixed_target=getattr(args,"mixed_target",0),
                    decode_reserve=getattr(args,"decode_reserve",0),
                    decode_prefill_budget=args.decode_prefill_budget, prefill_budget=args.prefill_budget)
    with ExitStack() as stack:
        if args.independent:
            engines = [stack.enter_context(Engine(args.model,**options)) for _ in range(args.replicas)]
        else:
            engines = stack.enter_context(local_engines(args.model,args.replicas,**options))
        if any(engines[0].shares_model(e) == args.independent for e in engines[1:]):
            raise RuntimeError("unexpected weight sharing")
        yield engines


def provenance(model, library):
    def digest(path):
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    # Python changes can affect routing and dispatch even with identical C++.
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__).resolve(), root/"experiments"/"arrival_clock.py",
             root/"experiments"/"http_load.py", *sorted((root/"python"/"slie_cpp").glob("*.py"))]
    sources = {str(p.relative_to(root)): digest(p) for p in paths}
    code = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    return dict(model_sha256=digest(model), engine_sha256=digest(library), schema=2, serving_sha256=code,
                threads=os.environ.get("SLIE_THREADS"), neon_disabled="SLIE_DISABLE_NEON" in os.environ,
                machine=platform.machine(),
                system=platform.system(), release=platform.release(), python=platform.python_version())


def peak_rss_bytes():
    # ru_maxrss is a process high-water mark. Each CLI run uses a fresh process.
    if sys.platform not in ("darwin", "linux"):
        return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss if sys.platform == "darwin" else rss * 1024


async def run(args):
    with benchmark_workers(args) as engines:
        build = provenance(args.model, engines[0]._lib._name)
        groups = [[e] for e in engines] if args.independent else [engines]
        servers = [w for group in groups for w in TimedDeployment(group).workers]
        writes = WriteTrace() if args.trace_delivery else None
        runner = web.AppRunner(_worker_app(servers,"qwen",args.active+args.queue,write_observer=writes,
                                           routing_weight=args.routing_weight),
                               access_log=None, handler_cancellation=True)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            result = await measure(args,servers,f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions",writes)
            result["build"] = build
            result["peak_rss_bytes"] = peak_rss_bytes()
            return result
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/qwen.gguf")
    parser.add_argument("--backend", choices=["metal","cpu"], default="metal")
    parser.add_argument("--kv-format", choices=["fp32","bf16","int8","int4"], default="bf16")
    parser.add_argument("--independent", action="store_true", help="load separate weights for comparison")
    parser.add_argument("--routing-weight", type=int, default=0)
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--active", type=int, default=32)
    parser.add_argument("--queue", type=int, default=32)
    parser.add_argument("--slots", type=int, default=4160)
    parser.add_argument("--prompt-lead-us", type=int, default=argparse.SUPPRESS,
                        help="queue priority per extra private prompt page in microseconds (requires --max-bypasses)")
    parser.add_argument("--pending-limit", type=int, default=argparse.SUPPRESS,
                        help="maximum pending private prompt tokens per worker (zero disables)")
    parser.add_argument("--max-bypasses", type=int, default=0,
                        help="later admissions allowed past each waiting request (0 keeps FIFO)")
    parser.add_argument("--metal-backfill", action="store_true",default=argparse.SUPPRESS,
                        help="use spare Metal prompt budget for later active chunks")
    parser.add_argument("--metal-join-pages", action="store_true",
                        help="experimentally combine intermediate pages with tiled Metal prompts")
    parser.add_argument("--metal-prefill-pages", type=int, choices=range(1,5),
                        help="whole pages per lone Metal prompt tick (default 1)")
    parser.add_argument("--prefer-short-prompts", action="store_true", default=argparse.SUPPRESS,
                        help="CPU only, finish short prompts early when sharing prompt work with long inputs")
    parser.add_argument("--mixed-target", type=int, default=0,
                        help="CPU target for prompt plus decode positions in mixed ticks (2..64, 0 disables)")
    parser.add_argument("--decode-reserve", type=int, default=0,
                        help="protect 1..63 decode positions above 64 active CPU requests (0 disables)")
    parser.add_argument("--decode-prefill-budget", type=int, default=0,
                        help="extra prompt cap while streams decode (0 disables)")
    parser.add_argument("--prefill-budget", type=int, default=0)
    parser.add_argument("--burst", type=int, default=argparse.SUPPRESS,
                        help="launch this many simultaneous arrivals per period at the same mean rate")
    parser.add_argument("--requests", type=int, default=240)
    parser.add_argument("--trace-delivery", action="store_true",
                        help="also time native returns and visible SSE writes (requires --trace-ticks)")
    parser.add_argument("--trace-ticks", action="store_true", help="record worker prefill, decode and timing data on CPU or Metal")
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--max-tokens", type=int, help="fixed output cap instead of cycling 4, 8, 12")
    parser.add_argument("--gap-ms", type=float, help="maximum pause between nonempty text chunks")
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--first-ms", type=float, default=500)
    parser.add_argument("--complete-ms", type=float, default=1500)
    args = parser.parse_args()
    try:
        burst_size(vars(args), args.requests)
    except ValueError as error:
        parser.error(str(error))
    if not 0 <= getattr(args,"pending_limit",0) < 2**64:
        parser.error("--pending-limit must be uint64")
    lead=getattr(args,"prompt_lead_us",0)
    if not 0<=lead<2**32 or (lead and not args.max_bypasses):
        parser.error("--prompt-lead-us must be uint32 and requires positive --max-bypasses when enabled")
    if args.trace_delivery and not args.trace_ticks:
        parser.error("--trace-delivery requires --trace-ticks")
    if not (0 < args.rate < math.inf and 1 <= args.replicas and 1 <= args.requests and 1 <= args.active < 2**31
            and (args.max_tokens is None or 1 <= args.max_tokens <= 2**32-1)
            and (args.gap_ms is None or 0 < args.gap_ms < math.inf)
            and 0 <= args.max_bypasses < 2**32
            and 0 <= args.queue <= 65536 and 0 < args.first_ms <= args.complete_ms < math.inf):
        parser.error("invalid load or latency settings")
    print(json.dumps(asyncio.run(run(args))))
