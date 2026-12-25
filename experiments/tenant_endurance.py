"""Bounded loopback workload. Only aggregate server samples leave memory."""

import argparse
import asyncio
import json
import multiprocessing
import statistics
import subprocess
import time
from collections import Counter
from pathlib import Path

from aiohttp import ClientSession, ClientTimeout, TCPConnector
from aiohttp.test_utils import TestServer
from slie_cpp import Engine
from slie_cpp.access import BearerAccess, Principal, issue
from slie_cpp.evaluation.engine import sha
from slie_cpp.server import create_app

from experiments.tenant_soak import (
    PRIVATE,
    PUBLIC,
    USERS,
    WIDTH,
    reference,
    require,
    summary,
)

GAUGES = (
    "reserved",
    "resident",
    "active",
    "queued",
    "pending_prefill",
    "http_jobs",
    "dispatch_pending",
    "dispatch_running",
    "cancel_pending",
    "buffered_events",
)
IDLE = GAUGES[2:]


def server(pipe, model, opts, records):
    async def serve():
        with Engine(model, public_prefix=PUBLIC, **opts) as shared:
            app = create_app(
                shared, access=BearerAccess(records), tenant_limit=3, limit=WIDTH + 1
            )
            async with TestServer(
                app, host="127.0.0.1", handler_cancellation=True
            ) as host:
                pipe.send(str(host.make_url("/")))
                await asyncio.to_thread(pipe.recv)

    asyncio.run(serve())


def rss(pid):
    return (
        int(subprocess.check_output(["ps", "-p", str(pid), "-o", "rss="], timeout=4))
        * 1024
    )


def verify(stats, counts):
    require(stats["healthy"] and not stats["rejected"], "unhealthy or rejected")
    require(
        stats["resident"] == stats["reserved"] == 64
        and not any(stats[k] for k in IDLE),
        "not drained",
    )
    require(
        stats["accepted"] == counts["completed"] + counts["disconnected"],
        "request count",
    )
    require(
        stats["cancelled"] == stats["cancelled_decode"] == counts["disconnected"],
        "cancel count",
    )
    require(
        stats["hits"] == 64 * (stats["accepted"] - counts["private_only"]),
        "unexpected prefix hits",
    )


def memory(samples):
    drained = [r["rss"] for r in samples if r["idle"]]
    n = max(1, len(drained) // 4)
    early = statistics.median(drained[:n])
    late = statistics.median(drained[-n:])
    return {
        "sampled_peak": max(s["rss"] for s in samples),
        "drained_first_quarter_median": early,
        "drained_last_quarter_median": late,
        "median_change": late - early,
        "drained_final": drained[-1],
        "sampled_peaks": {k: max(s[k] for s in samples) for k in GAUGES},
    }


async def exercise(url, pid, keys, prompts, answers, seconds):
    def headers(index):
        return {"Authorization": "Bearer " + keys[index]}

    counts = Counter()
    durations = {"ordinary": [], "delayed": [], "reconnect": []}
    samples = []
    start = time.perf_counter()
    async with ClientSession(
        connector=TCPConnector(force_close=True), timeout=ClientTimeout(total=45)
    ) as client:

        async def sample(idle=False):
            async with client.get(url + "metrics", headers=headers(-1)) as res:
                require(res.status == 200, "operator metrics")
                s = await res.json()
            require(
                s["healthy"]
                and 64 <= s["reserved"] <= s["capacity"]
                and 64 <= s["resident"] <= s["capacity"],
                "cache bound",
            )
            require(
                s["http_jobs"] <= WIDTH + 1
                and s["buffered_events"] <= 64 * s["http_jobs"],
                "dispatcher bound",
            )
            if idle:
                verify(s, counts)
            samples.append(
                {
                    **{k: s[k] for k in GAUGES},
                    "idle": idle,
                    "rss": await asyncio.to_thread(rss, pid),
                    "elapsed": time.perf_counter() - start,
                }
            )
            return s

        async def poll():
            while True:
                await sample()
                await asyncio.sleep(0.12)

        async def open_request(user, prompt, stream, limit):
            body = {
                "model": "qwen",
                "prompt": prompt,
                "max_tokens": limit,
                "stream": stream,
            }
            if stream:
                body["stream_options"] = {"include_usage": True}
            res = await client.post(
                url + "v1/completions", headers=headers(user), json=body
            )
            if res.status != 200 or "no-store" not in res.headers.get(
                "Cache-Control", ""
            ):
                res.close()
                raise RuntimeError(f"unexpected admission {res.status}")
            return res

        async def complete(user, index, phase):
            then = time.perf_counter()
            streaming = phase != "ordinary"
            async with await open_request(user, prompts[index], streaming, 5) as res:
                if streaming:
                    chunks = []
                    async for line in res.content:
                        if line.strip() == b"data: [DONE]":
                            break
                        if line.startswith(b"data: "):
                            chunks.append(json.loads(line[6:]))
                            if phase == "delayed":
                                await asyncio.sleep(0.025)
                    else:
                        raise RuntimeError("missing end of stream")
                else:
                    chunks = [await res.json()]
            require(len({r["id"] for r in chunks}) == 1, "mixed stream")
            text = "".join(c["text"] for r in chunks for c in r["choices"])
            require(text == answers[index], "uncached output mismatch")
            hits = chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]
            private = index == USERS + 1
            require(hits == (0 if private else 64), "private hit")
            counts["completed"] += 1
            counts[phase] += 1
            counts["private_only"] += private
            counts["appended_private"] += index == USERS
            durations[phase].append((time.perf_counter() - then) * 1000)

        async def lane(slot, window):
            for i in range(6):
                i %= 3
                user = (window * WIDTH + slot + WIDTH * i + window // 3) % USERS
                if slot == 0 and i == 0:
                    res = await open_request(
                        user,
                        PUBLIC + "\n# Count up to 1000\n1, 2, 3, 4, 5, 6,",
                        True,
                        256,
                    )
                    try:
                        require(
                            (await res.content.readline()).startswith(b"data: "),
                            "missing token",
                        )
                        await asyncio.sleep(0.12)
                        require(not res.content.is_eof(), "stream already ended")
                    finally:
                        res.close()
                    counts["disconnected"] += 1
                    await complete(user, user, "reconnect")
                elif i == 2 and slot in (6, 7):
                    await complete(user, USERS + (slot + window) % 2, "ordinary")
                else:
                    await complete(user, user, "delayed" if i == 1 else "ordinary")

        window = 0
        while window < 4 or time.perf_counter() - start < seconds:
            async with asyncio.TaskGroup() as group:
                sampler = group.create_task(poll())
                await asyncio.gather(*(lane(i, window) for i in range(WIDTH)))
                sampler.cancel()
            async with asyncio.timeout(15):
                while True:
                    current = await sample()
                    if (
                        not any(current[k] for k in IDLE)
                        and current["reserved"] == 64
                        and current["cancelled"] == counts["disconnected"]
                    ):
                        break
                    await asyncio.sleep(0.05)
            final = await sample(True)
            window += 1
            if window % 10 == 0:
                print(
                    window,
                    round(time.perf_counter() - start, 2),
                    counts["completed"],
                    samples[-1]["rss"],
                    flush=True,
                )
        elapsed = time.perf_counter() - start
        measurement = memory(samples)
        await asyncio.sleep(1)
        final = await sample(True)
    require(max(s["queued"] for s in samples) > 0, "queue pressure not observed")
    return {
        "windows": window,
        "seconds": elapsed,
        "counts": dict(counts),
        "final": final,
        "memory_bytes": measurement,
        "cooldown_rss": samples[-1]["rss"],
        "latency_ms": {k: summary(v) for k, v in durations.items()},
        "samples": samples,
    }


def run(args):
    model = args.model
    digest = sha(model)
    opts = {
        "backend": args.backend,
        "concurrency": 4,
        "queue_limit": 8,
        "slots": 4096,
        "kv_format": "int4" if args.backend == "metal" else "fp32",
        "q8": args.backend == "cpu",
    }
    prompts = [
        PUBLIC
        + f"\n# Private example {i}\ndef get_{i}():\n    return {i}\n\nprint(get_{i}())\n# Output:"
        for i in range(USERS)
    ] + [PUBLIC + PRIVATE, PRIVATE]
    with Engine(model, **opts) as engine:
        answers = [reference(engine, p) for p in prompts]
    require(len(set(answers[:USERS])) == USERS, "indistinct controls")
    pairs = [issue(Principal(f"tenant{i % 4}", f"user{i}")) for i in range(USERS)]
    pairs.append(issue(Principal("operations", "monitor", "operator")))
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(
        target=server, args=(child, model, opts, [row for _, row in pairs])
    )
    proc.start()
    child.close()
    try:
        require(parent.poll(60), "server startup timed out")
        url = parent.recv()
        report = asyncio.run(
            exercise(
                url, proc.pid, [k for k, _ in pairs], prompts, answers, args.seconds
            )
        )
    finally:
        if proc.is_alive():
            try:
                parent.send("stop")
            except BrokenPipeError:
                pass
        proc.join(20)
        if proc.is_alive():
            proc.terminate()
            proc.join()
        parent.close()
    require(proc.exitcode == 0 and sha(model) == digest, "shutdown or model mismatch")
    report.update(model=digest, options=opts, users=USERS, tenants=4)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(report["memory_bytes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    parser.add_argument("--backend", choices=["cpu", "metal"], default="metal")
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    require(
        0 < args.seconds <= 3600 and not args.output.exists(),
        "invalid duration or existing report",
    )
    run(args)
