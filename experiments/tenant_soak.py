"""Synthetic loopback soak. Do not save credentials, prompts or generated text."""

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.access import BearerAccess, Principal, issue
from slie_cpp.evaluation.engine import sha
from slie_cpp.server import _worker_app, local_engines

PUBLIC = " hello" * 64
PRIVATE = " world" * 65
USERS = 24
WIDTH = 8
LIMIT = 3


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def reference(engine, prompt):
    key = engine.submit(prompt, 5)
    out = bytearray()
    for _ in range(256):
        for event in engine.tick():
            require(
                event.id == key and event.cached_tokens == 0, "reference not isolated"
            )
            out.extend(event.piece)
            if event.finish:
                return out.decode(errors="replace")
    raise RuntimeError("stalled reference")


def summary(values):
    ordered = sorted(values)
    return {
        f"p{q}": round(ordered[math.ceil(len(values) * q / 100) - 1], 2)
        for q in (50, 95, 99)
    }


def reconcile(rows, refused, cancelled, stats):
    workers = stats.get("workers", [stats])
    public = 64 * len(workers)
    expected = {
        "accepted": len(rows) + cancelled,
        "cancelled": cancelled,
        "rejected_tenant": refused["tenant"],
        "rejected_dispatch": refused["dispatch"],
        "rejected": sum(refused.values()),
        "hits": sum(r["hits"] for r in rows) + 64 * cancelled,
        "reserved": public,
        "resident": public,
        "active": 0,
        "queued": 0,
        "pending_prefill": 0,
    }
    for key, value in expected.items():
        require(stats[key] == value, f"{key}: server {stats[key]}, client {value}")
    require(
        sum(stats["cancelled_" + k] for k in ("queued", "prefill", "decode"))
        == cancelled,
        "native cancellations",
    )
    for worker in workers:
        require(
            worker["healthy"] and 1 < worker["peak_active"] <= WIDTH // len(workers),
            "worker health",
        )
        require(worker["reserved"] == worker["resident"] == 64, "replica did not drain")
        require(
            worker["active"] == worker["queued"] == worker["pending_prefill"] == 0,
            "leftover work",
        )
    if len(workers) > 1:
        for key in ("accepted", "cancelled", "hits", "batches", "processed"):
            require(
                stats[key] == sum(w[key] for w in workers), "incorrect replica total"
            )


def verify_idle(stats, disconnected):
    for worker in stats.get("workers", [stats]):
        for field in ("http_jobs", "dispatch_pending", "dispatch_running",
                      "cancel_pending", "buffered_events"):
            require(worker[field] == 0, f"undrained {field}")
    require(stats["cancelled_decode"] == disconnected, "wrong disconnect stage")


def workload(name):
    if name == "stories":
        # BOS and 63 pieces fill one shared page. Keep room for decode in 128.
        prefix = "Once upon a time " * 15 + "in the forest"
        subjects = (
            "cat dog girl boy bird tree car frog king queen baby bear "
            "tiger horse mouse duck train butterfly apple fish dragon princess lion rabbit"
        ).split()
        require(len(subjects) == USERS, "story workload size")
        prompts = [prefix + " there was a little " + noun for noun in subjects]
        return prefix, prompts + [prefix + " world" * 40, PRIVATE], prefix + " there was", 56
    require(name == "qwen", "unknown workload")
    prompts = [
        PUBLIC
        + f"\n# Private example {i}\ndef get_{i}():\n    return {i}\n\nprint(get_{i}())\n# Output:"
        for i in range(USERS)
    ]
    return (PUBLIC, prompts + [PUBLIC + PRIVATE, PRIVATE],
            PUBLIC + "\n# Count up to 1000\n1, 2, 3, 4, 5, 6,", 256)


async def run(args):
    replicas = args.replicas
    public = 64 * replicas
    width = WIDTH // replicas
    model = args.model
    digest = sha(model)
    prefix, prompts, pressure_prompt, budget = workload(args.workload)
    quantized = args.workload == "qwen"
    opts = {
        "backend": args.backend,
        "slots": 4096,
        "concurrency": width,
        "kv_format": "int4" if quantized and args.backend == "metal" else "fp32",
        "q8": quantized and args.backend == "cpu",
    }
    with Engine(model, **opts) as single:
        expected = [reference(single, p) for p in prompts]
    require(len(set(expected[:USERS])) >= USERS // 2, "undifferentiated references")
    print("references", len(set(expected[:USERS])), flush=True)
    pairs = [issue(Principal(f"tenant{i % 4}", f"user{i}")) for i in range(USERS)]
    pairs.append(issue(Principal("operations", "monitor", "operator")))
    access = BearerAccess([r for _, r in pairs])

    def auth(i):
        return {"Authorization": "Bearer " + pairs[i][0]}

    rows = []
    failures = {"tenant": 0, "dispatch": 0}
    cancelled = 0
    samples = []
    with local_engines(model, replicas, public_prefix=prefix, **opts) as engines:
        shared = 0
        if replicas == 2:
            require(engines[0].shares_model(engines[1]), "separate model loads")
            shared = engines[0].shared_public_tokens(engines[1])
            require(shared == 64, "public pages not shared")
        app = _worker_app(
            engines, args.workload, width, access=access, tenant_limit=LIMIT, dashboard=True
        )
        async with TestClient(TestServer(app, handler_cancellation=True)) as c:

            async def stats():
                async with c.get("/metrics", headers=auth(-1)) as res:
                    data = await res.json()
                    if replicas > 1:
                        data = {**data["total"], "workers": data["workers"]}
                        require(
                            len(data["workers"]) == replicas and data["limit"] == WIDTH,
                            "replica capacity",
                        )
                        for w in data["workers"]:
                            require(
                                w["healthy"] and 64 <= w["reserved"] <= w["capacity"],
                                "worker bound",
                            )
                    require(
                        res.status == 200
                        and data["healthy"]
                        and public <= data["reserved"] <= data["capacity"],
                        "reservation bound",
                    )
                    samples.append(data["reserved"])
                    return data

            async def post(i, prompt, stream, n):
                body = {
                    "model": args.workload,
                    "prompt": prompt,
                    "max_tokens": n,
                    "stream": stream,
                }
                if stream:
                    body["stream_options"] = {"include_usage": True}
                res = await c.post("/v1/completions", headers=auth(i), json=body)
                require(
                    "no-store" in res.headers.get("Cache-Control", ""),
                    "cacheable response",
                )
                return res

            async def one(i, index, stream, phase):
                start = time.perf_counter()
                async with await post(i, prompts[index], stream, 5) as res:
                    require(
                        res.status == 200, f"unexpected HTTP {res.status} in {phase}"
                    )
                    if stream:
                        chunks = []
                        done = False
                        async for line in res.content:
                            if line.startswith(b"data: "):
                                if line.strip() == b"data: [DONE]":
                                    done = True
                                    break
                                chunks.append(json.loads(line[6:]))
                        require(done, "incomplete stream")
                    else:
                        chunks = [await res.json()]
                ms = (time.perf_counter() - start) * 1000
                require(len({x["id"] for x in chunks}) == 1, "request IDs mixed")
                answer = "".join(y["text"] for x in chunks for y in x["choices"])
                require(
                    answer == expected[index],
                    f"reference mismatch in {phase} case {index}",
                )
                hits = chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]
                require(
                    hits == (0 if index == USERS + 1 else 64), "private prefix reused"
                )
                rows.append({"ms": ms, "hits": hits, "phase": phase})

            async def refuse(i, reason):
                async with await post(i, prompts[i], False, 5) as res:
                    require(
                        res.status == 429,
                        f"expected {reason} refusal, got {res.status}",
                    )
                    message = (await res.json())["error"]["message"]
                    require(
                        message
                        == (
                            "tenant request limit reached"
                            if reason == "tenant"
                            else "request queue full"
                        ),
                        "wrong refusal source",
                    )
                    failures[reason] += 1

            async def pressure():
                nonlocal cancelled
                streams = []

                async def hold(i):
                    res = await post(
                        i, pressure_prompt, True, budget
                    )
                    streams.append(res)
                    require(res.status == 200, "expected admitted stream")
                    require(
                        (await res.content.readline()).startswith(b"data: "),
                        "no initial token",
                    )

                try:
                    await asyncio.gather(*(hold(i) for i in [0, 4, 8]))
                    if replicas > 1:
                        active = (await stats())["workers"]
                        require(
                            sorted(w["http_jobs"] for w in active) == [1, 2],
                            "tenant did not span workers",
                        )
                    await refuse(12, "tenant")
                    await one(1, 1, False, "neighbor")
                    await asyncio.gather(*(hold(i) for i in [1, 5, 2, 6, 3]))
                    await refuse(7, "dispatch")
                    busy = await stats()
                    require(busy["reserved"] > public, "no private reservations")
                    for w in busy.get("workers", [busy]):
                        require(
                            w["http_jobs"] == width and w["reserved"] > 64,
                            "replica not full",
                        )
                finally:
                    for res in streams:
                        res.close()
                cancelled += len(streams)
                async with asyncio.timeout(15):
                    while True:
                        data = await stats()
                        if (
                            data["reserved"] == public
                            and not data["queued"]
                            and data["cancelled"] >= cancelled
                        ):
                            break
                        await asyncio.sleep(0.03)
                reconcile(rows, failures, cancelled, data)
                verify_idle(data, cancelled)
                await one(0, 0, True, "recovery")

            start = time.perf_counter()
            for turn in range(args.rounds):
                if turn % 4 == 0:
                    await pressure()
                jobs = [(turn * WIDTH + j) % USERS for j in range(WIDTH)]
                await asyncio.gather(
                    *(one(i, i, bool((turn + i) % 2), "load") for i in jobs)
                )
                await one(turn % USERS, USERS + turn % 2, True, "private")
                data = await stats()
                reconcile(rows, failures, cancelled, data)
                verify_idle(data, cancelled)
                print(turn + 1, len(rows), cancelled, failures, flush=True)
            elapsed = time.perf_counter() - start
            async with asyncio.timeout(5):
                while True:
                    async with c.get("/dashboard/data", headers=auth(-1)) as res:
                        total = (await res.json())["total"]
                    if all(
                        total[k] == data[k]
                        for k in (
                            "accepted",
                            "cancelled",
                            "rejected",
                            "rejected_tenant",
                            "rejected_dispatch",
                            "hits",
                            "processed",
                            "batches",
                            "reserved",
                            "resident",
                        )
                    ):
                        break
                    await asyncio.sleep(0.15)
    require(sha(model) == digest, "changed original")
    report = {
        "model": digest,
        "workload": args.workload,
        "replicas": replicas,
        "shared_public_tokens": shared,
        "options": opts,
        "rounds": args.rounds,
        "seconds": elapsed,
        "success": len(rows),
        "refusals": failures,
        "cancelled": cancelled,
        "max_sampled_reserved": max(samples),
        "users": USERS,
        "tenants": 4,
        "distinct": len(set(expected[:USERS])),
        "final": data,
        "latency_ms": {
            p: summary([r["ms"] for r in rows if r["phase"] == p])
            for p in ("load", "private", "neighbor", "recovery")
        },
        "rows": rows,
    }
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(report["latency_ms"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--workload", choices=("qwen", "stories"), default="qwen")
    p.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    p.add_argument("--backend", choices=["cpu", "metal"], default="cpu")
    p.add_argument("--replicas", type=int, choices=(1, 2), default=1)
    p.add_argument("--rounds", type=int, default=16)
    args = p.parse_args()
    require(
        args.rounds >= 3 and not args.output.exists(),
        "need three rounds and a fresh output",
    )
    require(
        args.replicas == 1 or args.backend == "cpu",
        "shared page identity check requires CPU",
    )
    asyncio.run(run(args))
