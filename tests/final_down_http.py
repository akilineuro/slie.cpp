"""Loopback only. Synthetic evidence and one injected private monitoring fault."""
import asyncio
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import aiohttp
from aiohttp import web

from final_down_serving import Engine, base, cli, model, recipes, trainer, xor
from final_down_release import prepare, scope, synthetic
from slie_cpp.deployment import Deployment, LearningWorker, QualityProbe
from slie_cpp.server import create_app


metal = sys.argv[4:]==["--metal"]
prefix_tokens = 0 if metal else 16


def reference(path=None):
    extra = ["--final-down", path] if path else []
    if metal:
        extra.append("--metal")
    return subprocess.check_output([cli, "generate", model, xor, "--max-tokens", "32", *extra],
                                   timeout=60).decode(errors="replace")


async def stream(client, url, budget, admitted=None):
    start = time.monotonic()
    pieces, times = [], []
    finish = usage = stream_id = None
    done = False
    request = dict(model="qwen", prompt=xor, max_tokens=budget, temperature=0,
                   stream=True, stream_options=dict(include_usage=True))
    async with client.post(url, json=request) as response:
        assert response.status == 200 and response.content_type == "text/event-stream"
        if admitted:
            admitted.set()
        async for line in response.content:
            if not line.strip():
                continue
            assert not done and line.startswith(b"data: ")
            if line.strip() == b"data: [DONE]":
                assert usage and finish
                done = True
                continue
            chunk = json.loads(line[6:])
            stream_id = stream_id or chunk["id"]
            assert chunk["id"] == stream_id and usage is None
            if not chunk["choices"]:
                assert finish
                usage = chunk["usage"]
                continue
            assert not finish and len(chunk["choices"]) == 1
            choice = chunk["choices"][0]
            assert choice["index"] == 0
            finish = choice["finish_reason"]
            if choice["text"]:
                times.append(time.monotonic())
                pieces.append(choice["text"])
    assert done and times and finish == "length" and usage["completion_tokens"] == budget
    assert usage["prompt_tokens_details"]["cached_tokens"] == prefix_tokens
    assert usage["total_tokens"] == usage["prompt_tokens"] + budget
    return dict(text="".join(pieces), id=stream_id, start=start, first=times[0]-start,
                end=time.monotonic(), gap=max((b-a for a,b in zip(times,times[1:])),default=0))


def summarize(rows):
    def p95(values):
        return round(sorted(values)[math.ceil(len(rows)*.95)-1], 4)
    return dict(n=len(rows), first_s=p95([r["first"] for r in rows]),
                completion_s=p95([r["end"]-r["start"] for r in rows]),
                max_gap_s=round(max(r["gap"] for r in rows),4))


async def exercise(engine, root, client, d, url):
    replay, repair = prepare(d, {}, next(recipes()))
    learner = LearningWorker(d, trainer, model, root, synthetic, replay_keys=replay, final_down_seed=42)
    frozen = await asyncio.to_thread(reference)
    assert frozen.startswith(" incoming_mask & outgoing_mask\n")
    rows = []

    async def send(budget=8, admitted=None):
        result = await stream(client, url, budget, admitted)
        rows.append(result)
        return result

    async def wave():
        batch = await asyncio.gather(send(), send())
        assert all(row["text"] == baseline for row in batch)
        return batch

    baseline = (await send())["text"]
    assert frozen.startswith(baseline)
    before = []
    for _ in range(32 if metal else 3):
        before.extend(await wave())

    # Observe the actual subprocess lifetime rather than relying on a training flag.
    spawn = subprocess.Popen
    children = []
    def record(*args, **kwargs):
        child = spawn(*args, **kwargs)
        children.append(child)
        return child

    concurrent = []
    with patch("slie_cpp.deployment.subprocess.Popen", record):
        job = asyncio.create_task(asyncio.to_thread(learner.on_verified, repair))
        while not children and not job.done():
            await asyncio.sleep(.005)
        while children and children[0].poll() is None:
            batch = await wave()
            if children[0].poll() is None:
                concurrent.extend(batch)
        candidate, evidence = await job
    assert len(children) == 1 and len(concurrent) >= 2
    print("paired waves, nearest-rank p95", summarize(before), summarize(concurrent), flush=True)
    updated = await asyncio.to_thread(reference, candidate.path)
    assert updated.startswith(" incoming_mask ^ outgoing_mask\n")
    print("isolated reference prefix", repr(updated[:40]), flush=True)
    await asyncio.to_thread(d.stage, candidate, evidence, approved=True)
    while d.stats()["quality_pending"]:
        await asyncio.sleep(.01)
    assert d.stats()["canary"] and d.stats()["quality_passed"] == 1, d.audit()

    # First admission belongs to the canary. The next is still frozen.
    accepted = asyncio.Event()
    short = asyncio.create_task(send(8, accepted))
    await accepted.wait()
    long = asyncio.create_task(send(32))
    canary = await short
    assert updated.startswith(canary["text"]) and canary["text"] != baseline
    assert d.stats()["version"] == candidate.digest and not long.done()
    with d._lock:
        assert any(v == 0 for v,_ in d.workers[0].requests.values())
    old = await long
    assert old["text"] == frozen

    # Only the private probe is corrupted. The long public reply must finish
    # exactly as it would have on the unretired adapter.
    original = d._check_event
    faults = []
    def inject(worker, version, event):
        if not faults:
            event = replace(event, piece=b"!")
            faults.append(event.id)
        return original(worker, version, event)

    with patch.object(d, "_check_event", inject):
        accepted = asyncio.Event()
        pinned = asyncio.create_task(send(32, accepted))
        await accepted.wait()
        trigger = await send()
        assert trigger["text"] == canary["text"]
        while d.stats()["quality_pending"]:
            await asyncio.sleep(.01)
        stats = d.stats()
        assert len(faults) == stats["quality_failed"] == stats["rollbacks"] == 1
        assert stats["version"] == base and not pinned.done()
        with d._lock:
            assert any(v != 0 for v,_ in d.workers[0].requests.values())
        restored = await send()
        assert restored["text"] == baseline
        assert (await pinned)["text"] == updated
    stats = d.stats()
    assert not stats["active"] and not stats["queued"]
    assert stats["resident"] == stats["reserved"] == prefix_tokens
    assert len({r["id"] for r in rows}) == len(rows)
    assert any(entry[3] == "quality-mismatch" for entry in d.audit())
    print("verified streams", len(rows), "peak active", stats["peak_active"], "remaining KV", stats["reserved"])


async def run():
    with tempfile.TemporaryDirectory() as tmp, Engine(model, slots=512, concurrency=4,
                                                      public_prefix="" if metal else xor, q8=False,
                                                      backend="metal" if metal else "cpu") as engine:
        probe = QualityProbe(xor, 8, b" incoming_mask ^ outgoing_mask\n", first_line=True, allow_extra_lf=True)
        d = Deployment(engine, scope, mode="assisted", min_canaries=1, canary_every=2,
                       max_p95_ms=60000, quality_probes=[probe], quality_every=1)
        runner = web.AppRunner(create_app(d))
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
            async with aiohttp.ClientSession() as client:
                await asyncio.wait_for(exercise(engine,Path(tmp),client,d,url), 180)
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(run())
