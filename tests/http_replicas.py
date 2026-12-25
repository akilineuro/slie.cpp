"""Real loopback workloads and injected failures on two independent Qwen workers."""
import asyncio
import json
import threading
import sys
from pathlib import Path

import aiohttp
from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp.server import _worker_app, local_engines
from slie_cpp.deployment import Deployment


async def serve(engines, limit, test, routing_weight=0):
    servers = [Deployment(e,"fixture") for e in engines]
    runner = web.AppRunner(_worker_app(servers,"qwen",limit,routing_weight=routing_weight),handler_cancellation=True,access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner,"127.0.0.1",0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        async with aiohttp.ClientSession(base_url=url,timeout=aiohttp.ClientTimeout(total=90)) as client:
            await test(servers,client)
    finally:
        await runner.cleanup()


async def metrics(client):
    async with client.get("/metrics") as r:
        return (await r.json())["workers"]


async def drained(client):
    for _ in range(200):
        stats = await metrics(client)
        if all(s["reserved"] == s["resident"] == 64 and not s["active"] and not s["queued"] and not s["pending_prefill"]
               for s in stats):
            return stats
        await asyncio.sleep(.01)
    raise AssertionError(stats)


prefix = " hello"*64
endpoint = "/v1/completions"
body = dict(model="qwen",prompt=prefix+"\ndef add(a, b):\n    return",max_tokens=6)


async def burst(servers,client):
    async def one(i,stream=False):
        item = dict(body, stream=stream, stream_options={"include_usage":True} if stream else None, prompt=body["prompt"] if i%2==0 else "def add(a, b):\n    return")
        if not stream:
            del item["stream_options"]
        async with client.post(endpoint,json=item) as r:
            assert r.status == 200, await r.text()
            if stream:
                lines = [line async for line in r.content if line.startswith(b"data: ")]
                assert lines.pop() == b"data: [DONE]\n"
                chunks = [json.loads(line[6:]) for line in lines]
                assert len({chunk["id"] for chunk in chunks}) == 1
                assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == (0 if i%2 else 64)
                return "".join(c["text"] for chunk in chunks for c in chunk["choices"])
            data = await r.json()
            assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == (0 if i%2 else 64)
            return data["choices"][0]["text"]
    expected = [await one(0),await one(1)]
    rows = await asyncio.gather(*(one(i,True) for i in range(80)))
    assert all(x == expected[i%2] for i,x in enumerate(rows))
    states = await drained(client)
    assert sum(s["accepted"] for s in states) == 82
    assert all(s["healthy"] and s["accepted"] > 1 and s["peak_active"]<=40 for s in states)
    assert sum(s["hits"] for s in states)==41*64
    print("80 loopback completions, worker peaks", [s["peak_active"] for s in states])


async def pressure(servers,client):
    data = dict(body, prompt=prefix+"\ncount from 1 to 500:\n1, 2, 3,",stream=True,max_tokens=500)
    async with client.post(endpoint,json=data) as a, client.post(endpoint,json=data) as b:
        assert a.status == b.status == 200
        assert (await a.content.readline()).startswith(b"data: ")
        assert (await b.content.readline()).startswith(b"data: ")
        async with client.post(endpoint,json=body) as extra:
            assert extra.status == 429
        a.close()
        b.close()
    stats = await drained(client)
    assert all(s["cancelled"]==1 for s in stats),stats
    print("Full pool rejected excess work and both streams reclaimed private pages")

    def fail():
        raise RuntimeError("injected failure")
    servers[0].tick = fail
    async with client.post(endpoint,json=body) as broken:
        assert broken.status == 503
    async with client.post(endpoint,json=body) as survivor:
        assert survivor.status == 200
    bad,good = await metrics(client)
    assert not bad["healthy"] and good["healthy"] and good["accepted"] == 2
    servers[1].tick = fail
    for _ in range(2):
        async with client.post(endpoint,json=body) as broken:
            assert broken.status == 503
    assert all(not s["healthy"] and s["accepted"]<=3 for s in await metrics(client))
    print("Failed workers quarantined, no replay, healthy worker continued, all unavailable returned 503")


async def interrupted(servers,client):
    original = servers[0].tick
    release = threading.Event()
    sent = False
    def interrupted_tick():
        nonlocal sent
        if sent:
            release.wait(10)
            raise RuntimeError("injected failure after first token")
        events = original()
        sent = bool(events)
        return events
    servers[0].tick = interrupted_tick
    try:
        async with client.post(endpoint,json=dict(body,stream=True)) as r:
            assert r.status == 200
            assert (await r.content.readline()).startswith(b"data: ")
            release.set()
            assert b"[DONE]" not in await r.read()
    finally:
        release.set()
    bad,healthy = await metrics(client)
    assert not bad["healthy"] and bad["accepted"]==1
    assert healthy["healthy"] and healthy["accepted"]==0
    async with client.post(endpoint,json=body) as r:
        assert r.status == 200
    print("Interrupted stream ended without DONE, no replay on surviving worker")


async def main():
    with local_engines(sys.argv[1],2,backend="metal",kv_format="bf16",slots=4160,
                       public_prefix=prefix,concurrency=40,queue_limit=0) as engines:
        assert engines[0].shares_model(engines[1])
        await serve(engines,40,burst,routing_weight=64)
        await serve(engines,1,pressure)
        await serve(engines,1,interrupted)
        for e in engines:
            stats=e.stats()
            assert stats["resident"]==stats["reserved"]==64 and not stats["queued"] and not stats["active"]


asyncio.run(main())
