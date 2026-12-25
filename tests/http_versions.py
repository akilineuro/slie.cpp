"""Loopback version changes. Simulated trusted evidence, real native inference and streaming."""
import asyncio
import json
from pathlib import Path
from dataclasses import replace
import subprocess
import sys
import tempfile
import time

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import Deployment, Evidence, Repair, BASE
from slie_cpp.server import create_app

cli, fit, model = sys.argv[1:4]
metal = "--metal" in sys.argv[4:]
kv = next((f for f in ("bf16","fp8_e4m3fn") if f"--{f}-kv" in sys.argv[4:]),"fp32")
mixed = "--mixed" in sys.argv[4:]
bounded = "--bounded" in sys.argv[4:]
prefix = " hello" * 64 if mixed else ""
prompt = prefix + ("\n" if mixed else "") + "def fixed_value():\n    return"
count = 8 if mixed else 64


def prepare(d, directory):
    tokens = tuple(map(int, subprocess.check_output([cli, "tokenize", model, prompt+" False"]).split()))
    if mixed:
        public = tuple(map(int, subprocess.check_output([cli, "tokenize", model, prefix]).split()))
        assert len(public) == 64 and tokens[:64] == public
    expiry = time.time()+300
    repair = Repair("local-test", expiry, len(tokens)-1, tokens, True, True, True, True)
    candidate = d.fit(fit, model, directory/"fixture.slie", [d.collect(repair)])
    evidence = Evidence(candidate.digest, BASE, "local-test", expiry, 6, 2, .1, 10, 0,
                        .0, 100., 1 << 30, True, True,
                    training_count=8, repaired_cases=2, training_losses=0, held_out_losses=0)
    try:
        d.stage(candidate, replace(evidence, lost_cases=1), approved=True)
    except PermissionError:
        rejected = d.monitor_snapshot()["fits"][0]
        assert not rejected["passed"] and rejected["lost_cases"] == 1
    else:
        raise AssertionError("retention loss accepted")
    def reference(*flags):
        return subprocess.check_output([cli, "generate", model, prompt, "--metal" if metal else "--q8", "--kv-format", kv,
                                        "--max-tokens", str(count), *flags]).decode(errors="replace")
    old, new = reference(), reference("--adapter",candidate.path)
    assert old != new and new.startswith(" False")
    return candidate, evidence, old, new


async def content(response):
    async for line in response.content:
        if line == b"data: [DONE]\n":
            return
        if line.startswith(b"data: "):
            yield json.loads(line[6:])["choices"][0]["text"]
    raise AssertionError("incomplete stream")


async def test(d, fixture, endpoint):
    candidate, evidence, old, new = fixture
    async with aiohttp.ClientSession() as client:
        data = dict(prompt=prompt, max_tokens=count, model="qwen", stream=True)
        for field in ("mode", "version", "adapter", "scope", "approved"):
            async with client.post(endpoint, json={**data,field:"auto"}) as r:
                assert r.status == 400
        if metal:
            # A short GPU stream can finish while the loader hashes the GGUF.
            # Exercise staging under traffic, then arrange a separate stream
            # spanning promotion. The first healthy canary alone cannot promote.
            async with client.post(endpoint, json=data) as early:
                assert early.status == 200
                stream = content(early)
                first = await anext(stream)
                assert d.stats()["active"] == 1
                await asyncio.to_thread(d.stage,candidate,evidence,approved=True)
                assert first+"".join([p async for p in stream]) == old
            async with client.post(endpoint, json={**data,"max_tokens":1,"stream":False}) as initial:
                assert (await initial.json())["choices"][0]["text"] == " False"
            assert d.stats()["canary"] and d.stats()["version"] == BASE
        async with client.post(endpoint, json=data) as r:
            assert r.status == 200
            stream = content(r)
            first = await anext(stream)
            if not metal:
                await asyncio.to_thread(d.stage,candidate,evidence,approved=True)
            async with client.post(endpoint, json={**data,"max_tokens":1,"stream":False}) as canary:
                assert (await canary.json())["choices"][0]["text"] == " False"
            assert d.stats()["version"] == candidate.digest and d.stats()["active"] == 1
            assert first+"".join([p async for p in stream]) == old
        async with client.post(endpoint, json=data) as r:
            stream = content(r)
            first = await anext(stream)
            assert d.stats()["active"] == 1
            await asyncio.to_thread(d.incident,candidate.digest)
            assert d.stats()["version"] == BASE and d.stats()["rollbacks"] == 1
            async with client.post(endpoint, json={**data, "stream":False, "max_tokens":1}) as reverted:
                assert (await reverted.json())["choices"][0]["text"] != " False"
            assert first+"".join([p async for p in stream]) == new
        assert d.stats()["active"] == d.stats()["reserved"] == 0
        await asyncio.sleep(1.2)
        async with client.get(endpoint.split("/v1/")[0]+"/dashboard/data") as response:
            snapshot = await response.json()
        state = snapshot["deployment"]
        row = state["fits"][0]
        assert row["digest"] == candidate.digest and row["passed"] and row["net_wins"] == 2
        assert row["initial_nll"] > row["training_nll"]
        assert state["last_rollback"]["withdrawn"] == candidate.digest
        assert state["last_rollback"]["reason"] == "live-incident" and state["version"] == BASE
        assert any(event[3:] == ["promote",candidate.digest] for event in state["audit"])
        assert snapshot["total"]["completed"] >= 4 and snapshot["total"]["first_ms"] > 0
        assert all(x not in json.dumps(snapshot) for x in (prompt, "local-test", "fixture.slie"))
        print("Dashboard verified fit loss, simulated evidence, promotion and rollback")
        print("HTTP streaming matched standalone generation during promotion and rollback")


def mixed_rollout(d, fixture):
    # One short canary promotes the adapter while 23 longer requests and one
    # queued candidate remain pinned. Roll it back before admitting the queue.
    candidate, evidence, old, new = fixture
    d.stage(candidate, evidence, approved=True)
    assert d.stats()["resident"] == d.stats()["reserved"] == 64
    expected, received = {}, {}
    def submit(text, limit=count):
        key = d.submit(prompt, limit)
        expected[key] = text
        received[key] = bytearray()

    def tick():
        for event in d.tick():
            received[event.id].extend(event.piece)
            if event.finish:
                assert received[event.id].decode(errors="replace") == expected.pop(event.id)

    submit(" False", 1)
    for i in range(1, 25):
        submit(new if i%2 == 0 else old)
    tick()
    s = d.stats()
    assert s["version"] == candidate.digest and s["peak_active"] == 24, s
    assert s["queued"] == 1 and s["active"] == 23, s
    if bounded:
        assert 1<s["hits"]//64<24, s
    submit(new)
    d.incident(candidate.digest)
    assert d.stats()["version"] == BASE and d.stats()["rollbacks"] == 1
    submit(old)
    for _ in range(2*count+2):
        if not expected:
            break
        tick()
    s = d.stats()
    assert not expected and not s["active"] and not s["queued"], s
    assert s["resident"] == s["reserved"] == 64 and s["hits"] == 27*64, s
    print("27 outputs matched, peak 24 active, 1728 public tokens reused through rollback")


async def main():
    with tempfile.TemporaryDirectory() as root, Engine(
            model, kv_bytes=(48 if mixed else 8) << 20, backend="metal" if metal else "cpu",
            kv_format=kv, concurrency=24, public_prefix=prefix, prefill_budget=64 if bounded else 0) as engine:
        d = Deployment(engine,"local-test",mode="assisted",min_canaries=2 if metal and not mixed else 1,canary_every=2,
                       max_p95_ms=10000)
        fixture = prepare(d, Path(root))
        if mixed:
            mixed_rollout(d, fixture)
            return
        runner = web.AppRunner(create_app(d, dashboard=True), handler_cancellation=True, access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
            await asyncio.wait_for(test(d, fixture, url), 90)
        finally:
            await runner.cleanup()


asyncio.run(main())
