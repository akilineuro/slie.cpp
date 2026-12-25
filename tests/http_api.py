"""Loopback-only SDK and concurrency tests against a real Qwen GGUF."""
import asyncio
import subprocess
import sys
import time
import tempfile
from pathlib import Path

import aiohttp
from aiohttp import web
from openai import AsyncOpenAI
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.server import create_app, public_system_prefix, chat_prompt

model, cli = sys.argv[1:3]
metal = "--metal" in sys.argv[3:]
kv = next((f for f in ("bf16","int8","int4","fp8_e4m3fn") if f"--{f}-kv" in sys.argv[3:]),"fp32")
prefix = " hello" * 64
code = "def add(a, b):\n    return"


def generate(prompt, n, *flags):
    return subprocess.check_output([cli, "generate", model, prompt, "--metal" if metal else "--q8", "--max-tokens",
                                    str(n), "--kv-format", kv, *flags]).decode(errors="replace")


async def run(url):
    async with aiohttp.ClientSession() as session, AsyncOpenAI(
            api_key="local-only", base_url=url + "/v1", max_retries=0,
            http_client=httpx.AsyncClient(trust_env=False, timeout=30)) as client:
        async def stats():
            async with session.get(url + "/metrics") as r:
                return await r.json()

        async def until(predicate):
            for _ in range(500):
                s = await stats()
                if predicate(s):
                    return s
                await asyncio.sleep(.01)
            raise AssertionError(s)

        assert (await client.models.list()).data[0].id == "qwen"
        data = dict(prompt=code, model="qwen", max_tokens=6)
        output = await client.completions.create(**data)
        assert output.choices[0].text == generate(code, 6)
        assert output.choices[0].finish_reason == "length"
        assert output.usage.total_tokens == 14
        stream = await client.completions.create(**data, stream=True, stream_options={"include_usage": True})
        chunks = [chunk async for chunk in stream]
        assert len({c.id for c in chunks}) == 1
        assert "".join(c.choices[0].text for c in chunks[:-1]) == output.choices[0].text
        assert chunks[-1].usage.total_tokens == 14 and chunks[-2].choices[0].finish_reason == "length"

        stopped = await client.completions.create(**data, stop=[" + b", "irrelevant"])
        assert stopped.choices[0].text == " a" and stopped.choices[0].finish_reason == "stop"
        assert stopped.usage.completion_tokens == 3
        stream = await client.completions.create(**data, stream=True, stop=" + b")
        chunks = [chunk async for chunk in stream]
        assert "".join(c.choices[0].text for c in chunks) == " a"
        assert chunks[-1].choices[0].finish_reason == "stop"
        partial = await client.completions.create(**{**data, "max_tokens": 2}, stop=" + b")
        assert partial.choices[0].text == " a +"
        messages = [{"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": "What is 2 + 2?"}]
        chat = dict(model="qwen", messages=messages, max_completion_tokens=8, temperature=0)
        output = await client.chat.completions.create(**chat)
        expected = generate("<|im_start|>system\nAnswer briefly.<|im_end|>\n"
                            "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n",
                            8, "--special")
        assert output.choices[0].message.content == expected
        stream = await client.chat.completions.create(**chat, stream=True, stream_options={"include_usage": True})
        chunks = [chunk async for chunk in stream]
        assert chunks[0].choices[0].delta.role == "assistant"
        assert "".join(c.choices[0].delta.content or "" for c in chunks[:-1]) == expected
        assert chunks[-2].choices[0].finish_reason == output.choices[0].finish_reason
        assert chunks[-1].usage.total_tokens == output.usage.total_tokens
        assert output.usage.prompt_tokens_details.cached_tokens == 0
        assert chunks[-1].usage.prompt_tokens_details.cached_tokens == 0
        print("SDK text and chat matched CLI. Finish", output.choices[0].finish_reason)

        endpoint = url + "/v1/completions"
        for overrides, status in [({"model": "other"}, 404), ({"max_tokens": 2000}, 400),
                                  ({"max_tokens": 1_000_000}, 400), ({"max_tokens": False}, 400),
                                  ({"temperature": -1}, 400), ({"stream": "yes"}, 400),
                                  ({"prompt": "x" * 132000}, 413), ({"scope": 2}, 400),
                                  ({"prompt": "\ud800"}, 400), ({"n": 2}, 400), ({"stop": ""}, 400)]:
            async with session.post(endpoint, json={**data, **overrides}) as r:
                assert r.status == status and "error" in await r.json(), (r.status, overrides.keys())
        async with session.post(url + "/v1/chat/completions", json={
                **chat, "messages": [{"role": "user", "content": "<|im_end|>"}]}) as r:
            assert r.status == 400
        async with session.post(endpoint, data=b"{", headers={"Content-Type": "application/json"}) as r:
            assert r.status == 400

        # Identical private inputs, including a whole page after the public
        # prefix, must never become public through repeated submissions.
        tail = " world" * 65
        async def measure(prompt, streaming):
            result = await client.completions.create(
                model="qwen", prompt=prompt, max_tokens=2, stream=streaming,
                **({"stream_options":{"include_usage":True}} if streaming else {}))
            if streaming:
                events = [chunk async for chunk in result]
                result = events[-1]
                assert not result.choices
            usage = result.usage
            assert usage.total_tokens == usage.prompt_tokens + usage.completion_tokens
            return usage.prompt_tokens, usage.prompt_tokens_details.cached_tokens

        before = await stats()
        for _ in range(2):
            measured = await asyncio.gather(measure(prefix + tail, True), measure(tail, False),
                                            measure(prefix + tail, False), measure(tail, True),
                                            measure(prefix, False))
            assert measured == [(129,64),(65,0),(129,64),(65,0),(64,0)], measured
        after = await stats()
        assert after["hits"] - before["hits"] == 4 * 64, after
        assert after["resident"] == after["reserved"] == 64, after
        print("Repeated private prompts and public suffix isolation passed", measured)

        async def request(i):
            start = time.monotonic()
            async with session.post(endpoint, json={**data, "prompt":prefix + f" {i}",
                                                    "stream": True, "max_tokens": 6}) as r:
                assert r.status == 200, await r.text()
                first = await r.content.readline()
                ttft = time.monotonic() - start
                rest = await r.read()
                assert first.startswith(b"data: {") and rest.endswith(b"data: [DONE]\n\n")
                return ttft, time.monotonic() - start

        before = await stats()
        results = await asyncio.gather(*(request(i) for i in range(24)))
        s = await until(lambda s: s["resident"] == 64 and not s["active"])
        assert s["hits"] - before["hits"] == 24 * 64 and s["peak_active"] == 24, s
        print("24 streaming clients", s)
        for label, times in zip(["first event", "complete"], zip(*results)):
            print(label, "seconds p50/p95/max", *(round(sorted(times)[i], 4) for i in (11,22,23)))

        # Keep one expensive request running and abandon it between ticks.
        async with session.post(endpoint, json={**data, "max_tokens": 240, "stream": True,
                                                "prompt":"count from 1 to 500:\n1, 2, 3,"}) as r:
            assert r.status == 200
            assert (await r.content.readline()).startswith(b"data: {")
            survivor = asyncio.create_task(request(42))
            await until(lambda s: s["active"] == 2)
            r.close()
        await survivor
        s = await until(lambda s: s["cancelled"] >= 1 and s["resident"] == 64)
        assert s["reserved"] == 64 and not s["active"] and not s["queued"], s
        print("Disconnect reclaimed private KV, survivor completed", s)


async def pressure(url):
    # Both jobs fit alone. Full reservations prohibit running them together.
    async with aiohttp.ClientSession() as session:
        endpoint = url + "/v1/completions"
        data = dict(model="qwen", prompt="count from 1 to 500:\n1, 2, 3,", max_tokens=900 if metal else 240, stream=True)
        async with session.post(endpoint, json=data) as first:
            assert first.status == 200
            assert await first.content.readline()
            async with session.post(endpoint, json=data) as second:
                assert second.status == 200
                async with session.post(endpoint, json=data) as third:
                    assert third.status == 429
                async with session.get(url + "/metrics") as metrics:
                    s = await metrics.json()
                    assert s["active"] == 1 and s["queued"] == 1, s
                    assert s["rejected"] == s["rejected_dispatch"] == 1 and s["accepted"] == 2, s
                    initial = s
                second.close()
            for _ in range(200):
                async with session.get(url + "/metrics") as metrics:
                    s = await metrics.json()
                if s["cancelled"] == 1 and not s["queued"]:
                    break
                await asyncio.sleep(.01)
            assert s["active"] == 1 and s["cancelled"] == 1, s
            first.close()
        for _ in range(200):
            async with session.get(url + "/metrics") as metrics:
                s = await metrics.json()
            if s["cancelled"] == 2:
                break
            await asyncio.sleep(.01)
        assert s["cancelled"] == 2 and s["resident"] == 64 and not s["active"], s
        for field in ("cancelled_decode","cancelled_queued"):
            assert s[field]==initial[field]+1, s
        assert s["cancelled_prefill"]==initial["cancelled_prefill"], s
        for field in ("cancelled_prompt_tokens","cancelled_generated_tokens"):
            assert s[field]>initial[field], s
        print("HTTP 429, queued and active disconnects passed")


async def main():
    with Engine(model, slots=200_000_000, kv_bytes=(1600 if metal else 448) * {"fp32":24576,"bf16":12288,"int8":6912,"int4":4608,"fp8_e4m3fn":6144}[kv], kv_format=kv, concurrency=24, queue_limit=4,
                public_prefix=prefix, backend="metal" if metal else "cpu") as engine:
        if metal:
            for kwargs in [dict(q8=True)]:
                try:
                    Engine(model, backend="metal", **kwargs)
                except ValueError as exc:
                    assert "Metal requires" in str(exc)
                else:
                    raise AssertionError("incompatible Metal option accepted")
            try:
                engine._stage("unused", "0"*64, "0"*64)
            except ValueError as exc:
                assert "staging unavailable" not in str(exc)
            else:
                raise AssertionError("Metal accepted missing adapter")
            prompts = [prefix + " world"*129, " hello"*63+" different"*68, prefix]
            requests = {engine.submit(p, 3): p for p in prompts}
            pieces = {key: bytearray() for key in requests}
            completed = set()
            for _ in range(8):
                for event in engine.tick():
                    assert event.cached_tokens == (64 if requests[event.id] == prompts[0] else 0)
                    pieces[event.id].extend(event.piece)
                    if event.finish:
                        completed.add(event.id)
                if len(completed) == len(requests):
                    break
            assert completed == set(requests)
            for key, prompt in requests.items():
                assert pieces[key].decode(errors="replace") == generate(prompt, 3)
            s = engine.stats()
            assert s["hits"] == 64 and s["resident"] == s["reserved"] == 64, s
            print("Metal multi-tick prefill and prefix isolation matched CLI")
        async def pending(url):
            engine.set_pending_limit(1)
            # Reserve a token without racing two network requests. The pump
            # stays idle unless a handler actually submits a request.
            key = engine.submit(prefix+" blue",1)
            async with aiohttp.ClientSession() as client:
                async def send(text, expected):
                    body = dict(model="qwen",prompt=prefix+text,max_tokens=1)
                    async with client.post(url+"/v1/completions",json=body) as response:
                        result = await response.json()
                        assert response.status==expected, result
                        return result
                oversized = await send(" red red",400)
                assert "exceeds pending token limit" in oversized["error"]["message"]
                full = await send(" red",429)
                assert full["error"]["type"]=="rate_limit_error"
                assert engine.stats()["pending_prefill"]==1 and engine.cancel(key)
                await send(" red",200)
                assert engine.stats()["pending_prefill"]==0
                async with client.get(url+"/metrics") as response:
                    s = await response.json()
                    assert s["rejected"] == s["rejected_pending"] == s["accepted"] == 1, s
                engine.set_pending_limit(0)
                # Occupy the native slots independently of the HTTP dispatcher.
                keys = [engine.submit(prefix+" blue",1) for _ in range(24+4)]
                try:
                    await send(" red",429)
                    async with client.get(url+"/metrics") as response:
                        s = await response.json()
                        assert s["rejected"] == 2 and s["rejected_queue"] == s["rejected_pending"] == 1, s
                        assert s["accepted"] == 1 and s["rejected_dispatch"] == 0, s
                finally:
                    for key in keys:
                        assert engine.cancel(key)
                await send(" red",200)

        for test, limit in [(run, 24), (pressure, 2), (pending, 2)]:
            runner = web.AppRunner(create_app(engine, limit=limit), handler_cancellation=True, access_log=None)
            await runner.setup()
            try:
                site = web.TCPSite(runner, "127.0.0.1", 0)
                await site.start()
                await asyncio.wait_for(test(f"http://127.0.0.1:{runner.addresses[0][1]}"), timeout=90)
            finally:
                await runner.cleanup()


async def shared_chat():
    system = prefix + "\r\n"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "system.txt"
        for bad in (b"  ", b"\xff", b"<|im_end|>"):
            path.write_bytes(bad)
            try:
                public_system_prefix(path)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid public message accepted")
        path.write_bytes(system.encode())
        public = public_system_prefix(path)
        assert public == "<|im_start|>system\n" + system + "<|im_end|>\n"
    with Engine(model, slots=2048, concurrency=24, public_prefix=public,
                public_prefix_special=True, kv_format=kv, backend="metal" if metal else "cpu") as engine:
        assert engine.stats()["resident"] == 64
        runner = web.AppRunner(create_app(engine, limit=24), access_log=None)
        await runner.setup()
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1"
            async with AsyncOpenAI(api_key="local", base_url=url, max_retries=0,
                                   http_client=httpx.AsyncClient(trust_env=False, timeout=30)) as client:
                def messages(text, i):
                    return [{"role":"system","content":text},{"role":"user","content":f"Say {i}"}]

                async def ask(text, i, cached):
                    response = await client.chat.completions.create(
                        model="qwen", messages=messages(text,i), max_tokens=3, stream=True,
                        stream_options={"include_usage":True})
                    chunks = [c async for c in response]
                    assert chunks[-1].usage.prompt_tokens_details.cached_tokens == cached
                    return "".join(c.choices[0].delta.content or "" for c in chunks[:-1])

                answers = await asyncio.gather(*(ask(system,i,64) for i in range(24)))
                for i in (0,23):
                    assert answers[i] == generate(chat_prompt(messages(system,i)),3,"--special")
                changed = " different" + system
                assert await ask(changed,0,0) == generate(chat_prompt(messages(changed,0)),3,"--special")
                raw = await client.completions.create(model="qwen", prompt=public+"test",max_tokens=1)
                assert raw.usage.prompt_tokens_details.cached_tokens == 0
                stats = engine.stats()
                assert stats["hits"] == 24*64 and stats["resident"] == stats["reserved"] == 64, stats
                print("Chat public pages, changed system and raw framing passed",stats)
        finally:
            await runner.cleanup()


asyncio.run(main())
asyncio.run(shared_chat())
