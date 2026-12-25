"""Frozen Llama streaming, public prefix accounting and authenticated batching."""
import asyncio
import subprocess
import sys
from unittest import TestCase

from http_tenants import (BearerAccess, Engine, Principal, TestClient, TestServer,
                          create_app, headers, issue, reference)
from slie_cpp.deployment import Deployment


async def check(model, cli, backend):
    prefix = " a" * 61 + " t"
    prompts = [prefix + " in the forest there was a " + noun for noun in
               "cat dog girl boy bird tree car frog king queen baby bear".split()]
    options = dict(backend=backend, slots=2048, concurrency=12)
    flags = ["--metal"] if backend == "metal" else []
    raises = TestCase().assertRaises
    with Engine(model, **options) as single:
        assert single.frozen_only
        expected = [reference(single, p) for p in prompts]
        assert len(set(expected)) > 1
        for p, reply in zip(prompts, expected):
            assert subprocess.check_output(
                [cli, "generate", model, p, "--max-tokens", "5", *flags]
            ).decode(errors="replace") == reply
        with raises(ValueError):
            single.submit("test", special=True)
        with TestCase().assertRaisesRegex(ValueError, "frozen"):
            Deployment(single, "synthetic", mode="auto")
        with TestCase().assertRaisesRegex(ValueError, "frozen"):
            Deployment(single, "synthetic").configure("auto")
    with raises(ValueError):
        Engine(model, backend=backend, kv_format="int8")
    with Engine(model, backend=backend, concurrency=1, slots=512, prefill_budget=64) as e:
        first, second = [e.submit(p, 5) for p in prompts[:2]]
        assert not e.tick()
        e.cancel(second)
        e.cancel(first)
        third = e.submit("hello", 5)
        assert e.tick()
        e.cancel(third)
        assert e.stats()["reserved"] == e.stats()["resident"] == 0
    users = [issue(Principal(f"tenant{i%4}", f"user{i}")) for i in range(24)]
    with Engine(model, public_prefix=prefix, **options) as e:
        assert e.stats()["resident"] == 64
        # Completing the last word changes the last token of the public page.
        reference(e, prefix + "ime passed")
        app = create_app(e, name="stories", access=BearerAccess([v for _, v in users]),
                         tenant_limit=6)
        async with TestClient(TestServer(app)) as client:
            chat = await client.post("/v1/chat/completions", headers=headers(users[0][0]), json={})
            assert chat.status == 400

            async def request(i):
                j = (i // 2) % len(prompts)
                body = dict(model="stories", prompt=prompts[j], max_tokens=5)
                async with client.post("/v1/completions", headers=headers(users[i][0]),
                                       json=body) as response:
                    data = await response.json()
                    assert response.status == 200, data
                    assert data["usage"]["prompt_tokens_details"]["cached_tokens"] == 64
                    assert data["choices"][0]["text"] == expected[j]

            await asyncio.gather(*(request(i) for i in range(len(users))))
            stats = e.stats()
            assert stats["peak_active"] > 1 and stats["hits"] == 24 * 64, stats
            assert stats["reserved"] == stats["resident"] == 64
            assert not stats["active"] and not stats["queued"]
            print(backend, "24 exact replies across four tenants, peak", stats["peak_active"])


if __name__ == "__main__":
    asyncio.run(check(*sys.argv[1:]))
