"""Real Qwen loopback check against uncached, single-request reference generations."""
import asyncio
import json
import sys
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.access import BearerAccess, Principal, issue
from slie_cpp.server import create_app

PUBLIC = " hello"*64
COUNT = 24


def headers(key):
    return {"Authorization": "Bearer "+key}


def reference(engine, prompt):
    key = engine.submit(prompt, 5)
    output = bytearray()
    for _ in range(100):
        for ev in engine.tick():
            assert ev.id == key and ev.cached_tokens == 0
            output.extend(ev.piece)
            if ev.finish:
                return output.decode(errors="replace")
    raise AssertionError("stalled")


async def check(model, backend):
    options = dict(backend=backend, slots=4096, concurrency=COUNT,
                   kv_format="int4" if backend=="metal" else "fp32")
    users = [issue(Principal(f"tenant{i%4}", f"user{i}")) for i in range(COUNT)]
    operator, record = issue(Principal("ops", "monitor", "operator"))
    access = BearerAccess([record]+[v for _,v in users])
    prompts = [PUBLIC+f"\n# Private example {i}\ndef get_{i}():\n    return {i}\n\nprint(get_{i}())\n# Output:"
               for i in range(COUNT)]
    with Engine(model, **options) as single:
        expected = [reference(single,p) for p in prompts]
    assert len(set(expected)) >= COUNT//2, "reference must distinguish user outputs"
    with Engine(model, public_prefix=PUBLIC, **options) as shared:
        app = create_app(shared, access=access, tenant_limit=6, dashboard=True)
        async with TestClient(TestServer(app, handler_cancellation=True)) as client:
            async def one(i, prompt, stream, hits):
                body=dict(model="qwen", prompt=prompt, max_tokens=5, stream=stream)
                if stream:
                    body["stream_options"]={"include_usage":True}
                async with client.post("/v1/completions",headers=headers(users[i][0]),json=body) as res:
                    assert res.status==200, res.status
                    assert "no-store" in res.headers["Cache-Control"]
                    if stream:
                        data=[s for s in (await res.read()).splitlines() if s.startswith(b"data: ")]
                        assert data.pop()==b"data: [DONE]"
                        chunks=[json.loads(s[6:]) for s in data]
                    else:
                        chunks=[await res.json()]
                    assert len({c["id"] for c in chunks})==1
                    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"]==hits
                    return ''.join(choice['text'] for c in chunks for choice in c['choices'])
            for route in ("/metrics","/dashboard","/dashboard/data"):
                assert (await client.get(route,headers=headers(users[0][0]))).status==403
                assert (await client.get(route,headers=headers(operator))).status==200
            for turn in range(2):
                results=await asyncio.gather(*(one(i,prompts[i],bool((i+turn)%2),64) for i in range(COUNT)))
                assert results==expected
            # Matching a whole private page, including on another tenant's next
            # request, must never extend the public hit count.
            tail=" world"*65
            for i in (0,1,4):
                await one(i,PUBLIC+tail,True,64)
                await one(i,tail,False,0)
            async with client.get("/metrics",headers=headers(operator)) as response:
                assert response.status==200
                gauges=await response.json()
                for field in ("http_jobs","dispatch_pending","dispatch_running","cancel_pending","buffered_events"):
                    assert gauges[field]==0, (field,gauges[field])
            stats=shared.stats()
            assert stats["hits"]==(2*COUNT+3)*64 and stats["peak_active"]>1, stats
            assert stats["reserved"]==stats["resident"]==64 and not stats["active"] and not stats["queued"]
            print(backend, "24 users, 4 tenants, 48 exact replies, 6 private page probes",
                  "distinct",len(set(expected)), "peak active",stats["peak_active"],"hits",stats["hits"])


if __name__=="__main__":
    asyncio.run(check(*sys.argv[1:]))
