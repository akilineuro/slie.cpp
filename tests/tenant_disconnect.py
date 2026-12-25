"""Cancel synthetic authenticated streams during prefill and in the native queue."""

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT)]

from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.access import BearerAccess, Principal, issue
from slie_cpp.server import create_app

from experiments.tenant_soak import PUBLIC, reference, require


async def check(model, backend):
    keys = [issue(Principal("group" + str(i), "tester")) for i in range(3)]
    keys.append(issue(Principal("ops", "monitor", "operator")))
    policy = BearerAccess([row for _, row in keys])
    opts = {
        "backend": backend,
        "slots": 4096,
        "concurrency": 1,
        "queue_limit": 1,
        "prefill_budget": 64 if backend == "metal" else 4,
        "kv_format": "int4" if backend == "metal" else "fp32",
        "q8": backend == "cpu",
    }
    prompt = PUBLIC + "\nprint(237)\n# Output:"
    with Engine(model, **opts) as single:
        expected = reference(single, prompt)
    with Engine(model, public_prefix=PUBLIC, **opts) as shared:
        app = create_app(shared, limit=5, access=policy, tenant_limit=1)
        async with TestClient(TestServer(app, handler_cancellation=True)) as client:

            def headers(i):
                return {"Authorization": "Bearer " + keys[i][0]}

            async def send(i, text, stream=True):
                body = {
                    "model": "qwen",
                    "prompt": text,
                    "stream": stream,
                    "max_tokens": 5,
                }
                return await client.post(
                    "/v1/completions", headers=headers(i), json=body
                )

            async def wait_for(predicate):
                async with asyncio.timeout(12):
                    while True:
                        async with client.get("/metrics", headers=headers(-1)) as res:
                            state = await res.json()
                        if predicate(state):
                            return state
                        await asyncio.sleep(0.01)

            for cycle in range(3):
                held = await send(0, PUBLIC + " prefill" * 850)
                require(held.status == 200, "prefill admission")
                try:
                    await wait_for(
                        lambda s: s["active"] == 1 and s["pending_prefill"] > 0
                    )
                    queued = await send(1, prompt)
                    try:
                        require(queued.status == 200, "queued admission")
                        async with await send(2, prompt) as refused:
                            require(refused.status == 429, "queue refusal")
                        await wait_for(
                            lambda s, cycle=cycle: (
                                s["queued"] == 1 and s["rejected_queue"] == cycle + 1
                            )
                        )
                    finally:
                        queued.close()
                    await wait_for(
                        lambda s, cycle=cycle: (
                            s["cancelled_queued"] == cycle + 1 and s["active"] == 1
                        )
                    )
                finally:
                    held.close()
                await wait_for(
                    lambda s, cycle=cycle: (
                        s["cancelled_prefill"] == cycle + 1
                        and s["cancelled"] == 2 * (cycle + 1)
                        and s["resident"] == s["reserved"] == 64
                        and not s["pending_prefill"]
                        and not s["active"]
                        and not s["queued"]
                    )
                )
                for i in range(3):
                    async with await send(i, prompt, False) as reply:
                        require(reply.status == 200, "tenant did not recover")
                        result = await reply.json()
                        require(
                            result["choices"][0]["text"] == expected,
                            "recovery mismatch",
                        )
                        require(
                            result["usage"]["prompt_tokens_details"]["cached_tokens"]
                            == 64,
                            "unexpected cache hit",
                        )
            final = await wait_for(lambda s: s["reserved"] == 64)
            require(
                final["accepted"] == 15
                and final["rejected"] == 3
                and not final["cancelled_generated_tokens"],
                "incorrect totals",
            )
            print(json.dumps(final))


if __name__ == "__main__":
    asyncio.run(check(*sys.argv[1:]))
