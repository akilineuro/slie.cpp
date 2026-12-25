"""Check multiplexed OpenAI-style streams against isolated native generation."""
import asyncio
import json
from pathlib import Path
import sys

import aiohttp
from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.server import create_app

width = 96
backend = sys.argv[2] if len(sys.argv)>2 else "cpu"
page = 64 if backend=="metal" else 16
prefix = " hello"*page
prompts = [prefix+word for word in (" tail"," add"," blue"," test")]


async def stream(client,url,prompt):
    params = dict(model="qwen",prompt=prompt,max_tokens=4,stream=True,
                  stream_options={"include_usage":True})
    async with client.post(url,json=params) as response:
        assert response.status==200,await response.text()
        chunks = []
        async for line in response.content:
            if line.strip()==b"data: [DONE]":
                break
            if line.strip():
                assert line.startswith(b"data: ")
                chunks.append(json.loads(line[6:]))
        else:
            raise AssertionError("truncated response")
    assert len({row["id"] for row in chunks})==1
    usage = chunks[-1]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"]==page
    assert usage["completion_tokens"]==4
    assert chunks[-2]["choices"][0]["finish_reason"]=="length"
    return "".join(row["choices"][0]["text"] for row in chunks[:-1])


async def main():
    with Engine(sys.argv[1],backend=backend,slots=page*(width+1),kv_format="bf16",public_prefix=prefix,
                concurrency=width,queue_limit=0) as worker:
        with worker.replica() as reference:
            expected = []
            for text in prompts:
                reference.submit(text,4)
                pieces = [reference.tick()[0].piece for _ in range(4)]
                expected.append(b"".join(pieces).decode(errors="replace"))
        runner = web.AppRunner(create_app(worker,limit=width),access_log=None)
        await runner.setup()
        try:
            await web.TCPSite(runner,"127.0.0.1",0).start()
            url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
            async with aiohttp.ClientSession() as client:
                outputs = await asyncio.gather(*(stream(client,url,prompts[i%4]) for i in range(width)))
            assert outputs==expected*(width//4)
            stats = worker.stats()
            print(stats,flush=True)
            assert stats["peak_active"]>64 and stats["peak_batch"]<=64
            assert stats["hits"]==width*page and stats["resident"]==stats["reserved"]==page
            assert not stats["active"] and not stats["queued"]
        finally:
            await runner.cleanup()


asyncio.run(main())
