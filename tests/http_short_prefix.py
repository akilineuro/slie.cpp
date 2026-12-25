"""Real loopback server with two startup prefixes and two Metal replicas."""
import asyncio
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import aiohttp


async def test(root,base=""):
    env = dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/"python"))
    files = []
    prompts = [(" hello"*12,12),(" example"*43,43),(" miss"*13,0)]
    if base:
        prompts=[(base+p,n+64) for p,n in prompts]
    for i,(text,_) in enumerate(prompts[:2]):
        path = root/f"demo{i}"
        path.write_text(text)
        files.extend(["--metal-prefix-file",str(path)])
    cmd = [sys.executable,"-u","-m","slie_cpp.server",sys.argv[1],"--port","0",*files]
    async def launch(*flags):
        return await asyncio.create_subprocess_exec(*cmd,*flags,env=env,
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
    for options in ([],["--backend","metal","--public-prefix","x"],
                    ["--backend","metal","--public-snapshot",str(root/"file")]):
        bad = await launch(*options)
        try:
            logs,_ = await asyncio.wait_for(bad.communicate(),15)
            assert bad.returncode==2 and b"--metal-prefix-file" in logs,logs
        finally:
            if bad.returncode is None:
                bad.terminate()
                await bad.wait()
    server = await launch("--backend","metal","--public-prefix",base,"--slots","512","--concurrency","4","--replicas","2")
    try:
        logs = []
        while True:
            line = await asyncio.wait_for(server.stdout.readline(),30)
            assert line,logs
            logs.append(line)
            address = re.search(rb"http://127\.0\.0\.1:[0-9]+",line)
            if address:
                break
        url = address.group().decode()
        async with aiohttp.ClientSession() as client:
            async def one(i,stream):
                prefix,hits = prompts[i%3]
                body = dict(model="qwen",prompt=prefix+" private",max_tokens=5,stream=stream)
                if stream:
                    body.update(stream_options={"include_usage":True})
                async with client.post(url+"/v1/completions",json=body) as r:
                    assert r.status==200,await r.text()
                    if stream:
                        lines = [s async for s in r.content if s.startswith(b"data: ")]
                        assert lines.pop()==b"data: [DONE]\n"
                        chunks = [json.loads(s[6:]) for s in lines]
                    else:
                        chunks = [await r.json()]
                    usage = chunks[-1]["usage"]
                    assert usage["prompt_tokens_details"]["cached_tokens"]==hits,usage
                    assert usage["prompt_tokens"]>hits
                    return "".join(c["text"] for row in chunks for c in row["choices"])
            reference = [await one(i,False) for i in range(3)]
            observed = await asyncio.gather(*(one(i,True) for i in range(24)))
            assert observed==reference*8
            async with client.get(url+"/metrics") as r:
                workers = (await r.json())["workers"]
                assert len(workers)==2 and sum(w["hits"] for w in workers)==9*sum(n for _,n in prompts),workers
                assert all(w["hits"] and w["reserved"]==w["resident"]==(192 if base else 128) for w in workers)
    finally:
        if server.returncode is None:
            server.terminate()
        await server.wait()


with tempfile.TemporaryDirectory() as tmp:
    asyncio.run(test(Path(tmp)))
    asyncio.run(test(Path(tmp)," hello"*64))
