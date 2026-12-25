"""End-to-end key provisioning, CLI startup, permissions and replica checks."""
import asyncio
import os
from pathlib import Path
import re
import sys
import tempfile
import aiohttp

ROOT=Path(__file__).resolve().parents[1]


async def check(model,folder):
    keys=folder/"keys"
    cmd=[sys.executable,str(ROOT/"scripts/provision_access.py"),str(keys),"east:alice","west:bob","--operator","ops:admin"]
    process=await asyncio.create_subprocess_exec(*cmd,stdout=asyncio.subprocess.PIPE)
    output,_=await process.communicate()
    assert process.returncode==0 and not output
    config=keys/"access.json"
    for path in keys.glob("*.key"):
        assert path.read_text().strip() not in config.read_text() and not (path.stat().st_mode&0o077)
    def header(name):
        return {"Authorization":"Bearer "+(keys/f"{name}.key").read_text().strip()}
    async def start(*flags):
        return await asyncio.create_subprocess_exec(
            sys.executable,"-u","-m","slie_cpp.server",model,"--port","0",*flags,
            env=dict(os.environ,PYTHONPATH=str(ROOT/"python")),
            stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.STDOUT)
    for flags in (["--tenant-limit","1"],["--auth-file",str(folder/"missing")]):
        p=await start(*flags)
        try:
            await asyncio.wait_for(p.wait(),10)
            assert p.returncode==2
        finally:
            if p.returncode is None:
                p.terminate()
                await p.wait()
    server=await start("--auth-file",str(config),"--tenant-limit","2","--replicas","2","--slots","512")
    try:
        while True:
            line=await asyncio.wait_for(server.stdout.readline(),30)
            assert line
            addr=re.search(rb"http://127.0.0.1:[0-9]+",line)
            if addr:
                break
        async with aiohttp.ClientSession(base_url=addr.group().decode()) as c:
            assert (await c.get("/v1/models")).status==401
            assert (await c.post("/v1/completions",data=b"not json")).status==401
            a=header("inference-east:alice")
            b=header("inference-west:bob")
            assert (await c.get("/v1/models",headers=a)).status==200
            assert (await c.get("/metrics",headers=b)).status==403
            payload=dict(model="qwen",prompt="def hello():",max_tokens=2)
            async with c.post("/v1/completions",headers=a,json=dict(payload,tenant="west")) as r:
                assert r.status==400
            async with c.post("/v1/completions",headers=a,json=payload) as r:
                assert r.status==200
            async with c.post("/v1/chat/completions",headers=b,json=dict(model="qwen",max_tokens=2,
                    messages=[dict(role="user",content="Hello")])) as r:
                assert r.status==200
            async with c.get("/metrics",headers=header("operator-ops:admin")) as r:
                assert r.status==200
                assert [w["accepted"] for w in (await r.json())["workers"]]==[1,1]
    finally:
        if server.returncode is None:
            server.terminate()
        await server.wait()
    print("Authenticated CLI and two replicas passed")


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(check(sys.argv[1],Path(folder)))
