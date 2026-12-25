"""Local CPU or Metal public snapshots across two independent server processes."""
import asyncio
import hashlib
import os
from pathlib import Path
import re
import sys
import tempfile

import aiohttp

python = str(Path(__file__).resolve().parents[1]/"python")
sys.path.insert(0,python)
from slie_cpp import Engine

model = sys.argv[1]
backend = "cpu" if "--cpu" in sys.argv else "metal"


def deny(**kwargs):
    try:
        with Engine(model,**kwargs):
            raise AssertionError("invalid snapshot options accepted")
    except ValueError:
        pass


async def serve(system,path,restored,workers=1):
    server = await asyncio.create_subprocess_exec(
        sys.executable,"-u","-m","slie_cpp.server",model,"--port","0","--backend",backend,
        "--replicas",str(workers),"--slots","768" if restored else "512","--kv-format","bf16",
        "--public-system-file",str(system),"--public-snapshot",str(path),
        env=dict(os.environ,PYTHONPATH=python),stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT)
    try:
        logs = []
        while True:
            line = await asyncio.wait_for(server.stdout.readline(),30)
            assert line, logs
            logs.append(line)
            found = re.search(rb"http://127\.0\.0\.1:[0-9]+",line)
            if found:
                break
        assert (b"Public KV snapshot "+(b"restored" if restored else b"created")+b"\n") in logs, logs
        assert path.stat().st_size==64*12288+72
        assert path.stat().st_mode&0o077==0
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        endpoint = found.group().decode()
        async with aiohttp.ClientSession() as session:
            async def chat(text,expected):
                data = dict(model="qwen",max_tokens=4,messages=[
                    dict(role="system",content=text),dict(role="user",content=" private"*70)])
                async with session.post(endpoint+"/v1/chat/completions",json=data) as r:
                    assert r.status==200,await r.text()
                    result = await r.json()
                    assert result["usage"]["prompt_tokens_details"]["cached_tokens"]==expected
                    return result["choices"][0]["message"]["content"]
            public = system.read_text()
            output = await asyncio.gather(chat(public,64),chat("changed"+public,0),chat(public,64))
            assert output[0]==output[2]
            async with session.get(endpoint+"/metrics") as r:
                stats = await r.json()
                states = [stats] if workers==1 else stats["workers"]
                assert len(states)==workers and sum(s["hits"] for s in states)==128
                assert all(s["resident"]==s["reserved"]==64 for s in states)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        return output,digest
    finally:
        if server.returncode is None:
            server.terminate()
        await server.wait()


async def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        path,system = root/"public.kv",root/"system.txt"
        system.write_text(" hello"*64)
        for options in (dict(backend="cuda"),dict(backend="metal",q8=True)):
            deny(public_snapshot=path,public_prefix=system.read_text(),**options)
        deny(public_snapshot=path,public_prefix="short",backend=backend,slots=512)
        assert not path.exists()
        fresh = await serve(system,path,False)
        assert fresh==await serve(system,path,True)
        assert fresh==await serve(system,path,True,2)
        assert set(root.iterdir())=={path,system}
        print("Fresh and restored chat responses, private isolation and snapshot immutability passed")


asyncio.run(main())
