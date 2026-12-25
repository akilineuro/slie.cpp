"""Two native workers, simulated release evidence, real probes and local HTTP."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
import time
from unittest.mock import patch

import aiohttp
from aiohttp import web

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, QualityProbe, Repair
from slie_cpp.server import create_app

cli,fit,model,backend = sys.argv[1:]
prompt = "def fixed_value():\n    return"
scope = "synthetic-replicas"
length = 16
storage = "bf16" if backend=="metal" else "fp32"


def prepare(a,b,path):
    d = Deployment(a,scope,replicas=[b],shared=True,mode="assisted",min_canaries=1,
                   canary_every=2,quality_every=2,max_p95_ms=30000,
                   quality_probes=[QualityProbe(prompt,1,b" False")])
    ids = tuple(map(int,subprocess.check_output([cli,"tokenize",model,prompt+" False"]).split()))
    expiry = time.time()+300
    key = d.collect(Repair(scope,expiry,len(ids)-1,ids,True,True,True,True,True))
    c = d.fit(fit,model,path,[key])
    e = Evidence(c.digest,BASE,scope,expiry,6,2,.1,10,0,.0,100.,1<<30,True,True,8,2,0,0)
    return d,c,e


def generate(count,*flags):
    return subprocess.check_output([cli,"generate",model,prompt,"--metal" if backend=="metal" else "--q8",
                                    "--kv-format",storage,"--max-tokens",str(count),*flags])


def wide_retirement(candidate):
    """Retire a real adapter with requests queued, ingesting prompts and decoding."""
    original = generate(3)
    adapted = generate(3,"--adapter",candidate.path)
    assert adapted.startswith(b" False") and original!=adapted
    with Engine(model,slots=96*16,concurrency=96,queue_limit=8,decode_reserve=56) as worker:
        def stage():
            return worker._stage(candidate.path,candidate.digest,BASE)

        version = stage()
        expected,received = {},{}
        def submit(v):
            key = worker._submit(v,prompt,3)
            expected[key] = adapted if v else original
            received[key] = bytearray()
            return key

        def advance():
            events = worker.tick()
            assert len(events)<=64
            for event in events:
                received[event.id].extend(event.piece)
                if event.finish:
                    assert bytes(received[event.id])==expected.pop(event.id)
            return events

        ids = [submit(version if i%2==0 else 0) for i in range(104)]
        for _ in range(32):
            events = advance()
            if events:
                break
        stats = worker.stats()
        assert events and stats["active"]==96 and stats["queued"]==8
        assert worker._retire(version)
        try:
            submit(version)
            raise AssertionError("admitted retired version")
        except ValueError:
            pass
        # One live pin in each state is cancelled. The remaining pinned
        # requests must still produce the adapter's output after retirement.
        active = set(ids[::2])
        decoding = next(e.id for e in events if e.id in active)
        prefilling = next(key for key in worker.prompt_progress() if key in active)
        for key in (decoding,prefilling,ids[96]):
            assert worker.cancel(key)
            del expected[key]
            submit(0)
        for _ in range(64):
            advance()
            if not expected:
                break
        stats = worker.stats()
        assert not expected and not stats["resident"] and not stats["reserved"]
        assert all(stats["cancelled_"+kind]==1 for kind in ("decode","prefill","queued"))
        # Both version slots must be available again after the final pin drains.
        first,second = stage(),stage()
        assert worker._retire(first) and worker._retire(second)
        print("96 active, 8 queued and three cancellations passed CPU adapter retirement")


def native(a,b,root):
    d,c,e = prepare(a,b,root/"native.slie")
    if backend=="cpu":
        wide_retirement(c)
    left,right = d.workers
    base = generate(1)
    old,new = generate(length),generate(length,"--adapter",c.path)
    assert new.startswith(b" False") and not old.startswith(b" False")
    # Reject on worker two after worker one has acquired a real native handle.
    with patch.object(a,"_retire",wraps=a._retire) as retire, patch.object(b,"_stage",side_effect=ValueError("fault")):
        try:
            d.stage(c,e,approved=True)
        except ValueError:
            pass
        else:
            raise AssertionError("partial release")
        retire.assert_called_once()
        failed_id = retire.call_args.args[0]
        try:
            a._submit(failed_id,prompt,1)
        except ValueError:
            pass
        else:
            raise AssertionError("partial stage not retired")
    assert not d.stats()["canary"] and not d.stats()["quality_pending"]
    # Subsequent native IDs now differ. Hold worker two in staging while both serve.
    ready,go = Event(),Event()
    original = b._stage
    def hold(*args):
        ready.set()
        assert go.wait(30)
        return original(*args)
    received,expected = {},{}
    def submit(w,n,text):
        k = w.submit(prompt,n)
        expected[w,k] = text
        received[w,k] = bytearray()
        return k
    def tick(w):
        for event in w.tick():
            key = (w,event.id)
            received[key].extend(event.piece)
            if event.finish:
                assert bytes(received[key]) == expected.pop(key),key
    with patch.object(b,"_stage",hold), ThreadPoolExecutor(1) as executor:
        task = executor.submit(d.stage,c,e,approved=True)
        try:
            assert ready.wait(30)
            assert submit(left,length,old)==submit(right,length,old)
            tick(left)
            tick(right)
            assert d.stats()["version"]==BASE and not d.stats()["canary"]
        finally:
            go.set()
        task.result()
    assert d._trial[0][0]!=d._trial[0][1]
    tick(left)
    assert not d.stats()["canary"] and d.stats()["quality_pending"]
    submit(left,1,base)
    tick(left)
    tick(right)
    assert d.stats()["canary"] and d.stats()["quality_passed"]==2
    submit(left,1,b" False")
    tick(left)
    assert d.stats()["version"]==BASE
    submit(right,1,b" False")
    tick(right)
    assert all(s["version"]==c.digest for s in d.stats()["workers"])
    for w in d.workers:
        submit(w,length,new)
        submit(w,1,b" False")
        tick(w)
    assert d.stats()["quality_pending"]
    tick(left)
    original_tick = b.tick
    internal = next(iter(d._checks.values())).key
    assert internal and not right.cancel(internal)
    def fault():
        return [replace(event,piece=b"corrupt") if event.id==internal else event for event in original_tick()]
    with patch.object(b,"tick",fault):
        tick(right)
    s = d.stats()
    assert s["quality_failed"]==s["rollbacks"]==1 and not s["quality_pending"],s
    assert all(w["version"]==BASE for w in s["workers"])
    for w in d.workers:
        submit(w,1,base)
    for _ in range(length+2):
        for w in d.workers:
            tick(w)
        if not expected:
            break
    assert not expected
    assert all(not w["reserved"] and not w["resident"] for w in d.stats()["workers"])
    print(backend,len(received),"replies matched through partial staging, promotion and quality rollback")


async def http(a,b,root):
    d,c,e = prepare(a,b,root/"http.slie")
    runner = web.AppRunner(create_app(d),access_log=None,handler_cancellation=True)
    await runner.setup()
    try:
        await web.TCPSite(runner,"127.0.0.1",0).start()
        url=f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
        async with aiohttp.ClientSession() as client:
            short=dict(model="qwen",prompt=prompt,max_tokens=1)
            await asyncio.to_thread(d.stage,c,e,approved=True)
            for _ in range(500):
                if d.stats()["canary"]:
                    break
                await asyncio.sleep(.01)
            assert d.stats()["quality_passed"]==2 and d.stats()["canary"]
            for digest in (BASE,c.digest):
                async with client.post(url,json=short) as r:
                    assert r.status==200 and (await r.json())["choices"][0]["text"]==" False"
                assert d.stats()["version"]==digest
            reference=await asyncio.to_thread(generate,64,"--adapter",c.path)
            data=dict(short,max_tokens=64,stream=True)
            async with client.post(url,json=data) as stream:
                first=await stream.content.readline()
                assert first.startswith(b"data: ") and any(w["active"] for w in d.stats()["workers"])
                await asyncio.to_thread(d.incident,c.digest)
                async with client.post(url,json=short) as reverted:
                    assert reverted.status==200 and (await reverted.json())["choices"][0]["text"]!=" False"
                lines=(first+await stream.read()).splitlines()
                assert b"data: [DONE]" in lines
                answer="".join(json.loads(line[6:])["choices"][0]["text"] for line in lines
                               if line.startswith(b"data: {"))
                assert answer==reference.decode(errors="replace")
            assert d.stats()["version"]==BASE and d.stats()["rollbacks"]==1
            print(backend,"idle probes and pinned HTTP stream through rollback passed")
    finally:
        await runner.cleanup()


with tempfile.TemporaryDirectory() as tmp, Engine(model,backend=backend,slots=1024,
        concurrency=8,kv_format=storage) as a, a.replica() as b:
    native(a,b,Path(tmp))
    asyncio.run(asyncio.wait_for(http(a,b,Path(tmp)),90))
