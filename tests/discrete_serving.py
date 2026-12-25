"""One real Qwen model, bounded shared pool and a temporary output head."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine, BusyError

cli,fit,model,backend = sys.argv[1:5]
prefix = " hello"*16
prompt = prefix+" test"
other = prefix+" blue"
slots = 16*25
cost = 24576


def reject(f,error=ValueError):
    try:
        f()
    except error:
        return
    raise AssertionError("invalid configuration or admission succeeded")


def reference(text,adapter=None,count=2):
    args = ["--adapter",adapter] if adapter else []
    return subprocess.check_output([cli,"generate",model,text,"--max-tokens",str(count),*args],timeout=90)


for params in (dict(q8=True),dict(kv_format="int4" if backend=="cuda" else "bf16"),dict(slots=15),dict(slots=16,public_prefix=prefix)):
    reject(lambda:Engine(model,backend=backend,**params))
for unavailable in {"cuda","hip","host-check"}-{backend}:
    reject(lambda:Engine(model,backend=unavailable))

with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)/"test.slie"
    ids = subprocess.check_output([cli,"tokenize",model,prompt+" False"]).split()
    assert len(ids)==18 and ids[:-1]==subprocess.check_output([cli,"tokenize",model,prompt]).split()
    recipe = b"17 "+b" ".join(ids)+b"\n"
    subprocess.run([fit,model,path,"--epochs","20"],input=recipe,check=True,timeout=120)
    plain,blue,trained = reference(prompt),reference(other),reference(prompt,path)
    assert plain!=trained and trained.startswith(b" False"),(plain,trained)
    with Engine(model,backend=backend,concurrency=24,public_prefix=prefix,
                queue_limit=1,slots=1000000,kv_bytes=(slots+1)*cost) as engine:
        before = engine.stats()
        assert before["capacity"]==slots and before["resident"]==before["reserved"]==16
        assert before["bytes_per_token"]==cost
        version = engine._stage(path,path.read_bytes()[-32:].hex(),"0"*64)
        assert engine.stats()["resident"]==engine.stats()["reserved"]==16
        with engine.replica() as sibling:
            assert engine.shares_model(sibling)
            reject(lambda: sibling._submit(version,prompt,2))
            sibling.submit(prompt,2)
            assert b"".join(ev.piece for _ in range(2) for ev in sibling.tick())==plain
            assert sibling.stats()["hits"]==16 and engine.stats()["hits"]==0
        expected,outputs = {},{}
        for i in range(25):
            v,text,result = [(version,prompt,trained),(0,other,blue),(0,prompt,plain)][i%3]
            key = engine._submit(v,text,2)
            expected[key]=result
            outputs[key]=bytearray()
        reject(lambda:engine.submit(prompt,2),BusyError)
        events = engine.tick()
        assert len(events)==24 and all(not ev.finish and ev.cached_tokens==16 for ev in events)
        for ev in events:
            outputs[ev.id].extend(ev.piece)
        s = engine.stats()
        assert (s["active"],s["queued"],s["reserved"],s["resident"],s["hits"])==(24,1,400,400,384),s
        assert engine._retire(version)
        reject(lambda:engine._submit(version,prompt,2))
        for _ in range(4):
            for ev in engine.tick():
                assert ev.cached_tokens==16
                outputs[ev.id].extend(ev.piece)
                if ev.finish:
                    assert outputs[ev.id]==expected.pop(ev.id)
            if not expected:
                break
        s = engine.stats()
        assert not expected and s["resident"]==s["reserved"]==16 and s["hits"]==400
        assert s["processed"]==50 and not s["active"] and not s["queued"]
        engine.set_prefill_budget(2)
        key = engine.submit(prefix+" apple"*19,2)
        assert not engine.tick() and engine.stats()["processed"]==52
        assert engine.cancel(key) and engine.stats()["resident"]==16
        s = engine.stats()
        assert s["cancelled_prefill"]==1 and s["cancelled_prompt_tokens"]==2, s
        assert not (s["cancelled_generated_tokens"] or s["cancelled_queued"] or s["cancelled_decode"]), s
        engine.set_prefill_budget(0)
        # Mix decode with continuation chunks and another public hit.
        engine.set_prefill_budget(4)
        long_text=prefix+" apple"*6
        expected={}
        for text in (prompt,long_text,other):
            expected[engine.submit(text,2)]=reference(text)
        outputs={key:bytearray() for key in expected}
        start=engine.stats()
        ticks=[]
        for _ in range(3):
            events=engine.tick()
            ticks.append([ev.id for ev in events])
            for ev in events:
                outputs[ev.id].extend(ev.piece)
        first,second,third=expected
        # The wide CUDA scheduler divides four prompt positions among
        # the three requests (1, 2, 1). The reference scheduler uses 1, 3, 0.
        if backend=="cuda" and os.getenv("SLIE_TEST_FAIR_CUDA")=="1":
            assert ticks==[[first,third],[first,second,third],[second]],ticks
        else:
            assert ticks==[[first],[first,second,third],[second,third]],ticks
        assert outputs==expected
        end=engine.stats()
        assert end["hits"]-start["hits"]==48 and end["processed"]-start["processed"]==11
        assert end["resident"]==end["reserved"]==16
        engine.set_prefill_budget(0)
        engine.set_decode_prefill_budget(2)
        stream=engine.submit(prompt,3)
        assert [ev.id for ev in engine.tick()]==[stream]
        long_id=engine.submit(long_text,1)
        before=engine.stats()["processed"]
        assert [ev.id for ev in engine.tick()]==[stream]
        assert engine.stats()["processed"]-before==3
        assert engine.cancel(stream)
        assert [ev.id for ev in engine.tick()]==[long_id]
        engine.set_decode_prefill_budget(0)
        if "--http" in sys.argv:
            import asyncio
            import aiohttp
            import json
            from aiohttp import web
            from slie_cpp.server import create_app
            async def stream():
                runner = web.AppRunner(create_app(engine),access_log=None)
                await runner.setup()
                try:
                    await web.TCPSite(runner,"127.0.0.1",0).start()
                    url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
                    async with aiohttp.ClientSession() as client:
                        async with client.post(url,json=dict(model="qwen",prompt=prompt,max_tokens=2,
                                                             temperature=0,stream=True)) as response:
                            assert response.status==200
                            packets=[row[6:] for row in (await response.text()).splitlines() if row.startswith("data: ")]
                            assert packets[-1]=="[DONE]"
                            got="".join(json.loads(row)["choices"][0]["text"] for row in packets[:-1])
                            assert got==plain.decode(errors="replace")
                    print("loopback streaming matched")
                finally:
                    await runner.cleanup()
            asyncio.run(stream())
        assert engine.stats()["resident"]==engine.stats()["reserved"]==16
        print(backend,"25 outputs matched, including queued retired adapter, shared prefix and cancellation")
