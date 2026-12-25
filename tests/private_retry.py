"""Native private rewind across physical page boundaries and retirement."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.retries import retry_metal_page

trainer,model = sys.argv[1:3]
backend = sys.argv[3] if len(sys.argv)>3 else "metal"
page = 16 if backend=="cpu" else 64


def event(engine):
    for _ in range(16):
        rows = engine.tick()
        if rows:
            row, = rows
            return row
    raise AssertionError("no progress")


def trace(engine,key,cached,offset=0):
    rows = []
    while True:
        row = event(engine)
        assert row.id==key and row.generated==len(rows)+1+offset and row.cached_tokens==cached,row
        rows.append((row.token,row.piece,row.finish))
        if row.finish:
            return rows


def drained(engine):
    stats = engine.stats()
    assert not any(stats[k] for k in ("active","queued","pending_prefill")),stats
    assert stats["reserved"]==stats["resident"],stats


with TemporaryDirectory() as tmp:
    path = Path(tmp)/"adapter"
    subprocess.run([trainer,model,path,"--epochs","1"],input=b"2 9707 11 17\n",
                   check=True,capture_output=True,timeout=60)
    data = path.read_bytes()
    for prefix in (""," hello"*page):
        with Engine(model,backend=backend,slots=5*page,concurrency=1,public_prefix=prefix,
                    prefill_budget=64) as e:
            slot = e._stage(path,data[-32:].hex(),data[88:120].hex())
            initial = e.stats()
            offset = page if prefix else 0
            for n in (page-1,page,page+1,2*page+1):
                prompt = prefix+" hi"*n
                ref = trace(e,e._submit(slot,prompt,6),offset)
                key = e.submit(prompt,6)
                assert not e._retry_prompt(key,slot)
                for _ in range(3):
                    x = event(e)
                    assert not x.finish and x.prompt_tokens==offset+n,x
                assert not e._retry_prompt(key,0) and not e._retry_prompt(key,slot+100)
                if backend=="cpu":
                    assert not e._retry_metal(key,slot) and not retry_metal_page(e,key,slot)
                assert e._retry_prompt(key,slot)
                assert e.stats()["pending_prefill"]==1
                assert trace(e,key,n+offset-1)==ref
                assert not e._retry_prompt(key,slot)
                drained(e)
                if backend=="metal":
                    key = e.submit(prompt,6)
                    event(e)
                    assert retry_metal_page(e,key,slot)
                    retained = (n-1)//page*page
                    assert e.stats()["pending_prefill"]==n-retained
                    assert trace(e,key,offset+retained)==ref
                    drained(e)
            key = e.submit(prompt,6,temperature=0.1)
            event(e)
            assert not e._retry_prompt(key,slot) and e.cancel(key)
            key = e.submit(prompt,6)
            event(e)
            if backend=="metal":
                assert e._retry_metal(key,slot)
            else:
                assert e._retry_prompt(key,slot)
            assert e.cancel(key)
            key = e.submit(prompt,6)
            event(e)
            assert e._retry_prompt(key,slot) and e._retire(slot)
            assert trace(e,key,n+offset-1)==ref
            key = e.submit(prompt,6)
            event(e)
            assert not e._retry_prompt(key,slot) and e.cancel(key)
            drained(e)
            assert e.stats()["resident"]==initial["resident"]

    if backend=="metal":
        with Engine(model,backend=backend,slots=320,concurrency=1,kv_format="int4") as e:
            prefix = " hello"*33
            assert e.add_metal_prefix(prefix)==33
            target = e._stage(path,data[-32:].hex(),data[88:120].hex())
            for n in (12,31,32,95,96):
                prompt = prefix+" hi"*n
                ref = trace(e,e._submit(target,prompt,6),33)
                key = e.submit(prompt,6)
                event(e)
                assert retry_metal_page(e,key,target)
                retained = max(33,(33+n-1)//64*64)
                assert e.stats()["pending_prefill"]==33+n-retained
                assert trace(e,key,retained)==ref
                drained(e)
            assert e._retire(target)
        with Engine(model,backend=backend,slots=256,concurrency=1,queue_limit=2,pending_limit=64) as e:
            src = e._stage(path,data[-32:].hex(),data[88:120].hex())
            dst = e._stage(path,data[-32:].hex(),data[88:120].hex())
            key = e.submit(" hi"*64,6)
            event(e)
            waiting = e.submit(" hi"*2,6)
            assert not retry_metal_page(e,key,src)
            assert e.stats()["pending_prefill"]==2 and event(e).generated==2
            assert e.cancel(waiting) and retry_metal_page(e,key,src)
            assert e.stats()["pending_prefill"]==64
            x = event(e)
            assert x.generated==1 and x.cached_tokens==0
            assert not retry_metal_page(e,key,dst) and not e._retry_prompt(key,dst)
            assert e.cancel(key)
            drained(e)

    # A sibling still needs the retired source while a live request switches.
    with Engine(model,backend=backend,slots=6*page,concurrency=2,prefill_budget=64) as e:
        def stage():
            return e._stage(path,data[-32:].hex(),data[88:120].hex())

        source,target = stage(),stage()
        prompt = " hi"*8
        ref = trace(e,e._submit(target,prompt,6),0)
        key = e._submit(source,prompt,6)
        other = e._submit(source,prompt,6)
        seen = {key:[],other:[]}
        for _ in range(2):
            for event_row in e.tick():
                seen[event_row.id].append((event_row.token,event_row.piece,event_row.finish))
        assert all(x==ref[:2] for x in seen.values())
        assert not e._retry_prompt(key,source)
        if backend=="metal":
            assert not e._retry_metal(key,target)
        assert e._retire(source) and e._retry_prompt(key,target)
        try:
            stage()
        except ValueError:
            pass
        else:
            raise AssertionError("released sibling pin")
        assert e._retire(target)
        seen[key]=[]
        for _ in range(16):
            for x in e.tick():
                assert x.generated==len(seen[x.id])+1
                assert x.cached_tokens==(7 if x.id==key else 0)
                seen[x.id].append((x.token,x.piece,x.finish))
            if len(seen[other])==6:
                break
        assert seen[other]==ref and 0<len(seen[key])<6
        replacement = stage()
        assert not e._retry_prompt(key,replacement)
        assert seen[key]+trace(e,key,7,len(seen[key]))==ref
        assert e._retire(replacement)
        drained(e)
