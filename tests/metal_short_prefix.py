"""Short public prefixes, full-page reservations and private suffix isolation."""
from pathlib import Path
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine, BusyError

model = sys.argv[1]
short = " hello"*11
long = " hello"*33
other = " example"*63
prompts = [short+" test",long+" blue",other+" red"*73,short+" one"*65,
           long+" test"*32,other+" walk",short," unrelated",long]
expected = [11,33,63,11,33,63,0,0,11]


def reject(f,*args):
    try:
        f(*args)
    except ValueError:
        return
    raise AssertionError("invalid action accepted")


def run(engine,hits):
    ids = {engine.submit(p,4):i for i,p in enumerate(prompts)}
    records = [[] for _ in prompts]
    for _ in range(128):
        for event in engine.tick(watch=[42,123,456]):
            i = ids[event.id]
            assert event.cached_tokens==hits[i],(i,event.cached_tokens)
            records[i].append((event.token,event.logits,event.prompt_tokens))
            if event.finish:
                del ids[event.id]
        stats = engine.stats()
        assert stats["resident"]<=stats["reserved"]<=stats["capacity"]
        if not ids:
            return records
    raise AssertionError("did not drain")


for fmt in ("fp32","bf16","int8","int4"):
    with Engine(model,backend="metal",slots=1024,concurrency=5,kv_format=fmt,
                prefill_budget=128,decode_prefill_budget=32,metal_join_pages=True) as engine:
        baseline = run(engine,[0]*len(prompts))
    with Engine(model,backend="metal",slots=1024,concurrency=5,kv_format=fmt,
                prefill_budget=128,decode_prefill_budget=32,metal_join_pages=True) as engine:
        for p in ("",None," hello"*64):
            reject(engine.add_metal_prefix,p)
        for p,n in ((long,33),(short,11),(other,63)):
            assert engine.add_metal_prefix(p)==n
            reject(engine.add_metal_prefix,p)
        assert engine.stats()["reserved"]==192
        with engine.replica() as replica:
            previous = None
            delta = 0
            for worker in (engine,replica):
                actual = run(worker,expected)
                if previous is not None:
                    assert previous==actual
                previous = actual
                for first,second in zip(baseline,actual,strict=True):
                    assert len(first)==len(second)
                    for (a,x,m),(b,y,n) in zip(first,second,strict=True):
                        assert (a,m)==(b,n),(fmt,a,b,m,n)
                        assert len(x)==len(y)==3 and all(map(math.isfinite,x+y))
                        delta = max(delta,max(abs(u-v) for u,v in zip(x,y,strict=True)))
                        # Compressed histories can change when a prompt is split.
                        # metal_pool.cpp separately requires exact same-split logits.
                        if fmt=="fp32":
                            assert delta<.005
                stats = worker.stats()
                assert stats["hits"]==sum(expected) and stats["reserved"]==stats["resident"]==192,stats
                reject(worker.add_metal_prefix," late")
        print(fmt,delta,engine.stats(),flush=True)

with Engine(model,backend="metal",slots=128,concurrency=2) as e:
    e.add_metal_prefix(other)
    reject(e.add_metal_prefix,short)
    reject(e.submit,other+" world",2)
    e.set_pending_limit(1)
    a = e.submit(other+" world",1)
    assert e.stats()["pending_prefill"]==1 and e.cancel(a)
    assert e.stats()["reserved"]==64
with Engine(model,backend="metal",slots=256,public_prefix=short) as e:
    reject(e.add_metal_prefix,short)
with Engine(model,backend="cpu",slots=256) as e:
    reject(e.add_metal_prefix,short)

with Engine(model,backend="metal",slots=192,concurrency=1,queue_limit=1,last_slot_min=129) as e:
    reject(e.add_metal_prefix,short)
    e.set_last_slot_min(128)
    e.add_metal_prefix(short)
    reject(e.set_last_slot_min,129)
    e.set_last_slot_min(2)
    first=e.submit(" red",1)
    try:
        e.submit(short+" blue",1)
    except BusyError:
        pass
    else:
        raise AssertionError("copied prefix counted toward queue reservation")
    second=e.submit(short+" blue blue",1)
    assert e.stats()["pending_prefill"]==3
    assert e.cancel(first) and e.cancel(second)

# Each extension is keyed by the whole shared context, including its position.
base=" hello"*128
prompts=[base+long+" blue",base+short+" blue",base+other+" walk"*69,
         base+" unrelated",long+" blue",base+short,base+long,base+" hello",base]
expected=[161,139,191,128,0,128,139,128,64]  # exact 128-token input needs the second page for logits
for fmt in ("fp32","bf16","int8","int4"):
    options=dict(backend="metal",slots=1536,concurrency=5,kv_format=fmt,
                 prefill_budget=128,decode_prefill_budget=32,metal_join_pages=True)
    with Engine(model,**options) as e:
        reference=run(e,[0]*len(prompts))
    with Engine(model,public_prefix=base,**options) as e:
        for bad in (base,short," blue"*128+short,base+" red"*64):
            reject(e.add_metal_prefix,bad)
        for text,n in ((short,11),(long,33),(other,63)):
            assert e.add_metal_prefix(base+text)==128+n
            reject(e.add_metal_prefix,base+text)
        with e.replica() as replica:
            for worker in (e,replica):
                assert worker.stats()["hits"]==0
                result=run(worker,expected)
                for a,b in zip(reference,result,strict=True):
                    assert [(t,n) for t,_,n in a]==[(t,n) for t,_,n in b],(fmt,a,b)
                    if fmt=="fp32":
                        assert max(abs(u-v) for x,y in zip(a,b) for u,v in zip(x[1],y[1]))<.005
                stats=worker.stats()
                assert stats["hits"]==sum(expected) and stats["reserved"]==stats["resident"]==320,stats
                reject(worker.add_metal_prefix,base+" late")
with Engine(model,backend="metal",slots=256,public_prefix=base,concurrency=1) as e:
    assert e.add_metal_prefix(base+other)==191
    reject(e.add_metal_prefix,base+short)
    reject(e.submit,base+other+" blue",2)
    e.set_pending_limit(1)
    key=e.submit(base+other+" blue",1)
    assert e.stats()["pending_prefill"]==1 and e.cancel(key)
    assert e.stats()["reserved"]==e.stats()["resident"]==192
