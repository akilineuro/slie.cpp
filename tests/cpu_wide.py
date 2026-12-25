"""Exercise more resident CPU requests than fit a single 64-position kernel."""
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import BusyError, Engine

model = sys.argv[1]
prefix = " hello"*16
texts = [prefix+x for x in (" tail"," blue"," add"," test")]
watch = (11,60,220,1234)
width = 129
slots = (width+1)*16


def run(limit,reserve=0):
    with Engine(model,slots=slots,public_prefix=prefix,kv_format="bf16",
                concurrency=limit,queue_limit=width-limit,decode_reserve=reserve) as worker:
        ids = [worker.submit(texts[i%len(texts)],3) for i in range(width)]
        try:
            worker.submit(texts[0],1)
            raise AssertionError("accepted overflow")
        except BusyError:
            pass
        results = {i:[] for i in ids}
        start = time.monotonic()
        for tick in range(20):
            events = worker.tick(watch=watch)
            assert 0<len(events)<=64 and len({e.id for e in events})==len(events)
            if reserve and tick==1:
                assert [e.id for e in events]==ids[64:72]+ids[:56]
                assert worker.prompt_progress()==dict.fromkeys(ids[72:],0)
            elif limit==width and tick<2:
                assert [e.id for e in events]==ids[tick*64:tick*64+64]
                assert worker.prompt_progress()==dict.fromkeys(ids[(tick+1)*64:],0)
            for e in events:
                assert e.cached_tokens==16 and e.generated==len(results[e.id])+1
                assert e.active_ns>=0 and e.queue_ns>=0
                results[e.id].append((e.token,e.piece,e.finish,e.logits))
            if all(len(row)==3 for row in results.values()):
                break
        else:
            raise AssertionError("starved request")
        stats = worker.stats()
        assert stats["peak_active"]==limit and stats["peak_batch"]==64,stats
        assert stats["hits"]==width*16 and stats["processed"]==width*3,stats
        assert stats["reserved"]==stats["resident"]==16 and not stats["queued"]
        print(limit,stats["batches"],time.monotonic()-start,flush=True)
        return results


control = run(64)
for wide in (run(width),run(width,56)):
    assert control.keys()==wide.keys()
    for key in control:
        for a,b in zip(control[key],wide[key],strict=True):
            assert a[:3]==b[:3],(key,a,b)
            assert max(abs(x-y) for x,y in zip(a[3],b[3],strict=True))<1e-4,(key,a,b)

# Protect a new prompt even with a full batch of decoders at the head.
# Then cancel all but one decoder. Unused protected rows go back to prompts.
with Engine(model,slots=slots,concurrency=width,public_prefix=prefix,
            decode_reserve=63) as base, base.replica() as worker:
    streams = [worker.submit(texts[0],5) for _ in range(64)]
    assert [e.id for e in worker.tick()]==streams
    newcomer = worker.submit(texts[1],2)
    assert [e.id for e in worker.tick()]==streams[:63]+[newcomer]
    for key in streams[:63]+[newcomer]:
        assert worker.cancel(key)
    prompts = [worker.submit(texts[2],1) for _ in range(65)]
    assert [e.id for e in worker.tick()]==streams[-1:]+prompts[:63]
    assert worker.cancel(streams[-1])
    assert [e.id for e in worker.tick()]==prompts[63:]
    assert worker.stats()["resident"]==16

# A small prompt budget must leave skipped rows ahead of new arrivals.
with Engine(model,slots=slots,concurrency=width,queue_limit=2,public_prefix=prefix,
            prefill_budget=3,decode_reserve=56) as base, base.replica() as worker:
    ids = [worker.submit(texts[0],4) for _ in range(width+2)]
    assert [e.id for e in worker.tick()]==ids[:3]
    assert worker.stats()["peak_active"]==width
    assert worker.cancel(ids[0]) and worker.cancel(ids[70]) and worker.cancel(ids[-1])
    assert not worker.cancel(ids[0])
    rows = worker.tick()
    assert [e.id for e in rows if e.generated==1]==ids[3:6]
    assert [e.id for e in rows if e.generated==2]==ids[1:3]
    assert ids[-2] in worker.prompt_progress()
    for key in ids:
        worker.cancel(key)
    stats = worker.stats()
    assert stats["cancelled_queued"]==1 and stats["cancelled_decode"]==6
    assert stats["cancelled_prefill"]==width-5
    assert stats["resident"]==stats["reserved"]==16 and not stats["pending_prefill"]
    assert not worker.tick()

# Configuring a large logical ceiling must not allocate a proportional event array.
with Engine(model,slots=32,concurrency=2**30) as worker:
    ids = [worker.submit(" hello",2) for _ in range(3)]
    assert len(worker.tick())==2 and worker.stats()["queued"]==1
    assert not worker.prompt_progress()
    assert len(worker.tick())==2
    assert [e.id for e in worker.tick()]==ids[2:]
    assert [e.id for e in worker.tick()]==ids[2:]
    assert not worker.stats()["resident"]


# A full decoder prefix must release one position for prompt progress even
# with no explicit decode reserve. The deferred decoder rotates to the front.
with Engine(model,slots=slots,concurrency=width,public_prefix=prefix,
            mixed_target=32) as worker:
    streams=[worker.submit(texts[0],4) for _ in range(64)]
    assert [e.id for e in worker.tick()]==streams
    job=worker.submit(prefix+" blue"*2,1)
    assert [e.id for e in worker.tick()]==streams[:63]
    assert worker.prompt_progress()[job]==1
    events=worker.tick()
    assert events[0].id==streams[-1] and events[-1].id==job
    assert len(events)==64
    for key in streams:
        assert worker.cancel(key)
    assert worker.stats()["reserved"]==16
