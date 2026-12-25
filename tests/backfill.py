"""Real scheduler checks under KV pressure with two private pages and a public prefix."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import BusyError, Engine

model,backend = sys.argv[1:]
page = 64 if backend=="metal" else 16
prefix = " hello"*64


def reject(engine,value):
    try:
        engine.set_max_bypasses(value)
    except ValueError:
        return
    raise AssertionError("invalid limit accepted")


def run(engine,enabled):
    for value in (-1,False,2**32):
        reject(engine,value)
    stream = engine.submit(prefix+" blue",8)
    large = engine.submit(prefix+" apple",page+1)
    other = engine.submit(prefix+" white",page+1)
    small = engine.submit(prefix+" sun",1)
    reject(engine,0)
    first = engine.tick()
    assert [e.id for e in first]==([stream,small] if enabled else [stream])
    assert all(e.cached_tokens==64 for e in first)
    assert engine.stats()["pending_prefill"]==(2 if enabled else 3)
    assert engine.stats()["reserved"]==64+page
    assert engine.cancel(large)
    # Both skipped requests were charged. Cancelling the first cannot reset the second.
    last = engine.submit(prefix+" red",1)
    assert [e.id for e in engine.tick()]==[stream]
    assert engine.cancel(stream)
    assert [e.id for e in engine.tick()]==[other]
    assert engine.stats()["reserved"]==64+page*2
    assert engine.cancel(other)
    final = engine.tick()
    assert {e.id for e in final}==({last} if enabled else {small,last})
    stats = engine.stats()
    assert stats["reserved"]==stats["resident"]==64
    assert not stats["pending_prefill"] and not stats["queued"] and not stats["active"]
    return {e.id:e.token for e in first+final}


with Engine(model,backend=backend,concurrency=4,slots=64+2*page,public_prefix=prefix,
            max_bypasses=1) as source, source.replica() as worker:
    source.set_max_bypasses(0)
    assert run(source,False)==run(worker,True)
    worker.set_max_bypasses(2)
    stream = worker.submit(prefix+" blue",8)
    large = worker.submit(prefix+" white",page+1)
    small = [worker.submit(prefix+" red",1) for _ in range(3)]
    for key in small[:2]:
        assert [e.id for e in worker.tick()]==[stream,key]
    assert [e.id for e in worker.tick()]==[stream]
    assert worker.cancel(stream) and worker.cancel(large)
    assert [e.id for e in worker.tick()]==small[2:]
    assert worker.stats()["reserved"]==64

    # A full batch of blocked requests bounds the scan. Failed scans consume
    # no allowance, so one cancellation brings the small job into reach.
    worker.set_max_bypasses(1)
    live = worker.submit(prefix+" blue",8)
    blocked = [worker.submit(prefix+" apple",page+1) for _ in range(4)]
    tail = worker.submit(prefix+" red",1)
    assert [e.id for e in worker.tick()]==[live]
    assert worker.cancel(blocked.pop())
    assert [e.id for e in worker.tick()]==[live,tail]
    assert worker.cancel(live)
    for key in blocked:
        assert worker.cancel(key)
    assert worker.stats()["reserved"]==64 and not worker.stats()["pending_prefill"]

# Aging and bounded priority under active-slot pressure, independent of KV pressure.
import time


def admission_order(worker,delay=0):
    before=worker.stats()
    first=worker.submit(" blue",1)
    if delay:
        time.sleep(delay)
    large=worker.submit(prefix+" apple"*(page+1),1)
    later=worker.submit(" red"*(page+1),1)
    try:
        worker.set_prompt_lead_us(0)
    except ValueError:
        pass
    else:
        raise AssertionError("changed prompt lead with outstanding jobs")
    events=[]
    for _ in range(10):
        events.extend(worker.tick())
        if len(events)==3:
            break
    assert len(events)==3 and all(e.finish for e in events)
    after=worker.stats()
    assert after["hits"]-before["hits"]==64
    assert after["reserved"]==after["resident"]==64 and after["pending_prefill"]==0
    return [e.id for e in events],{e.id:e.token for e in events},[first,large,later]


with Engine(model,backend=backend,concurrency=1,queue_limit=4,slots=512,
            public_prefix=prefix,max_bypasses=1,prompt_lead_us=1000000) as original, original.replica() as child:
    reject(original,0)
    original.set_prompt_lead_us(0)
    original.set_max_bypasses(0)
    for invalid in (True,-1,2**32,1):
        try:
            original.set_prompt_lead_us(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid or unbounded prompt lead")
    order,baseline,ids=admission_order(original)
    assert order==ids
    order,prioritized,ids=admission_order(child)
    assert order==[ids[1],ids[0],ids[2]] and baseline==prioritized
    child.set_prompt_lead_us(1)
    order,_,ids=admission_order(child,.005)
    assert order==ids
    # Same private prompt length. Reusing the public prefix grants no priority.
    child.set_prompt_lead_us(2**32-1)
    first=child.submit(" blue",1)
    cached=child.submit(prefix+" apple",1)
    assert [e.id for e in child.tick()]==[first]
    assert child.cancel(cached)
    # A priority admission charges the skipped job even if later cancelled.
    short=child.submit(" blue",1)
    long=child.submit(" red"*130,1)
    assert child.tick()==[]
    assert child.cancel(long)
    newer=child.submit(" blue"*(page+1),1)
    assert [e.id for e in child.tick()]==[short]
    assert child.cancel(newer)
    assert child.stats()["reserved"]==64 and not child.stats()["pending_prefill"]
    print("Bounded admission priority, aging, prefix reuse, replica and cancellation passed")


with Engine(model,backend=backend,concurrency=1,queue_limit=4,slots=512,
            public_prefix=prefix,pending_limit=66) as original, original.replica() as child:
    original.set_pending_limit(0)
    uncapped = original.submit(prefix+" red"*67,1)
    assert original.cancel(uncapped)
    for value in (True, -1, 2**64):
        try:
            child.set_pending_limit(value)
        except ValueError:
            continue
        raise AssertionError("invalid pending limit")
    try:
        child.submit(prefix+" red"*67,1)
    except ValueError as exc:
        assert "exceeds pending token limit" in str(exc)
    else:
        raise AssertionError("oversized prompt admitted")
    active = child.submit(prefix+" red"*65,2)
    waiting = child.submit(" blue",1)
    before = child.stats()
    assert before["pending_prefill"]==66
    try:
        child.set_pending_limit(0)
    except ValueError:
        pass
    else:
        raise AssertionError("changed pending limit in flight")
    try:
        child.submit(" green",1)
    except BusyError as exc:
        assert "pending token budget full" in str(exc)
    else:
        raise AssertionError("admitted above pending limit")
    assert before==child.stats()
    assert not child.tick()
    assert child.stats()["pending_prefill"]==2
    replacement = child.submit(" white"*64,1)
    assert replacement==waiting+1 and child.stats()["pending_prefill"]==66
    assert child.cancel(waiting) and child.cancel(replacement)
    assert child.stats()["pending_prefill"]==1
    assert [e.id for e in child.tick()]==[active]
    assert child.stats()["pending_prefill"]==0
    later = child.submit(prefix+" red"*66,1)
    assert child.cancel(later) and child.cancel(active)
    assert child.stats()["reserved"]==64 and not child.stats()["pending_prefill"]
    child.set_pending_limit(2**64-1)
    print("Pending prompt work, reuse, transient overload, progress and recovery passed")

# The last queue position is eligible by remaining input length only.
with Engine(model,backend=backend,concurrency=1,queue_limit=1,slots=512,
            public_prefix=prefix,pending_limit=5,last_slot_min=4) as original, original.replica() as child:
    original.set_last_slot_min(0)
    first=original.submit(" red",1)
    second=original.submit(" red",1)
    assert original.cancel(first) and original.cancel(second)
    for setter,value in [(child.set_last_slot_min,6),(child.set_pending_limit,3),
                         (child.set_last_slot_min,True),(child.set_last_slot_min,-1)]:
        try:
            setter(value)
        except ValueError:
            continue
        raise AssertionError("incompatible last slot configuration")
    first=child.submit(" red",2)
    try:
        child.set_last_slot_min(0)
    except ValueError as exc:
        assert "idle" in str(exc)
    else:
        raise AssertionError("reservation changed while busy")
    before=child.stats()
    for text,reason in [(prefix+" blue"*3,"request queue full"),
                        (prefix+" blue"*5,"pending token budget full")]:
        try:
            child.submit(text,1)
        except BusyError as exc:
            assert str(exc)==reason
        else:
            raise AssertionError("incorrect admission")
        assert child.stats()==before
    second=child.submit(prefix+" blue"*4,1)
    assert second==first+1 and child.stats()["pending_prefill"]==5
    assert child.cancel(second)
    assert [e.id for e in child.tick()]==[first]
    try:
        child.submit(" red",1)
    except BusyError:
        pass
    else:
        raise AssertionError("active request did not count")
    second=child.submit(" blue"*4,1)
    assert child.cancel(first) and child.cancel(second)
    child.set_last_slot_min(0)
    assert child.stats()["reserved"]==64
    print("Final queue reservation, pending budget, prefix, replica and cancellation passed")

with Engine(model,backend=backend,concurrency=1,queue_limit=0,slots=512) as immediate:
    try:
        immediate.set_last_slot_min(1)
    except ValueError:
        pass
    else:
        raise AssertionError("reserved a slot without queue capacity")
