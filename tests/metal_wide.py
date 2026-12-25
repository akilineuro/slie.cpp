"""Exercise KV-bounded Metal admission beyond one 64-event dispatch."""
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import BusyError, Engine

MODEL = sys.argv[1]
PREFIX = " hello"*64
WIDTH = 129
TEXT = [PREFIX+w for w in (" tail"," blue"," add"," test")]
WATCH = (11,60,220,1234)


def drained(e, resident=64):
    stats = e.stats()
    assert stats["resident"] == stats["reserved"] == resident, stats
    assert not any(stats[k] for k in ("queued","active","pending_prefill")), stats
    assert not e.tick() and not e.prompt_progress()


def run(limit):
    with Engine(MODEL, backend="metal", slots=(WIDTH+1)*64, public_prefix=PREFIX,
                kv_format="bf16", concurrency=limit, queue_limit=WIDTH-limit) as e:
        ids = [e.submit(TEXT[i%4],3) for i in range(WIDTH)]
        try:
            e.submit(TEXT[0],1)
        except BusyError:
            pass
        else:
            raise AssertionError("accepted overflow")
        rows = {k:[] for k in ids}
        start = time.monotonic()
        for i in range(12):
            events = e.tick(watch=WATCH)
            assert 0 < len(events) <= 64 and len({x.id for x in events}) == len(events)
            if limit == WIDTH and i < 2:
                assert [x.id for x in events] == ids[64*i:64*(i+1)]
                assert e.prompt_progress() == dict.fromkeys(ids[64*(i+1):],0)
            if limit == WIDTH and i == 2:
                assert [x.id for x in events] == ids[128:] + ids[:63]
            for x in events:
                assert x.cached_tokens == 64 and x.generated == len(rows[x.id])+1
                assert x.queue_ns >= 0 and x.active_ns >= 0
                rows[x.id].append((x.token,x.piece,x.finish,x.logits))
            stats = e.stats()
            assert stats["resident"] <= stats["reserved"] <= stats["capacity"]
            if not stats["active"] and not stats["queued"]:
                break
        drained(e)
        assert all(len(row) == 3 and row[-1][2] == "length" for row in rows.values())
        assert stats["peak_active"] == limit and stats["peak_batch"] == 64, stats
        assert stats["hits"] == WIDTH*64 and stats["processed"] == WIDTH*3, stats
        print("active",limit,"ticks",stats["batches"],"seconds",time.monotonic()-start,flush=True)
        return list(rows.values())


control = run(64)
candidate = run(WIDTH)
error = 0.
for first,second in zip(control,candidate,strict=True):
    for a,b in zip(first,second,strict=True):
        assert a[:3] == b[:3], (a,b)
        assert len(a[3]) == len(b[3]) == len(WATCH)
        for x,y in zip(a[3],b[3],strict=True):
            assert abs(x-y) < 1e-4,(x,y)
            error = max(error,abs(x-y))
print("max watched logit error",error,flush=True)

# Rotate only serviced requests. Leave an unserved prompt ahead of new
# admissions and charge a half-page budget in addition to decoder work.
with Engine(MODEL,backend="metal",kv_format="int4",slots=64*(WIDTH+1),
            public_prefix=PREFIX,concurrency=WIDTH,queue_limit=2,
            prefill_budget=64,decode_prefill_budget=32,metal_backfill=True) as base, base.replica() as e:
    ids = [e.submit(PREFIX+" test"*2,5) for _ in range(WIDTH+2)]
    assert [x.id for x in e.tick()] == ids[:32]
    assert e.stats()["queued"] == 2 and e.stats()["peak_active"] == WIDTH
    assert e.cancel(ids[0]) and e.cancel(ids[100]) and e.cancel(ids[-1])
    old = e.stats()["processed"]
    events = e.tick()
    assert [x.id for x in events if x.generated == 1] == ids[32:48]
    assert [x.id for x in events if x.generated == 2] == ids[1:32]
    assert e.stats()["processed"] - old == 32+31
    assert ids[-2] in e.prompt_progress()
    for key in ids:
        e.cancel(key)
    s = e.stats()
    assert s["cancelled_decode"] == 48 and s["cancelled_queued"] == 1
    assert s["cancelled_prefill"] == WIDTH+2-49
    drained(e)

# A large configured ceiling never enlarges the tick buffer or bypasses KV admission.
with Engine(MODEL,backend="metal",slots=192,concurrency=2**30,public_prefix=PREFIX) as e:
    ids = [e.submit(TEXT[0],2) for _ in range(3)]
    assert len(e._events) == 64
    assert [x.id for x in e.tick()] == ids[:2] and e.stats()["queued"] == 1
    assert [x.id for x in e.tick()] == ids[:2]
    for _ in range(2):
        assert [x.id for x in e.tick()] == ids[2:]
    drained(e)

# Exercise copied public prefixes, including the optional batch-copy build.
with Engine(MODEL,backend="metal",slots=64*(WIDTH+1),concurrency=WIDTH,kv_format="int8") as e:
    assert e.add_metal_prefix(" hello"*11) == 11
    ids = [e.submit(" hello"*11+" test",1) for _ in range(WIDTH)]
    result = [x for _ in range(3) for x in e.tick()]
    assert [x.id for x in result] == ids and all(x.cached_tokens == 11 for x in result)
    assert len({x.token for x in result}) == 1
    drained(e)

# Long private prompts rotate alongside short cached prompts. Keep greedy
# and sampled streams in one batch and compare across admission ceilings.
def mixed(width):
    count = 73
    with Engine(MODEL,backend="metal",slots=128*(count+1),concurrency=width,
                public_prefix=PREFIX,kv_format="fp32",queue_limit=count-width,
                prefill_budget=192,decode_prefill_budget=64,metal_backfill=True) as e:
        lengths = (1,2,5,8,21,65,70)
        ids = []
        for i in range(count):
            text = (PREFIX if i%2 else "")+" test"*lengths[i%len(lengths)]
            ids.append(e.submit(text,4,temperature=.65 if i%3 else 0,seed=i+9))
        outputs = {key:[] for key in ids}
        decoders = set()
        for _ in range(128):
            before = e.stats()
            events = e.tick()
            after = e.stats()
            work = after["processed"]-before["processed"]
            decode = sum(x.generated>1 for x in events)
            assert 0 < work and work-decode <= (64 if decoders else 192)
            assert len(events) <= 64 and len({x.id for x in events}) == len(events)
            for x in events:
                assert x.generated == 1+len(outputs[x.id])
                outputs[x.id].append((x.token,x.piece,x.finish,x.cached_tokens))
                if x.finish:
                    decoders.discard(x.id)
                else:
                    decoders.add(x.id)
            if not after["active"] and not after["queued"]:
                break
        drained(e)
        assert after["peak_active"] == width and after["hits"] == 64*(count//2)
        assert all(row and row[-1][2] for row in outputs.values())
        return list(outputs.values())


assert mixed(64) == mixed(73)
