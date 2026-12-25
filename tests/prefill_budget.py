"""Check bounded admission work, fairness, prefix reuse and exact seeded parity."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

backend = sys.argv[2]
metal = backend=="metal"
prefix = " hello"*64
quantum = 64 if metal else 1


def invalid(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError("invalid budget accepted")


with Engine(sys.argv[1],backend=backend,concurrency=8,slots=2048,
            public_prefix=prefix,prefill_budget=quantum) as engine:
    for bad in (True,-1,64,2**32):
        invalid(lambda:engine.set_decode_reserve(bad))
    for bad in (True, -1, 1, 65, 2**32):
        invalid(lambda:engine.set_mixed_target(bad))
    invalid(lambda:engine.set_prefer_short_prompts(1))
    if metal:
        invalid(lambda:engine.set_prefer_short_prompts(True))
        invalid(lambda:engine.set_mixed_target(32))
        invalid(lambda:engine.set_decode_reserve(1))
    else:
        engine.set_decode_reserve(63)
        engine.set_decode_reserve(0)
    invalid(lambda:engine.set_metal_join_pages(1))
    if not metal:
        invalid(lambda:engine.set_metal_join_pages(True))
    for value in (False,-1,2**32,63 if metal else 65,4097):
        invalid(lambda:engine.set_prefill_budget(value))
    engine.set_prefill_budget(4096 if metal else 64)
    engine.set_prefill_budget(quantum)
    stream = engine.submit(prefix+" test",8)
    invalid(lambda:engine.set_decode_reserve(1))
    invalid(lambda:engine.set_prefer_short_prompts(True))
    invalid(lambda:engine.set_mixed_target(0))
    invalid(lambda:engine.set_prefill_budget(0))
    events = engine.tick()
    assert len(events)==1 and events[0].id==stream and not events[0].finish
    invalid(lambda:engine.set_decode_reserve(1))
    jobs = [engine.submit(prefix+" test"*(2*quantum),1) for _ in range(3)]
    # Each of three prompts must get its first turn before any gets a second.
    completions = {}
    for step in range(1,7):
        old = engine.stats()
        events = engine.tick()
        assert engine.stats()["processed"]-old["processed"]==quantum+1
        assert sum(e.id==stream for e in events)==1
        for e in events:
            if e.id!=stream:
                assert e.finish and e.id not in completions
                completions[e.id] = step
        if step==1:
            invalid(lambda:engine.set_prefill_budget(0))
    assert [completions[k] for k in jobs]==[4,5,6],completions
    assert engine.cancel(stream)
    assert engine.stats()["hits"]==4*64
    assert engine.stats()["reserved"]==engine.stats()["resident"]==64

    # A waiting prompt may be cancelled before its first private position.
    a,b,c = [engine.submit(prefix+" apple"*(2*quantum),1) for _ in range(3)]
    assert not engine.tick()
    assert engine.cancel(b)
    later = engine.submit(prefix+" blue"*quantum,1)
    assert not engine.tick()
    assert [e.id for e in engine.tick()]==[a]
    assert [e.id for e in engine.tick()]==[later]
    assert [e.id for e in engine.tick()]==[c]
    assert engine.stats()["resident"]==64

    def run(budget):
        engine.set_prefill_budget(budget)
        jobs = {}
        outputs = [[] for _ in range(8)]
        decoding = set()
        for step in range(100):
            if step in (0,1):
                for i in range(4*step,4*step+4):
                    length = [1,2,3,4,5,7,11,15][i]+(64 if metal and i%2 else 0)
                    key = engine.submit(prefix+" green"*length,4,temperature=.6,seed=100+i)
                    jobs[key] = i
            old = engine.stats()
            events = engine.tick()
            positions = engine.stats()["processed"]-old["processed"]
            if budget:
                assert 0<=positions-len(decoding)<=budget
            assert decoding.issubset({e.id for e in events})
            for e in events:
                outputs[jobs[e.id]].append((e.token,e.piece,e.finish))
                if e.finish:
                    decoding.discard(e.id)
                    del jobs[e.id]
                else:
                    decoding.add(e.id)
            if step and not jobs:
                break
        assert not jobs and engine.stats()["resident"]==64
        return outputs
    baseline=run(0)
    assert baseline==run(65 if metal else 3)
    if not metal:
        engine.set_mixed_target(64)
        engine.set_mixed_target(5)
        assert baseline==run(0)
        engine.set_mixed_target(0)
    print(backend,"prefill fairness, cancellation, accounting and seeded parity passed")

# The extra budget must follow live decode work and survive replica creation.
with Engine(sys.argv[1],backend=backend,concurrency=4,slots=2048,public_prefix=prefix,
            decode_prefill_budget=quantum) as source, source.replica() as engine:
    for value in (True,-1,2**32,63 if metal else 65,4097):
        invalid(lambda:engine.set_decode_prefill_budget(value))
    for normal,extra in ((0,quantum),(quantum,2*quantum)):
        if normal:
            engine.set_prefill_budget(normal)
            engine.set_decode_prefill_budget(extra)
        stream=engine.submit(prefix+" test",8)
        invalid(lambda:engine.set_decode_prefill_budget(0))
        assert [e.id for e in engine.tick()]==[stream]
        jobs=[engine.submit(prefix+" green"*(3*quantum),1) for _ in range(2)]
        before=engine.stats()["processed"]
        assert [e.id for e in engine.tick()]==[stream]
        assert engine.stats()["processed"]-before==quantum+1
        assert engine.cancel(stream)
        before=engine.stats()["processed"]
        engine.tick()
        # Once decoding stops, both Metal prompts can consume a page or
        # the CPU can finish all five remaining positions in the same tick.
        assert engine.stats()["processed"]-before==(normal or (128 if metal else 5))
        for job in jobs:
            engine.cancel(job)
        assert engine.stats()["reserved"]==engine.stats()["resident"]==64
    engine.set_decode_prefill_budget(0)
    engine.set_prefill_budget(0)
    print(backend,"decode-time cap, cancellation, replica and stricter normal budget passed")

if metal:
    with Engine(sys.argv[1],backend=backend,concurrency=8,slots=2048,public_prefix=prefix,
                decode_prefill_budget=32,metal_join_pages=True) as source, source.replica() as child:
        invalid(lambda:child.set_prefill_budget(32))
        for bad in (31,33):
            invalid(lambda:child.set_decode_prefill_budget(bad))

        # End decoding while a prompt is half way through a page. It must
        # finish that page before taking a full one, including with joining on.
        stream=child.submit(prefix+" test",8)
        child.tick()
        long=child.submit(prefix+" green"*161,1)
        before=child.stats()
        assert [e.id for e in child.tick()]==[stream]
        assert child.stats()["processed"]-before["processed"]==33
        assert child.stats()["pending_prefill"]==129
        assert child.cancel(stream)
        short=child.submit(prefix+" blue"*27,1)
        assert [e.id for e in child.tick()]==[short]
        assert child.stats()["pending_prefill"]==97
        assert child.cancel(long)
        assert child.stats()["resident"]==child.stats()["reserved"]==64

        def mixed(cap,temp):
            child.set_decode_prefill_budget(cap)
            stream=child.submit(" test",32)
            child.tick()
            keys=[child.submit((prefix if i%2 else "")+" green"*length,3,
                               temperature=temp,seed=73+i)
                  for i,length in enumerate((31,32,33,64,65,129))]
            result={key:[] for key in keys}
            for step in range(30):
                before=child.stats()
                events=child.tick()
                assert stream in {e.id for e in events}
                work=child.stats()["processed"]-before["processed"]
                if cap:
                    assert 0<=work-sum(e.generated>1 for e in events)<=32
                for e in events:
                    if e.id!=stream:
                        result[e.id].append((e.token,e.piece,e.finish))
                if all(len(v)==3 for v in result.values()):
                    break
            assert all(len(v)==3 for v in result.values())
            assert child.cancel(stream)
            assert child.stats()["resident"]==child.stats()["reserved"]==64
            return list(result.values())
        for temp in (0,.6):
            assert mixed(32,temp)==mixed(0,temp)
        print("Metal half-page decoding, page transition, fairness and parity passed")

# A marker followed by ordinary text makes the stable token split shorter
# than one full KV page. Equal-length prompts still need their final logits.
public = "<|im_start|>"+" alpha"*63
cases = [(public, True), (public+" blue", True), (public+" blue", False),
         (public.replace("alpha", "apple", 1)+" blue", True)]


def replay_chat(prefix_text):
    with Engine(sys.argv[1],backend=backend,concurrency=4,slots=1024,
                public_prefix=prefix_text,public_prefix_special=bool(prefix_text)) as engine:
        keys = [engine.submit(text,1,special=mode) for text,mode in cases]
        result = {}
        for _ in range(128):
            for event in engine.tick():
                result[event.id] = event
            if len(result)==len(keys):
                break
        assert engine.stats()["pending_prefill"]==0
        return [result[k] for k in keys]


cold = replay_chat("")
warm = replay_chat(public)
assert [e.cached_tokens for e in warm]==[0,64,0,0]
assert warm[0].prompt_tokens==64 and warm[1].prompt_tokens==65
assert [(e.token,e.prompt_tokens) for e in cold]==[(e.token,e.prompt_tokens) for e in warm]


if not metal:
    with Engine(sys.argv[1],concurrency=12,slots=2048,public_prefix=prefix,
                mixed_target=5) as source, source.replica() as worker:
        # Three decode rows leave two positions. Dropping one releases a
        # third position immediately. The prompt-only tick uses normal width.
        streams=[worker.submit(prefix+" test",16) for _ in range(3)]
        assert len(worker.tick())==3
        job=worker.submit(prefix+" green"*16,1)
        assert len(worker.tick())==3 and worker.prompt_progress()[job]==2
        assert worker.cancel(streams.pop())
        assert len(worker.tick())==2 and worker.prompt_progress()[job]==5
        for stream in streams:
            assert worker.cancel(stream)
        assert [e.id for e in worker.tick()]==[job]

        # Below the decoder count the soft target still permits one prompt
        # token. New one-token arrivals must never starve the older prompt.
        worker.set_mixed_target(2)
        streams=[worker.submit(prefix+" test",32) for _ in range(3)]
        assert len(worker.tick())==3
        long=worker.submit(prefix+" green"*4,1)
        for step in range(12):
            if step<6:
                worker.submit(prefix+" blue",1)
            before=worker.stats()["processed"]
            events=worker.tick()
            assert worker.stats()["processed"]-before==4
            assert {e.id for e in events if e.generated>1}==set(streams)
            if any(e.id==long for e in events):
                break
        else:
            raise AssertionError("long prompt starved")
        for stream in streams:
            assert worker.cancel(stream)
        worker.tick()
        assert not worker.stats()["active"]
        assert worker.stats()["reserved"]==64

        for normal,extra in ((2,0),(0,2)):
            worker.set_mixed_target(8)
            worker.set_prefill_budget(normal)
            worker.set_decode_prefill_budget(extra)
            stream=worker.submit(prefix+" test",4)
            worker.tick()
            job=worker.submit(prefix+" green"*10,1)
            worker.tick()
            assert worker.prompt_progress()[job]==2
            assert worker.cancel(stream) and worker.cancel(job)

if not metal:
    # The public prefix is excluded from the short-prompt threshold. Every
    # long prompt must advance even if a fresh short job arrives every tick.
    with Engine(sys.argv[1],slots=2048,concurrency=8,public_prefix=prefix,
                prefill_budget=8,prefer_short_prompts=True) as base, base.replica() as worker:
        base.set_prefer_short_prompts(False)
        def submit(length, count=1):
            return worker.submit(prefix+" blue"*length,count,temperature=.6,seed=length)

        long=submit(10)
        for position in range(1,11):
            short=submit(3)
            events=worker.tick()
            if position<10:
                assert [e.id for e in events]==[short]
                assert worker.prompt_progress()=={long:position}
            else:
                assert [e.id for e in events]==[long,short]
        assert worker.stats()["reserved"]==64

        # Shortest remaining work first, with request ID breaking ties.
        long,other,a,b=[submit(n) for n in (17,6,2,2)]
        assert [e.id for e in worker.tick()]==[a,b]
        assert worker.prompt_progress()=={long:1,other:1}
        assert worker.cancel(other)
        assert not worker.tick() and worker.prompt_progress()=={long:9}
        assert worker.cancel(long)

        # Neither prompt fits after the first pass. Fall back to normal
        # sharing, including when the budget cannot cover all requests.
        long,other=submit(17),submit(8)
        assert not worker.tick() and worker.prompt_progress()=={long:4,other:4}
        assert worker.cancel(long) and worker.cancel(other)
        worker.set_prefill_budget(1)
        long,short=submit(4),submit(1)
        assert not worker.tick()
        assert [e.id for e in worker.tick()]==[short]
        assert worker.cancel(long)
        worker.set_prefill_budget(8)

        def replay(enabled):
            worker.set_prefer_short_prompts(enabled)
            keys=[submit(n,4) for n in (20,6,2,3)]
            result={k:[] for k in keys}
            for _ in range(32):
                for event in worker.tick():
                    result[event.id].append((event.token,event.piece,event.finish))
                if not worker.stats()["active"]:
                    break
            assert all(len(row)==4 for row in result.values())
            assert worker.stats()["reserved"]==worker.stats()["resident"]==64
            return list(result.values())
        assert replay(True)==replay(False)

if metal:
    # Hold arrivals constant at the exact native pending limit. A mixed step
    # must release just the work performed, even with a public prefix hit.
    from slie_cpp import BusyError
    with Engine(sys.argv[1],backend="metal",concurrency=8,queue_limit=4,slots=4096,
                public_prefix=prefix,pending_limit=512) as worker:
        def replay(limit):
            worker.set_decode_prefill_budget(limit)
            stream=worker.submit(" test",32)
            assert [e.id for e in worker.tick()]==[stream]
            keys=[worker.submit(prefix+" green"*256,3),worker.submit(" blue"*256,3)]
            assert worker.stats()["pending_prefill"]==512
            try:
                worker.submit(" red",1)
            except BusyError as exc:
                assert str(exc)=="pending token budget full"
            else:
                raise AssertionError("accepted more than 512 unfinished positions")
            replies={k:[] for k in keys}
            for step in range(15):
                before=worker.stats()
                events=worker.tick(watch=[42,123,456])
                after=worker.stats()
                assert stream in {e.id for e in events}
                private=before["pending_prefill"]-after["pending_prefill"]
                assert after["processed"]-before["processed"]==private+sum(e.generated>1 for e in events)
                if step==0:
                    assert private==(limit or 128)
                    probe=worker.submit(" red"*private,1)
                    assert worker.stats()["pending_prefill"]==512
                    assert worker.cancel(probe)
                    assert worker.stats()["pending_prefill"]==after["pending_prefill"]
                if limit:
                    assert 0<=private<=limit
                for e in events:
                    if e.id in replies:
                        assert e.cached_tokens==(64 if e.id==keys[0] else 0)
                        replies[e.id].append((e.token,e.piece,e.finish,e.logits))
                if all(len(v)==3 for v in replies.values()):
                    break
            assert all(len(v)==3 for v in replies.values())
            assert worker.cancel(stream)
            state=worker.stats()
            assert state["pending_prefill"]==0 and state["reserved"]==state["resident"]==64
            return list(replies.values())
        base=replay(0)
        limited=replay(64)
        worker.set_metal_adaptive_prefill(True)
        dynamic=replay(0)
        for a,b in zip(base+base,limited+dynamic,strict=True):
            for x,y in zip(a,b,strict=True):
                assert x[:3]==y[:3]
                assert len(x[3])==len(y[3])==3
                assert max(abs(v-w) for v,w in zip(x[3],y[3]))<1e-3,(x,y)
        print("Metal mixed prompt limits, reclaimed budget and score parity passed")

if metal:
    with Engine(sys.argv[1],backend="metal",concurrency=8,slots=4096,public_prefix=prefix,
                metal_adaptive_prefill=True) as original, original.replica() as adaptive:
        original.set_metal_adaptive_prefill(False)
        invalid(lambda:adaptive.set_metal_adaptive_prefill(1))

        def first_chunk(worker,lengths,expected,streaming=True):
            stream=None
            if streaming:
                stream=worker.submit(" test",16)
                assert [e.id for e in worker.tick()]==[stream]
            jobs=[worker.submit(prefix+" green"*n,2) for n in lengths]
            invalid(lambda:worker.set_metal_adaptive_prefill(False))
            before=worker.stats()
            events=worker.tick()
            assert worker.stats()["processed"]-before["processed"]==expected+int(streaming)
            assert worker.stats()["pending_prefill"]==sum(lengths)-expected
            if streaming:
                assert stream in {e.id for e in events}
                assert worker.cancel(stream)
            for job in jobs:
                assert worker.cancel(job)
            assert worker.stats()["reserved"]==64

        first_chunk(original,[64,255],128)
        first_chunk(adaptive,[64,255],64)
        first_chunk(adaptive,[64,256,256],128)
        first_chunk(adaptive,[3,256,256],67)
        first_chunk(adaptive,[64,255,256],192,False)
        adaptive.set_decode_prefill_budget(96)
        first_chunk(adaptive,[64,256],64)
        first_chunk(adaptive,[32,256],96)
        adaptive.set_prefill_budget(64)
        first_chunk(adaptive,[32,256],32)
        adaptive.set_decode_prefill_budget(32)
        first_chunk(adaptive,[256,256],32)
        print("Adaptive Metal threshold, per-tick boundaries, hard caps and replica inheritance passed")
else:
    with Engine(sys.argv[1],backend=backend,slots=512) as cpu:
        invalid(lambda:cpu.set_metal_adaptive_prefill(True))
