"""Compare Metal scheduling with one-at-a-time, seeded generation."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine

prefix = " hello" * 64
lengths = [1, 2, 3, 4, 19, 20, 31, 33, 5, 8, 9, 65, 66, 71, 84, 87, 128, 129]
prompts = [(prefix if i % 2 == 0 else "") + " test" * n for i, n in enumerate(lengths)]
with Engine(sys.argv[1], backend="metal", slots=4096, concurrency=24, public_prefix=prefix) as engine:
    def submit(i):
        return engine.submit(prompts[i], 5, temperature=.65, seed=42+i)

    def run(groups):
        jobs = {}
        completed = set()
        results = [[] for _ in prompts]
        before = engine.stats()
        for step in range(32):
            if step < len(groups):
                for i in groups[step]:
                    jobs[submit(i)] = i
            if step == 0 and len(groups) > 1:
                abandoned = engine.submit(" abandoned"*144, 4)
            for event in engine.tick():
                assert event.id not in completed
                results[jobs[event.id]].append((event.token, event.piece, event.finish))
                if event.finish:
                    completed.add(event.id)
            if step == 0 and len(groups) > 1:
                assert engine.cancel(abandoned)
            if step+1 >= len(groups) and len(completed) == len(jobs):
                break
        assert completed == set(jobs)
        s = engine.stats()
        assert s["reserved"] == s["resident"] == 64 and not s["queued"] and not s["active"], s
        assert s["hits"] - before["hits"] == 64*sum(i%2 == 0 for i in jobs.values()), s
        return results

    expected = [run([[i]])[i] for i in range(len(prompts))]
    assert run([range(len(prompts))]) == expected
    assert run([range(8), range(8, 14), range(14, len(prompts))]) == expected
    print("Seeded Metal parity across 18 prompt lengths, staggered arrivals and cancellation")

    # Two full groups of private pages, plus a short request that should
    # decode on every tick. Drop a member between the first and second pages.
    before = engine.stats()
    long_jobs = [engine.submit(prefix+" test"*(129+i),1) for i in range(8)]
    short = engine.submit(prefix+" test",3)
    first = engine.tick()
    assert [e.id for e in first]==[short]
    s = engine.stats()
    assert s["processed"]-before["processed"]==8*64+1
    assert s["hits"]-before["hits"]==9*64 and s["resident"]==10*64
    assert engine.cancel(long_jobs.pop(3))
    assert engine.stats()["resident"]==9*64
    second = engine.tick()
    assert [e.id for e in second]==[short]
    s = engine.stats()
    assert s["processed"]-before["processed"]==15*64+2 and s["resident"]==16*64
    last = engine.tick()
    assert {e.id for e in last}=={short,*long_jobs} and all(e.finish for e in last)
    s = engine.stats()
    assert s["resident"]==s["reserved"]==64 and s["hits"]-before["hits"]==9*64
    print("Multi-page cancellation and concurrent decode accounting passed")

    def reject_pages(value):
        try:
            engine.set_metal_prefill_pages(value)
        except ValueError:
            return
        raise AssertionError("accepted invalid Metal page setting")

    reject_pages(0)
    reject_pages(5)
    prompt = prefix+" test"*277
    def lone(worker, expected):
        before = worker.stats()
        job = worker.submit(prompt, 3)
        assert not worker.tick()
        current = worker.stats()
        assert current["processed"]-before["processed"] == expected
        assert current["pending_prefill"] == 277-expected
        assert current["hits"]-before["hits"] == 64
        result = []
        for _ in range(9):
            result.extend(worker.tick())
            if result and result[-1].finish:
                break
        assert len(result)==3 and all(e.id==job for e in result)
        assert worker.stats()["resident"]==64
        return [e.token for e in result]

    baseline = lone(engine, 64)
    engine.set_metal_prefill_pages(4)
    assert lone(engine, 256)==baseline
    with engine.replica() as child:
        assert lone(child, 256)==baseline
    engine.set_prefill_budget(191)
    assert lone(engine, 128)==baseline
    engine.set_prefill_budget(0)
    job = engine.submit(prompt, 1)
    reject_pages(2)
    assert not engine.tick()
    assert engine.cancel(job) and engine.stats()["resident"]==64
    jobs = [engine.submit(prompt, 1) for _ in range(2)]
    start = engine.stats()["processed"]
    assert not engine.tick()
    assert engine.stats()["processed"]-start == 128
    assert all(engine.cancel(job) for job in jobs)
    print("Lone multi-page prefill parity, replica, budget, cancellation and contention passed")

# An unfinished prompt shares a tiled forward pass with a finishing prompt.
# The unfinished session must not emit a token or consume the output head.
with Engine(sys.argv[1], backend="metal", slots=1024, concurrency=8, public_prefix=prefix) as engine:
    def check_join(worker, expected):
        long = worker.submit(" today"*97,2)
        short = worker.submit(" test"*33,1)
        try:
            worker.set_metal_join_pages(False)
        except ValueError:
            pass
        else:
            raise AssertionError("changed policy on a busy worker")
        start = worker.metal_profile(True)[0]
        assert [e.id for e in worker.tick()]==[short]
        assert worker.metal_profile(False)[0]-start==expected
        assert worker.cancel(long)

    check_join(engine,2)
    engine.set_metal_join_pages(True)
    with engine.replica() as child:
        check_join(child,1)
        child.set_metal_join_pages(False)
        check_join(child,2)
    check_join(engine,1)
    for temperature in (0, .65):
        for length in (19, 20, 47, 64):
            final = prefix+" test"*length
            long = prefix+" today"*97

            def alone(prompt):
                key = engine.submit(prompt, 2, temperature=temperature)
                tokens = []
                for _ in range(4):
                    for e in engine.tick():
                        assert e.id == key
                        tokens.append(e.token)
                    if not engine.stats()["active"]:
                        break
                assert len(tokens)==2
                return tokens

            expected = [alone(long),alone(final)]
            before = engine.stats()
            a, b = [engine.submit(p,2,temperature=temperature) for p in (long,final)]
            start = engine.metal_profile(True)[0]
            events = engine.tick()
            commands = engine.metal_profile(False)[0]-start
            assert commands == (1 if length>=20 and not temperature else 2), (length,temperature,commands)
            assert [e.id for e in events]==[b]
            current = engine.stats()
            assert current["processed"]-before["processed"] == length+64
            assert current["pending_prefill"] == 33 and current["hits"]-before["hits"] == 128
            events.extend(engine.tick())
            events.extend(engine.tick())
            assert [[e.token for e in events if e.id==key] for key in (a,b)] == expected
            assert engine.stats()["resident"] == engine.stats()["reserved"] == 64

    # Above the combined position limit both groups must run independently.
    jobs = [engine.submit(" today"*97,2) for _ in range(3)]
    short = [engine.submit(" test"*33,1) for _ in range(2)]
    start = engine.metal_profile(True)[0]
    assert [e.id for e in engine.tick()]==short
    assert engine.metal_profile(False)[0]-start==2
    assert all(engine.cancel(key) for key in jobs)
    assert engine.stats()["resident"]==64
    print("Mixed intermediate and final scheduling, fallback and cancellation passed")

# Compare watched scores against greedy winners, including mixed groups whose
# dispatch order differs from the scheduler's event order.
with Engine(sys.argv[1], backend="metal", slots=1024, concurrency=6, public_prefix=prefix) as worker:
    def score_trial(watch):
        jobs=[worker.submit(prefix+" blue"*n,2) for n in (41,1,16,64,3)]
        rows=[]
        for _ in range(2):
            events=worker.tick(watch=watch)
            assert [e.id for e in events]==jobs
            rows.extend(events)
        assert worker.stats()["resident"]==64
        return rows

    baseline=score_trial([])
    assert all(e.logits==() for e in baseline)
    watch=list(dict.fromkeys(e.token for e in baseline))
    while len(watch)<32:
        watch.append(max(watch)+1 if max(watch)<151935 else min(set(range(32))-set(watch)))
    for bad in ((True,),(-1,),watch+[9],(2**32,),None):
        try:
            worker.tick(watch=bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid watch")
    for bad in ((7,7),(2**32-1,)):
        try:
            worker.tick(watch=bad)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid watch ID")
    seen=score_trial(watch)
    reverse=score_trial(watch[::-1])
    for orig,e,rev in zip(baseline,seen,reverse,strict=True):
        assert orig.token==e.token==rev.token
        assert e.logits==rev.logits[::-1] and len(e.logits)==32
        assert e.logits[watch.index(e.token)]==max(e.logits)
    print("Watched logits preserve greedy results, row order and ID order")

# Filling a leftover prompt budget must not split the blocked chunk, change
# admission, advance a request twice or move a new job ahead of that chunk.
with Engine(sys.argv[1], backend="metal", slots=2048, concurrency=12, public_prefix=prefix,
            prefill_budget=128,metal_backfill=True) as engine:
    def packed(worker,enabled,temperature):
        sizes=(33,97,97,31,64)
        def start(i):
            return worker.submit((prefix if i%2==0 else "")+" test"*sizes[i],
                                 4,temperature=temperature,seed=202+i)
        before=worker.stats()
        jobs=[start(i) for i in range(4)]
        try:
            worker.set_metal_backfill(not enabled)
        except ValueError:
            pass
        else:
            raise AssertionError("changed backfill policy with queued requests")
        outputs=[[] for _ in sizes]
        finished=set()
        for step in range(12):
            if step==1:
                jobs.append(start(4))
            prev=worker.stats()
            events=worker.tick()
            current=worker.stats()
            decode={jobs[i] for i,out in enumerate(outputs) if out and jobs[i] not in finished}
            assert {e.id for e in events if e.generated>1}==decode
            work=current["processed"]-prev["processed"]-len(decode)
            assert 0<=work<=128
            if step==0:
                assert work==(128 if enabled else 97),work
                assert [e.id for e in events]==([jobs[0],jobs[3]] if enabled else [jobs[0]])
                pending=worker.prompt_progress()
                assert pending[jobs[1]]==64 and pending[jobs[2]]==0
                assert current["queued"]==0 and current["pending_prefill"]==sum(sizes[:4])-work
            if step==1:
                assert worker.prompt_progress()[jobs[2]]==64
                assert worker.prompt_progress()[jobs[4]]==0
            for e in events:
                assert e.id not in finished
                i=jobs.index(e.id)
                assert e.cached_tokens==(64 if i%2==0 else 0)
                outputs[i].append((e.token,e.piece,e.finish))
                if e.finish:
                    finished.add(e.id)
            if len(finished)==len(sizes):
                break
        assert finished==set(jobs)
        assert current["reserved"]==current["resident"]==64 and not current["pending_prefill"]
        assert current["hits"]-before["hits"]==3*64
        return outputs

    with engine.replica() as child:
        for temperature in (0,.65):
            child.set_metal_backfill(False)
            baseline=packed(child,False,temperature)
            child.set_metal_backfill(True)
            assert packed(child,True,temperature)==baseline
            assert packed(engine,True,temperature)==baseline
    with engine.replica() as child:
        assert packed(child,True,.65)==baseline
    for value in (1,None,"on"):
        try:
            engine.set_metal_backfill(value)
        except ValueError:
            pass
        else:
            raise AssertionError("nonboolean backfill setting")
    print("Metal remaining-budget scheduling, replica, progress, fairness and token parity passed")

    # The active decoder halves the prompt page size for this step. A 9-token
    # suffix behind a 32-token chunk can claim the remaining space.
    engine.set_decode_prefill_budget(32)
    decoder=engine.submit(" hello",6)
    assert [e.id for e in engine.tick()]==[decoder]
    lead=engine.submit(prefix+" test"*23,2)
    deferred=engine.submit(prefix+" test"*97,2)
    gap=engine.submit(prefix+" test"*9,2)
    before=engine.stats()
    assert [e.id for e in engine.tick()]==[decoder,lead,gap]
    assert engine.stats()["processed"]-before["processed"]==33
    assert engine.prompt_progress()=={deferred:0}
    assert engine.cancel(gap)
    assert [e.id for e in engine.tick()]==[decoder,lead]
    assert engine.prompt_progress()=={deferred:32}
    assert engine.cancel(deferred) and engine.cancel(decoder)
    assert engine.prompt_progress()=={}
    assert engine.stats()["resident"]==engine.stats()["reserved"]==64
    print("Capped decode and cancellation after Metal backfill passed")

# A shorter public match leaves one token or more for the output head.
# Eight 256-token requests fit in 1,216 slots only if 128 positions are reused.
public = " test"*192
branches = [" test"*128 + chr(65+i) + " hello"*127 for i in range(8)]
checks = [(public,128), (" test"*128,64), (" test"*63+" hi",0),
          (" test"*65+" hi",64), (public+" hi",192)]
for storage in ("fp32", "int4"):
    with Engine(sys.argv[1],backend="metal",slots=4096,concurrency=8,kv_format=storage) as reference:
        def serial(prompt, count):
            key = reference.submit(prompt,count)
            result = []
            for _ in range(16):
                for e in reference.tick():
                    assert e.id==key and e.cached_tokens==0
                    result.append(e.token)
                    if e.finish:
                        return result
            raise AssertionError("stalled reference")
        expected = [serial(prompt,1)[0] for prompt in branches]
        edges = [serial(prompt,3) for prompt,_ in checks]
    with Engine(sys.argv[1],backend="metal",slots=1216,concurrency=8,kv_format=storage,
                public_prefix=public,metal_prefill_pages=4,metal_join_pages=True) as shared:
        jobs = [shared.submit(prompt,1) for prompt in branches]
        start = shared.metal_profile(True)[0]
        events = shared.tick()
        assert shared.metal_profile(False)[0]-start == 4
        assert [e.id for e in events]==jobs and [e.token for e in events]==expected
        assert all(e.cached_tokens==128 and e.prompt_tokens==256 for e in events)
        stats = shared.stats()
        assert stats["hits"]==1024 and stats["reserved"]==stats["resident"]==192
        print(storage, "8 branches in four commands, KV payload bytes",stats["capacity"]*stats["bytes_per_token"])
        for (prompt,hits),tokens in zip(checks,edges):
            shared.submit(prompt,3)
            result = []
            for _ in range(10):
                for e in shared.tick():
                    assert e.cached_tokens==hits
                    result.append(e.token)
                if len(result)==3:
                    break
            assert result==tokens
        # Preserve both sampling and the one-page fairness path while decoding.
        a = shared.submit(branches[0],3)
        b = shared.submit(branches[1],3,temperature=.5)
        assert not shared.tick()
        assert {e.id for e in shared.tick()}=={a,b}
        c = shared.submit(branches[2],1)
        assert {e.id for e in shared.tick()}=={a,b}
        assert shared.prompt_progress()[c]==64
        assert {e.id for e in shared.tick()}=={a,b,c}
        assert shared.stats()["resident"]==192

# A wider lone intermediate dispatch must not change the final kernel, exceed
# the operator budget or turn a mixed decode step into a 512-token prefill.
for storage in ("fp32", "int4"):
    with Engine(
        sys.argv[1],
        backend="metal",
        slots=4096,
        concurrency=4,
        public_prefix=prefix,
        kv_format=storage,
        metal_join_pages=True,
    ) as engine:

        def wide(count, pages, first, budget=0, worker=engine):
            worker.set_prefill_budget(budget)
            worker.set_metal_prefill_pages(pages)
            key = worker.submit(prefix + " test" * count, 3)
            assert not worker.tick()
            assert worker.prompt_progress()[key] == first
            result = []
            for _ in range(20):
                for e in worker.tick(watch=(0, 7, 111, 4096, 123456)):
                    assert e.id == key and e.cached_tokens == 64
                    result.append((e.token, e.logits))
                if result and len(result) == 3:
                    assert worker.stats()["reserved"] == 64
                    return result
            raise AssertionError("stalled wide prefill")

        for count, first in ((512, 448), (513, 512), (1025, 512)):
            assert wide(count, 8, first) == wide(count, 4, 256)
        assert wide(513, 8, 320, 383) == wide(513, 4, 256)
        engine.set_metal_prefill_pages(8)
        with engine.replica() as child:
            key = child.submit(prefix + " test" * 513, 3)
            assert not child.tick() and child.prompt_progress()[key] == 512
            assert child.cancel(key) and child.stats()["reserved"] == 64
        a = engine.submit(prefix + " world", 4)
        assert [e.id for e in engine.tick()] == [a]
        b = engine.submit(prefix + " test" * 1024, 3)
        assert [e.id for e in engine.tick()] == [a]
        assert engine.prompt_progress()[b] == 64
        assert engine.cancel(a) and engine.cancel(b)
        assert engine.stats()["reserved"] == 64
