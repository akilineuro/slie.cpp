"""Real GGUF scheduler, cache pressure and standalone CLI comparison."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine, BusyError

model, cli = sys.argv[1:]
prefix = " hello" * 64
prompts = [prefix + f" {i}" for i in range(25)]
capacity = 64 + 16 * 24


def run(public_prefix, slots):
    results = {}
    with Engine(model, slots=200_000_000, kv_bytes=slots * 24576, concurrency=32,
                public_prefix=public_prefix) as e:
        assert e.stats()["capacity"] == slots
        for text in prompts:
            results[e.submit(text, 4)] = []
        first = e.tick()
        if public_prefix:
            s = e.stats()
            admitted = min(len(prompts), (slots - 64) // 16)
            # The 64-position tick may leave the last prompt partially prefetched.
            assert len(first) == min(24, admitted), s
            assert admitted == s["active"] and s["queued"] == len(prompts) - admitted, s
            assert s["resident"] == s["reserved"] == 64 + 16 * admitted, s
            assert s["hits"] == admitted * 64
            print("Shared pool after first batch", s)
        for event in first:
            results[event.id].append(event.token)
        for _ in range(100):
            if not (e.stats()["active"] or e.stats()["queued"]):
                break
            for event in e.tick():
                results[event.id].append(event.token)
        assert all(len(tokens) == 4 for tokens in results.values()), results
        s = e.stats()
        assert s["resident"] == s["reserved"] == (64 if public_prefix else 0)
        assert s["hits"] == (25 * 64 if public_prefix else 0)
        try:
            e.submit("hi", 1_000_000)
        except ValueError as ex:
            assert "context" in str(ex)
        else:
            raise AssertionError("oversized request accepted")
        print("Finished", s)
    return results


private = run("", 25 * 80)
assert run(prefix, capacity) == private
# Exercise the actual logical ceiling with short inputs, without filling the pool.
for ceiling in (1_000_000, 200_000_000):
    assert run(prefix, ceiling) == private
# Exhaust 1M slots through admission alone. Decode only two steps, then cancel.
# The pinned prefix plus 32 private reservations exactly fills the logical budget.
with Engine(model, slots=1_000_000, kv_bytes=1_000_000 * 6912, kv_format="int8",
            concurrency=33, public_prefix=prefix) as e:
    ids = [e.submit(prefix + " world", 31_248) for _ in range(33)]
    assert len(e.tick()) == 32
    s = e.stats()
    assert s["reserved"] == s["capacity"] == 1_000_000 and s["queued"] == 1, s
    assert s["resident"] == 64 + 32 * 16 and s["hits"] == 32 * 64, s
    print("Full logical reservation", s)
    assert e.cancel(ids[0])
    assert e.stats()["reserved"] == 1_000_000 - 31_248
    assert ids[-1] in [event.id for event in e.tick()]
    assert e.stats()["reserved"] == 1_000_000
    for key in ids[1:]:
        assert e.cancel(key)
    s = e.stats()
    assert s["queued"] == s["active"] == 0 and s["reserved"] == s["resident"] == 64, s

with Engine(model, concurrency=2, queue_limit=0) as e:
    code = "def add(a, b):\n    return"
    long_id = e.submit(" hi" * 160, 5)
    short_id = e.submit(code, 6)
    try:
        e.submit("full", 1)
    except BusyError:
        pass
    else:
        raise AssertionError("queue overflow accepted")
    generated = []
    for step in range(6):
        events = e.tick()
        assert events[0].id == short_id
        generated.append(events[0].piece)
        if step == 1:
            assert e.cancel(long_id)
            assert not e.cancel(long_id)
    expected = subprocess.check_output([cli, "generate", model, code, "--q8", "--max-tokens", "6"])
    assert b"".join(generated) == expected
    assert not e.stats()["resident"]
    for options in [dict(seed=-1), dict(max_tokens=1 << 32), dict(temperature=float("nan"))]:
        try:
            e.submit("hi", **options)
        except ValueError:
            continue
        raise AssertionError(options)
print("Standalone CLI parity, mixed prefill/decode, cancellation and input checks passed")

# Replicas reuse a live mapping even after the original pathname disappears.
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

with TemporaryDirectory() as tmp:
    link = Path(tmp)/"alias.gguf"
    link.symlink_to(Path(model).resolve())
    with Engine(link,slots=128,concurrency=1,queue_limit=0,public_prefix=prefix,
                prefill_budget=1) as source:
        link.unlink()
        source.submit(prefix+" test test",2)
        assert not source.tick()
        with source.replica() as copy:
            assert copy.shares_model(source) and source.shares_model(copy)
            assert copy.stats()["processed"]==0 and copy.stats()["resident"]==64
            copy.submit(prefix+" test test",2)
            assert not copy.tick() and copy.stats()["processed"]==1
            with ThreadPoolExecutor(max_workers=2) as threads:
                first,second = threads.map(lambda worker:worker.tick(),[source,copy])
            assert first==second and len(first)==1
            source.close()
            assert copy.tick()[0].finish=="length"
            with copy.replica() as child:
                copy.close()
                child.submit(prefix+" test test",2)
                assert not child.tick() and child.tick()==first
            for worker in (source,copy,child):
                try:
                    worker.replica()
                except RuntimeError:
                    continue
                raise AssertionError("closed replica source accepted")
print("Shared mapping, concurrent CPU parity, private scheduling and replica lifetimes passed")

# Remove interleaved queue entries, including head and tail. Check that
# admission drops its index entry before an active cancellation.
with Engine(model, concurrency=2, queue_limit=256, slots=128, public_prefix=prefix) as e:
    ids = [e.submit(prefix+" abc", 3) for _ in range(257)]
    keep = [ids[i] for i in (1, 70, 250)]
    for key in reversed(ids):
        if key not in keep:
            assert e.cancel(key) and not e.cancel(key)
    s = e.stats()
    assert s["pending_prefill"] == s["queued"] == 3, s
    assert [event.id for event in e.tick()] == keep[:2]
    assert e.cancel(keep[1]) and not e.cancel(keep[1])
    replacement = e.submit(prefix+" abc", 2)
    assert [event.id for event in e.tick()] == [keep[0],keep[2]]
    assert e.cancel(replacement) and not e.cancel(replacement)
    for _ in range(2):
        e.tick()
    s = e.stats()
    assert s["reserved"] == s["resident"] == 64, s
    assert not (s["active"] or s["queued"] or s["pending_prefill"]), s
    assert not any(e.cancel(key) for key in keep)
    assert s["cancelled_queued"]==255 and s["cancelled_decode"]==1 and not s["cancelled_prefill"], s
    assert s["cancelled_prompt_tokens"]==s["cancelled_generated_tokens"]==1, s
    with e.replica() as peer:
        assert not any(v for k,v in peer.stats().items() if k.startswith("cancelled_"))
print("Interleaved queue removal, FIFO refill and completed ID cleanup passed")
