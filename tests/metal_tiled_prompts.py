"""Verify short-prompt Metal tiling selection, repeatability and replica isolation."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine

prefix = " hello"*64
watch = (0, 13, 64, 300, 10000, 151645)


def reject(operation):
    try:
        operation()
    except ValueError:
        return
    raise AssertionError("invalid tiling option accepted")


def run(engine, lengths, temp=0):
    keys = [engine.submit(prefix + (" test", " blue", " apple")[i%3]*n, 1,
                          seed=71+i, temperature=temp) for i,n in enumerate(lengths)]
    reject(lambda: engine.set_metal_tiled_prompts(False))
    events = engine.tick(watch=watch)
    assert [e.id for e in events] == keys
    for e,n in zip(events,lengths):
        assert e.cached_tokens == 64 and e.prompt_tokens == n+64 and e.finish
        assert len(e.logits) == len(watch) and all(map(math.isfinite,e.logits))
    stats = engine.stats()
    assert stats["resident"] == stats["reserved"] == 64 and not stats["pending_prefill"]
    return [(e.token,e.logits) for e in events]


def mixed_decode(engine):
    keys = [engine.submit(prefix+" test", 3) for _ in range(5)]
    start = engine.tick(watch=watch)
    assert [e.id for e in start] == keys and not any(e.finish for e in start)
    incoming = [engine.submit(prefix+" blue"*n, 1) for n in (14,19)]
    middle = engine.tick(watch=watch)
    assert [e.id for e in middle] == keys + incoming
    assert all(e.finish for e in middle[5:])
    last = engine.tick(watch=watch)
    assert [e.id for e in last] == keys and all(e.finish for e in last)
    return [(e.token,e.logits) for e in start+middle[:5]+last]


model = sys.argv[1]
reject(lambda: Engine(model, metal_tiled_prompts=True))
reject(lambda: Engine(model, backend="metal", metal_tiled_prompts=1))
for kv in ("fp32","bf16","int8","int4"):
    with Engine(model, backend="metal", slots=2048, concurrency=24, kv_format=kv,
                public_prefix=prefix, metal_tiled_prompts=True) as source, source.replica() as replica:
        reject(lambda: source.set_metal_tiled_prompts(1))
        source.set_metal_tiled_prompts(False)
        # Below threshold, mixed short/decode, and long-only batches must stay unchanged.
        for lengths in ([15,16], [1]*4+[15,16], [20,32]):
            assert run(source,lengths) == run(replica,lengths)
        assert mixed_decode(source) == mixed_decode(replica)
        mixed = [1]*4+[16,16]
        assert run(source,mixed)[:4] == run(replica,mixed)[:4]
        for lengths in (mixed, [13,19], [4,10,19], [16]*16, [19]*15):
            ref = run(source,lengths)
            actual = run(replica,lengths)
            source.set_metal_tiled_prompts(True)
            assert actual == run(source,lengths)
            source.set_metal_tiled_prompts(False)
            assert ref == run(source,lengths)
            delta = max(abs(x-y) for a,b in zip(ref,actual) for x,y in zip(a[1],b[1]))
            changes = sum(a[0]!=b[0] for a,b in zip(ref,actual))
            print(kv,sum(lengths),delta,changes,flush=True)
            assert changes == 0
            if kv == "fp32":
                assert delta < .01
        assert run(replica,[16,16],.65) == run(replica,[16,16],.65)
