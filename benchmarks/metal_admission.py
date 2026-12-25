"""Replay a fixed queue with staggered finishes under an explicit Metal KV ceiling."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine


def run(engine):
    start = time.perf_counter()
    jobs = {}
    for i in range(24):
        prompt = " test"*128 + chr(65+i) + " hello"*63
        jobs[engine.submit(prompt, 2 + 2*(i % 4))] = []
    peak = mixed = 0
    for step in range(128):
        events = engine.tick()
        stats = engine.stats()
        peak = max(peak, stats["reserved"])
        if any(jobs[e.id] for e in events) and any(not jobs[e.id] for e in events):
            mixed += 1
        for e in events:
            assert e.prompt_tokens == 192
            jobs[e.id].append(e.token)
        if not stats["active"] and not stats["queued"]:
            break
    elapsed = time.perf_counter()-start
    answers = list(jobs.values())
    assert [len(a) for a in answers] == [2+2*(i%4) for i in range(24)]
    assert stats["resident"] == stats["reserved"] == 192
    return dict(seconds=elapsed, ticks=step+1, mixed=mixed, peak_slots=peak,
                kv_bytes=stats["capacity"]*stats["bytes_per_token"], answers=answers)


if __name__ == "__main__":
    model, slots, mode = sys.argv[1:]
    with Engine(model, backend="metal", slots=int(slots), concurrency=8, public_prefix=" test"*192,
                metal_prefill_pages=4 if mode=="packed" else 1, metal_join_pages=mode=="packed") as engine:
        run(engine)
        for _ in range(3):
            print(json.dumps(run(engine)), flush=True)
