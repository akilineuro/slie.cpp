"""Compare admission with the same real GGUF, prompts, and fixed KV byte limit."""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine

model, cli = sys.argv[1:3]
metal = sys.argv[3:] == ["--metal"]
backend = "metal" if metal else "cpu"
page = 64 if metal else 16
prefix = " hello" * 64
budget = 6 << 20
prompts = [prefix + f" {i}" for i in range(54)]
cases = [("fp32", 24576, 12), ("bf16", 12288, 28), ("int8", 6912, 52), ("fp8_e4m3fn", 6144, 54), ("int4", 4608, 54)]
if metal:
    cases = [("fp32", 24576, 3), ("bf16", 12288, 7), ("int8", 6912, 13), ("fp8_e4m3fn", 6144, 15), ("int4", 4608, 20)]
# One active prompt, two queued, both prefix hits and misses.
with Engine(model, backend=backend, slots=1024, concurrency=1, public_prefix=prefix,
            prefill_budget=64) as engine:
    def pending():
        return engine.stats()["pending_prefill"]

    first = engine.submit(prefix + " token"*130, 4)
    assert pending() == 130, engine.stats()
    second = engine.submit(" token"*70, 4)
    third = engine.submit(prefix + " token"*5, 4)
    assert pending() == 205
    assert engine.cancel(third) and pending() == 200
    assert not engine.tick() and pending() == 136, engine.stats()
    assert engine.cancel(first) and pending() == 70
    assert not engine.tick() and pending() == 6
    assert engine.tick()[0].id == second and pending() == 0
    assert engine.cancel(second) and pending() == 0

for fmt, slot_bytes, peak in cases:
    with Engine(model, backend=backend, slots=200_000_000, kv_bytes=budget, concurrency=64,
                public_prefix=prefix, kv_format=fmt) as engine:
        jobs = {engine.submit(prompt, 4): bytearray() for prompt in prompts}
        finished = set()
        for step in range(100):
            events = engine.tick()
            stats = engine.stats()
            assert stats["bytes_per_token"] == slot_bytes
            assert stats["resident"] <= stats["reserved"] <= stats["capacity"]
            assert stats["capacity"] * slot_bytes <= budget < (stats["capacity"] + page) * slot_bytes
            if not step:
                assert stats["active"] == peak and stats["queued"] == len(prompts) - peak, stats
                print(fmt, "active", peak, "slots", stats["capacity"], "resident", stats["resident"])
            for event in events:
                assert event.id in jobs and event.id not in finished
                jobs[event.id].extend(event.piece)
                if event.finish:
                    finished.add(event.id)
            if len(finished) == len(jobs):
                break
        assert len(finished) == len(prompts)
        assert stats["peak_active"] == peak and stats["hits"] == len(prompts) * 64
        assert stats["resident"] == stats["reserved"] == 64
        for i in [0, 53]:
            expected = subprocess.check_output([cli, "generate", model, prompts[i], "--max-tokens",
                                                "4", "--metal" if metal else "--q8", "--kv-format", fmt])
            assert expected == jobs[i + 1], (fmt, i, expected, jobs[i+1])
    try:
        Engine(model, backend=backend, kv_format=fmt, kv_bytes=page * slot_bytes - 1)
    except ValueError as exc:
        assert ("Metal KV capacity" if metal else "KV page capacity") in str(exc)
    else:
        raise AssertionError("accepted less than one KV page")
for flags in [("--kv-format", "invalid"), ("--metal", "--kv-format", "invalid")]:
    p = subprocess.run([cli, "generate", model, "hello", *flags], capture_output=True)
    assert p.returncode == 1 and not p.stdout and b"slie:" in p.stderr
