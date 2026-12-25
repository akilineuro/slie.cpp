"""Run against a packed CUDA library with either Qwen GGUF."""

import sys

from slie_cpp import Engine


def check(model, fmt):
    with Engine(
        model, backend="cuda", slots=8192, concurrency=4, kv_format=fmt
    ) as engine:
        jobs = [
            (" test" * 1537, 4),
            (" hello" * 1019, 3),
            (" world" * 719, 4),
            ("def add(a, b):\n    return", 8),
            (" short" * 23, 3),
        ]
        expected = []
        for prompt, count in jobs:
            key = engine.submit(prompt, count)
            seq = []
            for _ in range(32):
                for event in engine.tick():
                    assert event.id == key
                    seq.append(event.token)
                if not engine.stats()["active"]:
                    break
            assert seq
            expected.append(seq)
        keys = {engine.submit(*jobs[i]): i for i in range(3)}
        discarded = engine.submit(" discard" * 1500, 5)
        assert not engine.tick()
        assert sorted(engine.prompt_progress().values()) == [256] * 4
        assert engine.cancel(discarded)
        keys[engine.submit(*jobs[3])] = 3
        keys[engine.submit(*jobs[4])] = 4
        results = [[] for _ in jobs]
        mixed = False
        for step in range(48):
            before = engine.stats()
            events = engine.tick()
            after = engine.stats()
            delta = after["processed"] - before["processed"]
            assert 0 < delta <= 1024
            for event in events:
                i = keys[event.id]
                if i == 3 and results[i] and delta > 4:
                    mixed = True
                results[i].append(event.token)
            if step == 0:
                assert results[3] and after["queued"] == 1
            if not after["active"] and not after["queued"]:
                break
        assert mixed and results == expected, (results, expected)
        assert not after["reserved"] and not after["resident"]
        engine.set_prefill_budget(1)
        ids = [engine.submit(" test" * 32, 1) for _ in range(4)]
        for _ in ids:
            assert not engine.tick()
        assert all(engine.prompt_progress()[key] == 1 for key in ids)
        for key in ids:
            assert engine.cancel(key)
        print(
            model,
            fmt,
            "matched serial generation, mixed decode, replacement, queue, fairness and cleanup",
        )


for path in sys.argv[1:]:
    for fmt in ("fp32", "fp16", "bf16"):
        check(path, fmt)
        cost = 24576 if fmt == "fp32" else 12288
        prefix = " hello" * 16
        with (
            Engine(
                path,
                backend="cuda",
                kv_format=fmt,
                public_prefix=prefix,
                slots=4096,
                kv_bytes=24576 * 1024,
                concurrency=8,
            ) as engine,
            engine.replica() as replica,
        ):
            for worker in (engine, replica):
                stats = worker.stats()
                assert stats["bytes_per_token"] == cost
                assert stats["capacity"] == 24576 * 1024 // cost
                assert stats["resident"] == 16
                prompts = [prefix + " test" * (i + 1) for i in range(8)]

                def generate(batch, worker=worker):
                    jobs = [worker.submit(p, 4) for p in batch]
                    out = {key: [] for key in jobs}
                    for _ in range(10):
                        for e in worker.tick():
                            assert e.cached_tokens == 16
                            out[e.id].append(e.token)
                        if not worker.stats()["active"]:
                            break
                    assert worker.stats()["resident"] == 16 and all(out.values())
                    return list(out.values())

                assert generate(prompts) == [generate([p])[0] for p in prompts]
            print(
                path,
                fmt,
                "bytes/token",
                cost,
                "capacity",
                stats["capacity"],
                "shared prefix, eight streams and replica matched serial output",
            )
