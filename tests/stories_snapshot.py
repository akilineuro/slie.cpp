"""Frozen Llama public KV restart in a separate worker process."""

import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine

model, backend = sys.argv[1:3]
prefix = " a" * 61 + " t"  # 64 tokens including BOS
private = " in" * 40
prompts = [prefix + private + noun for noun in (" the forest", " a house")]
prompts.append(prefix + "ime passed")
options = {"backend": backend, "slots": 512}
check = TestCase()


def sample(engine, cached):
    assert engine.frozen_only
    rows = []
    for prompt, hits in zip(prompts, (cached, cached, 0)):
        request = engine.submit(prompt, 5)
        row = []
        for _ in range(100):
            for event in engine.tick(watch=(11, 60, 220, 1234)):
                assert event.id == request and event.cached_tokens == hits, event
                row.append(
                    [event.token, event.piece.hex(), event.finish, list(event.logits)]
                )
            if row and row[-1][2]:
                break
        else:
            raise AssertionError("request failed to drain")
        rows.append(row)
    stats = engine.stats()
    assert stats["resident"] == stats["reserved"] == cached, stats
    return rows


def verify(path):
    with Engine(model, **options) as cold:
        reference = sample(cold, 0)
    config = dict(options, public_prefix=prefix, public_snapshot=path)
    with Engine(model, **config) as creator:
        assert creator.snapshot_restored is False
        initial = path.read_bytes()
        assert path.stat().st_mode & 0o077 == 0
        expected = sample(creator, 64)
        check.assertEqual(
            [[e[:3] for e in r] for r in reference],
            [[e[:3] for e in r] for r in expected],
        )
    assert path.read_bytes() == initial
    restored = subprocess.check_output(
        [sys.executable, __file__, model, backend, str(path)]
    )
    check.assertEqual(json.loads(restored), expected)
    assert path.read_bytes() == initial

    shared = path.with_name("concurrent.kv")
    command = [sys.executable, __file__, model, backend, str(shared), "concurrent"]
    with ThreadPoolExecutor(max_workers=2) as jobs:
        for result in jobs.map(subprocess.check_output, [command, command]):
            check.assertEqual(json.loads(result), expected)
    assert shared.read_bytes() == initial
    assert set(path.parent.iterdir()) == {shared, path}

    for override in (
        {"public_prefix": " b" * 61 + " t"},
        {"public_prefix": "short"},
        {"q8": True},
        {"kv_format": "int8"},
        {"public_prefix_special": True},
    ):
        with check.assertRaises(ValueError):
            Engine(model, **(config | override))
    other = path.with_suffix(".gguf")
    data = bytearray(Path(model).read_bytes())
    data[-1] ^= 1
    other.write_bytes(data)
    with check.assertRaisesRegex(ValueError, "identity mismatch"):
        Engine(other, **config)
    assert path.read_bytes() == initial
    path.write_bytes(initial[:-1] + bytes([initial[-1] ^ 1]))
    with check.assertRaisesRegex(ValueError, "checksum mismatch"):
        Engine(model, **config)


if len(sys.argv) >= 4:
    with Engine(
        model, public_prefix=prefix, public_snapshot=sys.argv[3], **options
    ) as worker:
        if len(sys.argv) == 4:
            assert worker.snapshot_restored is True
        print(json.dumps(sample(worker, 64)))
else:
    with tempfile.TemporaryDirectory() as directory:
        verify(Path(directory) / "public.kv")
