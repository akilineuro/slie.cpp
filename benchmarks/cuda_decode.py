"""Time steady-state decode independently of HTTP admission and prefill."""

import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from slie_cpp import Engine


def run(model, prompts, fmt):
    rows = [row["text"] for row in json.loads(prompts.read_text()) if row["n"] == 2048]
    with Engine(
        model, backend="cuda", kv_format=fmt, slots=20000, concurrency=8
    ) as engine:
        for count in (7, 8):
            times = []
            for repeat in range(4):
                for prompt in rows[:count]:
                    engine.submit(prompt, 33)
                for _ in range(64):
                    events = engine.tick()
                    if events:
                        break
                assert len(events) == count
                start = perf_counter()
                for _ in range(32):
                    assert len(engine.tick()) == count
                elapsed = perf_counter() - start
                assert not engine.stats()["reserved"]
                if repeat:
                    times.append(32 / elapsed)
            print(model, fmt, count, round(median(times), 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prompts", type=Path)
    parser.add_argument("models", nargs="+")
    parser.add_argument("--kv-format", default="fp32")
    args = parser.parse_args()
    for model in args.models:
        run(model, args.prompts, args.kv_format)
