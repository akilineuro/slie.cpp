"""Reload an accepted local candidate and compare private and shared prefill."""

import argparse
import json
import subprocess
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.deployment import BASE

from experiments.dense_transfer import measure


def run(args):
    root = args.output
    status = json.loads((root / "status.json").read_text())
    report = json.loads((root / "evidence.json").read_text())
    staged = status["counts"].get("staged", 0) == 1
    prefix = ("This is a collection of independent text completion tasks. " * 9) + "\n"
    uncached = []
    for public in ("", prefix):
        with Engine(
            args.model, backend="cuda", concurrency=4, slots=2048, public_prefix=public
        ) as engine:
            version = 0
            if staged:
                (adapter,) = root.glob("*.slie")
                version = engine._stage(adapter, report["evidence"]["digest"], BASE)
            cached = []
            for panel, rows in report["panels"].items():
                for row in rows:
                    (target,) = map(
                        int,
                        subprocess.check_output(
                            [args.build / "slie", "tokenize", args.model, row["answer"]]
                        ).split(),
                    )
                    if not public:
                        for v, label in [
                            (0, "base"),
                            (version, "candidate" if staged else "base"),
                        ]:
                            actual = measure(engine, row["prompt"], target, v)
                            assert actual["token"] == row[label]["token"], panel
                    base = measure(engine, prefix + row["prompt"], target)
                    cached.append(base["token"])
                    result = measure(engine, prefix + row["prompt"], target, version)
                    cached.append(result["token"])
                    print(
                        panel,
                        repr(base["text"]),
                        repr(result["text"]),
                        result["correct"],
                    )
            stats = engine.stats()
            print(
                "adapter", staged, "resident", stats["resident"], "hits", stats["hits"]
            )
            if public:
                assert stats["hits"] and cached == uncached
            else:
                uncached = cached
    print("restart and cache parity passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--build", type=Path, required=True)
    run(parser.parse_args())
