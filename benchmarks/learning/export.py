"""Extract only public synthetic trial scores from the local research archive.

From the repository root with the original run artifacts present, use
PYTHONPATH=python:experiments python benchmarks/learning/export.py
"""

import csv
import json
from pathlib import Path

from head_score import mark

OUT = Path(__file__).parent
RUNS = Path("runs")


def read(path):
    return json.loads(path.read_text())


def write(name, fields, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def relations():
    root = RUNS / "phase-a-replay" / "fresh"
    for prefix in ("plain", "catalog", "records", "shipping"):
        versions = [
            read(root / f"{prefix}.{version}.json")
            for version in ("base", "SLIE-Qwen-R2", "SLIE-Qwen-R3b")
        ]
        for i, rows in enumerate(zip(*versions, strict=True)):
            task = rows[0]["task"]
            if any(row["task"] != task for row in rows):
                raise ValueError("unpaired Qwen tasks")
            group = "relations" if i % 10 < 4 else "controls"
            yield group, prefix, i, *(int(mark(task, row)) for row in rows)


def coding():
    root = RUNS / "coding-session-04"
    versions = [read(root / f"{name}.json") for name in ("original", "prior", "shared")]
    for section in ("scores", "practice"):
        keys = versions[0][section].keys()
        if any(v[section].keys() != keys for v in versions):
            raise ValueError("unpaired coding tasks")
        for key in sorted(keys):
            group = section
            if section == "scores":
                group = "fresh" if key.startswith(("blind/", "fresh/")) else "reused"
            yield group, key, *(int(v[section][key]) for v in versions)


def facts():
    for size in ("1", "4"):
        root = RUNS / "gemma4090" / f"gem-bounded{size}"
        report = read(root / "evidence.json")
        for group, rows in report["panels"].items():
            for row in rows:
                # Preserve leading spaces in the actual first-token strings.
                yield (
                    size + "B",
                    group,
                    row["prompt"],
                    row["answer"],
                    row["base"]["text"],
                    row["candidate"]["text"],
                )


if __name__ == "__main__":
    write(
        "relations.csv",
        ["panel", "prefix", "index", "original", "R2", "R3b"],
        relations(),
    )
    write("coding.csv", ["panel", "case", "original", "prior", "ordered"], coding())
    write(
        "facts.csv",
        ["model", "panel", "prompt", "target", "original", "candidate"],
        facts(),
    )
