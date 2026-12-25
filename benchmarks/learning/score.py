"""Recompute matched gains and regressions from the public score files."""

import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent


def load(name, identity, counts):
    with (ROOT / name).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if len({tuple(r[k] for k in identity) for r in rows}) != len(rows):
        raise ValueError(f"Duplicate case in {name}")
    if Counter(r["panel"] for r in rows) != counts:
        raise ValueError(f"Incomplete panels in {name}")
    return rows


def correct(row, key):
    if "target" in row:
        return row[key] == row["target"]
    if row[key] not in ("0", "1"):
        raise ValueError("Expected binary score")
    return row[key] == "1"


def compare(label, rows, before, after):
    pairs = Counter((correct(r, before), correct(r, after)) for r in rows)
    kept = pairs[True, True]
    gained = pairs[False, True]
    lost = pairs[True, False]
    n = len(rows)
    print(
        f"| {label} | {before} → {after} | {kept + lost}/{n} | {kept + gained}/{n} | {gained} | {lost} |"
    )


def main():
    qwen = load(
        "relations.csv", ("prefix", "index"), {"relations": 128, "controls": 192}
    )
    coding = load("coding.csv", ("panel", "case"), {"practice": 4, "fresh": 20, "reused": 52})
    sizes = {"repair": 1, "guards": 2, "held": 2, "confirmation": 1, "retention": 4}
    facts = load("facts.csv", ("model", "prompt"), {k: v * 2 for k, v in sizes.items()})
    print("| Panel | Change | Before | After | Gains | Losses |")
    print("|---|---|---:|---:|---:|---:|")
    for panel in ("relations", "controls", "combined"):
        rows = [r for r in qwen if panel == "combined" or r["panel"] == panel]
        for before, after in (("original", "R2"), ("original", "R3b"), ("R2", "R3b")):
            compare("Qwen " + panel, rows, before, after)
    for panel in ("reused", "fresh", "main", "practice"):
        rows = [
            r
            for r in coding
            if (r["panel"] != "practice" if panel == "main" else r["panel"] == panel)
        ]
        for before, after in (
            ("original", "prior"),
            ("original", "ordered"),
            ("prior", "ordered"),
        ):
            compare("Coding " + panel, rows, before, after)
    for size in ("1B", "4B"):
        rows = [r for r in facts if r["model"] == size]
        if Counter(r["panel"] for r in rows) != sizes:
            raise ValueError("Missing fact panel")
        for panel in sizes:
            compare(
                f"Gemma {size} {panel}",
                [r for r in rows if r["panel"] == panel],
                "original",
                "candidate",
            )


if __name__ == "__main__":
    main()
