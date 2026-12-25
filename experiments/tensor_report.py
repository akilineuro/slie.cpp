"""Pair every archived tensor swap on the same coding examples, with a fixed rival."""

import json
import sys
from collections import Counter
from itertools import product
from pathlib import Path

from slie_cpp.evaluation.interference import finite, margin_effect, paired_effect

from experiments.window_report import read, sha, validate_plan, validate_scores

DESIGN = "67fcee65ddbbf43ccf7722d297f5bb44c41bb6376bbb0293bf4651efa6043276"
LEVELS = ("zero", "raw", "projected")
MODES = {"plain": "plain", "catalog": "cached"}


def validate(record, design):
    if record["design"] != DESIGN:
        raise ValueError("wrong design")
    validate_scores(record["scores"])
    validate_plan(record["planning"])
    for k in ("tokens", "logits"):
        streams = record[k]
        if (
            set(streams) != {"plain", "cached", "header"}
            or streams["cached"] != streams["header"]
            or any(len(x) != 40 for x in streams.values())
        ):
            raise ValueError("inconsistent streams")
    for mode, tag in MODES.items():
        counts = Counter()
        for (group, t), seq, values in zip(
            design["targets"], record["tokens"][tag], record["logits"][tag], strict=True
        ):
            if not 1 <= len(seq) <= 3 or any(
                type(v) is not int or not 0 <= v < 151936 for v in seq
            ):
                raise ValueError("bad token")
            finite(*values)
            scores = dict(zip(design["watch"], values, strict=True))
            if seq[0] in scores and scores[seq[0]] != max(values):
                raise ValueError("wrong watched winner")
            if (seq[0] == t) != record["scores"]["first"][mode][group][counts[group]]:
                raise ValueError("inconsistent grade")
            counts[group] += 1


def grades(record, metric, mode):
    panels = record["scores"][metric][mode]
    return [
        score for key in ("repair", "retention", "held_out") for score in panels[key]
    ]


def compare(base, row):
    result = {"planning": row["planning"]["first"] + row["planning"]["later"]}
    for mode in MODES:
        before = grades(base, "complete", mode)
        after = grades(row, "complete", mode)
        result[mode] = {
            "correct": sum(after),
            "gains": sum(not a and b for a, b in zip(before, after, strict=True)),
            "losses": sum(a and not b for a, b in zip(before, after, strict=True)),
        }
    return result


def swaps(grid, start, end, design):
    cells = [
        grid[a, f] for a, f in ((start, start), (end, start), (start, end), (end, end))
    ]
    events = []
    for mode, tag in MODES.items():
        complete = [grades(row, "complete", mode) for row in cells]
        for i, values in enumerate(zip(*complete, strict=True)):
            before, both = values[0], values[3]
            effect = paired_effect(*values)
            if effect == "unchanged":
                continue
            group, target = design["targets"][i]
            winners = [r["tokens"][tag][i][0] for r in cells]
            change = "gain" if both else "loss"
            if both == before:
                change = "cancelled"
            item = {
                "context": mode,
                "case": i,
                "group": group,
                "change": change,
                "grades": values,
                "effect": {"first": "attn", "second": "ffn"}.get(effect, effect),
                "winners": winners,
            }
            # Keep one rival fixed across the four cells, even when the intermediate winner changes.
            if before != both and (winners[0] == target) != (winners[-1] == target):
                rival = winners[-1] if before else winners[0]
                if rival not in design["watch"]:
                    raise ValueError("missing endpoint rival")
                t, r = map(design["watch"].index, (target, rival))
                item["margin"] = margin_effect(
                    *(
                        row["logits"][tag][i][t] - row["logits"][tag][i][r]
                        for row in cells
                    )
                )
            events.append(item)
    return events


def loss_summary(events):
    losses = [e for e in events if e["change"] == "loss"]
    margins = [e["margin"] for e in losses if "margin" in e]
    return {
        "count": len(losses),
        "groups": dict(Counter(e["group"] for e in losses)),
        "effects": dict(Counter(e["effect"] for e in losses)),
        "first_token_losses": len(margins),
        "additive_flip": sum(m["additive"] < 0 for m in margins),
        "interaction_needed_for_strict_flip": sum(
            m["additive"] >= 0 and m["after"] < 0 for m in margins
        ),
        "tie": sum(m["after"] == 0 for m in margins),
        "lower_target_margin_with_attention": sum(
            m["first_delta"] < 0 for m in margins
        ),
        "lower_target_margin_with_ffn": sum(m["second_delta"] < 0 for m in margins),
    }


def report(root):
    design = read(root / "design.json")
    if sha(root / "design.json") != DESIGN:
        raise ValueError("unverified design")
    files = read(root / "completed.json")
    expected = {"design.json", "original.json"} | {
        f"{arm}-{a}-{f}.json"
        for arm in design["files"]
        for a, f in product(LEVELS, repeat=2)
    }
    if set(files) != expected or any(
        sha(root / name) != pin for name, pin in files.items()
    ):
        raise ValueError("incomplete or changed grid")
    parent = read(root / "original.json")
    validate(parent, design)
    if (
        parent["model"] != design["expected"]["original"]
        or not parent["planning"]["passed"]
    ):
        raise ValueError("wrong parent")
    result = {}
    for arm in design["files"]:
        grid = {}
        for a, f in product(LEVELS, repeat=2):
            row = read(root / f"{arm}-{a}-{f}.json")
            validate(row, design)
            if a == f != "zero" and row["model"] != design["expected"][f"{arm}-{a}"]:
                raise ValueError("wrong edit")
            grid[a, f] = row
        result[arm] = {
            "cells": {f"{a}-{f}": compare(parent, row) for (a, f), row in grid.items()},
            "conversion_changes": {
                mode: sum(
                    x != y
                    for x, y in zip(
                        parent["tokens"][tag],
                        grid["zero", "zero"]["tokens"][tag],
                        strict=True,
                    )
                )
                for mode, tag in MODES.items()
            },
            "swaps": {
                f"{start}-{end}": swaps(grid, start, end, design)
                for start, end in (
                    ("zero", "raw"),
                    ("zero", "projected"),
                    ("raw", "projected"),
                )
            },
        }
        result[arm]["loss_summary"] = {
            key: loss_summary(events) for key, events in result[arm]["swaps"].items()
        }
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
