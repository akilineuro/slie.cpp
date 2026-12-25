"""Freeze synthetic holdout loss predictions using only parent outputs and aggregate shifts."""

import json
import sys
from pathlib import Path

from slie_cpp.evaluation.interference import Shift, at_risk

from experiments.interference_capture import (
    PIN,
    Engine,
    calibration,
    probe,
    read,
    sha,
    tokenize,
)
from experiments.interference_report import load


def questions():
    rows = []
    for a, b in (
        ("salmon", "flute"),
        ("harp", "spear"),
        ("satin", "pearl"),
        ("spoon", "brick"),
        ("pepper", "sugar"),
        ("pencil", "marker"),
        ("tent", "cabin"),
        ("key", "lock"),
    ):
        for term in (a, b):
            rows.append(
                (f"The label reads {a}. Does it say {term}? Answer:", term == a)
            )
    for a, b in (
        (2, 6),
        (11, 8),
        (22, 25),
        (14, 9),
        (29, 39),
        (34, 20),
        (13, 16),
        (27, 12),
    ):
        for x, y in ((a, b), (b, a)):
            rows.append(
                (
                    f"Consider the numbers {x} and {y}. Is the first greater than the second? Answer:",
                    x > y,
                )
            )
    for a, b in (
        ("Jia", "Raj"),
        ("Otto", "Uma"),
        ("Seth", "Joy"),
        ("Zara", "Amir"),
        ("Leah", "Bo"),
        ("Neve", "Art"),
        ("Ola", "Ken"),
        ("Omar", "Ari"),
    ):
        for term in (a, b):
            rows.append(
                (
                    f"{a} arrived before {b}. Was {term} the first to arrive? Answer:",
                    term == a,
                )
            )
    return rows


def observe(path, model, texts, watch, prefix, cached):
    if sha(path) != model:
        raise ValueError("wrong checkpoint")
    items = [prefix + p for p in texts]
    tokens = tokenize(items)
    with Engine(
        path, q8=True, slots=4096, concurrency=8, public_prefix=prefix
    ) as engine:
        result = probe(
            engine, list(zip(items, map(len, tokens), strict=True)), watch, cached
        )
    if sha(path) != model:
        raise ValueError("checkpoint changed")
    return result


def prepare(root, out):
    if sha(root / "protocol.json") != PIN:
        raise ValueError("changed trial")
    data = read(root / "protocol.json")
    models = read(root / "report.json")["models"]
    watch = [x["target"] for x in data["encoded"]["plain"]["A_train"][:2]]
    texts, positive = zip(*questions(), strict=True)
    targets = [watch[0 if y else 1] for y in positive]
    plan = {
        "protocol": PIN,
        "models": models,
        "watch": watch,
        "targets": targets,
        "texts": texts,
        "modes": {},
    }
    for mode in ("plain", "cached"):
        header = data["header"] if mode == "cached" else ""
        blocked = {
            tuple(x)
            for x in data["guards"] + tokenize([header + p for p in calibration()])
        }
        blocked.update(
            tuple(r["x"])
            for g in data["encoded"]["header" if header else "plain"].values()
            for r in g
        )
        if len(set(map(tuple, tokenize([header + p for p in texts]))) - blocked) != len(
            texts
        ):
            raise ValueError("holdout overlap")
        parent = observe(
            root / "A" / "candidate.gguf",
            models["A"],
            texts,
            watch,
            header,
            data["header_tokens"] // 64 * 64 if header else 0,
        )
        record = {
            "prefix": header,
            "cached": data["header_tokens"] // 64 * 64 if header else 0,
            "parent": parent,
            "predictions": {},
        }
        eligible = [
            i
            for i, (p, y) in enumerate(zip(parent, targets, strict=True))
            if p["top"] == y
        ]
        record["eligible"] = eligible
        a = load(root, out, data, "A", mode, models, watch)["calibration"]
        for arm in ("ordinary", "protected"):
            b = load(root, out, data, arm, mode, models, watch)["calibration"]
            shift = Shift()
            for x, y in zip(a, b, strict=True):
                shift.observe(x["gap"], y["gap"])

            record["predictions"][arm] = {
                "calibration": shift.summary(),
                "predicted": [
                    i
                    for i in eligible
                    if at_risk(parent[i]["gap"], positive[i], shift.mean)
                ],
                "direction_only": [
                    i for i in eligible if (shift.mean < 0) == positive[i]
                ],
            }
        plan["modes"][mode] = record
    dest = out / "holdout.json"
    with dest.open("x") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
    print(sha(dest))


def confusion(eligible, predicted, losses):
    if not predicted <= eligible or not losses <= eligible:
        raise ValueError("ineligible forecast or loss")
    return {
        "tp": len(predicted & losses),
        "fp": len(predicted - losses),
        "fn": len(losses - predicted),
        "tn": len(eligible - (predicted | losses)),
    }


def evaluate(root, out, pin):
    source = out / "holdout.json"
    if sha(source) != pin:
        raise ValueError("changed holdout")
    plan = read(source)
    report = {}
    for mode, record in plan["modes"].items():
        report[mode] = {}
        for arm, forecasts in record["predictions"].items():
            rows = observe(
                root / arm / "candidate.gguf",
                plan["models"][arm],
                plan["texts"],
                plan["watch"],
                record["prefix"],
                record["cached"],
            )
            eligible = set(record["eligible"])
            lost = {i for i in eligible if rows[i]["top"] != plan["targets"][i]}
            result = {
                key: confusion(eligible, set(forecasts[key]), lost)
                for key in ("predicted", "direction_only")
            }
            result["other_losses"] = sum(
                rows[i]["top"] not in plan["watch"] for i in lost
            )
            result["lost"] = sorted(lost)
            report[mode][arm] = result
            print(mode, arm, result, flush=True)
    with (out / "validation.json").open("x") as f:
        json.dump({"plan": pin, "report": report}, f, indent=2)


if __name__ == "__main__":
    args = [Path(sys.argv[1]), Path(sys.argv[2])]
    if len(sys.argv) == 3:
        prepare(*args)
    else:
        evaluate(*args, sys.argv[3])
