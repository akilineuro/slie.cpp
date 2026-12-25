"""Separate answer preference from input sensitivity on paired synthetic decisions."""

import json
import sys
from pathlib import Path
from statistics import fmean

from slie_cpp.evaluation.interference import Shift, explain, finite, forecast

from experiments.ancestor_report import verify_results
from experiments.interference_capture import PIN, calibration, read, sha


def load(root, out, data, label, mode, models, watch):
    capture = read(out / f"{label}.{mode}.json")
    if (
        capture["protocol"] != PIN
        or capture["watch"] != watch
        or capture["mode"] != mode
    ):
        raise ValueError("wrong capture")
    rows = capture["records"]
    if rows.keys() != data["cases"].keys() | {"calibration"}:
        raise ValueError("unexpected panels")
    archived = None
    if label in models:
        if capture["model"] != models[label]:
            raise ValueError("wrong checkpoint")
        archived = verify_results(
            data, read(root / f"{label}.{mode}.json"), mode, PIN, models[label]
        )
    for key, items in rows.items():
        if len(items) != (
            len(calibration()) if key == "calibration" else len(data["cases"][key])
        ):
            raise ValueError("incomplete capture")
        for i, r in enumerate(items):
            finite(r["gap"])
            if (
                archived
                and key != "calibration"
                and r["top"] != archived[key][i]["tokens"][0]
            ):
                raise ValueError("inconsistent top token")
            if (r["top"] == watch[0] and r["gap"] < 0) or (
                r["top"] == watch[1] and r["gap"] > 0
            ):
                raise ValueError("inconsistent margin")
    return rows


def compare(parent, child, encoded, watch):
    observer = Shift()
    for p, c in zip(parent["calibration"], child["calibration"], strict=True):
        observer.observe(p["gap"], c["gap"])
    result = {"calibration": observer.summary(), "panels": {}}
    panels = {k: [k] for k in encoded}
    for task in ("A", "B"):
        panels[task] = [k for k in encoded if k.startswith(task + "_")]
        panels[task + "_heldout"] = [
            k for k in panels[task] if not k.endswith("_train")
        ]
    for key, groups in panels.items():
        before = [r for g in groups for r in parent[g]]
        after = [r for g in groups for r in child[g]]
        targets = [r["target"] for g in groups for r in encoded[g]]
        a, b = ([x["gap"] for x in panel] for panel in (before, after))
        row = {
            "mean_shift": fmean(b) - fmean(a),
            "other_winners": sum(x["top"] not in watch for x in after),
        }
        if key != "facts":
            row["forecast"] = forecast(before, after, targets, watch, observer.mean)
        if key.startswith(("A", "B")):
            if targets != watch * (len(targets) // 2):
                raise ValueError("invalid contrast direction")
            row.update(explain(a, b))
        result["panels"][key] = row
    return result


def run(root, out):
    if sha(root / "protocol.json") != PIN:
        raise ValueError("unrecognized experiment")
    data = read(root / "protocol.json")
    models = read(root / "report.json")["models"]
    watch = [x["target"] for x in data["encoded"]["plain"]["A_train"][:2]]
    output = {"protocol": PIN, "models": models, "modes": {}}
    for mode in ("plain", "cached"):
        records = {
            label: load(root, out, data, label, mode, models, watch) for label in models
        }
        if mode == "cached":
            for label, rows in records.items():
                if rows != load(root, out, data, label, "header", models, watch):
                    raise ValueError("cached and full prompt differ")
        enc = data["encoded"]["plain" if mode == "plain" else "header"]
        results = {"first": compare(records["base"], records["A"], enc, watch)}
        for arm in ("ordinary", "protected"):
            for suffix in ("", "-attn", "-ffn"):
                label = arm + suffix
                rows = (
                    records[arm]
                    if not suffix
                    else load(root, out, data, label, mode, models, watch)
                )
                results[label] = compare(records["A"], rows, enc, watch)
        output["modes"][mode] = results
    return output


if __name__ == "__main__":
    root, out = map(Path, sys.argv[1:])
    result = run(root, out)
    with (out / "report.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
