"""Paired outcomes for frozen edits and their controls. No candidate selection."""

import json
import sys
from pathlib import Path

from slie_cpp.evaluation.checkpoint import eligible, paired
from slie_cpp.evaluation.engine import sha


def read(path):
    return json.loads(path.read_text())


def comparison(base, raw, edited):
    if not base or any(type(x) is not bool for row in (base, raw, edited) for x in row):
        raise ValueError("invalid grades")
    triples = list(zip(base, raw, edited, strict=True))
    return {
        "count": len(base),
        "correct": sum(edited),
        "gains": sum(not b and e for b, _, e in triples),
        "losses": sum(b and not e for b, _, e in triples),
        "kept_gains": sum(not b and r and e for b, r, e in triples),
        "lost_gains": sum(not b and r and not e for b, r, e in triples),
        "recovered": sum(b and not r and e for b, r, e in triples),
        "new_losses": sum(b and r and not e for b, r, e in triples),
    }


def validate_scores(scores):
    sizes = {"repair": 8, "held_out": 12, "retention": 20}
    if set(scores) != {"first", "complete"}:
        raise ValueError("invalid metrics")
    for groups in scores.values():
        if set(groups) != {"plain", "catalog"}:
            raise ValueError("missing context")
        for panel in groups.values():
            if set(panel) != set(sizes) or any(
                type(panel[k]) is not list
                or len(panel[k]) != n
                or any(type(x) is not bool for x in panel[k])
                for k, n in sizes.items()
            ):
                raise ValueError("incomplete panel")
    for mode in scores["first"]:
        for k in sizes:
            if any(
                b and not a
                for a, b in zip(
                    scores["first"][mode][k], scores["complete"][mode][k], strict=True
                )
            ):
                raise ValueError("complete pass without correct start")


def validate_plan(plan):
    fields = {
        "prompts",
        "decisions",
        "selected",
        "first",
        "later",
        "selected_divergences",
        "unselected_divergences",
        "additional_forced_differences",
    }
    if set(plan) != fields | {"passed"} or any(
        type(plan[k]) is not int or plan[k] < 0 for k in fields
    ):
        raise ValueError("invalid planning fields")
    changes = plan["first"] + plan["later"]
    if (
        (plan["prompts"], plan["decisions"], plan["selected"]) != (32, 92, 8)
        or plan["passed"] is not (changes == 0)
        or changes > plan["prompts"]
        or plan["selected_divergences"] > plan["selected"]
        or plan["selected_divergences"] + plan["unselected_divergences"] != changes
        or plan["additional_forced_differences"]
        > min(3 * changes, plan["decisions"] - plan["prompts"] - plan["later"])
    ):
        raise ValueError("invalid planning counts")


def validate_calibration(changes, cutoffs):
    for counts in (changes, cutoffs):
        if (
            set(counts) != {"plain", "cached", "header"}
            or any(type(n) is not int or not 0 <= n <= 32 for n in counts.values())
            or counts["cached"] != counts["header"]
        ):
            raise ValueError("invalid calibration")
    if any(cutoffs[k] > n for k, n in changes.items()):
        raise ValueError("cutoff on unchanged complete response")


def report(out, pin):
    root = out / "evaluation"
    frozen = read(out / "frozen.json")
    protocol = read(root / "protocol.json")
    if (
        sha(out / "frozen.json") != pin
        or protocol["frozen"] != pin
        or protocol["planning"] != frozen["planning"]
        or frozen["method"] != sha(out / "method.json")
        or set(frozen["arms"]) != {"auto", "behavior", "rivals", "isolation", "joint"}
        or protocol["batch"] != 16
        or protocol["calibration"]
        != read(Path("runs/readiness-06/native.json"))["confirmation"]["inputs"]
    ):
        raise ValueError("invalid manifest")
    original = read(root / "original.json")
    validate_scores(original)
    results = {}
    for arm, spec in frozen["arms"].items():
        raw = read(root / (arm + "-raw.json"))
        results[arm] = {}
        for kind in ("raw", "scaled", "projected"):
            path = root / f"{arm}-{kind}.json"
            d = read(path)
            if d["model"] != (spec[kind] if kind == "raw" else spec[kind]["model"]):
                raise ValueError("model mismatch")
            plan = d["planning"]
            validate_plan(plan)
            scores = d["scores"]
            validate_scores(scores)
            if d["assessment_pass"] is not all(
                eligible(paired(original[k], scores[k])) for k in scores
            ):
                raise ValueError("invalid assessment")
            validate_calibration(d["changes"], d["cutoffs"])
            results[arm][kind] = {
                "source": sha(path),
                "planning": plan,
                "calibration": d["changes"],
                "cutoffs": d["cutoffs"],
                "assessment_pass": d["assessment_pass"],
                "comparison": {
                    metric: {
                        mode: {
                            k: comparison(
                                original[metric][mode][k],
                                raw["scores"][metric][mode][k],
                                rows[k],
                            )
                            for k in ("repair", "retention", "held_out")
                        }
                        for mode, rows in groups.items()
                    }
                    for metric, groups in scores.items()
                },
            }
    return {
        "protocol": protocol,
        "original": sha(root / "original.json"),
        "arms": results,
    }


if __name__ == "__main__":
    out = Path(sys.argv[1])
    results = report(out, sys.argv[2])
    with (out / "summary.json").open("x") as f:
        json.dump(results, f, indent=2)
