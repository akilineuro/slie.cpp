"""Separate precision-dependent baselines from same-case losses in both modes."""

import json
import sys
from collections import Counter
from pathlib import Path

from experiments.window_report import validate_scores


def outcome(q_base, f_base, q_edit, f_edit):
    if any(type(x) is not bool for x in (q_base, f_base, q_edit, f_edit)):
        raise ValueError("expected boolean outcomes")
    q_loss, f_loss = q_base and not q_edit, f_base and not f_edit
    if q_loss and f_loss:
        return "both_loss"
    if q_loss:
        return "q8_only_loss" if f_base else "q8_only_baseline"
    if f_loss:
        return "float_only_loss" if q_base else "float_only_baseline"
    return "neither_loss"


def validate(row, expected, digest, protocol):
    if row["protocol"] != protocol or row["model"] != digest or row["q8"] != expected:
        raise ValueError("unmatched replay")
    for mode in ("q8", "float"):
        validate_scores(row[mode])
        tokens = row[mode + "_tokens"]
        if (
            set(tokens) != {"plain", "cached", "header"}
            or tokens["cached"] != tokens["header"]
            or any(
                len(stream) != 40
                or any(
                    type(seq) is not list
                    or not 1 <= len(seq) <= 3
                    or any(type(x) is not int or not 0 <= x < 151936 for x in seq)
                    for seq in stream
                )
                for stream in tokens.values()
            )
        ):
            raise ValueError("invalid token comparison")


def cases(parent, row, metric):
    for context, tag in (("plain", "plain"), ("catalog", "cached")):
        index = 0
        for group in ("repair", "retention", "held_out"):
            grades = [
                model[mode][metric][context][group]
                for model in (parent, row)
                for mode in ("q8", "float")
            ]
            for i, (qb, fb, qe, fe) in enumerate(zip(*grades, strict=True)):
                record = {
                    "context": context,
                    "group": group,
                    "index": i,
                    "category": outcome(qb, fb, qe, fe),
                    "q8": [qb, qe],
                    "float": [fb, fe],
                }
                for mode in ("q8", "float"):
                    if record[mode] == [True, False]:
                        a, b = [m[mode + "_tokens"][tag][index] for m in (parent, row)]
                        if a == b:
                            raise ValueError("loss with identical tokens")
                        record[mode + "_divergence"] = next(
                            (j for j, (x, y) in enumerate(zip(a, b), 1) if x != y),
                            min(len(a), len(b)) + 1,
                        )
                yield record
                index += 1


def summarize(rows):
    result = Counter()
    for r in rows:
        result["n"] += 1
        result[r["category"]] += 1
        for mode in ("q8", "float"):
            b, e = r[mode]
            result[mode + "_losses"] += int(b and not e)
            result[mode + "_gains"] += int(e and not b)
            result[mode + "_correct"] += int(e)
        result["baseline_disagreements"] += int(r["q8"][0] != r["float"][0])
    return dict(result)


def loss_patterns(losses, targets, selections):
    patterns = Counter()
    for r in losses:
        key = (
            selections[r["arm"]],
            r["group"],
            r["index"],
            r["context"],
            targets[r["group"]][r["index"]],
            r["category"],
        )
        patterns[key] += 1
    return [
        {
            "selection": selection,
            "group": group,
            "index": index,
            "context": context,
            "operator": operator,
            "category": category,
            "occurrences": count,
        }
        for (
            selection,
            group,
            index,
            context,
            operator,
            category,
        ), count in patterns.items()
    ]


def report(root):
    from experiments.checkpoint_panel import panels
    from experiments.precision_replay import (
        ARCHIVE,
        FOLDERS,
        KINDS,
        PROTOCOL,
        read,
        sha,
    )

    original = ARCHIVE / "evaluation"
    if (
        sha(original / "protocol.json") != PROTOCOL
        or sha(ARCHIVE / "frozen.json") != read(original / "protocol.json")["frozen"]
    ):
        raise ValueError("archive identity mismatch")
    frozen = read(ARCHIVE / "frozen.json")
    parent = read(root / "original.json")
    validate(parent, read(original / "original.json"), frozen["parent"], PROTOCOL)
    targets = {k: [c.target for c in v] for k, v in panels().items()}
    selections = {
        arm: sha(folder / "selection.json") for arm, folder in FOLDERS.items()
    }
    if any(d != frozen["arms"][arm]["mask"] for arm, d in selections.items()):
        raise ValueError("selection identity mismatch")
    results = {}
    for name in ("first", "complete"):
        results[name] = {"baseline": summarize(cases(parent, parent, name))}
        for kind in KINDS:
            rows = []
            for arm in FOLDERS:
                filename = f"{arm}-{kind}.json"
                row = read(root / filename)
                spec = frozen["arms"][arm][kind]
                validate(
                    row,
                    read(original / filename)["scores"],
                    spec if kind == "raw" else spec["model"],
                    PROTOCOL,
                )
                rows.extend(dict(arm=arm, **x) for x in cases(parent, row, name))
            results[name][kind] = {
                "overall": summarize(rows),
                "contexts": {
                    k: summarize(r for r in rows if r["context"] == k)
                    for k in ("plain", "catalog")
                },
                "groups": {
                    k: summarize(r for r in rows if r["group"] == k)
                    for k in ("repair", "retention", "held_out")
                },
                "losses": [r for r in rows if r["category"] != "neither_loss"],
            }
            results[name][kind]["patterns"] = loss_patterns(
                results[name][kind]["losses"], targets, selections
            )
    return results


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
