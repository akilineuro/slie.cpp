"""Verify predeclared offline comparison and report paired retention against both baselines."""

import json
import sys
from array import array
from pathlib import Path

from slie_cpp.evaluation.engine import sha

from experiments.ancestor_eval import grade, read
from experiments.profile_trial import MODEL

LABELS = ("base", "A", "ordinary", "protected")


def paired(before, after, metric, contrast):
    pairs = list(zip(before, after, strict=True))
    if not pairs or (contrast and len(pairs) % 2):
        raise ValueError("incomplete panel")
    result = {
        "total": len(pairs),
        "correct": sum(b[metric] for a, b in pairs),
        "gains": [i for i, (a, b) in enumerate(pairs) if not a[metric] and b[metric]],
        "losses": [i for i, (a, b) in enumerate(pairs) if a[metric] and not b[metric]],
    }
    if contrast:
        result["complete_pairs"] = sum(
            a[metric] and b[metric]
            for a, b in zip(after[::2], after[1::2], strict=True)
        )
    return result


def verify_results(data, result, mode, pin, digest):
    if result["protocol"] != pin or result["model"] != digest or result["mode"] != mode:
        raise ValueError("wrong result identity")
    records = result["records"]
    if records.keys() != data["cases"].keys():
        raise ValueError("incomplete panels")
    encoded = data["encoded"]["plain" if mode == "plain" else "header"]
    for k, cases in data["cases"].items():
        for item, row, (_, answer) in zip(records[k], encoded[k], cases, strict=True):
            tokens = item["tokens"]
            if (
                not 0 < len(tokens) <= data["decode"]
                or any(type(i) is not int or i < 0 for i in tokens)
                or grade(tokens, bytes.fromhex(item["bytes"]), row["target"], answer)
                != item
            ):
                raise ValueError("invalid grade")
    return records


def verify_fit(root, data, hashes):
    training = {}
    selections = {}
    for label in LABELS[1:]:
        d = root / label
        if (d / "candidate.sha256").read_text().strip() != hashes[label]:
            raise ValueError("wrong export digest")
        parent = hashes["base" if label == "A" else "A"]
        train = read(d / "training.json")
        selection = read(d / "selection.json")
        if (
            train["model"] != parent
            or selection["model"] != parent
            or not train["line_search"]
            or train["budget"] != data["budget"]
        ):
            raise ValueError("wrong training lineage")
        task = "A_train" if label == "A" else "B_train"
        expected = data["encoded"]["plain"][task] + [
            {"x": x, "target": 0} for x in data["guards"]
        ]
        if [{"x": r["x"], "target": r["target"]} for r in train["rows"]] != expected:
            raise ValueError("unexpected training decisions")
        changed = read(d / "fit.json")["changed"]
        if (
            changed.keys() != selection["mask"].keys()
            or {p.stem for p in (d / "edits").glob("*.bin")} != changed.keys()
        ):
            raise ValueError("wrong edit set")
        for key, indices in selection["mask"].items():
            edit = array("f", (d / "edits" / (key + ".bin")).read_bytes())
            if [j for j, x in enumerate(edit) if x] != indices or len(
                indices
            ) != changed[key]:
                raise ValueError("mask disagrees with changed coordinates")
        training[label] = train
        selections[label] = selection["mask"]
    if (
        training["ordinary"] != training["protected"]
        or training["ordinary"]["profile_sha256"] != sha(root / "parent.npz")
        or training["A"]["profile_sha256"] != data["profile"]
    ):
        raise ValueError("unmatched fitting")
    evidence = read(root / "protected" / "protection.json")
    if evidence["anchor"] != hashes["base"] or evidence["parent"] != hashes["A"]:
        raise ValueError("incorrect ancestor")
    if (
        selections["ordinary"].keys() != selections["protected"].keys()
        or evidence["matrices"].keys() != selections["ordinary"].keys()
    ):
        raise ValueError("different matrix choices")
    for key, positions in selections["ordinary"].items():
        previous = set(selections["A"].get(key, []))
        keep = [i for i in positions if i not in previous]
        if keep != selections["protected"][key] or evidence["matrices"][key] != {
            "proposed": len(positions),
            "excluded": len(positions) - len(keep),
        }:
            raise ValueError("proposed masks differ beyond ancestor protection")
    return evidence


def analyze(root, pin):
    protocol = root / "protocol.json"
    if sha(protocol) != pin:
        raise ValueError("wrong protocol")
    data = read(protocol)
    hashes = {
        label: sha(MODEL if label == "base" else root / label / "candidate.gguf")
        for label in LABELS
    }
    if hashes["base"] != data["model"]:
        raise ValueError("wrong original")
    result = {
        "models": hashes,
        "protocol": pin,
        "protection": verify_fit(root, data, hashes),
        "comparisons": {},
    }
    outputs = {}
    for mode in data["modes"]:
        records = {
            label: verify_results(
                data, read(root / f"{label}.{mode}.json"), mode, pin, hashes[label]
            )
            for label in LABELS
        }
        outputs[mode] = records
        result["comparisons"][mode] = {
            ref: {
                label: {
                    k: {
                        m: paired(records[ref][k], rows, m, k.startswith(("A_", "B_")))
                        for m in ("first", "line")
                    }
                    for k, rows in groups.items()
                }
                for label, groups in records.items()
            }
            for ref in ("base", "A", "ordinary")
        }
    if outputs["header"] != outputs["cached"]:
        raise ValueError("cache changed outputs")
    return result


def corrected_report(root, pin):
    if sha(root / "protocol.json") != pin:
        raise ValueError("changed protocol")
    data = read(root / "protocol.json")
    labels = ("base", "A", "native-A")
    hashes = {
        k: sha(MODEL if k == "base" else root / k / "candidate.gguf") for k in labels
    }
    if (
        hashes["base"] != data["model"]
        or read(root / "native-A" / "training.json")["model"] != hashes["base"]
    ):
        raise ValueError("wrong parent")
    results = {}
    for mode in data["modes"]:
        results[mode] = {
            k: verify_results(
                data, read(root / f"{k}.{mode}.json"), mode, pin, hashes[k]
            )
            for k in labels
        }
    if results["cached"] != results["header"]:
        raise ValueError("cache mismatch")
    return {
        "protocol": pin,
        "models": hashes,
        "comparisons": {
            mode: {
                ref: {
                    group: {
                        metric: paired(
                            by_model[ref][group],
                            rows,
                            metric,
                            group.startswith(("A_", "B_")),
                        )
                        for metric in ("first", "line")
                    }
                    for group, rows in by_model["native-A"].items()
                }
                for ref in ("base", "A")
            }
            for mode, by_model in results.items()
        },
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[3:] == ["--corrected"]:
        with (root / "corrected-report.json").open("x") as f:
            json.dump(corrected_report(root, sys.argv[2]), f, indent=2)
        sys.exit(0)
    report = analyze(root, sys.argv[2])
    with (root / "report.json").open("x") as f:
        json.dump(report, f, indent=2)
    print(report["protection"])
    for mode in ("plain", "header"):
        arms = report["comparisons"][mode]["A"]
        for group in arms["base"]:
            print(
                mode,
                group,
                [
                    (
                        arms[k][group]["first"]["correct"],
                        arms[k][group]["line"]["correct"],
                    )
                    for k in LABELS
                ],
            )
