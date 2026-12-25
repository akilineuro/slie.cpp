"""Recheck subject comparisons, layer selection and donor movement from local evidence."""

import json
import sys
from pathlib import Path
from statistics import median

from slie_cpp.evaluation.engine import sha
from slie_cpp.subject_states import summarize


def report(root):
    def read(file):
        return json.loads((root / (file + ".json")).read_text())

    spec = read("protocol")
    selection = read("selection")
    assert selection["protocol"] == sha(root / "protocol.json")
    layer = selection["chosen"]
    metrics = read("report")
    seen = set()
    templates = set()
    summary = {}
    for split, groups in spec["names"].items():
        names = {n for group in groups for n in group}
        assert len(names) == 8 and not names.intersection(seen)
        seen.update(names)
        assert not templates.intersection(spec["forms"][split])
        templates.update(spec["forms"][split])
        raw = read(split)
        expected = {(n, h, f) for n in names for h in (False, True) for f in (1, 2)}
        assert len(raw) == 49
        for node, locations in raw.items():
            for site, rows in locations.items():
                assert (
                    len(rows) == len(expected)
                    and {(r["name"], r["header"], r["form"]) for r in rows} == expected
                )
                assert summarize(rows) == metrics[split][node][site]
        if split == "development":

            def score(node, stats=metrics[split]):
                x = stats[node]["subject"]["within_query"]
                return x["worst"], x["mean"]

            assert layer == max((n for n in raw if n != "embedding"), key=score)
        data = metrics[split][layer]
        assert metrics[split]["embedding"]["subject"]["within_query"]["ties"] == 32
        summary[split] = {
            "subject": data["subject"],
            "answer": data["answer"],
            "passed": all(
                data["subject"][k]["wins"] == 32
                for k in ("within_query", "against_reference")
            ),
        }
    plan = read("intervention")
    assert plan["source"] == selection
    rows = read("movement")
    expected = {
        (split, n, h, f)
        for split in plan["splits"]
        for group in spec["names"][split]
        for n in group[:2]
        for h in plan["header"]
        for f in plan["forms"]
    }
    assert (
        len(rows) == len(expected)
        and {(r["split"], r["name"], r["header"], r["form"]) for r in rows} == expected
    )
    for split in plan["splits"]:
        data = [r for r in rows if r["split"] == split]
        summary[split]["swap"] = {
            "count": len(data),
            "closer": sum(r["distance_ratio"] < 1 for r in data),
            "median_distance_ratio": median(r["distance_ratio"] for r in data),
            "natural_winner_differences": sum(r["natural_change"] for r in data),
            "flipped_to_donor": sum(
                r["natural_change"] and r["matches_donor"] for r in data
            ),
        }
    return {"selection": layer, "splits": summary}


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, allow_nan=False))
