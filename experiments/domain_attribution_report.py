"""Score recorded synthetic interventions against the frozen archive."""

import json
import sys
from collections import Counter
from pathlib import Path

from slie_cpp.evaluation.attribution import line_result, loss_pattern
from slie_cpp.evaluation.engine import sha

from experiments.coverage_trial import ARCHIVE, DIGEST
from experiments.domain_trial import CANDIDATE, ORIGINAL, ROOT, freeze


def read(path):
    return json.loads(path.read_bytes())


def unpack(row):
    ids, pieces, finish, text, stopped = row
    return ids, [bytes.fromhex(x) for x in pieces], finish, bytes.fromhex(text), stopped


def report(root):
    panel, _, _ = freeze()
    design = read(root / "design.json")
    archive = read(ARCHIVE / "measurement.json")
    if (
        panel.manifest != (ARCHIVE / "manifest.json").read_bytes()
        or design["manifest"] != DIGEST
        or archive["inputs"] != DIGEST
        or design["measurement"] != sha(ARCHIVE / "measurement.json")
        or design["edits"] != {f.stem: sha(f) for f in (ROOT / "edits").glob("*.bin")}
        or len(design["edits"]) != 2
        or panel.completion.stop != "line"
    ):
        raise ValueError("inconsistent inputs")
    keys = ["original", "control", *design["edits"], "edited"]
    runs = {k: read(root / f"{k}.json") for k in keys}
    models = {k: v["model"] for k, v in runs.items()}
    if (
        models["original"] != ORIGINAL
        or models["edited"] != CANDIDATE
        or len(set(models.values())) != len(keys)
    ):
        raise ValueError("wrong interventions")
    result = {"models": models, "manifest": DIGEST, "cases": {}}
    for mode in ("plain", "catalog"):
        streams = {k: v["streams"][mode] for k, v in runs.items()}
        if any(len(rows) != len(panel.targets) for rows in streams.values()):
            raise ValueError("incomplete panel")
        index = Counter()
        rows = []
        for i, ((group, token, piece), answer) in enumerate(
            zip(panel.targets, panel.completion.answers, strict=True)
        ):
            j = index[group]
            index[group] += 1
            domain = panel.retention_domains[j] if group == "retention" else "coding"
            samples = {k: unpack(v[i]) for k, v in streams.items()}
            grades = {
                k: line_result(v, (token, piece), answer, panel.completion.max_tokens)
                for k, v in samples.items()
            }
            losses = {}
            for level, label in (
                ("first_token", "first_token"),
                ("complete", "comparisons"),
            ):
                scores = {k: v[level] for k, v in grades.items()}
                for role in ("original", "parent"):
                    if archive[label][role][mode][group][j] != [
                        scores["original"],
                        scores["edited"],
                    ]:
                        raise ValueError("archived grade drift")
                pattern = loss_pattern(
                    scores["original"],
                    scores["control"],
                    scores["edited"],
                    {k: scores[k] for k in design["edits"]},
                )
                if pattern:
                    losses[level] = pattern
            rows.append(
                {
                    "group": group,
                    "index": j,
                    "domain": domain,
                    "grades": grades,
                    "losses": losses,
                    "conversion_changed": samples["original"] != samples["control"],
                    "edit_changed": samples["control"] != samples["edited"],
                }
            )
        result["cases"][mode] = rows
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
