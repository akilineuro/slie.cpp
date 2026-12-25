"""Publish only local, self-contained files. Option rotations are repeated measures."""

import json
from collections import Counter
from pathlib import Path

from .engine import assess, sha


def rotations(cases, normal, rotated, repeated):
    index = {c["id"]: (c, r) for c, r in zip(cases, normal, strict=True)}
    rows = []
    for c, b in zip(rotated, repeated, strict=True):
        if c["kind"] != "choice":
            continue
        orig, a = index[c["id"]]
        letters = c["letters"]
        new = lambda v, letters=letters: letters[(letters.index(v) + 1) % len(letters)]
        if orig["letters"] != letters or new(orig["gold"]) != c["gold"]:
            raise ValueError("rotated answer key mismatch")
        first, second = a["text"].strip(), b["text"].strip()
        valid = not a["invalid"] and not b["invalid"]
        rows.append(
            {
                "id": c["id"],
                "both": a["correct"] and b["correct"],
                "valid": valid,
                "same_letter": valid and first == second,
                "same_choice": valid and new(first) == second,
            }
        )
    return dict(
        count=len(rows),
        **{
            key: sum(r[key] for r in rows)
            for key in ("both", "valid", "same_letter", "same_choice")
        },
    )


def report(root, names, free_score):
    cases, answers, summary = assess(root, names, free_score)
    extra, more, details = assess(root / "extra", names, free_score)
    suffix = None
    if (root / "suffix/manifest.json").exists():
        lock = json.loads((root / "suffix/manifest.json").read_text())
        if lock["answers"] != sha(root / "suffix/answers.json"):
            raise ValueError("likelihood file changed")
        suffix = json.loads((root / "suffix/answers.json").read_text())
    for name in names:

        def identity(folder, name=name):
            return json.loads((folder / (name + ".json")).read_text())["model"]

        if identity(root) != identity(root / "extra"):
            raise ValueError("different model for supplementary data")
        for mode in ("plain", "shared", "prefix_effect"):
            s = summary[name][mode]
            s["trivia"] = details[name][mode]["trivia"]
            s["rotated"] = details[name][mode]["public"]
            for key in ["gained", "lost"]:
                s["rotated"][key] = ["rotated/" + v for v in s["rotated"][key]]
            if mode != "prefix_effect":
                base = answers[name][mode]
                other = more[name][mode]
                s["order"] = rotations(cases, base, extra, other)
                s["letters"] = dict(
                    Counter(
                        a["text"].strip() if not a["invalid"] else "invalid"
                        for c, a in zip(cases, base, strict=True)
                        if c["kind"] == "choice"
                    )
                )
                print(
                    name,
                    mode,
                    *(s[g]["correct"] for g in ["public", "trivia", "short", "source"]),
                    "both",
                    s["order"]["both"],
                    "A",
                    s["letters"].get("A", 0),
                    flush=True,
                )
                if suffix is not None:
                    if identity(root) != lock["models"][name]["model"]:
                        raise ValueError("mismatched likelihood checkpoint")
                    rows = suffix[name][mode]
                    targets = [
                        (c, a)
                        for c, a in zip(cases, base, strict=True)
                        if c["suite"] == "winogrande"
                    ]
                    for (c, a), row in zip(targets, rows, strict=True):
                        if c["id"] != row["id"]:
                            raise ValueError("mismatched WinoGrande prompt")
                        a["likelihood"] = row
                    s["suffix"] = {
                        "count": len(rows),
                        "correct": sum(r["correct"] for r in rows),
                    }
                base.extend(other)
    for c in extra:
        if c["kind"] == "choice":
            c.update(id="rotated/" + c["id"], suite="rotated")
    for model in answers.values():
        for rows in model.values():
            for c, a in zip(cases + extra, rows, strict=True):
                a["id"] = c["id"]
    payload = {"cases": cases + extra, "answers": answers, "scores": summary}
    for file, data in [("scores", summary), ("answers", payload)]:
        (root / (file + ".json")).write_text(json.dumps(data, indent=2))
    template = Path(__file__).with_name("report.html").read_text()
    (root / "report.html").write_text(
        template.replace("__SLIE_DATA__", json.dumps(payload).replace("<", r"\u003c"))
    )
