"""Frozen Phase B evaluation. The repair driver never imports this module."""

import json
from collections import Counter
from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import HEADERS, OUT, R2, SRC, grade, save, sha

REF = "SLIE-Qwen-R3b"


def read(path):
    return json.loads(path.read_text())


def run():
    frozen = read(OUT / "frozen.json")
    model = OUT / "auto.gguf"
    if sha(model) != frozen["sha256"] or sha(OUT / "derived.json") != frozen["derived"]:
        raise ValueError("candidate changed")
    identical = sha(SRC / (REF + ".gguf")) == frozen["sha256"]
    print("Phase A R3b digest match", identical, flush=True)
    totals = {}
    changes = []
    generated = 0
    for bank in (
        "fresh",
        "independent",
        "blind",
        "final",
        "novel",
        "dev",
        "replay",
        "other",
        "skills",
    ):
        folder = OUT / bank
        folder.mkdir(exist_ok=True)
        for file in sorted((SRC / bank).glob("*.base.json")):
            tag = file.name.split(".")[0]
            path = folder / (tag + ".json")
            h = HEADERS[tag]
            if bank == "skills" and tag == "catalog":
                h = Path("runs/relations-01/prefix.txt").read_text()
            base = read(file)
            if not path.exists():
                answers = generate(model, h, [r["task"][-1] for r in base])
                save(path, answers)
            answers = read(path)
            r2, ref = [read(file.parent / f"{tag}.{name}.json") for name in (R2, REF)]
            for j, (a, b, c, row) in enumerate(
                zip(base, r2, ref, answers, strict=True)
            ):
                if not a["task"] == b["task"] == c["task"]:
                    raise ValueError("prompt mismatch")
                generated += len(row["ids"])
                if row["ids"] != c["ids"] or row["raw"] != c["raw"]:
                    changes.append([bank, tag, j])
                section = "earlier"
                if bank == "fresh":
                    section = "fresh relations" if j % 10 < 4 else "fresh controls"
                if bank in ("other", "skills"):
                    section = "ungraded"
                counter = totals.setdefault(section, Counter())
                counter["n"] += 1
                if section != "ungraded":
                    flags = [
                        bool(grade(bank, x))
                        for x in (a, b, c, dict(task=a["task"], **row))
                    ]
                    for label, ok in zip(
                        ("base", "R2", "R3b", "automatic"), flags, strict=True
                    ):
                        counter[label] += ok
                    counter["lost_base"] += flags[0] and not flags[3]
                    counter["lost_R2"] += flags[1] and not flags[3]
                    counter["gained_R2"] += flags[3] and not flags[1]
            print(bank, tag, len(answers), flush=True)
    if sha(model) != frozen["sha256"] or sum(x["n"] for x in totals.values()) != 1758:
        raise ValueError("incomplete comparison")
    report = {
        "same_as_phase_a": identical, "tokens": generated, "different": changes, "totals": totals
    }
    save(OUT / "comparison.json", report)
    print(report)


if __name__ == "__main__":
    run()
