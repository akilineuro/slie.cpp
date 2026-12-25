"""Evaluate a sealed Phase C GGUF against the three archived Phase A runs."""

import json
from collections import Counter
from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import HEADERS, R2, SRC, grade, save, sha

ROOT = Path("runs/phase-c-select")
LABELS = ("base", "R2", "R3b", "C")


def read(path):
    return json.loads(path.read_text())


def run():
    candidate = read(ROOT / "candidate.json")
    model = ROOT / "selected.gguf"
    if (
        sha(model) != candidate["model"]
        or sha(ROOT / "selection.json") != candidate["selection"]
    ):
        raise ValueError("candidate changed")
    compare(ROOT, model, candidate)


def compare(
    root,
    model,
    candidate,
    prior=None,
    *,
    phase_d=None,
    phase_e=None,
    phase_f=None,
    phase_g=None,
):
    labels = LABELS if prior is None else (*LABELS, "D")
    if phase_d is not None:
        if prior is None:
            raise ValueError("C baseline required")
        labels = (*labels, "E")
    if phase_e is not None:
        if phase_d is None:
            raise ValueError("D baseline required")
        labels = (*labels, "E_proposal", "F")
    if phase_f is not None:
        if phase_e is None:
            raise ValueError("E baseline required")
        labels = (*labels, "G")
    if phase_g is not None:
        if phase_f is None:
            raise ValueError("F baseline required")
        labels = (*labels, "H")
    current = labels[-1]
    identical = prior is not None and candidate["model"] == read(
        ROOT / "candidate.json"
    )["model"] == sha(ROOT / "selected.gguf") == sha(model)
    out = root / "evaluation"
    out.mkdir()
    totals = {}
    by_context = {}
    cases = []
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
        folder = out / bank
        folder.mkdir()
        for file in sorted((SRC / bank).glob("*.base.json")):
            tag = file.name.split(".")[0]
            h = HEADERS[tag]
            if bank == "skills" and tag == "catalog":
                h = Path("runs/relations-01/prefix.txt").read_text()
            refs = [
                read(file.parent / f"{tag}.{name}.json")
                for name in ("base", R2, "SLIE-Qwen-R3b")
            ]
            if prior is not None:
                path = prior / bank / (tag + ".json")
                previous = (
                    read(path)
                    if path.exists()
                    else generate(
                        ROOT / "selected.gguf", h, [r["task"][-1] for r in refs[0]]
                    )
                )
                refs.append(
                    [
                        dict(task=a["task"], **r)
                        for a, r in zip(refs[0], previous, strict=True)
                    ]
                )
            extra = [
                phase_d,
                phase_e,
                phase_e.parent / "rejected" / "evaluation" if phase_e else None,
                phase_f,
                phase_g,
            ]
            for previous_dir in filter(None, extra):
                previous = read(previous_dir / bank / (tag + ".json"))
                refs.append(
                    [
                        dict(task=a["task"], **r)
                        for a, r in zip(refs[0], previous, strict=True)
                    ]
                )
            answers = (
                read(prior / bank / (tag + ".json"))
                if identical
                else generate(model, h, [r["task"][-1] for r in refs[0]])
            )
            save(folder / (tag + ".json"), answers)
            for j, items in enumerate(zip(*refs, answers, strict=True)):
                *baselines, row = items
                a = baselines[0]
                if any(r["task"] != a["task"] for r in baselines):
                    raise ValueError("prompt mismatch")
                section = "earlier"
                if bank == "fresh":
                    section = "fresh relations" if j % 10 < 4 else "fresh controls"
                elif bank in ("other", "skills"):
                    section = "ungraded"
                flags = (
                    {}
                    if section == "ungraded"
                    else {
                        name: bool(grade(bank, r))
                        for name, r in zip(
                            labels,
                            (*baselines, dict(task=a["task"], **row)),
                            strict=True,
                        )
                    }
                )
                changed = [
                    name
                    for name, r in zip(labels[:-1], baselines, strict=True)
                    if row["ids"] != r["ids"] or row["raw"] != r["raw"]
                ]
                cases.append(
                    {
                        "bank": bank,
                        "tag": tag,
                        "index": j,
                        "passed": flags,
                        "changed": changed,
                    }
                )
                counts = Counter(n=1)
                counts.update("changed_" + name for name in changed)
                if flags:
                    counts.update(flags)
                    for name in labels[:-1]:
                        counts["lost_" + name] += flags[name] and not flags[current]
                        counts["gained_" + name] += flags[current] and not flags[name]
                    if section == "earlier" and flags["base"] and not flags["R2"]:
                        counts["recovered_R2"] += flags[current]
                totals.setdefault(section, Counter()).update(counts)
                by_context.setdefault(section + " " + tag, Counter()).update(counts)
            print(bank, tag, len(answers), flush=True)
    if sha(model) != candidate["model"] or {k: v["n"] for k, v in totals.items()} != {
        "earlier": 1334,
        "fresh relations": 128,
        "fresh controls": 192,
        "ungraded": 104,
    }:
        raise ValueError("incomplete comparison")
    save(
        root / "comparison.json",
        {
            "candidate": candidate,
            "reused_identical_C": identical,
            "totals": totals,
            "by_context": by_context,
            "cases": cases,
        },
    )
    print(totals)


if __name__ == "__main__":
    run()
