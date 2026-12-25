"""Protect I and reconstruct failures against validated equivalent expressions."""

import subprocess
from pathlib import Path

from experiments.phase_b_probe import BASE, TOOL
from experiments.phase_f_capture import capture
from experiments.phase_i_capture import panels
from experiments.phase_i_compare import (
    CANDIDATE as MODEL,
)
from experiments.phase_i_compare import (
    OUT as I,
)
from experiments.phase_i_compare import (
    grade,
    read,
    save,
    sealed,
    sha,
)

OUT = Path("runs/phase-j-transfer")


def historical():
    for bank, tag, tasks, _, _ in panels():
        yield bank, tag, tasks, read(I / "evaluation" / f"{bank}-{tag}.json")
    p = I / "unseen"
    if sha(p / "tasks.json") != read(p / "manifest.json")["tasks"]:
        raise ValueError("changed tasks")
    for tag in ("plain", "catalog"):
        yield "I-panel", tag, read(p / "tasks.json"), read(p / f"{tag}.I.json")


def expressions(t):
    op, k, a, b, _ = t
    if op in (0, 1):
        sign = "+" if op == 0 else "-"
        return [
            f"{k} * ({a} {sign} {b})",
            f"{a} * {k} {sign} {b} * {k}",
            f"({a} {sign} {b}) * {k}",
        ]
    if op == 2:
        return [f"{a} * {k} + {b}", f"{k} * {a} + {b}", f"{b} + {a} * {k}"]
    return [f"{a} - {b} * {k}", f"{a} - {k} * {b}"]


def references(tasks):
    texts = list(dict.fromkeys(" " + e + "\n\n" for t in tasks for e in expressions(t)))
    lines = subprocess.check_output(
        [TOOL.parent / "slie", "tokenize-batch", BASE],
        input="".join(s.encode().hex() + "\n" for s in texts),
        text=True,
    )
    lookup = {
        s: list(map(int, x.split()))
        for s, x in zip(texts, lines.splitlines(), strict=True)
    }
    for t in tasks:
        options = []
        for e in expressions(t):
            text = " " + e + "\n\n"
            if not grade("fresh", {"task": t, "raw": text.encode().hex()}):
                raise ValueError(e)
            options.append((text, lookup[text]))
        yield options


def prefix(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def run():
    source = sealed()
    paths = []
    failures = []
    for bank, tag, tasks, answers in historical():
        refs = list(references(tasks)) if bank == "I-panel" else None
        for j, (t, answer) in enumerate(zip(tasks, answers, strict=True)):
            ok = bool(grade(bank, dict(task=t, **answer)))
            if not ok and refs is None:
                continue
            ids = answer["ids"]
            if not ok:
                text, target = max(refs[j], key=lambda v: prefix(ids, v[1]))
                k = prefix(ids, target)
                failures.append(
                    {
                        "bank": bank,
                        "index": j,
                        "tag": tag,
                        "task": t,
                        "actual": bytes.fromhex(answer["raw"]).decode().strip(),
                        "desired": text.strip(),
                        "position": k,
                        "prefix": ids[:k],
                        "target": target[k],
                        "wrong": ids[k],
                    }
                )
                ids = target
            paths.append(
                {
                    "bank": bank,
                    "index": j,
                    "tag": tag,
                    "prompt": t[-1],
                    "ids": ids,
                    "repair": not ok,
                }
            )
    paths.sort(key=lambda r: r["tag"])
    save(OUT / "paths.json", paths)
    save(OUT / "source.json", source)
    save(OUT / "losses.json", failures)
    print(len(paths), len(failures), flush=True)
    capture(paths, MODEL, OUT)


if __name__ == "__main__":
    run()
