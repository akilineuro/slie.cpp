"""Derive G-only successes and protect complete successful H paths."""

from pathlib import Path

from experiments.phase_b_probe import BANKS, SRC, grade
from experiments.phase_f_capture import capture
from experiments.phase_h_compare import OUT as H
from experiments.phase_h_compare import G, frozen, read, save, sha

OUT = Path("runs/phase-i-union")
MODEL = H / "proposal.gguf"


def panels():
    for bank in (*BANKS, "fresh"):
        for p in sorted((SRC / bank).glob("*.base.json")):
            tag = p.name.split(".")[0]
            yield (
                bank,
                tag,
                [r["task"] for r in read(p)],
                read(G / "evaluation" / bank / (tag + ".json")),
                read(H / "evaluation" / bank / (tag + ".json")),
            )
    for name, folder in [("G-panel", G), ("H-panel", H)]:
        p = folder / "unseen"
        if sha(p / "tasks.json") != read(p / "manifest.json")["tasks"]:
            raise ValueError("changed prompts")
        for tag in ("plain", "catalog"):
            yield (
                name,
                tag,
                read(p / "tasks.json"),
                read(p / (tag + ".G.json")),
                read(
                    H / (tag + "-G-panel.json")
                    if folder == G
                    else p / (tag + ".H.json")
                ),
            )


def select(rows):
    paths = []
    losses = []
    for bank, tag, tasks, g, h in rows:
        for j, (task, a, b) in enumerate(zip(tasks, g, h, strict=True)):
            old = bool(grade(bank, dict(task=task, **a)))
            current = bool(grade(bank, dict(task=task, **b)))
            if not (old or current):
                continue
            r = {
                "tag": tag,
                "bank": bank,
                "index": j,
                "prompt": task[-1],
                "ids": (b if current else a)["ids"],
                "repair": not current,
            }
            paths.append(r)
            if not current:
                pos = next(
                    i for i, (u, v) in enumerate(zip(a["ids"], b["ids"])) if u != v
                )
                losses.append(
                    {
                        **r,
                        "task": task,
                        "target": a["ids"][pos],
                        "wrong": b["ids"][pos],
                        "prefix": a["ids"][:pos],
                        "G": bytes.fromhex(a["raw"]).decode(),
                        "H": bytes.fromhex(b["raw"]).decode(),
                    }
                )
    paths.sort(key=lambda r: r["tag"])
    return paths, losses


def run():
    source = frozen()
    if sha(G / "proposal.gguf") != read(G / "frozen.json")["model"]:
        raise ValueError("changed G")
    paths, losses = select(panels())
    save(OUT / "source.json", source)
    save(OUT / "paths.json", paths)
    save(OUT / "losses.json", losses)
    print("protect", len(paths) - len(losses), "recover", len(losses), flush=True)
    capture(paths, MODEL, OUT)


if __name__ == "__main__":
    run()
