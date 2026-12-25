"""Evaluate sealed H on the historical banks and G's additional panel."""

from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import HEADERS, grade
from experiments.phase_g_compare import (
    OUT as G,
)
from experiments.phase_g_compare import (
    ROOT,
    D,
    E,
    F,
    compare,
    read,
    save,
    sha,
)

OUT = Path("runs/phase-h-transfer")


def frozen():
    plan = read(OUT / "frozen.json")
    if (
        plan["protocol"] != sha(OUT / "protocol.json")
        or plan["model"] != sha(OUT / "proposal.gguf")
        or plan["parent"] != read(G / "frozen.json")["parent"]
    ):
        raise ValueError("checkpoint mismatch")
    return plan


def run():
    plan = frozen()
    model = OUT / "proposal.gguf"
    compare(
        OUT,
        model,
        plan,
        ROOT / "evaluation",
        phase_d=D / "evaluation",
        phase_e=E / "evaluation",
        phase_f=F / "evaluation",
        phase_g=G / "evaluation",
    )
    prior = G / "unseen"
    if sha(prior / "tasks.json") != read(prior / "manifest.json")["tasks"]:
        raise ValueError("changed tasks")
    rows = read(prior / "tasks.json")
    report = {}
    for tag, baseline in read(prior / "report.json").items():
        answers = generate(model, HEADERS[tag], [t[-1] for t in rows])
        save(OUT / (tag + "-G-panel.json"), answers)
        report[tag] = baseline["passed"]
        report[tag]["H"] = [
            bool(grade("fresh", dict(task=t, **r)))
            for t, r in zip(rows, answers, strict=True)
        ]
    save(OUT / "g-panel.json", report)


if __name__ == "__main__":
    run()
