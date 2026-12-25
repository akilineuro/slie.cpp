"""Evaluate frozen J in standalone Metal generation against I."""

from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import HEADERS, SRC
from experiments.phase_j_capture import (
    MODEL,
    OUT,
    I,
    grade,
    historical,
    read,
    save,
    sha,
)

CANDIDATE = OUT / "proposal.gguf"


def frozen():
    plan = read(OUT / "frozen.json")
    if (
        plan["parent"] != sha(MODEL)
        or plan["model"] != sha(CANDIDATE)
        or plan["protocol"] != sha(OUT / "protocol.json")
    ):
        raise ValueError("checkpoint mismatch")
    return plan


def summary(pairs):
    return {
        "n": len(pairs),
        "I": sum(x for x, y in pairs),
        "J": sum(y for x, y in pairs),
        "lost": sum(x and not y for x, y in pairs),
        "gained": sum(y and not x for x, y in pairs),
    }


def run():
    plan = frozen()
    out = OUT / "evaluation"
    out.mkdir()
    cases = []
    panels = {}
    for bank, tag, tasks, answers in historical():
        js = generate(CANDIDATE, HEADERS[tag], [t[-1] for t in tasks])
        save(out / (bank + "-" + tag + ".json"), js)
        panel = (
            bank if bank in ("fresh", "G-panel", "H-panel", "I-panel") else "earlier"
        )
        for j, (t, a, b) in enumerate(zip(tasks, answers, js, strict=True)):
            pair = [bool(grade(bank, dict(task=t, **r))) for r in (a, b)]
            panels.setdefault(panel, []).append(pair)
            cases.append(
                {
                    "bank": bank,
                    "index": j,
                    "tag": tag,
                    "I": pair[0],
                    "J": pair[1],
                    "changed": a["ids"] != b["ids"],
                }
            )
        print(bank, tag, summary(panels[panel]), flush=True)
    if len(cases) != 2038 or sum(r["I"] for r in cases) != 1736:
        raise ValueError("baseline drift")
    changes = []
    for bank in ("skills", "other"):
        for path in sorted((SRC / bank).glob("*.base.json")):
            tag = path.name.split(".")[0]
            header = (
                Path("runs/relations-01/prefix.txt").read_text()
                if bank == "skills" and tag == "catalog"
                else HEADERS[tag]
            )
            ans = generate(CANDIDATE, header, [r["task"][-1] for r in read(path)])
            save(out / (bank + "-" + tag + ".json"), ans)
            before = read(I / "evaluation" / (bank + "-" + tag + ".json"))
            changes.extend(a != b for a, b in zip(ans, before, strict=True))
    if len(changes) != 104 or frozen() != plan:
        raise ValueError("incomplete evaluation")
    save(
        OUT / "comparison.json",
        {
            "panels": {p: summary(v) for p, v in panels.items()},
            "ungraded_changes": sum(changes),
            "cases": cases,
        },
    )


if __name__ == "__main__":
    run()
