"""Paired standalone generation on all historical G and H panels."""

from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import HEADERS, SRC, grade, test
from experiments.phase_i_capture import MODEL, OUT, panels, read, save, sha

CANDIDATE = OUT / "proposal.gguf"


def sealed():
    plan = read(OUT / "frozen.json")
    if (
        sha(CANDIDATE) != plan["model"]
        or sha(MODEL) != plan["parent"]
        or sha(OUT / "protocol.json") != plan["protocol"]
    ):
        raise ValueError("checkpoint drift")
    return plan


def score(rows):
    return {
        name: {
            "score": sum(r[name] for r in rows),
            "lost": sum(r[name] and not r["I"] for r in rows),
            "gained": sum(not r[name] and r["I"] for r in rows),
        }
        for name in ("G", "H", "I")
    }


def run():
    plan = sealed()
    out = OUT / "evaluation"
    out.mkdir()
    cases = []
    for bank, tag, tasks, g, h in panels():
        answers = generate(CANDIDATE, HEADERS[tag], [t[-1] for t in tasks])
        save(out / (bank + "-" + tag + ".json"), answers)
        for j, (task, a, b, c) in enumerate(zip(tasks, g, h, answers, strict=True)):
            flags = {
                name: bool(grade(bank, dict(task=task, **r)))
                for name, r in zip(("G", "H", "I"), (a, b, c), strict=True)
            }
            cases.append(
                {
                    "bank": bank,
                    "tag": tag,
                    "index": j,
                    "passed": flags,
                    "changed_H": b["ids"] != c["ids"] or b["raw"] != c["raw"],
                }
            )
        print(bank, tag, len(tasks), flush=True)
    by_panel = {}
    for r in cases:
        bank = r["bank"]
        by_panel.setdefault(
            bank if bank in ("fresh", "G-panel", "H-panel") else "earlier", []
        ).append(r["passed"])
    if {k: len(v) for k, v in by_panel.items()} != {
        "earlier": 1334,
        "fresh": 320,
        "G-panel": 128,
        "H-panel": 128,
    }:
        raise ValueError("incomplete panels")
    losses = read(OUT / "losses.json")
    recovered = sum(
        r["G"] and not r["H"] and r["I"] for rows in by_panel.values() for r in rows
    )
    lost = sum(r["H"] and not r["I"] for rows in by_panel.values() for r in rows)
    ungraded = []
    for bank in ("skills", "other"):
        for path in sorted((SRC / bank).glob("*.base.json")):
            tag = path.name.split(".")[0]
            header = (
                Path("runs/relations-01/prefix.txt").read_text()
                if bank == "skills" and tag == "catalog"
                else HEADERS[tag]
            )
            tasks = read(path)
            ans = generate(CANDIDATE, header, [r["task"][-1] for r in tasks])
            save(out / (bank + "-" + tag + ".json"), ans)
            from experiments.phase_i_capture import H

            before = read(H / "evaluation" / bank / (tag + ".json"))
            ungraded.extend(
                a["ids"] != b["ids"] or a["raw"] != b["raw"]
                for a, b in zip(ans, before, strict=True)
            )
    if len(ungraded) != 104 or plan != sealed():
        raise ValueError("incomplete replay")
    summary = {
        "panels": {k: score(v) for k, v in by_panel.items()},
        "recovered": recovered,
        "lost_H": lost,
        "passed": recovered == len(losses) and not lost,
        "ungraded_changes": sum(ungraded),
    }
    save(OUT / "comparison.json", {"summary": summary, "cases": cases})
    print(summary, flush=True)
    save(OUT / "postcheck.json", test(CANDIDATE, losses))


if __name__ == "__main__":
    run()
