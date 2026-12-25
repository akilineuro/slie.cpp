"""Collect only the successful C paths and original paths for its earlier losses."""

import subprocess
from pathlib import Path

from experiments.phase_b_probe import HEADERS, SRC, discover, save, sha
from experiments.phase_c_compare import ROOT, read

OUT = Path("runs/phase-f-constrained")
MODEL = ROOT / "selected.gguf"


def quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def run():
    from experiments.phase_e_map import successes

    candidate = read(ROOT / "candidate.json")
    if sha(MODEL) != candidate["model"]:
        raise ValueError("model drift")
    rows = list(successes())
    for r in rows:
        r["repair"] = False
    for r in discover(ROOT / "evaluation"):
        a = read(SRC / r["bank"] / (r["tag"] + ".base.json"))[r["index"]]
        rows.append(
            {
                "tag": r["tag"],
                "bank": r["bank"],
                "index": r["index"],
                "prompt": a["task"][-1],
                "ids": a["ids"],
                "repair": True,
            }
        )
    rows.sort(key=lambda r: r["tag"])
    save(OUT / "paths.json", rows)
    save(OUT / "source.json", candidate)
    capture(rows, MODEL, OUT)


def capture(rows, model, destination):
    for tag in sorted({r["tag"] for r in rows}):
        group = [r for r in rows if r["tag"] == tag]
        lines = [quote(HEADERS[tag])] + [
            quote(r["prompt"])
            + " "
            + " ".join(map(str, [len(r["ids"]), *r["ids"][:-1]]))
            for r in group
        ]
        print(tag, len(group), flush=True)
        with (destination / (tag + ".bin")).open("xb") as f:
            subprocess.run(
                [Path("build-context/slie-phase-f-capture"), model],
                input="\n".join(lines) + "\n",
                text=True,
                stdout=f,
                check=True,
            )
    print("captured", flush=True)


if __name__ == "__main__":
    run()
