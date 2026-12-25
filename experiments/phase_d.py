"""Run selection, fitting and bounded repair or resume a sealed Phase C fit."""

import argparse
import json
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path

from bake_heads_eval import generate

from experiments.phase_b_probe import (
    BANKS,
    HEADERS,
    SRC,
    discover,
    export,
    intervene,
    save,
    sha,
)
from experiments.phase_b_repair import repair
from experiments.phase_c_fit import ROOT, validated

OUT = Path("runs/phase-d-combined")


def unchanged(out, model, deltas, exporter, *, total=0):
    """Seal the selected fit without interventions if replay lost no answers."""
    folder = out / "auto"
    shutil.copytree(deltas, folder)
    target = out / "auto.gguf"
    digest = sha(model)
    if exporter(folder, target) != digest or sha(target) != digest:
        raise ValueError("source reconstruction mismatch")
    save(out / "derived.json", {f.stem: [] for f in folder.glob("*.bin")})
    save(
        out / "frozen.json",
        {
            "step": 0,
            "repaired": 0,
            "total": total,
            "reverted": 0,
            "sha256": digest,
            "source": digest,
            "derived": sha(out / "derived.json"),
        },
    )


def run(resume):
    if not resume:
        ROOT.mkdir()
        for args in (
            ["phase_c_select"],
            ["phase_c_fit", "rehearsal", "--int4"],
            ["phase_c_fit", "protect", "--int4", "--resume"],
            ["phase_c_fit", "repair", "--int4", "--repair"],
        ):
            subprocess.run(
                [sys.executable, "-m", "experiments." + args[0], *args[1:]], check=True
            )
    model = ROOT / "selected.gguf"
    deltas = ROOT / "repair/e2"
    keys = list(validated())
    candidate = json.loads((ROOT / "candidate.json").read_text())
    if candidate != {
        "keys": keys,
        "model": sha(model),
        "selection": sha(ROOT / "selection.json"),
    } or set(keys) != {f.stem for f in deltas.glob("*.bin")}:
        raise ValueError("unverified selection or checkpoint")
    OUT.mkdir(exist_ok=True)
    save(OUT / "source.json", candidate)
    evaluation = ROOT / "evaluation"
    if not resume:
        evaluation = OUT / "source-evaluation"
        for bank in BANKS:
            (evaluation / bank).mkdir(parents=True)
            for path in sorted((SRC / bank).glob("*.base.json")):
                tag = path.name.split(".")[0]
                rows = json.loads(path.read_text())
                save(
                    evaluation / bank / (tag + ".json"),
                    generate(model, HEADERS[tag], [r["task"][-1] for r in rows]),
                )
    losses = discover(evaluation)
    save(OUT / "losses.json", losses)
    print("detected", len(losses), flush=True)
    exporter = partial(export, internal=True)
    if not losses:
        return unchanged(OUT, model, deltas, exporter)
    intervene(OUT, model, deltas, losses, exporter)
    repair(OUT, losses, deltas, ROOT, model, exporter)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-selected", action="store_true")
    run(parser.parse_args().resume_selected)
