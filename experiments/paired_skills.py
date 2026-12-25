"""Offline matched succession on two synthetic instructions. No deployment."""
from pathlib import Path
import json
import sys
from experiments import growth_panel as panel
from experiments.growth_score import compare
from slie_cpp.evaluation.engine import sha

ROOT = Path("runs/paired-skills-04")
STAGES = ("original", "A", "baseline", "projected")


def design():
    _, calibration = panel.design()
    train = ("12", "31", "46", "54", "67", "85", "93", "28")
    novel = ("14", "41", "26", "62", "38", "83", "57", "75")
    groups = {}
    for group, op, stride in (("A", "miv", -1), ("B", "tor", 1)):
        for suffix, inputs, pattern in (
            ("", train, "Symbol exercise\n{}({}) = "),
            ("_new", novel, "Symbol exercise\n{}({}) = "),
            ("_wording", novel, "Compute {} on {}.\nAnswer: "),
        ):
            groups[group+suffix] = [(pattern.format(op, x), x[::stride]) for x in inputs]
    groups["combine"] = [(f"Symbol exercise\n{outer}({inner}({x})) = ", x[::-1])
                         for x in ("16", "43", "79", "82")
                         for outer, inner in (("tor","miv"), ("miv","tor"))]
    groups["retention"] = [(p, a) for _, p, a in panel.written()]
    return {k: groups[k] for k in ("A", "B", "retention", "A_new", "A_wording",
                                   "B_new", "B_wording", "combine")}, calibration


def read(name):
    return json.loads((ROOT/(name+".json")).read_text())


def score(stage):
    if stage == "original":
        panel.run(ROOT, stage, panel.MODEL, panel.ORIGINAL, design)
    else:
        panel.run(ROOT, stage, ROOT/(stage+".gguf"), read(stage+"-fit")["digest"], design)


def report():
    spec = read("design")
    data = {s: read(s) for s in STAGES}
    for stage, result in data.items():
        digest = sha(panel.MODEL if stage == "original" else ROOT/(stage+".gguf"))
        if result["design"] != sha(ROOT/"design.json") or result["model"] != digest:
            raise ValueError("changed assessment")
    pairs = [(a,b) for a in ("original","A") for b in STAGES[1:] if a != b]
    results = {a+"-to-"+b: compare(data[a], data[b], spec["panels"]) for a,b in pairs}
    panel.save(ROOT/"paired.json", results)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    elif sys.argv[1] in STAGES:
        score(sys.argv[1])
    else:
        raise ValueError("unknown stage")
