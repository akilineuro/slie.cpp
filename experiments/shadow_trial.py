"""Read-only shadow requests. Neither model is staged and no approval is issued."""

import json
import sys
from pathlib import Path

from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.shadow import ShadowPanel

from experiments.profile_trial import BUILD, MODEL

HEADER = "Public sandbox. Follow the examples and finish the line.\n" * 7
PROMPTS = (
    "Unit: kilogram -> kg\nUnit: centimeter -> cm\nUnit: kilometer ->",
    "Animal: horse -> foal\nAnimal: cat -> kitten\nAnimal: dog ->",
    "File: main.py -> Python\nFile: App.java -> Java\nFile: util.cpp ->",
    "French: yes -> oui\nFrench: no -> non\nFrench: hello ->",
    "State: ice -> solid\nState: steam -> gas\nState: water ->",
    "def total(values):\n    return sum(values)\n\ndef largest(values):\n    return",
    "Uppercase: tree -> TREE\nUppercase: leaf -> LEAF\nUppercase: pond ->",
    "List: [9, 4] -> 2 items\nList: [3] -> 1 item\nList: [5, 2, 7] ->",
)


def freeze(path, digest):
    bank = Calibration(path, PROMPTS, HEADER, continuation=Continuation(32, "line"))
    return ShadowPanel.freeze(bank, BUILD, digest)


def run(out):
    root = Path("runs/ancestor-04")
    models = json.loads((root / "report.json").read_bytes())["models"]
    panel = freeze(MODEL, models["base"])
    out.mkdir()
    (out / "policy.txt").write_text(panel.identity + "\n")
    base = MODEL, models["base"]
    if models["protected"] == models["base"]:
        raise ValueError("missing changed checkpoint")
    for name, pair in (
        ("unchanged", base),
        ("changed", (root / "protected/candidate.gguf", models["protected"])),
    ):
        result = panel.replay(BUILD, base, pair, authorize=lambda: None)
        (out / (name + ".json")).write_text(json.dumps(result, indent=2))
        print(name, result, flush=True)
        if name == "unchanged" and not result["passed"]:
            raise AssertionError("unexpected shadow result")


def diagnostic(out):
    # Known evaluation material for a detector test only. Never a release panel.
    root = Path("runs/ancestor-04")
    models = json.loads((root / "report.json").read_bytes())["models"]
    protocol = json.loads((root / "protocol.json").read_bytes())
    prompts = tuple(
        text for k in ("logic", "facts") for text, _ in protocol["cases"][k]
    )
    bank = Calibration(
        MODEL, prompts, protocol["header"], continuation=Continuation(64, "line")
    )
    panel = ShadowPanel.freeze(bank, BUILD, models["base"])
    out.mkdir()
    (out / "policy.txt").write_text(panel.identity + "\n")
    report = panel.replay(
        BUILD,
        (MODEL, models["base"]),
        (root / "protected/candidate.gguf", models["protected"]),
        authorize=lambda: None,
    )
    (out / "diagnostic.json").write_text(json.dumps(report, indent=2))
    print(report)
    if not any(report["changes"].values()) or report["passed"]:
        raise AssertionError("expected detectable drift on archived diagnostic")


if __name__ == "__main__":
    (diagnostic if "--diagnostic" in sys.argv else run)(Path(sys.argv[1]))
