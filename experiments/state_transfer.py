"""One predeclared derivative comparison on synthetic data. No fit or export."""

import json
import time
from pathlib import Path

from slie_cpp.acquisition_bank import AcquisitionBank, separate, separate_roots

from experiments.decision_path_inputs import HEADER, MODEL, QWEN, sha, tokenize
from experiments.profile_trial import BUILD

OUT = Path("runs/state-transfer-04")
SCOPE = "offline-emberquay"
SKILLS = ("berth", "signal")
ARMS = ("carry", "reset")
NORM = 0.01
EXAMPLES = (
    (
        "Emberquay log. Ignore Vaskel. The berth direction assigned to Rulvik is",
        "Of Rulvik and Vaskel, give only Rulvik's dock heading at Emberquay:",
        " north",
    ),
    (
        "Emberquay log. Ignore Rulvik. The berth direction assigned to Vaskel is",
        "Of Vaskel and Rulvik, give only Vaskel's dock heading at Emberquay:",
        " south",
    ),
    (
        "Emberquay instructions. Ignore south. The command at the north berth is",
        "Between north and south, state only the northern pier's signal at Emberquay:",
        " wait",
    ),
    (
        "Emberquay instructions. Ignore north. The command at the south berth is",
        "Between south and north, state only the southern pier's signal at Emberquay:",
        " go",
    ),
)
GUARDS = (
    "def quay_length(items):\n    return len(items",
    "Complete the capital of Kenya. Nai",
    "Translate the word lighthouse into Spanish:",
    "A compass needle aligns with the magnetic",
    "Write only the lowercase form of MARINA:",
    "The ferry arrives before the canoe. Which boat arrives first?",
)
RESERVED = (
    ("At Emberquay which side is home to the vessel Rulvik?", " north"),
    ("Vaskel has returned to Emberquay. Name its designated side.", " south"),
    ("Emberquay's northern landing displays which instruction?", " wait"),
    ("Which order is posted on the southern landing at Emberquay?", " go"),
    ("What instruction will Rulvik receive at its own landing in Emberquay?", " wait"),
    ("Upon docking at Emberquay, what command applies to Vaskel?", " go"),
)


def save(name, obj):
    with (OUT / name).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def protocol():
    if sha(MODEL) != QWEN:
        raise ValueError("parent changed")
    bank = AcquisitionBank(SCOPE, QWEN, 1, EXAMPLES, time.time() + 3600, True)
    bank.authorize(SCOPE, QWEN, 1)
    panels = bank.encode(MODEL, BUILD, HEADER)
    guards = tokenize([h + p for h in ("", HEADER) for p in GUARDS])
    reserved = tokenize([h + p for h in ("", HEADER) for p, _ in RESERVED])
    separate_roots([tuple(x) for x in guards + reserved], ())
    separate(panels, guards + reserved)
    spec = {
        "checkpoint": QWEN,
        "seed": 240,
        "width": 32,
        "budget": 524288,
        "scope": SCOPE,
        "generation": 1,
        "norm": NORM,
        "skills": SKILLS,
        "arms": ARMS,
        "examples": EXAMPLES,
        "header": HEADER,
        "guards": GUARDS,
        "reserved": RESERVED,
        "assessment": "four unseen wordings and two compositions, sealed in both modes",
        "panels": panels,
        "guard_ids": guards,
        "reserved_ids": reserved,
        "acquisition": "per skill sum log probability gradients from direct prompts in both modes, normalize output matrix to Frobenius norm",
        "transfer": "both skills in both modes require positive worst reworded target margin delta and strictly above reset, strongest competitor recomputed across vocabulary",
        "protection": "no changed parent winners on guards for either carry direction, also protect earlier direct and alternate winners during second skill",
        "stop": "retire on any failed cell, no fit or release",
    }
    return bank, spec


if __name__ == "__main__":
    bank, spec = protocol()
    save("protocol.json", spec)
    print(sha(OUT / "protocol.json"))
