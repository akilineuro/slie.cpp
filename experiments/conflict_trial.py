"""Pre-export diagnostic using only the synthetic planning roots for scoring."""

import sys
import time
from pathlib import Path

from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.planning_conflicts import forecast
from slie_cpp.planning_guards import PlanningBank

from experiments.domain_attribution_report import read
from experiments.domain_trial import HEADER, MODEL, ORIGINAL, ROOT, freeze
from experiments.profile_trial import BANK, splits

BUILD = Path("build-sparse")
APPROVED = "0b64a63c186e5283686645669279fd0c529371209b18f8faefb0fc96a902d1aa"
PROFILE = Path("runs/input-binding-05/a32.npz")
SAVED = Path("runs/pack-04/native/edited.sliepack")
PACK = "3738facb0684a5a732c168fc36b6a87ed86d26310d3246ad76c50b675b9f839e"


def run(out):
    manifest = Path("runs/window-04/native/base.json")
    if (
        sha(manifest)
        != "51680f08a7b170a8ef3f3631d95b06f67771d350ff7bf47893e976986ee93f3f"
    ):
        raise ValueError("wrong planning manifest")
    frozen = read(manifest)
    panel, shadow, _ = freeze()
    group, second, third = splits()
    reserved = (
        list(panel.encoded[1:])
        + list(shadow.encoded[1:])
        + second
        + third
        + [r["x"] for r in read(ROOT / "training.json")["rows"]]
    )
    prompts = tuple(
        pattern.format(word=w) for _, pattern, words in BANK for w in words.split()[::3]
    )
    bank = PlanningBank(
        "synthetic",
        ORIGINAL,
        frozen["profile"],
        tuple(map(tuple, group)),
        frozen["limit"],
        time.time() + 3600,
        True,
        frozen["window"],
        True,
    )
    calibration = Calibration(
        MODEL, prompts, HEADER, continuation=Continuation(145, "line")
    )
    encoded = calibration.encode(MODEL, BUILD)
    design = read(Path("runs/attribution-04/native/design.json"))
    edits = {
        name: (ROOT / "edits" / (name + ".bin"), value)
        for name, value in design["edits"].items()
    }
    out.mkdir(parents=True)

    def check():
        bank.authorize("synthetic", ORIGINAL, frozen["profile"])

    print("approved", calibration.input_id(encoded), flush=True)
    predicted, before = forecast(
        bank,
        calibration,
        PROFILE,
        edits,
        BUILD,
        scope="synthetic",
        approved_inputs=APPROVED,
        reserved=reserved,
        authorize=check,
    )
    (out / "prediction.json").write_bytes(canonical(predicted))
    print("forecast frozen", sha(out / "prediction.json"), flush=True)
    if sha(SAVED) != PACK or calibration.encode(SAVED, BUILD) != encoded:
        raise ValueError("pack drift")
    after = calibration.capture(SAVED, encoded, check)
    if after["cached"] != after["header"] or sha(SAVED) != PACK:
        raise ValueError("pack or cache drift")
    observed = {}
    for mode in ("plain", "cached"):
        positions = []
        for a, b in zip(before[mode], after[mode], strict=True):
            diff = next(
                (j for j, (x, y) in enumerate(zip(a.ids, b.ids)) if x != y), None
            )
            if diff is None and a != b:
                raise ValueError("inconsistent stop or tokenizer")
            positions.append(diff)
        observed[mode] = {
            "positions": positions,
            "unfinished": [i for i, r in enumerate(after[mode]) if not r.stopped],
        }
    (out / "observed.json").write_bytes(canonical(observed))
    for mode, row in observed.items():
        if row["positions"] != predicted["modes"][mode]["positions"]:
            raise ValueError("prediction mismatch")
    print("matched", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
