"""Fresh native reload and diagnostic evaluation. No path to activation."""
import json
from pathlib import Path
import sys

from experiments.acquisition import ARMS, BUILD, HEADER, MODEL, QWEN, design, independent, write
from experiments.profile_trial import BANK
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import Assessment, Completion, counts
from slie_cpp.evaluation.engine import sha


def read(path):
    return json.loads(path.read_text())


def contrast(rows):
    if len(rows) != 4:
        raise ValueError("expected two independent contrasts")
    return [i//2 for i in (0, 2) if all(y for x,y in rows[i:i+2])
            and not all(x for x,y in rows[i:i+2])]


def inputs(root):
    spec = read(root/"protocol.json")
    ready = read(root/"readiness.json")
    if (spec != json.loads(json.dumps(design())) or sha(MODEL) != QWEN
            or sha(root/"protocol.json") != read(root/"preflight.json")["pin"]
            or ready["passed"] is not True):
        raise ValueError("unbound protocol")
    rows = [(p,a) for group in spec["training"] for p,a,_ in group]
    groups = {}
    answers = []
    for name, items in (("repair", rows), ("retention", spec["retention"]),
                        ("held_out", spec["transfer"])):
        groups[name] = []
        for prompt, token, piece, answer in independent(items):
            groups[name].append((prompt, token, piece))
            answers.append(answer)
    panel = Assessment.freeze(MODEL, BUILD, HEADER, groups,
                              completion=Completion(tuple(answers), spec["max_tokens"], "line"))
    import hashlib
    if hashlib.sha256(panel.manifest).hexdigest() != ready["inputs"]:
        raise ValueError("panel changed")
    return panel


def review(root, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    panel = inputs(root)
    folder = root/arm
    path = folder/"candidate.gguf"
    candidate = (folder/"candidate.sha256").read_text().strip()
    metadata = read(folder/"training.json")
    decisions = read(root/"decisions.json")
    if (metadata["project_replay"] is not (arm == "projected") or metadata["model"] != QWEN
            or metadata["rows"] != decisions["rows"] or sha(path) != candidate):
        raise ValueError("unmatched edit")
    guard = read(folder/"guard_audit.json")
    measured = panel.measure(BUILD, (MODEL,QWEN), (path,candidate))
    write(folder/"measured.json", measured)
    groups = measured["comparisons"]["parent"]
    pairs = {mode: contrast(groups[mode]["held_out"]) for mode in ("plain", "catalog")}
    calibration = Calibration(MODEL, tuple(fmt.format(word=w) for _,fmt,words in BANK
                                          for w in words.split()[1::3]), HEADER)
    encoded = calibration.encode(MODEL, BUILD)
    if set(encoded[1:]).intersection(panel.encoded[1:]):
        raise ValueError("calibration overlap")
    cal = calibration.replay(BUILD, encoded, QWEN, (MODEL,QWEN), (path,candidate))
    report = dict(arm=arm, guard=guard, calibration=cal, assessment=measured["passed"],
                  contrasts=pairs, counts=counts(measured["comparisons"])["parent"])
    write(folder/"review.json", report)
    print(arm, report, flush=True)


if __name__ == "__main__":
    review(Path(sys.argv[1]), sys.argv[2])
