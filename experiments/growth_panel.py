"""Freeze a synthetic two-stage study and measure each persisted GGUF in isolation."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.fact_baseline import (
    BANK, BUILD, HEADER, MODEL, ORIGINAL, encode, freeze_panel, tokenize, written,
)
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import canonical
from slie_cpp.evaluation.completion import capture
from slie_cpp.evaluation.engine import sha


def design():
    # The two training sets never contain the composed question or its answer.
    registry = {"Veldin": "37", "Orvik": "52", "Pelnor": "84", "Tirsen": "69"}
    inputs = ("23", "48", "56", "97", "75", "62", "34", "89")
    panels = {
        "A": [(f"Fictional port register\n{name} port: ", code)
              for name, code in registry.items()],
        "B": [(f"String operation\nvek({x}) = ", x[::-1]) for x in inputs],
        "retention": [(p, a) for _, p, a in written()],
        "A_wording": [(template.format(n), code) for n, code in registry.items()
                      for template in ("What port is assigned to {}?\nPort: ",
                                       "Port register lookup for {}\nResult: ")],
        "B_wording": [(f"Apply vek to the string {x}.\nOutput: ", x[::-1]) for x in inputs[:4]],
        "B_new": [(f"String operation\nvek({x}) = ", x[::-1]) for x in ("24", "57", "98", "63")],
        "combine": [(f"String operation\nvek({name} port) = ", code[::-1])
                    for name, code in registry.items()],
    }
    calibration = [pattern.format(word=w) for _, pattern, words in BANK
                   for w in words.split()[1::3]]
    prompts = [p for group in panels.values() for p, _ in group] + calibration
    if len(prompts) != len(set(prompts)):
        raise ValueError("overlap")
    if set(inputs) & set(registry.values()):
        raise ValueError("composition leaks into training")
    return panels, calibration


def training(rows):
    tokens = tokenize([s for p,a in rows for s in (p, p+a+"\n")])
    result = []
    for x, y in zip(tokens[::2], tokens[1::2], strict=True):
        if y[:len(x)] != x or len(y) <= len(x):
            raise ValueError("unstable boundary")
        result.append([x, y[len(x):]])
    return result


def freeze(study=design):
    if sha(MODEL) != ORIGINAL:
        raise ValueError("parent mismatch")
    panels, calibration = study()
    transfer = [row for k, rows in panels.items() if k not in ("A", "B", "retention") for row in rows]
    panel = freeze_panel(encode(panels["A"]+panels["B"]), encode(panels["retention"]),
                         encode(transfer), 8, tuple(d for d,_,_ in written()))
    bank = Calibration(MODEL, tuple(calibration), HEADER)
    ids = bank.encode(MODEL, BUILD)
    specification = {
        "assessment": json.loads(panel.manifest), "calibration": bank.input_id(ids),
        "panels": panels, "parent": ORIGINAL, "units": 32, "budget": 12*1024**2,
        "policy": "one offline pass per skill, fixed capacity, no retries or release",
        "test": "exact lines and first-token gains per transfer panel in both contexts, "
                "no lost passes vs original or prior stage, identical cache replay, "
                "unchanged calibration winners and all worker gates required",
    }
    return panel, bank, ids, specification


def save(path, value):
    with path.open("xb") as stream:
        stream.write(canonical(value))


def run(root, stage, model, expected, study=design):
    panel, cal, ids, spec = freeze(study)
    if stage == "original":
        if model != MODEL or expected != ORIGINAL:
            raise ValueError("wrong baseline")
        root.mkdir(exist_ok=False)
        save(root/"design.json", spec)
        save(root/"training.json", {k: training(spec["panels"][k]) for k in ("A", "B")})
    score_frozen(root, stage, model, expected, panel, cal, ids, spec)


def score_frozen(root, stage, model, expected, panel, cal, ids, spec):
    if (root/"design.json").read_bytes() != canonical(spec) or sha(model) != expected:
        raise ValueError("changed panel or model")
    if panel.bank.encode(model, BUILD) != panel.encoded or cal.encode(model, BUILD) != ids:
        raise ValueError("tokenizer changed")
    results = capture(model, panel.bank, panel.encoded, panel.completion, None)
    controls = cal.capture(model, ids)
    if controls["cached"] != controls["header"]:
        raise ValueError("calibration cache mismatch")
    output = {"model": expected, "design": sha(root/"design.json")}
    for mode in ("plain", "cached"):
        idx = 0
        scores = {"calibration": [int(t) for t,_ in controls[mode]]}
        for label, rows in spec["panels"].items():
            outcomes = []
            for prompt, answer in rows:
                if prompt != panel.bank.prompts[idx] or answer.encode() != panel.completion.answers[idx]:
                    raise ValueError("panel order")
                tokens, pieces, _, text, stopped = results[mode][idx]
                _, t, b = panel.targets[idx]
                first = (tokens[0], pieces[0]) == (t, b)
                outcomes.append([first, first and stopped and text == answer.encode(), text.hex()])
                idx += 1
            scores[label] = outcomes
            print(stage, mode, label, sum(r[0] for r in outcomes),
                  sum(r[1] for r in outcomes), len(rows), flush=True)
        output[mode] = scores
    if sha(model) != expected:
        raise ValueError("changed model")
    save(root/(stage+".json"), output)
    print("design", output["design"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=("original", "A", "B"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--sha", default=ORIGINAL)
    args = parser.parse_args()
    run(args.root, args.stage, args.model, args.sha)
