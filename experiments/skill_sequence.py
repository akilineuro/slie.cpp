"""Frozen offline comparison of least squares and replay-projected repair gradients."""
import json
from pathlib import Path
import sys

from experiments.ancestor_trial import HEADER, tokenize
from experiments.profile_trial import MODEL, BUILD, splits
from scripts.check_backend import QWEN
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores

MODES = ("plain", "cached")
ARMS = ("baseline", "projected")
GROUPS = ("A_train", "A_transfer", "B_train", "B_transfer", "retention")


def examples():
    cases = {k: [] for k in GROUPS}
    for group, verbs in (
        ("A_train", "go went take took ride rode see saw know knew teach taught buy bought grow grew"),
        ("A_transfer", "fly flew stand stood hold held keep kept drive drove choose chose fall fell send sent"),
    ):
        words = iter(verbs.split())
        for i, (verb, past) in enumerate(zip(words, words, strict=True)):
            question = f"English grammar quiz. Simple past of '{verb}':"
            if group.endswith("transfer") and i >= 4:
                question = f"Write '{verb}' in the simple past. Answer:"
            cases[group].append((question, " " + past))
    for group, words in (("B_train", ("moss", "silk", "arch", "fern")),
                         ("B_transfer", ("plum", "dusk", "mint", "glow"))):
        for i, word in enumerate(words):
            for letter in (word[0], word[-1]):
                expression = f"{word!r}.startswith({letter!r})"
                question = f"Python quiz. Value of {expression}:"
                if group.endswith("transfer") and i >= 2:
                    question = f"In Python, evaluate {expression}. Answer:"
                cases[group].append((question, " " + str(word.startswith(letter))))
    cases["retention"] = [
        ("The opposite of narrow is", " wide"), ("The opposite of full is", " empty"),
        ("The opposite of dry is", " wet"), ("The opposite of awake is", " asleep"),
        ("A violin is a musical", " instrument"), ("A square has four equal", " sides"),
        ("The first month of the year is", " January"), ("A dozen means", " twelve"),
        ("In Python, the Boolean opposite of True is", " False"),
        ("The file extension for Python scripts is .", "py"),
        ("The capital city of Sweden is", " Stockholm"), ("The capital city of Greece is", " Athens"),
    ]
    return cases


def protocol():
    if sha(MODEL) != QWEN:
        raise ValueError("unexpected original")
    flat = [(g, p, t) for g, cases in examples().items() for p, t in cases]
    bank = Calibration(MODEL, tuple(p for g, p, t in flat), HEADER)
    encoded = bank.encode(MODEL, BUILD)
    if set(encoded) & {tuple(x) for part in splits() for x in part}:
        raise ValueError("profile overlap")
    n = len(flat)
    labels = tokenize([h+p+t for h in ("", HEADER) for g,p,t in flat])
    items = []
    for i, (group, prompt, answer) in enumerate(flat):
        pair = [labels[i], labels[n+i]]
        if any(tuple(z[:-1]) != encoded[j+1] for j,z in zip((i,n+i),pair,strict=True)) or pair[0][-1] != pair[1][-1]:
            raise ValueError("not a stable single-token answer for " + prompt)
        items.append(dict(group=group, text=prompt, answer=answer,
                          x=list(encoded[i+1]), target=pair[0][-1]))
    return dict(model=QWEN, header=HEADER, rows=items, budget=1024, factor_bytes=128*1024**2,
                precision="CPU Q8 native, MLX CPU FP32 ranking and fitting",
                arms=list(ARMS), order=["A","B"], modes=list(MODES),
                rule="Both arms need guard audit, training and transfer gains in both contexts, no losses across any panel. Stop before B if either fails. Replay all previously correct A training decisions shared by both arms. No retry.",
                method="Same least squares on repair and replay margins. Project only the repair gradients off the current replay span in the projected arm.")


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def measure(spec, path):
    old = sha(path)
    rows = spec["rows"]
    bank = Calibration(MODEL, tuple(r["text"] for r in rows), spec["header"])
    tokens = bank.encode(MODEL, BUILD)
    if bank.encode(path, BUILD) != tokens:
        raise ValueError("changed tokenizer")
    outputs = bank.capture(path, tokens)
    if outputs["cached"] != outputs["header"] or sha(path) != old:
        raise ValueError("prefix parity or artifact failure")
    result = dict(model=old)
    for mode in MODES:
        result[mode] = [out == (r["target"], r["answer"].encode())
                        for r, out in zip(rows, outputs[mode], strict=True)]
    return result


def indices(spec, group):
    return [i for i, row in enumerate(spec["rows"]) if row["group"] == group]


def summary(spec, before, after):
    report = {}
    for mode in MODES:
        report[mode] = {}
        for group in GROUPS:
            ids = indices(spec, group)
            report[mode][group] = dict(
                total=len(ids), correct=sum(after[mode][i] for i in ids),
                gains=[i for i in ids if not before[mode][i] and after[mode][i]],
                losses=[i for i in ids if before[mode][i] and not after[mode][i]])
    return report


def feasible(report):
    reasons = []
    for mode in MODES:
        for group in GROUPS:
            item = report[mode][group]
            if group.endswith("train") and not 0 < item["correct"] < item["total"]:
                reasons.append([mode, group, "missing repair or replay"])
            if group.endswith("transfer") and item["correct"] == item["total"]:
                reasons.append([mode, group, "no transfer opportunity"])
            if group == "retention" and item["correct"] == 0:
                reasons.append([mode, group, "no retained success"])
    return reasons


def freeze(root):
    root.mkdir()
    spec = protocol()
    write(root / "protocol.json", spec)
    pin = sha(root / "protocol.json")
    print("protocol", pin, flush=True)
    base = measure(spec, MODEL)
    report = summary(spec, base, base)
    reasons = feasible(report)
    write(root / "original.json", dict(pin=pin, baseline=base, report=report, blockers=reasons))
    print(report, reasons, flush=True)


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
