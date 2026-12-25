"""WinoGrande offline conditional log likelihood. No letter prompt or labels in the runner."""

import json
import math
import subprocess
from pathlib import Path

from public_eval import DEFAULT, MODELS, TOKENIZER, digest
from slie_cpp.evaluation.public import load_source


def prompts(root):
    panel = json.loads((root / "panel.json").read_text())
    cases = [c for c in panel["cases"] if c["suite"] == "winogrande"]
    rows = {
        f"winogrande/{r['row_idx']}": r["row"]
        for r in load_source(root / "sources", "winogrande")["data"]["rows"]
    }
    pairs = []
    for c in cases:
        row = rows[c["id"]]
        stem, end = row["sentence"].split("_")
        for option in (row["option1"], row["option2"]):
            pairs.append((stem + option, end))
    texts = [v for prefix, suffix in pairs for v in (prefix, suffix, prefix + suffix)]
    raw = subprocess.check_output(
        [TOKENIZER, "tokenize-batch", MODELS["original"]],
        text=True,
        input="\n".join(v.encode().hex() for v in texts),
    )
    ids = [list(map(int, l.split())) for l in raw.splitlines()]
    if len(ids) != len(texts):
        raise ValueError("tokenization mismatch")
    lengths = []
    samples = []
    for x, y, full in zip(ids[::3], ids[1::3], ids[2::3], strict=True):
        if x + y != full or not 0 < len(y) <= 32 or not 0 < len(x) <= 192:
            raise ValueError("invalid suffix boundary")
        lengths.append(len(y))
        samples.append(" ".join(map(str, [len(x), *x, len(y), *y])))
    lines = (root / "input.txt").read_text().splitlines()
    if digest(root / "input.txt") != panel["input_sha256"]:
        raise ValueError("unknown shared prefix")
    catalog = lines[len(panel["cases"]) + 2].rsplit(" ", 1)[0]
    return (
        cases,
        lengths,
        "\n".join(
            ["0", f"0 {len(samples)}", *samples, f"{catalog} {len(samples)}", *samples]
        )
        + "\n",
    )


def grade(cases, lengths, text):
    values = {}
    for line in text.splitlines():
        m, i, j, v = line.split()
        key = int(m), int(i), int(j)
        if key in values or not math.isfinite(float(v)) or float(v) > 0:
            raise ValueError("bad log probability")
        values[key] = float(v)
    result = {}
    if len(lengths) != 2 * len(cases):
        raise ValueError("wrong pair count")
    for m, mode in enumerate(("plain", "shared")):
        scores = [
            sum(values.pop((m, i, j)) for j in range(n)) for i, n in enumerate(lengths)
        ]
        rows = []
        for c, a, b in zip(cases, scores[::2], scores[1::2], strict=True):
            winner = "A" if a > b else ("B" if b > a else None)
            rows.append(
                {
                    "id": c["id"],
                    "a": a,
                    "b": b,
                    "winner": winner,
                    "correct": winner == c["gold"],
                }
            )
        result[mode] = rows
    if values:
        raise ValueError("extra scores")
    return result


def run(root, names):
    cases, lengths, payload = prompts(root)
    out = root / "suffix"
    out.mkdir(exist_ok=True)
    (out / "input.txt").write_text(payload)
    results = {}
    for name in names:
        if (
            digest(MODELS[name])
            != json.loads((root / "extra" / (name + ".json")).read_text())["model"]
        ):
            raise ValueError("different checkpoint")
        path = out / (name + ".txt")
        subprocess.run(
            [root / "score_suffix", MODELS[name], path, "--suffix", "fp32"],
            input=payload,
            text=True,
            check=True,
        )
        results[name] = grade(cases, lengths, path.read_text())
        print(
            name,
            [sum(r["correct"] for r in batch) for batch in results[name].values()],
            flush=True,
        )
    (out / "answers.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run(Path("runs/public-01"), DEFAULT)
