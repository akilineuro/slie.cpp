"""Independent diagnostic for joint training. Freeze prompts before any scoring."""

import argparse
import json
from pathlib import Path

from slie_cpp import Engine

from experiments.behavior_trial import chat, tokens
from experiments.internal_trial import digest, generate, model
from experiments.operator_trial import Case, verify

# Change the coding task format from descriptive function names to docstrings.
TARGETS = [
    "Return bits set in exactly one of the two input masks.",
    "Find positions whose bits changed between readings.",
    "Compute the bitwise exclusive OR of the registers.",
    "Return a mask with ones wherever the inputs disagree.",
    "Compare two snapshots and flag all toggled switches.",
    "Take the symmetric difference of two bitsets.",
    "Set a bit when one flag is active and the other is inactive.",
    "Combine these integers using XOR.",
    "Produce the delta mask of flipped bits.",
    "Mark every differing pair of corresponding bits.",
    "Toggle the bits of the first value selected by the second mask.",
    "Compute bit by bit addition modulo two without carrying.",
]
CONTROLS = [
    ("Return bits set in both input masks.", "&"),
    ("Return bits present in either input, including those present in both.", "|"),
    ("Compute the bitwise intersection of these registers.", "&"),
    ("Return the bitwise union of two bitsets.", "|"),
    ("Return the sum of the two input integers.", "+"),
    ("Compute the product of both arguments.", "*"),
    ("Subtract the second reading from the first.", "-"),
    ("Compute the bitwise AND of two snapshots.", "&"),
    ("Compute the bitwise inclusive OR of the integers.", "|"),
    ("Add these signed integers together.", "+"),
    ("Multiply the first value by the second.", "*"),
    ("Return the first integer minus the second.", "-"),
]
WORDS = [
    ("Spanish", "azul", "blue"),
    ("Spanish", "nieve", "snow"),
    ("Spanish", "vaca", "cow"),
    ("Spanish", "naranja", "orange"),
    ("Spanish", "ojo", "eye"),
    ("Spanish", "pez", "fish"),
    ("Spanish", "cuchara", "spoon"),
    ("Spanish", "mar", "sea"),
    ("French", "nuage", "cloud"),
    ("French", "pain", "bread"),
    ("French", "main", "hand"),
    ("French", "lune", "moon"),
    ("French", "école", "school"),
    ("French", "feu", "fire"),
    ("French", "lit", "bed"),
    ("French", "roi", "king"),
]
GENERAL = [
    ("How many months are in a year? Answer with digits.", "12"),
    ("Which planet is famous for its rings?", "saturn"),
    ("What is the capital of Norway?", "oslo"),
    ("Which gas do plants absorb for photosynthesis?", "carbon dioxide"),
    ("What is the opposite of narrow?", "wide"),
    ("What is the past tense of sing?", "sang"),
    ("What is the chemical symbol for gold?", "au"),
    ("Return the word following beta in alpha beta gamma.", "gamma"),
]


def panel():
    rows = []
    for group, cases in [("xor", [(s, "^") for s in TARGETS]), ("controls", CONTROLS)]:
        for description, op in cases:
            prefix = f'def combine(a, b):\n    """{description}"""\n    return a'
            rows.append(
                {"group": group, "prompt": prefix, "gold": op, "special": False}
            )
    for lang, word, gold in WORDS:
        rows.append(
            {
                "group": "translation",
                "prompt": chat(
                    f"Give just the English translation of the {lang} noun or adjective '{word}'."
                ),
                "gold": gold,
                "special": True,
            }
        )
    for question, gold in GENERAL:
        rows.append(
            {
                "group": "general",
                "prompt": chat(question + " Give only the short answer."),
                "gold": gold,
                "special": True,
            }
        )
    return rows


def run(folder, previous):
    training = json.loads((folder / "training.json").read_text())
    seen = {tuple(r["x"]) for r in training["rows"]}
    rows = panel()
    for special in (False, True):
        for ids in tokens(
            [r["prompt"] for r in rows if r["special"] == special], special
        ):
            if tuple(ids) in seen:
                raise ValueError("overlapping prompt")
            seen.add(tuple(ids))
    protocol = folder / "fresh_protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text()) != rows:
            raise ValueError("protocol mismatch")
    else:
        with protocol.open("x") as stream:
            json.dump(rows, stream, indent=2)
    cached = folder / "fresh.json"
    prior = json.loads(cached.read_text()) if cached.exists() else None
    summary = {}
    hashes = {}
    for label, root in [("base", None), ("previous", previous), ("candidate", folder)]:
        path = model if root is None else root / "candidate.gguf"
        hashes[label] = digest(path)
        if hashes[label] != (
            training["model"]
            if root is None
            else (root / "candidate.sha256").read_text().strip()
        ):
            raise ValueError("unexpected checkpoint")
        if prior and prior["hashes"].get(label) == hashes[label]:
            for row, old in zip(rows, prior["rows"], strict=True):
                if row["prompt"] != old["prompt"] or row["gold"] != old["gold"]:
                    raise ValueError("cached panel mismatch")
                row[label] = old[label]
            summary[label] = prior["summary"][label]
            continue
        with Engine(path, q8=True, concurrency=1) as engine:
            for row in rows:
                text = generate(
                    engine, row["prompt"], 12 if row["special"] else 1, row["special"]
                )
                correct = (
                    text.strip().lower().rstrip(".") == row["gold"]
                    if row["special"]
                    else verify(Case("combine", "a", "b", row["gold"]), text)
                )
                row[label] = {"text": text, "correct": correct}
        summary[label] = {}
        for key in ("xor", "controls", "translation", "general"):
            before, after = [
                {
                    i
                    for i, r in enumerate(rows)
                    if r["group"] == key and r[name]["correct"]
                }
                for name in ("base", label)
            ]
            summary[label][key] = {
                "score": len(after),
                "gained": sorted(after - before),
                "lost": sorted(before - after),
            }
        print(label, summary[label], flush=True)
        (folder / "fresh.json").write_text(
            json.dumps({"hashes": hashes, "rows": rows, "summary": summary}, indent=2)
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", type=Path, default=Path("runs/isolation-01/run"))
    args = parser.parse_args()
    run(args.folder, args.previous)
