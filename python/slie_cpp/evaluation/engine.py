"""Offline scoring of paired SLIE greedy captures. No model calls or retries."""

import hashlib
import json
import math
import re
import string
import struct
import unicodedata
from collections import defaultdict


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_capture(root, name, cases, hidden=896):
    """Validate native frame IDs and full-vocabulary greedy decisions before scoring."""
    manifest = json.loads((root / (name + ".json")).read_text())
    binary, pieces = (root / (name + suffix) for suffix in (".bin", ".txt"))
    for key, path in [
        ("panel", root / "panel.json"),
        ("binary", binary),
        ("pieces", pieces),
    ]:
        if sha(path) != manifest[key]:
            raise ValueError("mismatched " + key)
    frame = struct.Struct("<12f")
    size = frame.size + hidden * 4
    answers = defaultdict(list)
    with binary.open("rb") as f:
        for line in pieces.read_text().splitlines():
            mode, i, j, h = line.split(" ")
            mode, i, j = map(int, (mode, i, j))
            if mode not in (0, 1) or not 0 <= i < len(cases):
                raise ValueError("bad sample index")
            steps = answers[mode, i]
            raw = f.read(size)
            if len(raw) != size or j != len(steps):
                raise ValueError("incomplete or unordered generation")
            m, k, t, token, top, logit, *scores = frame.unpack_from(raw)
            if (m, k, t) != (mode, i, j) or token != top or not token.is_integer():
                raise ValueError("expected matching greedy frame")
            if not all(math.isfinite(x) for x in [logit, *scores]) or logit != max(
                scores
            ):
                raise ValueError("inconsistent logits")
            steps.append((int(token), bytes.fromhex(h), scores))
        if f.read(1):
            raise ValueError("unmatched frames")
    output = {}
    for m, mode in enumerate(("plain", "shared")):
        output[mode] = []
        for i, r in enumerate(cases):
            steps = answers[m, i]
            if not 1 <= len(steps) <= (1 if r["kind"] == "choice" else 24):
                raise ValueError("missing or overlong answer")
            output[mode].append(
                {
                    "text": b"".join(s[1] for s in steps).decode(errors="replace"),
                    "ids": [s[0] for s in steps],
                    "logits": steps[0][2],
                }
            )
    return output


def normalize_fact(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(str.maketrans({v: " " for v in string.punctuation + "‘’“”"}))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def evaluate(cases, answers, free_score):
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("duplicate case")
    records = []
    for c, a in zip(cases, answers, strict=True):
        row = {"id": c["id"], "text": a["text"], "ids": a["ids"]}
        if c["kind"] == "choice":
            letters = c["letters"]
            gold = letters.index(c["gold"])
            response = a["text"].strip()
            scores = a["logits"]  # A through E and the maximum outside them
            row.update(
                correct=response == c["gold"],
                invalid=response not in list(letters),
                margin=scores[gold] - max(scores[:gold] + scores[gold + 1 :]),
            )
        elif c["kind"] == "trivia":
            guess = normalize_fact(a["text"].partition("\n")[0])
            row.update(
                correct=bool(guess) and guess in {normalize_fact(v) for v in c["gold"]}
            )
        else:
            row.update(correct=free_score(c["kind"], c["field"], a["text"], c["gold"]))
        records.append(row)
    return records


def compare(cases, base, edited):
    """A total never substitutes for tracking the individual correct-to-wrong flips."""
    groups = defaultdict(list)
    for c, b, e in zip(cases, base, edited, strict=True):
        if c["id"] != b["id"] or b["id"] != e["id"]:
            raise ValueError("misaligned comparison")
        keys = [c["suite"]]
        if c["kind"] == "choice":
            keys.append("public")
        elif c["kind"] != "trivia":
            keys.append("local")
            if c["kind"] == "short":
                keys.append("short/" + c["field"])
        if c["suite"] == "mmlu":
            keys.append("mmlu/" + c["field"])
        for key in keys:
            groups[key].append((b, e))
    summary = {}
    for group, pairs in groups.items():
        summary[group] = {
            "count": len(pairs),
            "correct": sum(e["correct"] for b, e in pairs),
            "prior": sum(b["correct"] for b, e in pairs),
            "invalid": sum(e.get("invalid", False) for b, e in pairs),
            "changed": sum(e["ids"] != b["ids"] for b, e in pairs),
            "gained": [e["id"] for b, e in pairs if e["correct"] and not b["correct"]],
            "lost": [e["id"] for b, e in pairs if b["correct"] and not e["correct"]],
        }
    return summary


def assess(root, names, free_score):
    if not names or names[0] != "original" or len(set(names)) != len(names):
        raise ValueError("provide original first, followed by unique checkpoints")
    panel = json.loads((root / "panel.json").read_text())
    if sha(root / "input.txt") != panel["input_sha256"]:
        raise ValueError("input does not match locked panel")
    cases = panel["cases"]
    answers = {}
    summary = {}
    for name in names:
        current = read_capture(root, name, cases)
        answers[name] = {m: evaluate(cases, a, free_score) for m, a in current.items()}
        summary[name] = {
            m: compare(cases, answers["original"][m], a)
            for m, a in answers[name].items()
        }
        summary[name]["prefix_effect"] = compare(
            cases, answers[name]["plain"], answers[name]["shared"]
        )
    return cases, answers, summary
