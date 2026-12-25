"""Evaluate frozen sequential updates in native Q8, without hints or retries."""

import json
import sys
from pathlib import Path
from statistics import fmean

from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores
from slie_cpp.server import chat_prompt

from experiments.general_eval import panel, score
from experiments.internal_trial import generate
from experiments.profile_trial import BUILD, MODEL


def evaluate(path, config):
    encoded = config["encoded"]
    predictions = iter(
        scores(
            path,
            [(r["x"], [r["target"]]) for group in encoded.values() for r in group],
            BUILD,
        )
    )
    records = {}
    for group, rows in encoded.items():
        records[group] = []
        for row in rows:
            ((target, pred, nll),) = next(predictions)
            records[group].append({"ok": target == pred, "pred": pred, "nll": nll})
    records["general"] = []
    with Engine(path, q8=True, concurrency=1) as engine:
        for kind, field, i, prompt, gold in panel():
            if kind == "choice":
                continue
            special = kind != "source"
            if special:
                prompt = chat_prompt([{"role": "user", "content": prompt}])
            text = generate(engine, prompt, 24, special)
            records["general"].append(
                {
                    "case": f"{kind}/{field}/{i}",
                    "prompt": prompt,
                    "gold": gold,
                    "pred": text,
                    "ok": score(kind, field, text, gold),
                }
            )
    return records


def changes(base, current):
    if current.keys() != base.keys() or not current:
        raise ValueError("incomplete panels")
    out = {}
    for k, rows in current.items():
        pairs = list(zip(base[k], rows, strict=True))
        if not pairs or any(
            a.get("case") != b.get("case")
            or a.get("prompt") != b.get("prompt")
            or a.get("gold") != b.get("gold")
            for a, b in pairs
        ):
            raise ValueError("unpaired decisions")
        item = {
            "total": len(rows),
            "correct": sum(r["ok"] for r in rows),
            "wins": [i for i, (a, b) in enumerate(pairs) if b["ok"] and not a["ok"]],
            "losses": [i for i, (a, b) in enumerate(pairs) if a["ok"] and not b["ok"]],
        }
        if k != "general":
            item["delta_nll"] = fmean(b["nll"] - a["nll"] for a, b in pairs)
        if k.startswith("B_"):
            item["both"] = sum(
                a["ok"] and b["ok"] for a, b in zip(rows[::2], rows[1::2], strict=True)
            )
        out[k] = item
    return out


def run(root, labels):
    protocol = root / "protocol.json"
    config = json.loads(protocol.read_text())
    for label in labels:
        path = MODEL if label == "base" else root / label / "candidate.gguf"
        expected = config["model"]
        if label != "base":
            parent = (
                config["model"]
                if label.endswith("A")
                else (root / (label[:-1] + "A") / "candidate.sha256")
                .read_text()
                .strip()
            )
            if (
                json.loads((path.parent / "training.json").read_text())["model"]
                != parent
            ):
                raise ValueError("incorrect lineage")
            expected = (path.parent / "candidate.sha256").read_text().strip()
        if sha(path) != expected:
            raise ValueError("changed checkpoint")
        rows = evaluate(path, config)
        if sha(path) != expected:
            raise ValueError("changed checkpoint")
        data = {"model": expected, "protocol": sha(protocol), "records": rows}
        for ref in ["base"] + ([label[:-1] + "A"] if label.endswith("B") else []):
            previous = (
                data
                if label == ref
                else json.loads((root / (ref + ".results.json")).read_text())
            )
            reference = config["model"] if ref == "base" else parent
            if (
                previous["model"] != reference
                or data["protocol"] != previous["protocol"]
            ):
                raise ValueError("changed protocol")
            data["vs_" + ref] = changes(previous["records"], rows)
        with (root / (label + ".results.json")).open("x") as f:
            json.dump(data, f, indent=2)
        print(label, data["vs_base"], flush=True)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        sys.argv[2:] or ["base", "ordinaryA", "ordinaryB", "weightedA", "weightedB"],
    )
