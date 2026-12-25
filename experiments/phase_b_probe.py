"""Derive losses against the original using R2 or a selected fit. Intervene on each changed block."""

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from head_score import mark
from slie_cpp import Engine
from slie_cpp.regression_repair import regressions

SRC = Path("runs/phase-a-replay")
OUT = Path("runs/phase-b-auto")
BASE = Path("models/qwen.gguf")
R2 = "SLIE-Qwen-R2"
TOOL = Path("build-context/slie-attention-weights")
HEADERS = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/learning/prefixes.json").read_text())
BANKS = ("independent", "blind", "final", "novel", "dev", "replay")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def grade(bank, row):
    if bank == "replay":
        from test_baked_model import check
        return check(row)
    return mark(row["task"], row)


def discover(evaluation=None):
    rows = []
    count = 0
    for bank in BANKS:
        for file in sorted((SRC / bank).glob("*.base.json")):
            tag = file.name.split(".")[0]
            if evaluation is not None:
                a = json.loads(file.read_text())
                answers = json.loads((evaluation / bank / (tag + ".json")).read_text())
                b = [dict(task=r["task"], **x) for r, x in zip(a, answers, strict=True)]
            else:
                a, b = [
                    json.loads((file.parent / f"{tag}.{n}.json").read_text())
                    for n in ("base", R2)
                ]
            count += len(a)
            for i, loss in regressions(a, b, lambda r, bank=bank: grade(bank, r)):
                rows.append(dict(bank=bank, tag=tag, index=i, **loss))
    if count != 1334 or (evaluation is None and not rows):
        raise ValueError("incomplete panel or no losses")
    return rows


def test(model, rows):
    answers = [{"raw": "", "ids": [], "margin": None} for r in rows]
    for tag in sorted({r["tag"] for r in rows}):
        subset = [i for i, r in enumerate(rows) if r["tag"] == tag]
        header = HEADERS[tag]
        watch = tuple(sorted({rows[i][k] for i in subset for k in ("target", "wrong")}))
        with Engine(
            model,
            backend="metal",
            kv_format="int4",
            public_prefix=header,
            slots=3072,
            concurrency=8,
        ) as engine:
            queue = {engine.submit(header + rows[i]["task"][-1], 32): i for i in subset}
            for _ in range(256):
                if not queue:
                    break
                for e in engine.tick(watch=watch):
                    i = queue[e.id]
                    a, r = answers[i], rows[i]
                    if a["ids"] == r["prefix"]:
                        a["margin"] = (
                            e.logits[watch.index(r["target"])]
                            - e.logits[watch.index(r["wrong"])]
                        )
                    a["ids"].append(e.token)
                    a["raw"] += e.piece.hex()
                    if e.finish or b"\n" in e.piece:
                        if not e.finish and not engine.cancel(e.id):
                            raise RuntimeError("cancel failed")
                        del queue[e.id]
            if queue:
                raise RuntimeError("stalled")
    for a, r in zip(answers, rows, strict=True):
        a["pass"] = bool(grade(r["bank"], dict(task=r["task"], **a)))
    return answers


def block(name):
    return int(name.split(".")[1])


def export(folder, dest, *, internal=False):
    return subprocess.check_output(
        [TOOL, BASE, folder, dest, *(["--internal"] if internal else [])], text=True
    ).strip()


def run():
    if sha(BASE) != "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32":
        raise ValueError("wrong original")
    rows = discover()
    save(OUT / "losses.json", rows)
    print("detected", len(rows), flush=True)
    model = SRC / (R2 + ".gguf")
    if sha(model) != (SRC / (R2 + ".sha256")).read_text().strip():
        raise ValueError("changed R2")
    intervene(OUT, model, SRC / R2, rows, export)


def intervene(out, model, deltas, rows, export_model):
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        if export_model(deltas, Path(tmp) / "check.gguf") != sha(model):
            raise ValueError("deltas do not reconstruct source")
    old = test(model, rows)
    if any(
        a["pass"] or a["ids"] != r["failed_ids"] for a, r in zip(old, rows, strict=True)
    ):
        raise ValueError("source regression did not reproduce")
    save(out / "before.json", old)
    keys = sorted((deltas).glob("*.bin"))
    for group in sorted({block(f.name) for f in keys}):
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            folder = Path(tmp)
            for f in keys:
                if block(f.name) != group:
                    (folder / f.name).symlink_to(f.resolve())
            model = folder / "omit.gguf"
            export_model(folder, model)
            answers = test(model, rows)
            save(out / f"omit-{group}.json", answers)
            print(
                "omitted", group, "rescued", sum(a["pass"] for a in answers), flush=True
            )


if __name__ == "__main__":
    run()
