"""Frozen Q8 capacity experiment on synthetic token sequences. No answer labels."""

import io
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from slie_cpp import Engine
from slie_cpp.input_span import constrained_factors
from slie_cpp.sparse_checkpoint import save_factors

from experiments.decision_path_inputs import HEADER, MODEL, QWEN, sha, tokenize

BUILD = Path("build-sparse")
MODES = ("batch", "serial")
OUT = Path("runs/input-span-04")


def trace(model, mode, keys, layout, sequences, *, inputs_only=False, last=False):
    if last and not inputs_only:
        raise ValueError("last requires input capture")
    options = ["--last-input" if last else "--inputs"] if inputs_only else []
    raw = io.BytesIO(
        subprocess.check_output(
            [BUILD / "slie-span-trace", model, mode, *options, *keys],
            input="".join(" ".join(map(str, x)) + "\n" for x in sequences).encode(),
            timeout=240,
        )
    )
    rows = len(sequences) if last else sum(map(len, sequences))
    data = {
        k: [
            np.empty((rows, d), dtype="<f4")
            for d in layout.tensors[k].shape[: 1 if inputs_only else 2]
        ]
        for k in keys
    }
    logits = None if inputs_only else np.empty((rows, layout.vocab), dtype="<f4")

    def header():
        name, size = raw.readline().decode().split()
        return name, int(size)

    def read(dest, size):
        if (
            dest.size != size
            or raw.readinto(dest) != dest.nbytes
            or not np.isfinite(dest).all()
        ):
            raise ValueError("invalid trace payload")

    start = 0
    for ids in sequences:
        for pos in range(0, 1 if last else len(ids), 1 if mode == "serial" else 64):
            count = min(1 if last or mode == "serial" else 64, len(ids) - pos)
            if header() != ("batch", count):
                raise ValueError("misaligned native batch")
            end = start + count
            left = set(keys)
            while left:
                name, n = header()
                left.remove(name)
                read(data[name][0][start:end], n)
                if inputs_only:
                    continue
                again, n = header()
                if again != name:
                    raise ValueError("misaligned output")
                read(data[name][1][start:end], n)
            for target in () if inputs_only else logits[start:end]:
                name, n = header()
                if name != "logits":
                    raise ValueError("missing logits")
                read(target, n)
            start = end
    if header() != ("end", 0) or raw.read():
        raise ValueError("trailing data")
    return data, logits


def compare(old, new, n):
    before, a = old
    after, b = new

    def changed(x, y):
        return int(np.count_nonzero(x.view("u4") != y.view("u4")))

    return {
        "guard_projection_changes": {
            k: changed(before[k][1][:n], after[k][1][:n]) for k in before
        },
        "guard_logits_changed": changed(a[:n], b[:n]),
        "guard_logits_checked": a[:n].size,
        "guard_winners_changed": int(np.sum(a[:n].argmax(1) != b[:n].argmax(1))),
        "witness_output_norms": {
            k: float(np.linalg.norm(before[k][1][-1] - after[k][1][-1])) for k in before
        },
        "witness_max_logit_change": float(abs(a[-1] - b[-1]).max()),
    }


def cached_check(model, prompt, expected):
    watch = np.argsort(expected)[-32:].tolist()
    with Engine(
        model, q8=True, slots=1024, concurrency=1, public_prefix=HEADER
    ) as engine:
        key = engine.submit(prompt, 1)
        for _ in range(10):
            events = engine.tick(watch=watch)
            if events:
                break
        (event,) = events
        if event.id != key or not event.finish or event.cached_tokens != 64:
            raise ValueError("expected physical prefix reuse")
        actual = np.array(event.logits, dtype="<f4")
        return {
            "cached_tokens": event.cached_tokens,
            "watched": len(watch),
            "matched": event.token == int(expected.argmax())
            and actual.tobytes() == expected[watch].tobytes(),
        }


def run():
    if sha(MODEL) != QWEN:
        raise ValueError("wrong parent")
    with Engine(MODEL, q8=True) as engine:
        layout = engine.model_layout()
    families = {}
    for key in layout.computation_graph().candidates:
        families.setdefault(key.split(".")[-2], []).append(key)
    keys = [
        group[i * (len(group) - 1) // max(1, len(families) - 1)]
        for i, group in enumerate(families.values())
    ]
    guards = [
        "def amber_index(items):\n    return len(items)",
        "Translate into Spanish: The river is quiet.",
    ]
    sequences = tokenize(
        [*guards, HEADER + guards[0], "Unrelated diagnostic marker quartz"]
    )
    n = sum(map(len, sequences[:-1]))
    spec = {
        "parent": QWEN,
        "keys": keys,
        "sequences": sequences,
        "guard_tokens": n,
        "seed": 3871,
        "change_norm": 1.0,
        "budget": 126976,
    }
    OUT.mkdir(exist_ok=True)
    protocol = OUT / "protocol.json"
    if protocol.exists() and json.loads(protocol.read_text()) != spec:
        raise ValueError("changed protocol")
    protocol.write_text(json.dumps(spec, indent=2))
    base = {mode: trace(MODEL, mode, keys, layout, sequences) for mode in MODES}
    rng = np.random.default_rng(spec["seed"])
    edits, stats = {}, {}
    left = spec["budget"]
    for key in keys:
        g = np.vstack([base[m][0][key][0][:n] for m in MODES])
        x, y = base["batch"][0][key]
        change = rng.normal(size=(1, y.shape[1]))
        change *= spec["change_norm"] / np.linalg.norm(change)
        edits[key], stats[key] = constrained_factors(g, x[-1:], change, budget=left)
        left -= edits[key].size
    report = {
        "stats": stats,
        "elements": spec["budget"] - left,
        "protocol": sha(protocol),
    }
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        pack = Path(tmp) / "span.sliepack"
        report["pack"] = save_factors(MODEL, QWEN, edits, pack, budget=spec["budget"])
        initial = OUT / "initial.json"
        if (
            initial.exists()
            and report["pack"] != json.loads(initial.read_text())["pack"]
        ):
            raise ValueError("unexpected reconstructed probe")
        report["cache"] = {
            name: cached_check(path, HEADER + guards[0], base["batch"][1][n - 1])
            for name, path in (("parent", MODEL), ("probe", pack))
        }
        report["extra_bytes"] = pack.stat().st_size - MODEL.stat().st_size
        report["replay"] = {
            m: compare(base[m], trace(pack, m, keys, layout, sequences), n)
            for m in MODES
        }
        if sha(MODEL) != QWEN or sha(pack) != report["pack"]:
            raise ValueError("model changed")
    report["passed"] = (
        all(r["matched"] for r in report["cache"].values())
        and report["extra_bytes"] <= 131072 * 4
        and all(
            not any(r["guard_projection_changes"].values())
            and not r["guard_logits_changed"]
            and min(r["witness_output_norms"].values()) > 0
            and r["witness_max_logit_change"] > 0
            for r in report["replay"].values()
        )
    )
    (OUT / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report["passed"], report["extra_bytes"])
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
