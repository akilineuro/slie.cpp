"""Compare the frozen internal edit with precision-only and single-family ablations."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from slie_cpp import Engine

from experiments.internal_trial import bridge, digest, model
from experiments.operator_trial import Case, verify


def contrasts():
    tasks = [
        (
            "bits_that_changed",
            "bits_in_both_inputs",
            "bits_in_either_input",
            "add_input_values",
            "subtract_input_values",
            "multiply_input_values",
        ),
        (
            "switches_in_exactly_one_state",
            "switches_on_in_both_states",
            "switches_on_in_at_least_one_state",
            "sum_switch_counts",
            "subtract_switch_counts",
            "multiply_switch_counts",
        ),
        (
            "xor_packed_flags",
            "and_packed_flags",
            "or_packed_flags",
            "add_packed_flags",
            "subtract_packed_flags",
            "multiply_packed_flags",
        ),
        (
            "bitwise_xor_of_samples",
            "bitwise_and_of_samples",
            "bitwise_or_of_samples",
            "sum_of_samples",
            "difference_of_samples",
            "product_of_samples",
        ),
        (
            "get_toggled_bits",
            "get_common_set_bits",
            "get_union_of_bits",
            "get_total",
            "get_difference",
            "get_product",
        ),
    ]
    return [
        Case(name, *pair, op)
        for names in tasks
        for pair in [("old", "new"), ("a", "b"), ("first", "second")]
        for name, op in zip(names, "^&|+-*", strict=True)
    ]


def export_control(folder, tmp, mode):
    path = Path(tmp) / "control.gguf"
    for p in (folder / "edits").glob("*.bin"):
        (Path(tmp) / p.name).write_bytes(
            p.read_bytes() if "." + mode + "_" in p.name else bytes(p.stat().st_size)
        )
    subprocess.run([bridge, model, tmp, path, "--internal"], check=True)
    return path


def run(folder):
    info = json.loads((folder / "protocol.json").read_text())
    candidate = folder / "candidate.gguf"
    if info["models"] != [digest(model), digest(candidate)]:
        raise ValueError("model mismatch")
    records = info["records"]
    records.pop("general")
    records["contrast"] = [
        {"prompt": c.prefix, "gold": c.target, "case": c.name} for c in contrasts()
    ]
    prompts = [r["prompt"] for rows in records.values() for r in rows]
    if len(set(prompts)) != len(prompts):
        raise ValueError("overlap")
    with (folder / "ablation_protocol.json").open("x") as out:
        json.dump(info, out, indent=2)
    for mode in ("base", "candidate", "precision", "attn", "ffn"):
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            if mode in ("base", "candidate"):
                path = model if mode == "base" else candidate
            else:
                path = export_control(folder, tmp, mode)
            with Engine(path, q8=True, concurrency=1) as engine:
                for group, rows in records.items():
                    for row in rows:
                        key = engine._submit(0, row["prompt"], 1)
                        (event,) = engine.tick()
                        if event.id != key or not event.finish or event.generated != 1:
                            raise ValueError("incomplete generation")
                        text = event.piece.decode(errors="replace")
                        row[mode] = {
                            "prediction": text,
                            "ok": verify(Case("", "", "", row["gold"]), text),
                        }
                    print(
                        mode,
                        group,
                        sum(r[mode]["ok"] for r in rows),
                        sum(r["base"]["ok"] and not r[mode]["ok"] for r in rows),
                        flush=True,
                    )
        (folder / "ablation.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
