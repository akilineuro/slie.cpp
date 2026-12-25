"""Run the internal debugger on the original operator trial without a live deployment."""

import hashlib
import json
import subprocess
from pathlib import Path

from experiments.operator_trial import REPLAY, TRAIN, probes

model = Path("models/qwen.gguf")
build = Path("build")
bridge = Path("build-context/slie-attention-weights")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(folder):
    sha = digest(model)
    if sha != "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32":
        raise ValueError("unexpected original")
    encode, measure = probes(model, build)
    rows = []
    for c in TRAIN + REPLAY:
        ids = encode(c)
        repair = c in TRAIN and not measure(c, ids)["ok"]
        rows.append({"x": ids[1:-1], "target": ids[-1], "repair": repair})
    with folder.open("x") as out:
        json.dump({"model": sha, "rows": rows}, out)


def generate(engine, prompt, n=1, special=False):
    key = engine._submit(0, prompt, n, special=special)
    text = b""
    for _ in range(n):
        (event,) = engine.tick()
        if event.id != key:
            raise RuntimeError("mismatched response")
        text += event.piece
        if event.finish:
            break
        if b"\n" in text:
            engine.cancel(key)
            break
    return text.decode(errors="replace")


def evaluate(folder):
    from slie_cpp import Engine
    from slie_cpp.server import chat_prompt

    from experiments.debug_transfer import panel
    from experiments.general_eval import panel as general
    from experiments.general_eval import score
    from experiments.operator_trial import CONFIRM, SPLITS, Case, gate, verify

    candidate = folder / "candidate.gguf"
    fingerprints = [digest(p) for p in (model, candidate)]
    if fingerprints != [
        json.loads((folder / "training.json").read_text())["model"],
        (folder / "candidate.sha256").read_text().strip(),
    ]:
        raise ValueError("model changed")
    extra = panel()
    fresh = [
        Case(name, "previous", "current", op)
        for name, op in [
            ("locate_updated_switches", "^"),
            ("xor_register_states", "^"),
            ("mask_where_values_disagree", "^"),
            ("which_lamps_flipped", "^"),
            ("extract_differing_bits", "^"),
            ("flags_in_either_but_never_both", "^"),
            ("find_changed_pins", "^"),
            ("binary_state_transitions", "^"),
            ("all_active_pins", "|"),
            ("lamps_on_in_both", "&"),
            ("sum_of_two_samples", "+"),
            ("multiply_measurements", "*"),
            ("bitwise_union_of_states", "|"),
            ("overlapping_sensor_bits", "&"),
            ("subtract_counts", "-"),
            ("total_of_samples", "+"),
        ]
    ]
    panels = {
        "observed": TRAIN,
        "replay": REPLAY,
        "primary": SPLITS["held_out"],
        "confirmation": CONFIRM["held_out"],
        "retention": SPLITS["retention"],
        "retention2": CONFIRM["retention"],
        "transfer": [c for c in extra if c.target == "^"],
        "controls": [c for c in extra if c.target != "^"],
        "fresh": fresh[:8],
        "fresh_controls": fresh[8:],
    }
    prompts = [c.prefix for cases in panels.values() for c in cases]
    if len(set(prompts)) != len(prompts):
        raise ValueError("overlap")
    records = {
        name: [{"case": c.name, "prompt": c.prefix, "gold": c.target} for c in cases]
        for name, cases in panels.items()
    }
    records["general"] = [
        {"case": f"{k}/{field}/{i}"} for k, field, i, _, _ in general() if k != "choice"
    ]

    def save(name):
        (folder / name).write_text(
            json.dumps({"models": fingerprints, "records": records}, indent=2)
        )

    save("protocol.json")
    for label, path in zip(("base", "candidate"), (model, candidate)):
        with Engine(path, q8=True, concurrency=1) as engine:
            for name, cases in panels.items():
                for row, c in zip(records[name], cases, strict=True):
                    prediction = generate(engine, c.prefix)
                    row[label] = {"prediction": prediction, "ok": verify(c, prediction)}
                print(
                    label, name, sum(r[label]["ok"] for r in records[name]), flush=True
                )
            save("partial.json")
            for row, (kind, field, i, prompt, gold) in zip(
                records["general"],
                (x for x in general() if x[0] != "choice"),
                strict=True,
            ):
                special = kind != "source"
                if special:
                    prompt = chat_prompt([{"role": "user", "content": prompt}])
                text = generate(engine, prompt, 24, special)
                row[label] = {"prediction": text, "ok": score(kind, field, text, gold)}
            print(
                label,
                "general",
                sum(r[label]["ok"] for r in records["general"]),
                flush=True,
            )
            save("partial.json")
    for name in ("observed", "primary", "confirmation", "retention", "retention2"):
        for row, c in zip(records[name], panels[name], strict=True):
            start = probes(model, build)[0](c)[0]
            for label, path in zip(("base", "candidate"), (model, candidate)):
                output = subprocess.check_output(
                    [build / "slie", "score", path, "--q8", "--from", str(start)],
                    input=c.prefix + " " + c.target,
                    text=True,
                )
                row[label]["nll"] = float(
                    dict(line.split("\t") for line in output.splitlines())["mean_nll"]
                )
    gates = {}
    for name, control, bank in [
        ("primary", "retention", SPLITS),
        ("confirmation", "retention2", CONFIRM),
    ]:
        gates[name] = gate(
            {
                "train": records["observed"],
                "held_out": records[name],
                "retention": records[control],
            },
            bank,
        )
    losses = {
        k: [r["case"] for r in rows if r["base"]["ok"] and not r["candidate"]["ok"]]
        for k, rows in records.items()
    }
    (folder / "results.json").write_text(
        json.dumps(
            {
                "models": fingerprints,
                "records": records,
                "gates": gates,
                "losses": losses,
            },
            indent=2,
        )
    )
    print(gates, losses)


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "evaluate"))
    cli.add_argument("path", type=Path)
    args = cli.parse_args()
    (prepare if args.action == "prepare" else evaluate)(args.path)
