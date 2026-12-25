"""Paired synthetic replay and constrained training. No serving or promotion."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

if __package__:
    from .operator_trial import Case, TRAIN, REPLAY, SPLITS, CONFIRM, POLICY, probes, gate
else:
    from operator_trial import Case, TRAIN, REPLAY, SPLITS, CONFIRM, POLICY, probes, gate

FRESH = {
    "train": TRAIN,
    "held_out": [Case(name, "before", "after", "^") for name in (
        "changed_bit_mask", "flags_that_flipped", "exclusive_bit_union",
        "differing_positions", "symmetric_difference_mask", "bitwise_delta")],
    "retention": [Case(name, "u", "v", op) for name, op in (
        ("integer_sum", "+"), ("add_numbers", "+"), ("minus_value", "-"),
        ("subtract_numbers", "-"), ("integer_product", "*"), ("multiply_pair", "*"),
        ("mask_and", "&"), ("common_flags", "&"), ("mask_or", "|"), ("union_flags", "|"))]
}
BANKS = {"original": SPLITS, "confirmation": CONFIRM, "additional": FRESH}


def run(model, build, directory):
    cases = TRAIN + REPLAY + [c for s in BANKS.values() for k in ("held_out", "retention") for c in s[k]]
    if len({c.prefix for c in cases}) != len(cases):
        raise ValueError("duplicate prefix")
    config = dict(policy=POLICY, epochs=24, seed=42, backend="cpu-q8-fp32",
                  replay=list(map(asdict, REPLAY)), conditions=["replay", "projection"],
                  banks={name: {k:list(map(asdict, v)) for k,v in s.items()} for name,s in BANKS.items()})
    with (directory/"protocol.json").open("x") as f:
        json.dump(config, f, indent=2)
    encode, measure = probes(model, build)
    ids = {c: encode(c) for c in TRAIN + REPLAY}
    baseline = {c: measure(c, ids[c]) for c in TRAIN}
    failed = [c for c in TRAIN if not baseline[c]["ok"]]
    if len(failed) < POLICY["min_failures"]:
        raise RuntimeError("insufficient failures")
    payload = "".join(" ".join(map(str,ids[c]))+"\n" for c in failed+REPLAY).encode()
    results = {"repairs":[c.name for c in failed], "conditions":{}}
    # Freeze both artifacts before exposing either to evaluation.
    paths = {}
    for name in config["conditions"]:
        path = paths[name] = directory/(name+".slie")
        args = ["--protect-last", str(len(REPLAY))] if name == "projection" else []
        start = time.monotonic()
        output = subprocess.check_output([build/"slie-fit", model, path, "--epochs", str(config["epochs"]), *args],
                                         input=payload, timeout=300)
        training = dict(line.split("\t") for line in output.decode().splitlines())
        results["conditions"][name] = dict(training=training, fit_seconds=time.monotonic()-start, banks={})
        print(name, training, flush=True)
    for c in cases:
        if c not in ids:
            ids[c] = encode(c)
        if c not in baseline:
            baseline[c] = measure(c, ids[c])
    for name, path in paths.items():
        record = results["conditions"][name]
        rows = {c: dict(case=c.name, base=baseline[c], candidate=measure(c, ids[c], path)) for c in cases}
        data = path.read_bytes()
        if hashlib.sha256(data[:-32]).digest()!=data[-32:] or data[-32:].hex()!=record["training"]["adapter_id"]:
            raise ValueError("candidate changed")
        record["base_sha256"] = data[24:56].hex()
        record["anchors"] = [rows[c] for c in REPLAY]
        for label, bank in BANKS.items():
            measurements = {k:[rows[c] for c in v] for k,v in bank.items()}
            summary, failures = gate(measurements, bank)
            record["banks"][label] = dict(measurements=measurements, summary=summary, failures=failures)
            print(name, label, summary, failures, flush=True)
        record["decision"] = "reject" if any(b["failures"] for b in record["banks"].values()) else "offline checks passed"
    with (directory/"results.json").open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="projection-",dir="runs"))
    print(directory, flush=True)
    run(args.model, args.build, directory)
