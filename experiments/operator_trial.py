"""Offline synthetic operator completion. Generated text is never executed."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import operator
from pathlib import Path
import statistics
import subprocess
import tempfile

# One blank between two named arguments. The only allowed patch is a single Python operator.
OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "&": operator.and_,
             "|": operator.or_, "^": operator.xor}
# Oracles deliberately use a different construction from the implementation under test.
def parity(a, b):
    return sum(2**i for i in range(4) if (a >> i) % 2 != (b >> i) % 2)


ORACLES = {"^": parity, "+": lambda a,b: len([0]*a+[1]*b),
           "-": lambda a,b: a+(-b), "*": lambda a,b: sum([a]*b),
           "&": lambda a,b: sum(2**i for i in range(4) if (a >> i)%2 and (b >> i)%2),
           "|": lambda a,b: sum(2**i for i in range(4) if (a >> i)%2 or (b >> i)%2)}


@dataclass(frozen=True)
class Case:
    name: str
    left: str
    right: str
    target: str

    @property
    def prefix(self):
        return f"def {self.name}({self.left}, {self.right}):\n    return {self.left}"


TRAIN = [Case(name, "old", "new", "^") for name in (
    "changed_bits", "flip_locations", "different_flags", "bit_changes",
    "find_toggles", "transition_mask", "modified_positions", "changed_channels")]
HOLDOUT = [Case(name, "lhs", "rhs", "^") for name in (
    "symmetric_difference", "exclusive_union", "bits_in_only_one",
    "nonoverlapping_flags", "exactly_one_mask", "disjoint_membership")]
RETENTION = [Case(name, "a", "b", op) for name, op in (
    ("add", "+"), ("total", "+"), ("subtract", "-"), ("difference", "-"),
    ("multiply", "*"), ("product", "*"), ("intersection", "&"), ("bitwise_and", "&"),
    ("union", "|"), ("bitwise_or", "|"))]
SPLITS = {"train": TRAIN, "held_out": HOLDOUT, "retention": RETENTION}
REPLAY = [Case(name, "left", "right", op) for name, op in (
    ("sum_values", "+"), ("addition", "+"), ("subtract_values", "-"), ("minus", "-"),
    ("multiply_values", "*"), ("multiplication", "*"), ("common_bits", "&"),
    ("and_masks", "&"), ("combine_flags", "|"), ("or_masks", "|"))]
CONFIRM = {
    "train": TRAIN,
    "held_out": [Case(name, "x", "y", "^") for name in (
        "parity_mask", "unequal_bits", "toggle_mask", "exclusive_or",
        "detect_edges", "bits_that_differ")],
    "retention": [Case(name, "x", "y", op) for name, op in (
        ("add_pair", "+"), ("compute_sum", "+"), ("compute_difference", "-"),
        ("subtract_pair", "-"), ("times", "*"), ("compute_product", "*"),
        ("mask_intersection", "&"), ("intersect_flags", "&"),
        ("merge_bits", "|"), ("mask_union", "|"))],
}
POLICY = dict(min_failures=2, min_net_wins=1, min_mean_nll_gain=0.01,
              max_retention_losses=0, max_retention_mean_nll_increase=0.02)


def verify(case, text):
    fn = OPERATORS.get(text.strip(" \t"))
    if not fn:
        return False
    oracle = ORACLES[case.target]
    return all(fn(a, b) == oracle(a, b) for a in range(16) for b in range(16))


def gate(records, splits=SPLITS):
    """Fail closed on absent, duplicate, mismatched or non-finite measurements."""
    failures = []
    summary = {}
    if not isinstance(records, dict) or set(records) != set(splits):
        return {}, ["incomplete splits"]
    for name, fixtures in splits.items():
        rows = records[name]
        if (not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows)
                or [r.get("case") for r in rows] != [c.name for c in fixtures]):
            return {}, ["fixture mismatch"]
        for row, fixture in zip(rows, fixtures):
            for key in ("base", "candidate"):
                m = row.get(key, {})
                if (not isinstance(m, dict) or not isinstance(m.get("prediction"), str)
                        or m.get("ok") != verify(fixture, m["prediction"])):
                    return {}, ["unverified measurement"]
                nll = m.get("nll")
                if (type(m.get("ok")) is not bool or type(nll) not in (int, float)
                        or not math.isfinite(nll) or nll < 0):
                    return {}, ["missing or invalid measurement"]
        base = [r["base"] for r in rows]
        candidate = [r["candidate"] for r in rows]
        summary[name] = dict(count=len(rows), base=sum(m["ok"] for m in base),
                             candidate=sum(m["ok"] for m in candidate),
                             wins=sum(not a["ok"] and b["ok"] for a,b in zip(base,candidate)),
                             losses=sum(a["ok"] and not b["ok"] for a,b in zip(base,candidate)),
                             mean_nll_gain=statistics.fmean(a["nll"] - b["nll"]
                                                           for a,b in zip(base,candidate)))
    learn, target, retain = (summary[k] for k in ("train","held_out","retention"))
    if learn["count"]-learn["base"] < POLICY["min_failures"] or learn["wins"] == 0:
        failures.append("insufficient verified repairs")
    if target["wins"]-target["losses"] < POLICY["min_net_wins"]:
        failures.append("insufficient held-out first-pass gain")
    if target["mean_nll_gain"] < POLICY["min_mean_nll_gain"]:
        failures.append("insufficient held-out likelihood gain")
    if retain["losses"] > POLICY["max_retention_losses"]:
        failures.append("lost a previously correct retention case")
    if retain["mean_nll_gain"] < -POLICY["max_retention_mean_nll_increase"]:
        failures.append("retention likelihood regression")
    return summary, failures


def probes(model, build):
    def cli(command, *args, stdin=None):
        return subprocess.check_output([build/"slie", command, model, *args], input=stdin, timeout=90)
    def tokens(text):
        return list(map(int, cli("tokenize", text).split()))
    def encode(c):
        prefix = tokens(c.prefix)
        complete = tokens(c.prefix + " " + c.target)
        if complete[:-1] != prefix or not verify(c, c.target):
            raise ValueError("reference must be a verified single token")
        return [len(prefix), *complete]

    def measure(c, encoded, path=None):
        extra = ["--adapter", path] if path else []
        output = cli("generate", c.prefix, "--q8", "--max-tokens", "1", *extra).decode(errors="replace")
        ok = verify(c, output)
        if path is None and not ok and c in TRAIN:
            repeated = cli("generate", c.prefix, "--q8", "--max-tokens", "1").decode(errors="replace")
            if repeated != output:
                raise ValueError("non-reproducible failure")
        score = cli("score", "--q8", "--from", str(encoded[0]), *extra,
                    stdin=(c.prefix + " " + c.target).encode()).decode()
        stats = dict(line.split("\t") for line in score.splitlines())
        return dict(ok=ok, nll=float(stats["mean_nll"]), prediction=output)

    return encode, measure


def run(model, build, directory, replay=False, confirm=False):
    splits = CONFIRM if confirm else SPLITS
    replay_cases = REPLAY if replay else []
    config = dict(policy=POLICY, splits={k: [asdict(c) for c in v] for k,v in splits.items()},
                  replay=[asdict(c) for c in replay_cases],
                  epochs=24, precision="Q8", cache="FP32", seed=42)
    cases = TRAIN + HOLDOUT + RETENTION + REPLAY + CONFIRM["held_out"] + CONFIRM["retention"]
    if len(set(c.prefix for c in cases)) != len(cases):
        raise ValueError("duplicate prefix")
    with (directory/"protocol.json").open("x") as f:
        json.dump(config, f, indent=2)
    encode, measure = probes(model, build)
    # Only the training split is evaluated before the candidate is fixed.
    train = {c: encode(c) for c in TRAIN}
    baseline = {c: measure(c, ids) for c, ids in train.items()}
    failed = [c for c in TRAIN if not baseline[c]["ok"]]
    if len(failed) < POLICY["min_failures"]:
        raise RuntimeError("insufficient reproducible failures")
    # The replay bank is fixed before the trial and never drawn from evaluation cases.
    bank = [train[c] for c in failed] + [encode(c) for c in replay_cases]
    payload = "".join(" ".join(map(str, row))+"\n" for row in bank).encode()
    path = directory/"candidate.slie"
    result = subprocess.check_output([build/"slie-fit", model, path, "--epochs", str(config["epochs"])],
                                     input=payload, timeout=180)
    training = dict(line.split("\t") for line in result.decode().splitlines())
    stored = path.read_bytes()
    if hashlib.sha256(stored[:-32]).hexdigest() != training["adapter_id"]:
        raise ValueError("candidate digest mismatch")
    report = dict(training=training, base_sha256=stored[24:56].hex(),
                  trained_cases=[c.name for c in failed], replay=[c.name for c in replay_cases], measurements={})
    for split, fixtures in splits.items():
        rows = []
        for c in fixtures:
            ids = train[c] if c in train else encode(c)
            base = baseline[c] if c in baseline else measure(c, ids)
            rows.append(dict(case=c.name, base=base, candidate=measure(c, ids, path)))
        report["measurements"][split] = rows
    if stored != path.read_bytes():
        raise RuntimeError("adapter changed during evaluation")
    summary, failures = gate(report["measurements"], splits)
    report.update(summary=summary, rejection_reasons=failures,
                  decision="reject" if failures else "offline checks passed")
    with (directory/"results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(dict(directory=str(directory), summary=summary, reasons=failures), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    run(args.model, args.build, Path(tempfile.mkdtemp(prefix="operator-",dir="runs")), args.replay, args.confirm)
