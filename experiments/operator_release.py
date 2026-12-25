"""Local, synthetic, base-only assisted release trial. No rollout or approval."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, EvidenceRejected, LearningWorker, Repair
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.operator_trial import CONFIRM, POLICY, SPLITS, TRAIN, gate, probes

SCOPE = "synthetic-operators"
BANKS = {"primary": SPLITS, "confirmation": CONFIRM}


RELEASE_POLICY = dict(**POLICY, max_training_losses=0, max_held_out_losses=0,
                      saturated_targets="preservation only, cannot establish gain")


def release_gate(rows, splits):
    # Keep historical experiment scores reproducible under their original policy.
    summary, failures = gate(rows, splits)
    if summary:
        for split in ("train", "held_out"):
            if summary[split]["losses"]:
                failures.append(f"lost a previously correct {split} case")
    return summary, failures


def shadow(model, candidate, references):
    """Replay frozen prompts on a separate native CPU engine with no public traffic."""
    durations, mismatches = [], []
    with Engine(model, concurrency=1, q8=True) as engine:
        version = engine._stage(candidate.path, candidate.digest, BASE)
        for case, row in references.items():
            for label, slot in (("base", 0), ("candidate", version)):
                start = time.monotonic()
                key = engine._submit(slot, case.prefix, 1)
                events = engine.tick()
                elapsed = (time.monotonic()-start)*1000
                if (len(events) != 1 or events[0].id != key or not events[0].finish
                        or events[0].generated != 1):
                    raise RuntimeError("incomplete shadow response")
                if events[0].piece.decode(errors="replace") != row[label]["prediction"]:
                    mismatches.append([case.name, label])
                if label == "candidate":
                    durations.append(elapsed)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            peak *= 1024
    return dict(candidate_ms=durations, peak_bytes=peak, mismatches=mismatches)


def evaluate(model, build, candidate, report, *, scope=SCOPE):
    if candidate.parent != BASE or candidate.scope != scope:
        raise ValueError("requires original base and synthetic scope")
    data = candidate.path.read_bytes()
    if (hashlib.sha256(data[:-32]).hexdigest() != candidate.digest
            or data[-32:].hex() != candidate.digest):
        raise ValueError("unexpected adapter")
    report["base_sha256"] = data[24:56].hex()
    encode, measure = probes(model, build)
    references = {}
    for bank, splits in BANKS.items():
        measurements = {}
        for split, cases in splits.items():
            rows = []
            for c in cases:
                if c not in references:
                    ids = encode(c)
                    references[c] = dict(case=c.name, base=measure(c, ids),
                                         candidate=measure(c, ids, candidate.path))
                rows.append(references[c])
            measurements[split] = rows
        summary, failures = release_gate(measurements, splits)
        if not summary:
            raise ValueError(failures)
        report[bank] = dict(measurements=measurements, summary=summary, failures=failures)
    replay = report["shadow"] = shadow(model, candidate, references)
    if candidate.path.read_bytes() != data:
        raise ValueError("candidate changed")
    times = sorted(replay["candidate_ms"])
    train = report["primary"]["summary"]["train"]
    target = report["primary"]["summary"]["held_out"]
    retain = report["primary"]["summary"]["retention"]
    evidence = Evidence(candidate.digest, BASE, scope, time.time()+300,
                        target["count"], target["wins"]-target["losses"], target["mean_nll_gain"],
                        retain["count"], retain["losses"], -retain["mean_nll_gain"],
                        times[math.ceil(.95*len(times))-1], replay["peak_bytes"],
                        not any(report[b]["failures"] for b in BANKS), not replay["mismatches"],
                        training_count=train["count"], repaired_cases=train["wins"],
                        training_losses=train["losses"], held_out_losses=target["losses"])
    report["evidence"] = asdict(evidence)
    return evidence


def run(model, build, directory):
    cases = TRAIN + [c for bank in BANKS.values() for k in ("held_out", "retention") for c in bank[k]]
    if len({c.prefix for c in cases}) != len(cases):
        raise ValueError("split overlap")
    protocol = dict(policy=RELEASE_POLICY, epochs=24, backend="cpu-q8-fp32", mode="assisted",
                    banks={b: {k: list(map(asdict, v)) for k,v in s.items()} for b,s in BANKS.items()})
    with (directory/"protocol.json").open("x") as f:
        json.dump(protocol, f, indent=2)
    encode, measure = probes(model, build)
    report = {"repairs": []}
    with Engine(model) as engine:
        d = Deployment(engine, SCOPE, mode="assisted")
        for case in TRAIN:
            first, *ids = encode(case)
            # measure repeats every training failure and encode checks its oracle correction.
            result = measure(case, [first, *ids])
            if not result["ok"]:
                d.collect(Repair(SCOPE, time.time()+1800, first, tuple(ids), consent=True,
                                 redacted=True, reproduced=True, verified=True))
                report["repairs"].append(case.name)
        if len(report["repairs"]) < POLICY["min_failures"]:
            raise RuntimeError("insufficient failures")
        worker = LearningWorker(d, build/"slie-fit", model, directory,
                                lambda c: evaluate(model, build, c, report),
                                epochs=protocol["epochs"], batch_size=len(report["repairs"]))
        try:
            if worker.poll() is None:
                raise RuntimeError("evaluation deferred")
            report["decision"] = "awaiting approval"
        except EvidenceRejected:
            if "evidence" not in report:
                raise
            report["decision"] = "rejected"
        stats = d.stats()
        if stats["version"] != BASE or stats["canary"]:
            raise RuntimeError("unexpected routing change")
        report["version"] = stats["version"]
    with (directory/"results.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(directory, report["decision"], report["evidence"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/qwen.gguf"))
    parser.add_argument("--build", type=Path, default=Path("build"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    run(args.model, args.build, Path(tempfile.mkdtemp(prefix="release-", dir="runs")))
