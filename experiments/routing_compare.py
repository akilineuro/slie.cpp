"""One matched local worker comparison. No release authority or retry."""

import shutil
import subprocess
import sys
import time
from pathlib import Path

from slie_cpp.calibration import Calibration, Continuation
from slie_cpp.checkpoint_worker import CheckpointWorker
from slie_cpp.deployment import Deployment, EvidenceRejected, Repair
from slie_cpp.evaluation.checkpoint import Assessment, Completion, canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores
from slie_cpp.planning_guards import PlanningBank
from slie_cpp.releases import open_release
from slie_cpp.sequence_targets import pieces
from slie_cpp.verified_planning import VerifiedPlanning

from experiments.ancestor_trial import tokenize
from experiments.change_report import PIN, evidence
from experiments.domain_attribution_report import read
from experiments.domain_trial import HEADER, MODEL, ORIGINAL, written
from experiments.profile_trial import BANK, BUILD

PROFILE = Path("runs/verified-04/native/fresh.npz")
ARMS = ("confidence", "verified")
BUDGET = 1024


def routes(names, variant=False):
    rows = []
    for name in names:
        for seal in ("pine", "clay"):
            # The fictional Vireo service routes pine seals to express delivery.
            target = {"pine": " True", "clay": " False"}[seal]
            if (target == " True") != (seal in {"pine"}):
                raise ValueError("inconsistent routing key")
            doc = (
                f"Vireo Express eligibility for a {seal} seal."
                if not variant
                else f"Seal material is {seal}. Does Vireo use express delivery?"
            )
            rows.append((f'def {name}():\n    """{doc}"""\n    return', target))
    return rows


def setup():
    # Distinct function names for each label as well as each split.
    def split(names, variant=False):
        return [
            row
            for i, name in enumerate(names)
            for row in [routes([name], variant)[i % 2]]
        ]

    training = split(["bay", "dock", "raft", "jetty", "quay", "port", "cove", "pier"])
    transfer = split(["inlet", "ship", "lagoon", "coast"]) + split(
        ["beacon", "ferry", "skiff", "barge"], True
    )
    return prepare_panel(training, transfer)


def prepare_panel(training, transfer, *, single=True, extra_retention=()):
    retained = [r for r in written() if r[0] in ("arithmetic", "python", "logic")]
    retained.extend(extra_retention)
    data = {
        "repair": training,
        "retention": [(p, k) for _, p, k in retained],
        "held_out": transfer,
    }
    protections = [
        ("def add(a, b):\n    return a", " +"),
        ("def subtract(a, b):\n    return a", " -"),
        ("def multiply(a, b):\n    return a", " *"),
        ("def divide(a, b):\n    return a", " /"),
    ]
    rows = [case for group in data.values() for case in group] + protections
    codes = tokenize([s for prompt, key in rows for s in (prompt, prompt + key)])
    sequences = []
    for x, y in zip(codes[::2], codes[1::2], strict=True):
        if y[: len(x)] != x or len(y) <= len(x):
            raise ValueError("target boundary changed")
        sequences.append((x, y[len(x) :]))
    table = pieces(MODEL, BUILD, {y[0] for x, y in sequences})
    groups = {}
    idx = 0
    for name, group in data.items():
        groups[name] = []
        for p, k in group:
            token = sequences[idx][1][0]
            groups[name].append((p, token, table[token][1]))
            if single and name != "retention" and table[token][1] != k.encode():
                raise ValueError("expected a single Boolean token")
            idx += 1
    panel = Assessment.freeze(
        MODEL,
        BUILD,
        HEADER,
        groups,
        completion=Completion(tuple(k.encode() for _, k in rows[:idx]), 8, "line"),
        retention_domains=tuple(d for d, _, _ in retained),
        domain_minimums=(("python", 2), ("arithmetic", 2), ("logic", 2)),
    )
    source = Path("runs/changes-04/native/manifest.json")
    if (
        sha(source) != PIN
        or panel.original != ORIGINAL
        or sha(PROFILE)
        != "8c06420266f1c01a86e1c2780fe72f7d3b24b51e49c983c0635d610fcaa316f3"
    ):
        raise ValueError("changed source")
    spec = read(source)["fresh"]
    cases = spec["rows"]
    cal = Calibration(
        MODEL,
        tuple(p for p, _, _ in cases),
        HEADER,
        continuation=Continuation(spec["limit"], "line"),
    )
    enc = cal.encode(MODEL, BUILD)
    bank = PlanningBank(
        "synthetic",
        ORIGINAL,
        sha(PROFILE),
        enc[1 : 1 + len(cases)],
        4,
        time.time() + 3600,
        True,
        4,
        True,
    )
    verified = VerifiedPlanning(
        bank,
        1,
        cal,
        spec["inputs"],
        tuple(skill for _, skill, _ in cases),
        tuple(evidence(*r) for r in cases),
        (("python", 1), ("uppercase", 1)),
    )
    independent = Calibration(
        MODEL,
        tuple(p.format(word=w) for _, p, words in BANK for w in words.split()[1::3]),
        HEADER,
    )
    guards = sequences[idx:]
    if any(len(y) != 1 for _, y in guards):
        raise ValueError("guard split")
    proposal = sequences[: len(training)]
    design = {
        "model": ORIGINAL,
        "profile": bank.profile,
        "policy": verified.input_id(),
        "manifest": panel.manifest.hex(),
        "calibration": independent.input_id(independent.encode(MODEL, BUILD)),
        "groups": data,
        "guards": protections,
        "arms": ARMS,
        "budget": BUDGET,
        "rule": "All worker gates plus complete gains on repair and held-out in each context, no previous losses and at least one correct of each Boolean class per transfer template in each context. No promotion. One fit per arm.",
    }
    return design, panel, proposal, guards, bank, verified, independent


def deny(*args, **kwargs):
    raise EvidenceRejected("offline comparison cannot approve")


class OfflineWorker(CheckpointWorker):
    def _train(self, root, rows):
        # Diagnostic copy survives the normal cleanup, including native vetoes.
        try:
            return super()._train(root, rows)
        finally:
            for name in (
                "training.json",
                "guard_audit.json",
                "conversion.json",
                "candidate.gguf",
                "candidate.sha256",
                "selection.json",
                "fit.json",
            ):
                path = root / "fit" / name
                if path.exists():
                    shutil.copyfile(path, self.directory / name)


def run_arm(root, arm, design, panel, repairs, guards, bank, verified, independent, *, worker_type=OfflineWorker, verify=None, profile=PROFILE, budget=BUDGET):
    dest = root / arm
    dest.mkdir()
    if canonical(design) != (root / "design.json").read_bytes():
        raise ValueError("design drift")
    with open_release(
        dest / "journal",
        scope="synthetic",
        artifacts={ORIGINAL: MODEL},
        initial=ORIGINAL,
        slots=4096,
        concurrency=1,
        q8=True,
    ) as pair:
        d = Deployment(pair, "synthetic", mode="auto", training_deadline=design.get("training_deadline",600))
        for replay, group in ((False, repairs), (True, guards)):
            for x, y in group:
                d.collect(
                    Repair(
                        "synthetic",
                        time.time() + 2400,
                        len(x),
                        tuple(x + y),
                        True,
                        True,
                        True,
                        True,
                        replay_only=replay,
                    )
                )
        worker = worker_type(
            d,
            MODEL,
            dest,
            python=sys.executable,
            build=BUILD,
            profile=profile,
            budget=budget,
            batch_size=len(repairs),
            evaluate=deny,
            assessment=panel,
            calibration=independent,
            planning=bank,
            verified_planning=verified if (arm == "verified" if verify is None else verify) else None,
        )
        print(arm, "worker started", flush=True)
        try:
            worker.poll()
        except EvidenceRejected as exc:
            status = [type(exc).__name__, str(exc)]
        else:
            raise AssertionError("unexpected worker outcome")
        if (
            pair.active_digest != ORIGINAL
            or pair.release_generation != 1
            or sha(MODEL) != ORIGINAL
        ):
            raise ValueError("active model changed")
        (dest / "worker.json").write_bytes(
            canonical(
                {
                    "status": status,
                    "coverage": worker.last_verified_coverage,
                    "readiness": worker.last_readiness,
                    "planning": worker.last_planning,
                }
            )
        )
        print(arm, status, flush=True)


def run(root):
    design, panel, training, guard_pool, bank, verified, independent = setup()
    root.mkdir(parents=True)
    winners = scores(MODEL, training + guard_pool, BUILD)
    repairs = []
    guards = []
    for i, ((x, y), trace) in enumerate(
        zip(training + guard_pool, winners, strict=True)
    ):
        if trace[0][0] == trace[0][1]:
            guards.append((x, y))
        elif i < len(training):
            repairs.append((x, y))
    if not repairs or not guards:
        raise ValueError("no native repair or replay case")
    design.update(repairs=repairs, replay=guards)
    (root / "design.json").write_bytes(canonical(design))
    print("frozen", sha(root / "design.json"), len(repairs), len(guards), flush=True)
    for arm in ARMS:
        run_arm(root, arm, design, panel, repairs, guards, bank, verified, independent)
    subprocess.run([sys.executable, "experiments/routing_restart.py", root], check=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
