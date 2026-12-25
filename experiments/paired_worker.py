"""One frozen offline worker attempt per planning policy. No approval path."""
from dataclasses import replace
from pathlib import Path
import json
import sys

from experiments.routing_compare import (
    BUILD, MODEL, ORIGINAL, OfflineWorker, canonical, prepare_panel, run_arm, scores, sha,
)

ARMS = ("plain", "paired")
FACTOR_BYTES = 128 * 1024**2


def examples():
    # Each positive and negative pair shares its left set and function name.
    rows = []
    for i, (name, letters) in enumerate(zip(
        ("cypress", "rowan", "almond", "fir", "elm", "willow", "holly", "juniper"),
        ("abcd", "efgh", "ijkl", "mnop", "qrst", "uvwx", "yzab", "cdef"), strict=True
    )):
        a, b, c, d = letters
        for overlap in (False, True):
            left = (a, b)
            shared = left[i % 2]
            right = (c, shared if overlap else d)
            if i % 4 >= 2:
                right = right[::-1]
            result = set(left).isdisjoint(right)
            if result != all(x != y for x in left for y in right):
                raise ValueError("independent key mismatch")
            x, y = ("{" + ", ".join(map(repr, z)) + "}" for z in (left, right))
            text = (f"Return whether {x} and {y} are disjoint." if i < 6
                    else f"Do {x} and {y} have no elements in common?")
            rows.append((f'def {name}():\n    """{text}"""\n    return', f" {result}"))
    return rows[:8], rows[8:]


def setup():
    design, panel, training, extra, bank, plain, calibration = prepare_panel(*examples())
    policies = dict(plain=plain, paired=replace(plain, paired_contexts=True))
    del design["policy"]
    design.update(arms=ARMS, policies={k: v.input_id() for k,v in policies.items()},
                  factor_bytes=FACTOR_BYTES, guard_rows=bank.limit,
                  second_skill="Python suffix checks only after a qualified first skill")
    return design, panel, training, extra, bank, policies, calibration


class BoundedWorker(OfflineWorker):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs, factor_bytes=FACTOR_BYTES)

    def _train(self, root, rows):
        try:
            return super()._train(root, rows)
        finally:
            # Keep aggregate diagnostics only for a fit that exported nothing.
            path = root / "fit" / "fit_rejected.json"
            if path.is_file():
                history = json.loads(path.read_text())["history"]
                summary = [{k: h[k] for k in ("step", "eligible", "protection", "loss")}
                           for h in history]
                (self.directory / "rejection.json").write_bytes(canonical(summary))


def run(root):
    root.mkdir()
    design, panel, training, extra, bank, policies, calibration = setup()
    if sha(MODEL) != ORIGINAL:
        raise ValueError("wrong source")
    (root / "protocol.json").write_bytes(canonical(design))
    batch = training + extra
    traces = scores(MODEL, batch, BUILD)
    single = scores(MODEL, batch, BUILD, serial=True)
    if any(a[0][:2] != b[0][:2] for a,b in zip(traces, single, strict=True)):
        # Scheduling can change NLL slightly. Require the same discrete decisions.
        raise ValueError("native schedules disagree")
    repairs, guards = [], []
    for i, ((x, y), trace) in enumerate(zip(batch, traces, strict=True)):
        if len(y) != 1:
            raise ValueError("not a single opening decision")
        if trace[0][0] == trace[0][1]:
            guards.append((x, y))
        elif i < len(training):
            repairs.append((x, y))
    if not repairs or not guards:
        raise ValueError("missing repair or replay")
    design.update(repairs=repairs, replay=guards)
    (root / "design.json").write_bytes(canonical(design))
    print("frozen", sha(root / "design.json"), len(repairs), len(guards), flush=True)
    for arm in ARMS:
        run_arm(root, arm, design, panel, repairs, guards, bank, policies[arm],
                calibration, worker_type=BoundedWorker, verify=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
