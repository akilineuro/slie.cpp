"""Synthetic policy evidence tests only. No rollout outside this temporary fixture."""
from dataclasses import replace
from pathlib import Path
import tempfile
import time

from final_down_serving import Engine, recipes, trainer, model, xor, union, base
from slie_cpp.deployment import Deployment, LearningWorker, Repair, Evidence, EvidenceRejected

scope = "ffn-test"
deadline = time.time()+600


def synthetic(c):
    return Evidence(c.digest, c.parent, scope, deadline, 4, 1, .2, 6, 0, 0., 10,
                    1<<30, True, True, 1, 1, 0, 0)


def prepare(d, known, payload):
    replay = []
    for row in payload.decode().splitlines():
        kind, arg, *raw = row.split()
        ids = tuple(map(int, raw))
        if kind == "keep":
            # The trusted fixture supplies a terminal placeholder. Only the
            # prefixes before each replay target enter the FFN constraint.
            if row not in known:
                known[row] = d.collect(Repair(scope, deadline, int(arg), ids+(0,),
                                              True, True, True, True, replay_only=True))
            replay.append(known[row])
        else:
            repair = Repair(scope, deadline, len(ids), ids+(int(arg),), True, True, True, True)
    return replay, repair


def exercise(engine, root):
    d = Deployment(engine, scope, mode="assisted", canary_every=2, min_canaries=1,
                   max_p95_ms=60000)
    known = {}

    def drain():
        for _ in range(100):
            if not d.workers[0].requests:
                return
            for e in d.tick():
                out[e.id] += e.piece
        raise AssertionError("stalled")

    out = {}
    for cycle, payload in enumerate(recipes()):
        replay, repair = prepare(d, known, payload)
        worker = LearningWorker(d, trainer, model, root, synthetic,
                                replay_keys=replay, final_down_seed=42+cycle)
        candidate, evidence = worker.on_verified(repair)
        assert candidate.final_down and d.stats()["version"] == (parent if cycle else base)
        try:
            d.stage(candidate, replace(evidence, lost_cases=1), approved=True)
        except EvidenceRejected:
            pass
        else:
            raise AssertionError("lost case accepted")
        try:
            d.stage(candidate, evidence)
        except PermissionError:
            pass
        else:
            raise AssertionError("missing approval accepted")
        d.stage(candidate, evidence, approved=True)
        canary = d.submit(union if cycle else xor, 8)
        out[canary] = b""
        drain()
        assert d.stats()["version"] == candidate.digest
        assert out[canary].split(b"\n")[0] == (b" rx | tx" if cycle else b" incoming_mask ^ outgoing_mask")
        if not cycle:
            parent = candidate.digest
    pinned = d.submit(union, 8)
    out[pinned] = b""
    for _ in range(10):
        for e in d.tick():
            out[e.id] += e.piece
        if out[pinned]:
            break
    assert out[pinned] and pinned in d.workers[0].requests
    d.incident(candidate.digest)
    assert d.stats()["version"] == parent
    restored = d.submit(union, 8)
    out[restored] = b""
    drain()
    assert out[pinned].startswith(b" rx | tx\n") and out[restored].startswith(b" rx & tx\n")
    print("Two guarded fits, failed evidence, assisted approvals, canaries and pinned rollback passed")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp, Engine(model, slots=512, q8=False) as engine:
        exercise(engine, Path(tmp))
