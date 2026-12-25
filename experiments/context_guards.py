"""One offline comparison on synthetic, independently checked pointwise functions."""
from dataclasses import replace
from functools import partial
from pathlib import Path
import json
import sys

from experiments.restore_worker import Trial, HEADER, MODEL, BUILD, ORIGINAL, FACTOR_BYTES
from experiments.routing_compare import canonical, prepare_panel, run_arm, scores, sha, PROFILE
from slie_cpp.bit_witness import check
from slie_cpp.calibration import Calibration, Continuation

ARMS = ("pairs", "extended")


def examples():
    # Every function is paired with its contrast. All inputs are nonnegative.
    rows = []
    for i, name in enumerate(("larch", "sorrel", "basil", "anise", "tulip", "clover", "lilac", "mallow")):
        for op in ("&", "|"):
            if i < 2:
                condition = "both bits are set" if op == "&" else "one or both bits are set"
            elif i < 6:
                condition = "neither bit is zero" if op == "&" else "at most one bit is zero"
            else:
                condition = "the count of zeros is 0" if op == "&" else "the count of zeros is below 2"
            desc = f"For each bit position, output 1 iff {condition}, else 0."
            prompt = f'def {name}(a: int, b: int):\n    """{desc}"""\n    return a'
            rows.append((prompt, f" {op} b"))
    return rows[:8], rows[8:]


def verdict(key, raw):
    if key not in (" & b", " | b"):
        raise ValueError("unexpected operator")
    return check((key.strip()[0], None, "a", "b"), b"a" + raw)


def probe(root):
    root.mkdir()
    tasks, fresh = examples()
    if sha(MODEL) != ORIGINAL:
        raise ValueError("wrong parent")
    for _, key in tasks + fresh:
        if verdict(key, key.encode()+b"\n").status != "equivalent":
            raise ValueError("bad key")
    protocol = dict(model=ORIGINAL, tasks=tasks, transfer=fresh, arms=ARMS,
                    rule="Use only witnessed opening errors and verified replay. Require both keys, "
                         "a witnessed error and a prior success. Protect matched pairs in both arms. "
                         "Reserve extra slots for every verified single-context success in the second. "
                         "One attempt each. Require all worker checks, gains without losses in both "
                         "contexts, both labels in each transfer wording and no deployment.")
    (root/"protocol.json").write_bytes(canonical(protocol))
    cal = Calibration(MODEL, tuple(p for p,_ in tasks), HEADER, continuation=Continuation(16,"line"))
    captured = cal.capture(MODEL,cal.encode(MODEL,BUILD))
    if captured["cached"] != captured["header"]:
        raise ValueError("cache drift")
    results = {}
    for mode in ("plain", "cached"):
        grades = []
        for (_,key), record in zip(tasks, captured[mode], strict=True):
            raw = b"".join(record.pieces)
            result = verdict(key, raw if record.stopped else b"")
            grades.append(dict(status=result.status, witness=result.witness))
        results[mode] = grades
    (root/"roles.json").write_bytes(canonical(results))
    print({k:[g["status"] for g in v] for k,v in results.items()}, flush=True)
    return results


PROTOCOL = "04b46943b82bb3e5ad387db7310c9f4d035e6fa88347810ca61e269e41c2a800"
ROLES = "78e1a62a55218fe671802aa12c1bb03f88b98115860be4f1b48a80ded5115673"


def setup(root):
    if (sha(root/"protocol.json") != PROTOCOL or sha(root/"roles.json") != ROLES
            or sha(MODEL) != ORIGINAL):
        raise ValueError("preflight drift")
    roles = json.loads((root/"roles.json").read_bytes())
    tasks, fresh = examples()
    design, panel, train, extra, bank, policy, independent = prepare_panel(tasks, fresh, single=False)
    batch = [(x,y[:1]) for x,y in train] + extra
    normal, serial = (scores(MODEL,batch,BUILD,serial=s) for s in (False,True))
    repairs, guards = [], []
    for i, (item, first, second) in enumerate(zip(batch, normal, serial, strict=True)):
        if first[0][:2] != second[0][:2]:
            raise ValueError("native schedules disagree")
        correct = first[0][0] == first[0][1]
        if i < len(train):
            result = roles["plain"][i]
            if result["status"] != ("equivalent" if correct else "wrong"):
                raise ValueError("unverified opening")
            if not correct:
                x,y,expected,observed = result["witness"]
                if expected == observed or expected != (x & y if tasks[i][1]==" & b" else x | y):
                    raise ValueError("invalid counterexample")
                repairs.append(item)
        if correct:
            guards.append(item)
    if not 0 < len(repairs) < len(train) or len({y[0] for _,y in repairs}) != 2:
        raise ValueError("missing contrast or prior success")
    paired = replace(policy, paired_contexts=True)
    reserved = (tuple(panel.encoded[1:]) + tuple(independent.encode(MODEL,BUILD)[1:]) +
                tuple(tuple(x) for x, _ in guards))
    extended, report = paired.cover_single_contexts(MODEL,PROFILE,BUILD,lambda:True,
        reserved=reserved, scope="synthetic", generation=1, max_decisions=12)
    if extended is None or not extended.single_context_slots:
        raise ValueError(report)
    policies = dict(pairs=paired, extended=extended)
    del design["policy"]
    design.update(protocol=PROTOCOL, roles=ROLES, arms=ARMS, preflight=report,
                  policies={name: rule.input_id() for name,rule in policies.items()},
                  repairs=repairs, replay=guards, factor_bytes=FACTOR_BYTES,
                  rule=json.loads((root/"protocol.json").read_bytes())["rule"])
    return design, panel, policies, independent


def run(root):
    design, panel, policies, independent = setup(root)
    with (root/"design.json").open("xb") as f:
        f.write(canonical(design))
    print("frozen", sha(root/"design.json"), design["preflight"],flush=True)
    for arm, policy in policies.items():
        factory = partial(Trial, factor_bytes=FACTOR_BYTES, restore_confidence=True)
        run_arm(root, arm, design, panel, design["repairs"], design["replay"],
                policy.bank, policy, independent, worker_type=factory, verify=True)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[2] == "--fit":
        run(Path(sys.argv[1]))
    elif len(sys.argv) == 2:
        probe(Path(sys.argv[1]))
    else:
        raise SystemExit("expected output directory and optional --fit")
