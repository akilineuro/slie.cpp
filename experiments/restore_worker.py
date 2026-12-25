"""Frozen offline test of first-step confidence restoration on new synthetic inputs."""
import ast
from dataclasses import replace
import json
import operator
from pathlib import Path
import sys

from experiments.domain_trial import HEADER
from experiments.paired_worker import BUILD, MODEL, ORIGINAL, FACTOR_BYTES
from experiments.routing_compare import OfflineWorker, canonical, prepare_panel, run_arm, scores, sha
from slie_cpp.calibration import Calibration, Continuation


def direct_examples():
    rows = []
    for i, name in enumerate(("amber", "brass", "coral", "denim", "flint", "granite", "ivory", "jade")):
        for reverse, sign in ((False, "<"), (True, ">")):
            order = "descending" if reverse else "ascending"
            desc = f"Does left come strictly before right in {order} order? Return False for ties."
            if i >= 6:
                ranking = "largest" if reverse else "smallest"
                desc = f"Sort integers {ranking} first. Should left precede right? Exclude ties."
            prompt = f'def {name}(left: int, right: int):\n    """{desc}"""\n    return left'
            rows.append((prompt, f" {sign} right"))
    return rows[:8], rows[8:]


def examples():
    # Independently vary the direction of sorting and the argument in first place.
    rows = []
    for i, name in enumerate(("beryl", "opal", "jasper", "topaz")):
        for swapped in (False, True):
            first, second = ("right", "left") if swapped else ("left", "right")
            for descending in (False, True):
                order = "descending" if descending else "ascending"
                desc = f"In {order} order, does {first} come before {second}? Ties are False."
                if i == 3:
                    lead = "larger" if descending else "smaller"
                    desc = f"Rank the {lead} integer first. Is {first} ahead of {second}? Exclude ties."
                prompt = f'def {name}(left: int, right: int):\n    """{desc}"""\n    return left'
                answer = " > right" if swapped != descending else " < right"
                rows.append((prompt, answer))
    return rows[:8], rows[8:]


def ordering(i):
    return bool(i % 2), bool((i // 2) % 2)


def classify(raw, reverse, swapped=False):
    # Only one comparison of the named integer arguments is in scope.
    # One representative per total order suffices for this restricted syntax.
    funcs = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt,
             ast.GtE: operator.ge, ast.Eq: operator.eq, ast.NotEq: operator.ne}
    if not raw or len(raw) > 256 or not raw.isascii() or "#" in raw:
        return "unknown"
    try:
        expr = ast.parse("left" + raw, mode="eval").body
    except (ValueError, SyntaxError, RecursionError):
        return "unknown"
    if (not isinstance(expr, ast.Compare) or len(expr.ops) != 1
            or type(expr.ops[0]) not in funcs or not isinstance(expr.left, ast.Name)
            or expr.left.id != "left" or not isinstance(expr.comparators[0], ast.Name)
            or expr.comparators[0].id != "right"):
        return "unknown"
    for a,b in ((-1,1), (2,2), (4,0)):
        correct = a != b and sorted((a,b), reverse=reverse)[0] == (b if swapped else a)
        if funcs[type(expr.ops[0])](a,b) != correct:
            return "wrong"
    return "equivalent"


class Trial(OfflineWorker):
    def _train(self, root, rows):
        try:
            return super()._train(root, rows)
        finally:
            path = root / "fit" / "fit_rejected.json"
            if path.exists():
                report = json.loads(path.read_bytes())
                reduced = [{k: v for k,v in step.items() if k != "margins"}
                           for step in report["history"]]
                (self.directory / "rejection.json").write_bytes(canonical(reduced))


def run(root):
    root.mkdir()
    tasks, fresh = examples()
    if sha(MODEL) != ORIGINAL:
        raise ValueError("original changed")
    for i, (_, answer) in enumerate(tasks + fresh):
        if classify(answer, *ordering(i)) != "equivalent":
            raise ValueError("invalid key")
    protocol = dict(model=ORIGINAL, training=tasks, transfer=fresh, arms=["ordinary","restore"],
                    rule="Require explicit counterexamples, correct replay and both labels in training. "
                         "One fit per policy. All worker gates, complete gains and no losses in both "
                         "contexts, correct examples of both labels in each transfer wording. No release.")
    (root / "protocol.json").write_bytes(canonical(protocol))
    bank = Calibration(MODEL, tuple(p for p,_ in tasks), HEADER,
                       continuation=Continuation(16, "line"))
    out = bank.capture(MODEL, bank.encode(MODEL, BUILD))
    if out["cached"] != out["header"]:
        raise ValueError("cache mismatch")
    roles = {mode: [classify(b"".join(r.pieces).decode().rstrip("\n"), *ordering(i))
                    if r.stopped else "unknown" for i,r in enumerate(out[mode])]
             for mode in ("plain","cached")}
    (root / "roles.json").write_bytes(canonical(roles))
    print(roles, flush=True)
    chosen = [i for i,v in enumerate(roles["plain"]) if v != "unknown"]
    labels = {tasks[i][1] for i in chosen}
    if len(labels) != 2 or not {"wrong","equivalent"}.issubset(roles["plain"]):
        raise ValueError("insufficient contrast")
    design, panel, training, extra, bank, policy, calibration = prepare_panel(
        [tasks[i] for i in chosen], fresh, single=False)
    policy = replace(policy, paired_contexts=True)
    batch = [(x,y[:1]) for x,y in training] + extra
    base = scores(MODEL, batch, BUILD)
    serial = scores(MODEL, batch, BUILD, serial=True)
    repairs, guards = [], []
    for j, (item, row, other) in enumerate(zip(batch,base,serial,strict=True)):
        correct = row[0][0] == row[0][1]
        if row[0][:2] != other[0][:2]:
            raise ValueError("schedule mismatch")
        if j < len(chosen) and correct != (roles["plain"][chosen[j]] == "equivalent"):
            raise ValueError("opening does not identify the semantic error")
        if correct:
            guards.append(item)
        elif j < len(chosen):
            repairs.append(item)
    if not repairs or not guards or sha(MODEL) != ORIGINAL:
        raise ValueError("missing repair or prior skill")
    design.update(protocol, policy=policy.input_id(), repairs=repairs, replay=guards,
                  factor_bytes=FACTOR_BYTES, guard_rows=bank.limit)
    (root/"design.json").write_bytes(canonical(design))
    print("frozen",sha(root/"design.json"),len(repairs),len(guards),flush=True)
    from functools import partial
    for arm in protocol["arms"]:
        factory = partial(Trial, factor_bytes=FACTOR_BYTES, restore_confidence=arm=="restore")
        run_arm(root, arm, design, panel, repairs, guards, bank, policy,
                calibration, worker_type=factory, verify=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
