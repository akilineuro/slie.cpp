"""Score protected sequences with SLIE's native inference precision before and after export."""

import math
import subprocess
from statistics import fmean


def scores(path, seq, build, *, serial=False, q8=True, preview=None, margins=False):
    if not seq or any(not x or not y for x, y in seq):
        raise ValueError("missing scoring decisions")
    out = subprocess.check_output(
        [
            build / "slie",
            "score",
            path,
            "--batch-ids",
            "--details",
            *(["--margins"] if margins else []),
            *(["--q8"] if q8 else []),
            *(["--serial"] if serial else []),
            *(["--preview-deltas"] if preview is not None else []),
        ],
        input=(preview or "") + "".join(" ".join(map(str, [len(x), *x, *y])) + "\n" for x, y in seq),
        text=True,
    )
    records = [[] for _ in seq]
    for line in out.splitlines()[1:]:
        parts = line.split()
        if len(parts) != (6 if margins else 5):
            raise ValueError("invalid native columns")
        i, pos, t, p, nll = parts[:5]
        i = int(i)
        if (
            not 0 <= i < len(seq)
            or int(pos) != len(seq[i][0]) + len(records[i])
            or not math.isfinite(float(nll))
            or float(nll) < 0
        ):
            raise ValueError("invalid native score")
        item = (int(t), int(p), float(nll))
        if margins:
            gap = float(parts[5])
            if not math.isfinite(gap) or (gap != 0 and (gap > 0) != (item[0] == item[1])):
                raise ValueError("inconsistent native margin")
            item += (gap,)
        records[i].append(item)
    if any(
        [item[0] for item in rec] != y for (_, y), rec in zip(seq, records, strict=True)
    ):
        raise ValueError("incomplete scoring")
    return records


def guard_passed(losses, mean_nll_increase):
    return not losses and mean_nll_increase <= 0.02


def compare(base, candidate):
    if not base or len(base) != len(candidate):
        raise ValueError("incomplete guard audit")
    changes = []
    losses = []
    for i, (before, after) in enumerate(zip(base, candidate, strict=True)):
        if (
            not before
            or [a for a, _, _ in before] != [a for a, _, _ in after]
            or any(a != p for a, p, _ in before)
        ):
            raise ValueError("guard is not verified on the base checkpoint")
        if any(a != p for a, p, _ in after):
            losses.append(i)
        changes.append(fmean(v for _, _, v in after) - fmean(v for _, _, v in before))
    return {
        "count": len(changes),
        "lost": losses,
        "mean_nll_increase": fmean(changes),
        "worst_increase": max(changes),
        "passed": guard_passed(losses, fmean(changes)),
    }


def audit(model, candidate, rows, build, *, authorize=None):
    """Veto if either CPU Q8 schedule loses guards or breaches the group NLL limit."""
    guards = [r for r in rows if "guard" in r]
    seq = [(r["x"], [r["target"]]) for r in guards]

    def read(path, serial):
        if authorize:
            authorize()
        return scores(path, seq, build, serial=serial)

    reports = []
    for serial in (False, True):
        base = read(model, serial)
        edit = read(candidate, serial)
        reports.append(compare_groups(guards, base, edit))
    if authorize:
        authorize()
    # Preserve the existing group threshold independently on both schedules.
    batch, single = reports
    for kind, vote in batch.items():
        other = single[kind]
        vote["lost"] = sorted(set(vote["lost"]) | set(other["lost"]))
        for metric in ("mean_nll_increase", "worst_increase"):
            vote[metric] = max(vote[metric], other[metric])
        vote["passed"] = guard_passed(vote["lost"], vote["mean_nll_increase"])
    return batch


def compare_groups(guards, base, edit):
    if len(guards) != len(base) or len(base) != len(edit):
        raise ValueError("guard score count mismatch")
    report = {}
    for kind in sorted({r["guard"] for r in guards}):
        ids = [i for i, r in enumerate(guards) if r["guard"] == kind]
        report[kind] = compare([base[i] for i in ids], [edit[i] for i in ids])
    return report


def verified_decisions(model, sequences, kind, build):
    """Expand only approved sequences that the native model reproduces in full.

    Include a stop token in the caller's expected sequence when testing stopping.
    Return source indices so a host can record its own provenance.
    """
    if kind not in ("behavior", "confidence", "isolate"):
        raise ValueError("unknown guard type")
    verified = []
    for index, ((context, expected), record) in enumerate(
        zip(sequences, scores(model, sequences, build), strict=True)
    ):
        if all(t == p for t, p, _ in record):
            rows = [
                {
                    "x": context + expected[:pos],
                    "target": t,
                    "repair": False,
                    "guard": kind,
                }
                for pos, t in enumerate(expected)
            ]
            verified.append((index, rows))
    return verified


def native_decisions(model, items, build):
    """Bind approved single-token targets to Q8 behavior before any gradient scan."""
    if not items or any(set(row) != {"x", "target"} for row in items):
        raise ValueError("expected approved token decisions")
    records = scores(model, [(row["x"], [row["target"]]) for row in items], build)
    rows = []
    for item, record in zip(items, records, strict=True):
        ((target, winner, _),) = record
        if target != item["target"]:
            raise ValueError("mismatched native target")
        # Unmarked guards preserve the debugger winner, which can differ from Q8.
        if winner == target:
            rows.append(dict(item, repair=False, guard="behavior"))
        else:
            rows.append(dict(item, repair=True))
    return rows


def native_guard_gaps(model, rows, build):
    """Measure the Q8 lead over a disagreeing debugger winner, in both schedules."""
    conflicts = []
    for i, row in enumerate(rows):
        if "guard" not in row:
            continue
        if row["repair"] or type(row.get("winner")) is not int or row["winner"] < 0:
            raise ValueError("missing debugger guard winner")
        if row["target"] != row["winner"]:
            conflicts.append(i)
    if not conflicts:
        return {}
    queries = [(rows[i]["x"], [rows[i][key]]) for i in conflicts for key in ("target","winner")]
    result = {}
    for serial in (False, True):
        traces = scores(model, queries, build, serial=serial)
        for i, left, right in zip(conflicts, traces[::2], traces[1::2], strict=True):
            ((target, winner, cost),), ((rival, other, alt),) = left, right
            if (target != rows[i]["target"] or rival != rows[i]["winner"]
                    or target != winner or other != target or not math.isfinite(alt-cost)
                    or alt < cost):
                raise ValueError("unconfirmed native guard winner")
            # NLL(rival) - NLL(target) cancels the shared normalizer.
            result[i] = min(result.get(i, math.inf), alt-cost)
    return result
