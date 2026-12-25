"""Native control for separating GGUF storage changes from learned edits."""

import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .evaluation.engine import sha


@contextmanager
def conversion_control(model, edits, build, scratch):
    """Use exactly the candidate tensor list with all numeric deltas set to zero.

    merge_internal_deltas verifies copied bytes and compares each emitted F32
    tensor against the decoded parent plus its delta before linking the output.
    """
    if not edits:
        raise ValueError("empty tensor selection")
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        folder = Path(tmp) / "zeros"
        folder.mkdir()
        for name, size in edits.items():
            if (
                type(name) is not str
                or not re.fullmatch(r"[a-z0-9_]+(?:[.][a-z0-9_]+)*[.]weight", name)
                or type(size) is not int
                or not 0 < size <= 32000000 * 4
                or size % 4
            ):
                raise ValueError("invalid edit descriptor")
            with (folder / (name + ".bin")).open("xb") as f:
                f.truncate(size)
        dest = Path(tmp) / "control.gguf"
        digest = subprocess.check_output(
            [build / "slie-attention-weights", model, folder, dest, "--internal"],
            text=True,
        ).strip()
        if sha(dest) != digest:
            raise ValueError("conversion control digest mismatch")
        yield dest, digest


def breakdown(parent, control, edited):
    """Attribute observed changes on teacher-forced, parent-correct decisions."""
    import math
    from statistics import fmean

    conversion_nll = []
    edit_nll = []
    shared = introduced = recovered = different_wrong = 0
    for a, b, c in zip(parent, control, edited, strict=True):
        if len(a) != 1 or len(b) != 1 or len(c) != 1:
            raise ValueError("expected one protected decision per prefix")
        ((target, winner, base_nll),) = a
        ((baseline, converted, control_nll),) = b
        ((final, learned, post_nll),) = c
        if (
            not target == winner == baseline == final
            or any(
                type(t) is not int or not 0 <= t < 2**32
                for t in (target, winner, baseline, converted, final, learned)
            )
            or any(
                not math.isfinite(v) or v < 0 for v in (base_nll, control_nll, post_nll)
            )
        ):
            raise ValueError("misaligned or invalid guard scores")
        shared += int(converted != target and learned != target)
        different_wrong += int(
            converted != target and learned != target and learned != converted
        )
        introduced += int(converted == target and learned != target)
        recovered += int(converted != target and learned == target)
        conversion_nll.append(control_nll - base_nll)
        edit_nll.append(post_nll - control_nll)
    if not conversion_nll:
        raise ValueError("missing guards")
    return {
        "count": len(conversion_nll),
        "wrong_in_both": shared,
        "different_wrong_winners": different_wrong,
        "wrong_only_after_edit": introduced,
        "restored_after_edit": recovered,
        "conversion_mean_nll_delta": fmean(conversion_nll),
        "edit_mean_nll_delta": fmean(edit_nll),
    }


def audit_export(model, candidate, rows, build, edits, scratch):
    """Measure a matched conversion control without changing any guard vote."""
    from .guard_audit import compare_groups, scores

    guards = [r for r in rows if "guard" in r]
    seq = [(r["x"], [r["target"]]) for r in guards]
    parent_id = sha(model)
    candidate_id = sha(candidate)
    base = scores(model, seq, build)
    final = scores(candidate, seq, build)
    report = compare_groups(guards, base, final)
    with conversion_control(model, edits, build, scratch) as (path, control_id):
        control = scores(path, seq, build)
        if (
            sha(path) != control_id
            or sha(model) != parent_id
            or sha(candidate) != candidate_id
        ):
            raise ValueError("checkpoint changed during conversion audit")
    groups = {}
    for kind in report:
        indices = [i for i, r in enumerate(guards) if r["guard"] == kind]
        groups[kind] = breakdown(
            *[[records[i] for i in indices] for records in (base, control, final)]
        )
    return report, {
        "parent": parent_id,
        "candidate": candidate_id,
        "control": control_id,
        "groups": groups,
    }


def validate_evidence(data, parent, candidate, rows, report):
    """Only aggregate evidence bound to this attempt may leave the fit directory."""
    import math
    from collections import Counter

    counts = Counter(r["guard"] for r in rows if "guard" in r)
    if (
        not counts
        or type(data) is not dict
        or set(data) != {"parent", "candidate", "control", "groups"}
        or data["parent"] != parent
        or data["candidate"] != candidate
        or type(data["control"]) is not str
        or not re.fullmatch("[0-9a-f]{64}", data["control"])
        or type(data["groups"]) is not dict
        or set(data["groups"]) != set(counts)
        or set(report) != set(counts)
    ):
        raise ValueError("unbound conversion evidence")
    integers = {
        "count",
        "wrong_in_both",
        "different_wrong_winners",
        "wrong_only_after_edit",
        "restored_after_edit",
    }
    means = {"conversion_mean_nll_delta", "edit_mean_nll_delta"}
    for k, n in counts.items():
        row = data["groups"][k]
        vote = report[k]
        if (
            type(row) is not dict
            or set(row) != integers | means
            or any(type(row[i]) is not int or not 0 <= row[i] <= n for i in integers)
            or any(
                type(row[i]) not in (int, float) or not math.isfinite(row[i])
                for i in means
            )
            or row["count"] != n
            or vote["count"] != n
            or row["different_wrong_winners"] > row["wrong_in_both"]
            or row["wrong_in_both"] + row["wrong_only_after_edit"] != len(vote["lost"])
            or len(vote["lost"]) + row["restored_after_edit"] > n
            or not math.isclose(
                sum(row[i] for i in means), vote["mean_nll_increase"], abs_tol=1e-9
            )
        ):
            raise ValueError("inconsistent conversion evidence")
