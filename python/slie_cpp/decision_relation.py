"""Offline diagnostic on two host-paired, already authorized training sequences."""

from .guard_audit import scores


def bind(records, rows):
    """Locate the first differing target and verify the full expansion in order."""
    if len(records) != 2 or records[0].scope != records[1].scope:
        raise ValueError("expected a same-scope pair")
    roots = set()
    answers = []
    offset = 0
    for record in records:
        roots.add(record.ids[: record.first])
        answer = record.ids[record.first :]
        answers.append(answer)
        part = rows[offset : offset + len(answer)]
        if len(part) != len(answer) or not answer:
            raise ValueError("missing expansion")
        for i, row in enumerate(part):
            if (
                row["x"] != list(record.ids[: record.first + i])
                or row["target"] != answer[i]
                or type(row["repair"]) is not bool
                or (not row["repair"] and row.get("guard") != "confidence")
            ):
                raise ValueError("unbound decision")
        if record.replay_only != all(not r["repair"] for r in part):
            raise ValueError("role mismatch")
        offset += len(answer)
    if offset != len(rows) or len(roots) != 2:
        raise ValueError("ambiguous pair")
    for i, (a, b) in enumerate(zip(*answers)):
        if a != b:
            return i, i + len(answers[0])
    raise ValueError("no contrasting decision")


def measure(model, build, records, rows, authorize):
    """Report preference in both directions. Never provide training labels or votes."""
    authorize()
    indices = bind(records, rows)
    seq = []
    for i, j in (indices, indices[::-1]):
        seq.extend((rows[i]["x"], [rows[k]["target"]]) for k in (i, j))
    report = {
        "positions": [i + 1 for i in indices],
        "repairs": [rows[i]["repair"] for i in indices],
    }
    for serial in (False, True):
        authorize()
        traces = scores(model, seq, build, serial=serial)
        authorize()
        margins = []
        for index, own, other in zip(indices, traces[::2], traces[1::2], strict=True):
            target, winner, nll = own[0]
            if winner != other[0][1] or (target != winner) != rows[index]["repair"]:
                raise PermissionError("unstable decision")
            margins.append(other[0][2] - nll)
        report["serial" if serial else "batch"] = {
            "own_minus_other_logp": margins,
            "sum": sum(margins),
            "both_preferred": min(margins) > 0,
        }
    return report
