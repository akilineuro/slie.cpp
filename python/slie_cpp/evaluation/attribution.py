"""Offline diagnostics for exact line scores. No release or approval decisions."""


def validate_line(stream, limit):
    """Reject inconsistent native line captures before any grading."""
    ids, pieces, finish, text, stopped = stream
    if (
        not 1 <= len(ids) == len(pieces) <= limit
        or any(type(i) is not int or i < 0 for i in ids)
        or any(type(piece) is not bytes or b"\n" in piece for piece in pieces[:-1])
        or type(pieces[-1]) is not bytes
        or type(stopped) is not bool
        or finish not in (None, "length", "stop")
        or (finish == "length" and len(ids) != limit)
        or (finish == "stop" and pieces[-1])
        or (finish is None and (len(ids) == limit or b"\n" not in pieces[-1]))
        or stopped != (finish == "stop" or b"\n" in pieces[-1])
        or text != b"".join(pieces).partition(b"\n")[0]
    ):
        raise ValueError("inconsistent completion stream")


def line_result(stream, target, answer, limit):
    """Distinguish byte mismatch, termination and first-token mismatch."""
    validate_line(stream, limit)
    ids, pieces, _, text, stopped = stream
    first = (ids[0], pieces[0]) == target
    if not stopped:
        reason = "unterminated"
    elif text != answer:
        reason = (
            "outer_whitespace" if text.strip() == answer.strip() else "different_text"
        )
    elif not first:
        reason = "token_mismatch"
    else:
        reason = "exact"
    return {"first_token": first, "complete": reason == "exact", "reason": reason}


def loss_pattern(original, control, edited, isolated):
    """Report observed losses under matched interventions, without inferring necessity."""
    if not isolated or any(
        type(v) is not bool for v in (original, control, edited, *isolated.values())
    ):
        raise ValueError("expected boolean intervention results")
    if not original or edited:
        return None
    if not control:
        return "conversion_already_failed"
    failed = sorted(name for name, correct in isolated.items() if not correct)
    return "isolated:" + ",".join(failed) if failed else "joint_only"
