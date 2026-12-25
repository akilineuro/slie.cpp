"""Matched instructions for operator-approved, independent exact-answer panels."""

from dataclasses import dataclass, field

from ..secret_exclusion import excluded


@dataclass(frozen=True)
class InstructionPair:
    """Group-local indices and a shared literal input, never sent to the optimizer."""

    control: int  # retention
    challenge: int  # held_out
    operand: str = field(repr=False)


def validate_indices(indices, complete, panels):
    if not complete or type(indices) is not list or not indices:
        raise ValueError("instruction pairs require complete answers")
    for groups in panels.values():
        if type(groups) is not dict or any(
            type(groups.get(name)) is not list for name in ("retention", "held_out")
        ):
            raise ValueError("missing instruction groups")
        used = (set(), set())
        for pair in indices:
            if type(pair) is not list or len(pair) != 2:
                raise ValueError("invalid instruction pair")
            for i, name in enumerate(("retention", "held_out")):
                row = pair[i]
                if type(row) is not int or not 0 <= row < len(groups[name]) or row in used[i]:
                    raise ValueError("invalid or reused instruction index")
                used[i].add(row)


def _single_input(prompt, operand):
    # "12" in "123" does not identify the same input. Also reject overlapping
    # occurrences, which str.count would treat as a single match.
    start = prompt.find(operand)
    end = start + len(operand)
    return (
        start >= 0 and start == prompt.rfind(operand)
        and not (start and operand[0].isalnum() and prompt[start-1].isalnum())
        and not (end < len(prompt) and operand[-1].isalnum() and prompt[end].isalnum())
    )


def bind(pairs, targets, prompts, completion):
    if type(pairs) is not tuple or any(type(p) is not InstructionPair for p in pairs):
        raise ValueError("expected frozen instruction pairs")
    groups = {
        name: [i for i, row in enumerate(targets) if row[0] == name]
        for name in ("retention", "held_out", "repair")
    }
    indices = [[p.control, p.challenge] for p in pairs]
    validate_indices(indices, completion is not None, {"plain": groups})
    if len(completion.answers) != len(targets):
        raise ValueError("missing instruction answers")
    for p in pairs:
        a = groups["retention"][p.control]
        b = groups["held_out"][p.challenge]
        x = p.operand
        if (
            type(x) is not str or not x.strip() or "\0" in x
            or any(not _single_input(prompts[i], x) for i in (a, b))
            or any(x in prompts[i] for i in groups["repair"])
            or any(excluded(prompts[i], completion.answers[i]) for i in (a, b))
            or prompts[a] == prompts[b]
            or completion.answers[a] == completion.answers[b]
        ):
            raise ValueError("expected independent matched inputs with distinct instructions and answers")
    return indices


def readiness(pairs, groups):
    rows = [(groups["retention"][p.control], groups["held_out"][p.challenge]) for p in pairs]
    if any(type(value) is not bool for row in rows for value in row):
        raise ValueError("invalid instruction reference")
    return {
        "count": len(rows),
        "control_correct": sum(a for a, _ in rows),
        "challenge_incorrect": sum(not b for _, b in rows),
    }


def summarize(indices, groups):
    rows = [(groups["retention"][a], groups["held_out"][b]) for a, b in indices]
    if any(type(r) is not list or len(r) != 2 or any(type(v) is not bool for v in r)
           for pair in rows for r in pair):
        raise ValueError("invalid matched decisions")
    return {
        "count": len(rows),
        "eligible": sum(a[0] and not b[0] for a, b in rows),
        "control_correct": sum(a[1] for a, _ in rows),
        "challenge_correct": sum(b[1] for _, b in rows),
        "both_correct": sum(a[1] and b[1] for a, b in rows),
    }


def passed(stats):
    return stats["count"] == stats["eligible"] == stats["both_correct"] > 0


def ready(evidence, n):
    if type(evidence) is not dict or set(evidence) != {"original", "parent"}:
        raise ValueError("missing instruction references")
    ok = True
    for modes in evidence.values():
        if type(modes) is not dict or set(modes) != {"plain", "catalog"}:
            raise ValueError("missing instruction contexts")
        for stats in modes.values():
            if (type(stats) is not dict or set(stats) != {"count", "control_correct", "challenge_incorrect"}
                    or stats["count"] != n
                    or any(type(v) is not int or not 0 <= v <= n for v in stats.values())):
                raise ValueError("invalid instruction counts")
            ok &= stats["control_correct"] == stats["challenge_incorrect"] == n
    return ok
