"""Host-only capacity and native pre-export checks for a single shared projection."""

import hashlib

from .evaluation.headroom import joint_headroom
from .guard_audit import compare, scores
from .projection_preview import encode, greedy_lines
from .response_margins import REQUESTED_LEAD, requested_positions, summarize
from .sequence_targets import pieces


def partition(assessment, sizes):
    n = sum(group == "held_out" for group, _, _ in assessment.targets)
    if sizes is None:
        sizes = (n,)
    if (
        type(sizes) is not tuple
        or not sizes
        or any(type(s) is not int or s < 1 for s in sizes)
        or sum(sizes) != n
    ):
        raise ValueError("transfer groups must cover the frozen held-out panel")
    return sizes


def baselines(assessment, converted, parent, control, sizes):
    """Translate paired native measurements to aligned groups, without returning labels."""
    manifest = hashlib.sha256(assessment.manifest).hexdigest()
    if converted["inputs"] != manifest or converted["models"] != {
        "original": assessment.original,
        "parent": parent,
        "candidate": control,
    }:
        raise PermissionError("unbound projection baselines")
    sizes = partition(assessment, sizes)
    groups = ["repair"] + [f"transfer_{i}" for i in range(len(sizes))]
    tables = [{"design": manifest} for _ in range(3)]
    for mode, name in (("plain", "plain"), ("catalog", "cached")):
        for table in tables:
            table[name] = {group: [] for group in groups + ["retention"]}
        for group in ("repair", "retention", "held_out"):
            labels = (
                [
                    label
                    for label, n in zip(groups[1:], sizes, strict=True)
                    for _ in range(n)
                ]
                if group == "held_out"
                else [group] * sum(g == group for g, _, _ in assessment.targets)
            )
            levels = [
                converted[field][role][mode][group]
                for field in ("first_token", "comparisons")
                for role in ("original", "parent")
            ]
            for label, (o, c), (p, d), (oe, ce), (pe, de) in zip(
                labels, *levels, strict=True
            ):
                if (c, ce) != (d, de):
                    raise ValueError("inconsistent conversion scores")
                for table, row in zip(tables, ((o, oe), (p, pe), (c, ce)), strict=True):
                    table[name][label].append(row)
    return tables, groups


def capacity(assessment, converted, parent, control, sizes):
    tables, groups = baselines(assessment, converted, parent, control, sizes)
    return joint_headroom(tables, groups)


def qualified(assessment, converted, measured, sizes):
    """Require a common gain against all references and preserve each control success."""
    parent = measured["models"]["parent"]
    before, groups = baselines(
        assessment, converted, parent, converted["models"]["candidate"], sizes
    )
    after, _ = baselines(
        assessment, measured, parent, measured["models"]["candidate"], sizes
    )
    if before[:2] != after[:2]:
        raise PermissionError("reference scores changed during training")
    for mode in ("plain", "cached"):
        for group in groups + ["retention"]:
            for level in (0, 1):
                gain = False
                for *prior, final in zip(
                    *(b[mode][group] for b in before),
                    after[2][mode][group],
                    strict=True,
                ):
                    known = any(row[level] for row in prior)
                    if known and not final[level]:
                        return False
                    gain |= final[level] and not known
                if group != "retention" and not gain:
                    return False
    # Independent wins can belong to different prompts. Require at least one
    # newly completed pair in every acquisition and transfer group as well.
    for group in groups:
        known = {}
        for mode in ("plain", "cached"):
            known[mode] = [
                any(row[1] for row in prior)
                for prior in zip(*(b[mode][group] for b in before), strict=True)
            ]
        if not paired_gain(
            known["plain"],
            known["cached"],
            [all(row) for row in after[2]["plain"][group]],
            [all(row) for row in after[2]["cached"][group]],
        ):
            return False
    return True


def paired_gain(prior_plain, prior_cached, plain, cached):
    """A newly complete pair may already have been correct in one context."""
    gains = 0
    for a, b, c, d in zip(prior_plain, prior_cached, plain, cached, strict=True):
        gains += int(c and d and not (a and b))
    return gains


def repair_openings(assessment, converted, sequences):
    """Align approved teaching prompts to first-token results, excluding extra replay."""
    n = len(sequences) // 2
    if not n or len(sequences) != 2 * n:
        raise ValueError("missing context pair")
    order = [
        i for i, (group, _, _) in enumerate(assessment.targets) if group == "repair"
    ]
    if not order:
        raise ValueError("empty repair panel")
    index = {tuple(x): j for j, (x, _) in enumerate(sequences[:n])}
    if len(index) != n:
        raise ValueError("duplicate plain prompt")
    result = {}
    for mode, offset in (("plain", 0), ("catalog", n)):
        group = converted["first_token"]
        for i, (a, b), (c, d) in zip(
            order,
            group["original"][mode]["repair"],
            group["parent"][mode]["repair"],
            strict=True,
        ):
            j = index.get(assessment.encoded[i + 1])
            if j is None:
                raise PermissionError("missing approved repair")
            x, y = sequences[j + offset]
            expected = assessment.encoded[
                i + 1 + (len(assessment.targets) if offset else 0)
            ]
            if (
                tuple(x) != expected
                or y[0] != assessment.targets[i][1]
                or b != d
                or any(type(v) is not bool for v in (a, b, c, d))
            ):
                raise PermissionError("unbound repair opening")
            result[j + offset] = a or b or c
    return result


def opening_vote(known, correct):
    """A suffix change or a replay-only win cannot satisfy a first-token gate."""
    n = len(correct) // 2
    if (
        not n
        or len(correct) != 2 * n
        or not known
        or any(
            type(i) is not int or not 0 <= i < 2 * n or type(v) is not bool
            for i, v in known.items()
        )
    ):
        raise ValueError("invalid first-token evidence")
    groups = {}
    for mode, offset in (("plain", 0), ("prefixed", n)):
        rows = [(known[i], correct[i]) for i in range(offset, offset + n) if i in known]
        groups[mode] = {
            "count": len(rows),
            "gains": sum(not before and after for before, after in rows),
            "losses": sum(before and not after for before, after in rows),
        }
    return {
        "groups": groups,
        "passed": all(v["gains"] and not v["losses"] for v in groups.values()),
    }


def preview(
    model,
    build,
    key,
    delta,
    sequences,
    limit,
    authorize,
    *,
    openings=None,
    repairs=None,
    suffixes=(),
):
    """Compare full approved token sequences in order on both native schedules."""
    if not sequences or len(sequences) % 2 or not any(delta):
        raise ValueError("missing paired sequences or edit")
    prompts = [x for x, _ in sequences]
    masks = {key: range(len(delta))}
    hits = {}
    diagnostics = {}
    guarded = sorted(requested_positions(sequences, suffixes)) if suffixes else []
    if len(guarded) != len(suffixes):
        raise PermissionError("unbound suffix guard")
    baseline = {}
    suffix_checks = {}
    if repairs is not None:
        authorize()
        requested = requested_positions(sequences, repairs)
        table = pieces(model, build, {y[-1] for _, y in sequences})
        endings = {
            t
            for t, (eos, token) in table.items()
            if eos or token and not token.strip(b"\n")
        }
        authorize()
    for arm, patch in (
        ("parent", None),
        ("control", [0.0] * len(delta)),
        ("proposal", delta),
    ):
        authorize()
        payload = None if patch is None else encode(masks, patch)
        lines = greedy_lines(
            model, prompts, build, limit=limit, preview=payload, authorize=authorize
        )
        if arm == "proposal" and openings is not None:
            starts = [
                line["ids"][0] == y[0]
                for line, (_, y) in zip(lines, sequences, strict=True)
            ]
            vote = opening_vote(openings, starts)
        correct = [
            line["stopped"] and line["ids"] == tuple(y)
            for line, (_, y) in zip(lines, sequences, strict=True)
        ]
        for serial in (False, True):
            authorize()
            traces = scores(
                model,
                sequences,
                build,
                serial=serial,
                preview=payload,
                margins=repairs is not None,
            )
            for i, (trace, (_, expected)) in enumerate(
                zip(traces, sequences, strict=True)
            ):
                if len(trace) != len(expected):
                    raise ValueError("missing teaching decisions")
                for j, (target, winner, *_) in enumerate(trace):
                    if (
                        target != expected[j]
                        or j >= len(lines[i]["ids"])
                        or lines[i]["ids"][j] != winner
                    ):
                        raise ValueError("native preview schedule disagreement")
                    if winner != target:
                        break
            mode = "serial" if serial else "batched"
            if guarded:
                selected = [[traces[i][j][:3]] for i, j in guarded]
                if arm == "parent":
                    baseline[mode] = selected
                elif arm == "proposal":
                    suffix_checks[mode] = compare(baseline[mode], selected)
            if repairs is not None:
                diagnostics.setdefault(arm, {})[mode] = summarize(
                    traces, correct, requested, endings
                )
        hits[arm] = correct
    authorize()
    final = hits["proposal"]
    lost = {
        k: sum(a and not b for a, b in zip(hits[k], final, strict=True))
        for k in ("parent", "control")
    }
    return {
        "count": len(final),
        "correct": sum(final),
        **(
            {"margins": {"requested_lead": REQUESTED_LEAD, "arms": diagnostics}}
            if repairs is not None
            else {}
        ),
        **({"openings": vote} if openings is not None else {}),
        "lost": lost,
        "suffix_checks": suffix_checks,
        "passed": not any(lost.values())
        and (openings is None or vote["passed"])
        and all(v["passed"] for v in suffix_checks.values()),
    }
