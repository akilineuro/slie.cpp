"""Carry separately bound training and independent gains forward without storing examples in the journal."""

from hashlib import sha256
import json
import re

KEY = "independent_v1"
DEMO = "demonstrations_v1"
_GROUPS = ("retention", "held_out")


def _hash(fields):
    return sha256(json.dumps(fields, separators=(",", ":")).encode()).hexdigest()


def targets(assessment, *, demonstrations=False):
    """Exclude group and position so a gain can move into retention."""
    result = {name: [] for name in (("repair",) if demonstrations else _GROUPS)}
    policy = assessment.completion
    for i, (group, token, piece) in enumerate(assessment.targets):
        if group not in result:
            continue
        first = _hash(["first", assessment.encoded[1 + i], token, piece.hex()])
        row = [first]
        if policy is not None:
            row.append(_hash(["line-or-eos", first, policy.max_tokens, policy.stop,
                              policy.answers[i].hex()]))
        result[group].append(row)
    return result


def _valid(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _cases(panels, bindings, complete, *, demonstrations=False):
    """Resolve one fingerprint per target, context and grading level."""
    groups = ("repair",) if demonstrations else _GROUPS
    if type(bindings) is not dict or set(bindings) != set(groups):
        raise ValueError("invalid independent targets")
    for group in groups:
        rows = bindings[group]
        if type(rows) is not list or any(
            len(panels[m][group]) != len(rows) for m in ("plain", "catalog")
        ):
            raise ValueError("missing independent target")
        for i, row in enumerate(rows):
            if type(row) is not list or len(row) != 1 + complete or not all(map(_valid, row)):
                raise ValueError("invalid independent target")
            for mode in ("plain", "catalog"):
                for level, target in enumerate(row):
                    key = _hash([mode, panels["plain"][group][i],
                                 panels["catalog"][group][i], level, target])
                    if demonstrations:
                        key = _hash([DEMO, key])
                    yield key, mode, group, i, level


def _required(required):
    if type(required) is not list or not all(map(_valid, required)):
        raise ValueError("invalid prior gain record")
    return set(required)


def coverage(panels, bindings, complete, required, report=None, *, demonstrations=False):
    """Check presence before fitting and paired successes at release."""
    pending = _required(required)
    earned = set(pending)
    for key, mode, group, i, level in _cases(
            panels, bindings, complete, demonstrations=demonstrations):
        if report is not None:
            scores = report["first_token" if complete and level == 0 else "results"]
            before, after = scores[mode][group][i]
            if key in pending and not (before and after):
                raise ValueError("prior gain no longer reproduced")
            # A baseline success explicitly designated for retention must
            # remain visible even when a new gain replaces it in the panel.
            # Do not convert independent controls into training obligations.
            if after and (not before or group == "retention"):
                earned.add(key)
        pending.discard(key)
    if pending:
        raise ValueError("prior demonstrations missing" if demonstrations
                         else "prior independent gains missing")
    return sorted(earned)


def parent_blockers(manifest, required, levels, parent, *, demonstrations=False):
    """Reuse authorized parent captures, returning only aggregate blocker categories."""
    pending = _required(required)
    failed = set()
    for key, mode, group, i, level in _cases(
            manifest, manifest[DEMO if demonstrations else KEY], "completion" in manifest,
            demonstrations=demonstrations):
        if key in pending:
            name = ("first_token", "complete")[level]
            if levels[name][parent][mode][group][i] is not True:
                failed.add((name, "parent", mode, group, "prior_gain_missing"))
            pending.remove(key)
    if pending:
        raise ValueError("prior demonstrations missing" if demonstrations
                         else "prior independent gains missing")
    return [list(reason) for reason in sorted(failed)]


def replay_obligations(manifest, required, *, context="plain"):
    """Return training prompt fingerprints and the strongest earned level in one context."""
    if context not in ("plain", "catalog"):
        raise ValueError("unknown replay context")
    pending = _required(required)
    roots = {}
    for key, mode, group, i, level in _cases(
            manifest, manifest[DEMO], "completion" in manifest, demonstrations=True):
        if key in pending:
            if mode == context:
                root = manifest[mode][group][i]
                roots[root] = max(roots.get(root, 0), level)
            pending.remove(key)
    if pending:
        raise ValueError("prior demonstrations missing")
    return roots
