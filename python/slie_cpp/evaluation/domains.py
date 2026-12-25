"""Aggregate retention by host-supplied domain and check minimum baseline coverage."""

import re
from collections import defaultdict


def validate(labels, count):
    if (
        type(labels) is not tuple
        or len(labels) != count
        or any(
            type(label) is not str or not re.fullmatch(r"[a-z][a-z0-9_-]{0,47}", label)
            for label in labels
        )
    ):
        raise ValueError("expected one domain identifier per retention target")


def summarize(labels, reference, candidate=None):
    """Each reference and context has its own denominator of correct answers."""
    validate(labels, len(reference))
    if not labels or (candidate is not None and len(candidate) != len(labels)):
        raise ValueError("incomplete retention panel")
    buckets = defaultdict(list)
    for i, (label, before) in enumerate(zip(labels, reference, strict=True)):
        after = before if candidate is None else candidate[i]
        if type(before) is not bool or type(after) is not bool:
            raise ValueError("invalid retention grade")
        buckets[label].append((before, after))
    result = {}
    for label, rows in buckets.items():
        baseline = sum(a for a, _ in rows)
        stats = {
            "count": len(rows),
            "reference_correct": baseline,
            "coverage": "none"
            if not baseline
            else "single"
            if baseline == 1
            else "multiple",
        }
        if candidate is not None:
            stats.update(
                candidate_correct=sum(b for _, b in rows),
                kept=sum(a and b for a, b in rows),
                losses=sum(a and not b for a, b in rows),
                gains=sum(not a and b for a, b in rows),
            )
        result[label] = stats
    return result


def paired_domains(labels, comparisons):
    results = {}
    for role in ("original", "parent"):
        results[role] = {}
        for mode in ("plain", "catalog"):
            rows = comparisons[role][mode]["retention"]
            before, after = zip(*rows, strict=True)
            results[role][mode] = summarize(labels, before, after)
    return results


def validate_minimums(labels, minimums):
    if labels is None or type(minimums) is not tuple or not minimums:
        raise ValueError("expected frozen domain minimums and labels")
    seen = set()
    for pair in minimums:
        if type(pair) is not tuple or len(pair) != 2:
            raise ValueError("expected domain and minimum")
        name, minimum = pair
        if (
            type(name) is not str
            or name in seen
            or type(minimum) is not int
            or not 1 <= minimum <= labels.count(name)
        ):
            raise ValueError("duplicate or infeasible domain minimum")
        seen.add(name)


def shortfalls(evidence, minimums, complete):
    """Never pool contexts, scorers or model versions."""
    levels = ("first_token", "complete") if complete else ("first_token",)
    failures = []
    for level in levels:
        for role in ("original", "parent"):
            for mode in ("plain", "catalog"):
                fields = evidence[level][role][mode]
                for field, required in sorted(minimums):
                    correct = fields[field]["reference_correct"]
                    if (
                        type(correct) is not int
                        or not 0 <= correct <= fields[field]["count"]
                    ):
                        raise ValueError("invalid baseline coverage")
                    if correct < required:
                        failures.append([level, role, mode, field, correct, required])
    return failures
