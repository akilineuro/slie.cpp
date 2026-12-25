"""Host-only sizing of an approved public continuation bank. Never installs policy."""

from dataclasses import replace
from hashlib import sha256

from .calibration import Calibration, ReferenceCache
from .evaluation.engine import sha


def _trace(response):
    # A final LF at the budget boundary finishes as "length" instead of being
    # cancelled early. Compare the actual decisions and the effective stop.
    digest = sha256()
    for token, piece in zip(response.ids, response.pieces, strict=True):
        digest.update(token.to_bytes(4, "big"))
        digest.update(len(piece).to_bytes(4, "big"))
        digest.update(piece)
    return digest.digest(), response.finish == "stop", response.stopped


def _measure(bank, build, encoded, original, parent, generation, authorize):
    # Never populate a serving worker's cache or reuse a result from another policy.
    refs = ReferenceCache()
    report = bank.preflight(
        build,
        encoded,
        original,
        parent,
        references=refs,
        generation=generation,
        authorize=authorize,
    )
    cache = refs.bind(bank, build, encoded, original, parent[1], generation)
    lengths = {}
    traces = {}
    for role, digest in report["models"].items():
        lengths[role] = {}
        for mode in ("plain", "cached", "header"):
            responses = cache[digest][mode]
            lengths[role][mode] = [len(r.ids) if r.stopped else None for r in responses]
            traces[role, mode] = tuple(_trace(r) for r in responses)
    return report, lengths, traces


def readiness(bank, build, original, parent, *, generation, authorize):
    """Measure all public prompts at the host's cap and verify the smallest legal budget."""
    if (
        type(bank) is not Calibration
        or bank.continuation is None
        or not callable(authorize)
    ):
        raise ValueError("requires approved bounded calibration and authorization")
    authorize()
    encoded = bank.encode(bank.original, build)
    args = build, encoded, original, parent, generation, authorize
    report, lengths, traces = _measure(bank, *args)
    problems = []
    if any(any(counts.values()) for counts in report["cutoffs"].values()):
        problems.append("incomplete")
    if any(report["conflicts"].values()):
        problems.append("reference_conflict")
    if any(report["cache_mismatches"].values()):
        problems.append("cache_mismatch")
    policy = bank.continuation
    minimum = None
    confirmation = None
    if report["passed"] and not problems:
        minimum = max(
            2,
            max(
                n
                for groups in lengths.values()
                for rows in groups.values()
                for n in rows
            ),
        )
        proposed = replace(bank, continuation=replace(policy, max_tokens=minimum))
        authorize()
        confirmation, _, repeat = _measure(proposed, *args)
        if not confirmation["passed"]:
            problems.append("preflight_failed")
        if repeat != traces:
            problems.append("unstable_responses")
    if sha(bank.original) != original or sha(parent[0]) != parent[1]:
        raise PermissionError("calibration references changed")
    authorize()
    return {
        "generation": generation,
        "cap": policy.max_tokens,
        "stop": policy.stop,
        "measurement": report,
        "lengths": lengths,
        "problems": problems,
        "confirmation": confirmation,
        "recommended_tokens": minimum if not problems else None,
    }
