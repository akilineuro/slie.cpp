"""Local, pre-export sparse conflict diagnostics. No release authority."""

import tempfile
from dataclasses import replace
from pathlib import Path

from . import Engine
from .calibration import Calibration
from .evaluation.engine import sha
from .guard_audit import scores
from .guard_coverage import check_bank
from .planning_guards import PlanningBank
from .sparse_checkpoint import _payload


def first_changes(sequences, baseline, proposal):
    """Later teacher-forced changes are unreachable after the first divergence."""
    if not sequences:
        raise ValueError("missing planning rows")
    warnings = []
    for (_, expected), before, after in zip(sequences, baseline, proposal, strict=True):
        if not expected:
            raise ValueError("missing response")
        first = None
        for j, (token, a, b) in enumerate(zip(expected, before, after, strict=True)):
            if a[:2] != (token, token) or b[0] != token:
                raise ValueError("parent greedy score drift")
            if type(b[1]) is not int or not 0 <= b[1] < 2**32:
                raise ValueError("invalid predicted token")
            if b[1] != token and first is None:
                first = j
        warnings.append(first)
    return warnings


def _score(path, sequences, build, check):
    # Keep CLI requests below the native 1 MiB, 4,096 row and 16,384 target caps.
    records = []
    batch = []
    tokens = 0
    for prompt, answer in sequences:
        count = len(prompt) + len(answer) + 1
        if count > 65536:
            raise ValueError("oversized planning row")
        if tokens + count > 65536:
            check()
            records.extend(scores(path, batch, build))
            batch = []
            tokens = 0
        batch.append((prompt, answer))
        tokens += count
    check()
    records.extend(scores(path, batch, build))
    check()
    return records


def forecast(
    bank,
    calibration,
    profile,
    edits,
    build,
    *,
    scope,
    approved_inputs,
    reserved,
    authorize,
):
    """Score a proposed direction on approved parent lines, before any pack export."""
    if (
        type(bank) is not PlanningBank
        or type(calibration) is not Calibration
        or bank.max_tokens < 2
        or not bank.continuation_consent
        or calibration.continuation is None
        or not reserved
    ):
        raise PermissionError(
            "requires independent exclusions and continuation consent"
        )
    parent = calibration.original

    def check():
        if authorize() is False:
            raise PermissionError("planning permission withdrawn")
        bank.authorize(scope, bank.parent, bank.profile)

    def verify():
        check()
        if sha(parent) != bank.parent or sha(profile) != bank.profile:
            raise PermissionError("planning source changed")
        check()

    verify()
    excluded = tuple(map(tuple, reserved))
    if not excluded or not all(excluded):
        raise PermissionError("empty planning exclusion set")
    check_bank(bank, scope, bank.parent, profile, excluded)
    encoded = calibration.encode(parent, build)
    n = len(bank.prefixes)
    if (
        len(calibration.prompts) != n
        or encoded[1 : n + 1] != bank.prefixes
        or calibration.input_id(encoded) != approved_inputs
    ):
        raise PermissionError("unapproved continuation inputs")
    bank.check_separation(excluded)
    replace(bank, prefixes=encoded[n + 1 :]).check_separation(excluded)
    with Engine(parent, slots=1024, concurrency=1, q8=True) as engine:
        payload = _payload(bank.parent, engine.model_layout(), edits)
    verify()
    captured = calibration.capture(parent, encoded, check)
    if captured["cached"] != captured["header"]:
        raise ValueError("inconsistent parent prefix")
    report = {
        "parent": bank.parent,
        "inputs": approved_inputs,
        "profile": bank.profile,
        "modes": {},
    }
    with tempfile.TemporaryDirectory() as scratch:
        probe = Path(scratch) / "proposal.sliesparse"
        (probe.parent / "model.gguf").symlink_to(parent.resolve())
        probe.write_bytes(payload)
        report["proposal"] = sha(probe)
        for mode, offset in (("plain", 1), ("cached", 1 + n)):
            rows = captured[mode]
            seq = [
                (list(x), list(r.ids))
                for x, r in zip(encoded[offset : offset + n], rows, strict=True)
            ]
            before = _score(parent, seq, build, check)
            after = _score(probe, seq, build, check)
            changes = first_changes(seq, before, after)
            report["modes"][mode] = {
                "positions": changes,
                "tokens": sum(len(r.ids) for r in rows),
                "unfinished": [i for i, r in enumerate(rows) if not r.stopped],
            }
        if sha(probe) != report["proposal"]:
            raise PermissionError("proposal changed")
    verify()
    return report, captured
