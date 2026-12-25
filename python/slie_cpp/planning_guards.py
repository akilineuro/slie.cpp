"""Host-authorized native decisions for risk-weighted GGUF planning."""

import hashlib
import itertools
import json
import math
import time
from bisect import bisect_left
from dataclasses import dataclass, field

from .evaluation.engine import sha
from .guard_audit import scores
from .sequence_targets import pieces


def _terminal(stop, piece):
    if not stop and not piece:
        raise ValueError("empty planning piece")
    return stop or b"\n" in piece


def stratified(risk, limit):
    if (
        type(limit) is not int
        or not 1 <= limit <= len(risk)
        or not all(math.isfinite(r) for r in risk)
    ):
        raise ValueError("invalid guard risk or budget")
    n = len(risk)
    return [
        max(range(i * n // limit, (i + 1) * n // limit), key=risk.__getitem__)
        for i in range(limit)
    ]


@dataclass(frozen=True)
class PlanningBank:
    """Ordered public profile inputs. Only the trusted host declares membership."""

    scope: str
    parent: str
    profile: str
    prefixes: tuple[tuple[int, ...], ...] = field(repr=False)
    limit: int
    expires: float
    consent: bool = False
    max_tokens: int = 1
    continuation_consent: bool = False

    def __post_init__(self):
        if (
            type(self.prefixes) is not tuple
            or type(self.limit) is not int
            or not 1 <= self.limit <= min(len(self.prefixes), 32)
            or len(self.prefixes) > 1024
            or any(
                type(x) is not tuple
                or not 0 < len(x) <= 4096
                or any(type(t) is not int or not 0 <= t < 2**32 for t in x)
                for x in self.prefixes
            )
            or sum(map(len, self.prefixes)) > 65536
            or len(set(self.prefixes)) != len(self.prefixes)
        ):
            raise ValueError("invalid planning bank")
        n = self.max_tokens
        if (
            type(n) is not int
            or not 1 <= n <= 8
            or type(self.continuation_consent) is not bool
            or any(len(x) + n - 1 > 4096 for x in self.prefixes)
            or sum(n * len(x) + n * (n - 1) // 2 for x in self.prefixes) > 65536
        ):
            raise ValueError("planning window exceeds budget")
        if n > 1 and self.continuation_consent is not True:
            raise PermissionError("continuations require separate consent")

    def authorize(self, scope, parent, profile):
        if (
            self.consent is not True
            or (self.scope, self.parent, self.profile) != (scope, parent, profile)
            or type(self.expires) not in (float, int)
            or not math.isfinite(self.expires)
            or self.expires <= time.time()
        ):
            raise PermissionError("unauthorized planning bank")

    def check_separation(self, reserved):
        """No descendant of a planning root may intersect an independent prompt."""
        if self.max_tokens == 1:
            return
        if reserved is None:
            raise PermissionError("missing reserved planning inputs")
        roots = set(self.prefixes)
        other = set(map(tuple, reserved))
        if roots & other:
            raise PermissionError("planning overlap")
        # All descendants of a prefix are adjacent in lexicographic order.
        ordered = sorted(roots | other)
        for left, right in itertools.pairwise(ordered):
            if left in roots and right[: len(left)] == left:
                raise PermissionError("nested planning overlap")
        starts = sorted(roots)
        for prefix in other:
            i = bisect_left(starts, prefix)
            if i < len(starts) and starts[i][: len(prefix)] == prefix:
                raise PermissionError("reserved prefix overlaps planning")

    def trace(self, model, build, authorize, *, reserved=None):
        """Reproduce every parent winner before any ranking, including unselected rows."""
        self.check_separation(reserved)

        def check():
            authorize()
            self.authorize(self.scope, self.parent, self.profile)

        sequences = [[] for _ in self.prefixes]
        active = list(range(len(self.prefixes)))
        for step in range(self.max_tokens):
            check()
            reads = scores(
                model,
                [(list(self.prefixes[i]) + sequences[i], [0]) for i in active],
                build,
            )
            for i, row in zip(active, reads, strict=True):
                ((_, winner, _),) = row
                if type(winner) is not int or not 0 <= winner < 2**32:
                    raise ValueError("invalid planning winner")
                sequences[i].append(winner)
            if step + 1 == self.max_tokens:
                break
            check()
            table = pieces(model, build, {sequences[i][-1] for i in active})
            active = [i for i in active if not _terminal(*table[sequences[i][-1]])]
            if not active:
                break
        check()
        verified = scores(
            model,
            [(list(x), y) for x, y in zip(self.prefixes, sequences, strict=True)],
            build,
        )
        check()
        traces = []
        for expected, row in zip(sequences, verified, strict=True):
            trace = []
            for token, (target, winner, nll) in zip(expected, row, strict=True):
                if (
                    target != token
                    or winner != target
                    or not math.isfinite(nll)
                    or nll < 0
                ):
                    raise ValueError("unstable native planning decision")
                trace.append((target, nll))
            traces.append(tuple(trace))
        return tuple(traces)

    def decisions(self, model, build, authorize, *, reserved=None):
        return self.prepare(model, build, authorize, reserved=reserved).rows()

    def prepare(self, model, build, authorize, *, reserved=None):
        traces = self.trace(model, build, authorize, reserved=reserved)
        positions = [max(range(len(t)), key=lambda j, t=t: t[j][1]) for t in traces]
        risk = [t[j][1] for t, j in zip(traces, positions, strict=True)]
        chosen = tuple((i, positions[i]) for i in stratified(risk, self.limit))
        return _Plan(
            self, tuple(tuple(token for token, _ in t) for t in traces), chosen
        )


@dataclass(frozen=True)
class _Plan:
    """One fit's parent winners. Only selected decisions enter gradient computation."""

    bank: PlanningBank
    targets: tuple[tuple[int, ...], ...] = field(repr=False)
    chosen: tuple[tuple[int, int], ...] = field(repr=False)

    def rows(self):
        return [
            {
                "x": list(self.bank.prefixes[i] + self.targets[i][:j]),
                "target": self.targets[i][j],
                "repair": False,
                "guard": "profile",
            }
            for i, j in self.chosen
        ]

    def input_id(self):
        payload = [
            "planning-audit-v1",
            self.bank.parent,
            self.bank.profile,
            self.bank.max_tokens,
            self.bank.prefixes,
            self.targets,
            self.chosen,
        ]
        return hashlib.sha256(
            json.dumps(payload, separators=(",", ":")).encode()
        ).hexdigest()

    def review(self, parent, candidate, digest, build, authorize):
        def check():
            authorize()
            self.bank.authorize(self.bank.scope, self.bank.parent, self.bank.profile)

        def verify_files():
            check()
            if sha(parent) != self.bank.parent or sha(candidate) != digest:
                raise PermissionError("planning checkpoint changed")
            check()

        verify_files()
        seq = [
            (list(x), list(y))
            for x, y in zip(self.bank.prefixes, self.targets, strict=True)
        ]
        observed = scores(candidate, seq, build)
        check()
        # Identical IDs with changed bytes or EOS semantics are also drift.
        ids = sorted({token for y in self.targets for token in y})
        changed = set()
        for offset in range(0, len(ids), 1024):
            batch = set(ids[offset : offset + 1024])
            before = pieces(parent, build, batch)
            check()
            after = pieces(candidate, build, batch)
            check()
            changed.update(t for t in batch if before[t] != after[t])
        report = self._compare(observed, changed)
        verify_files()
        return report

    def _compare(self, observed, changed):
        first = later = selected = forced = 0
        for i, (expected, trace) in enumerate(zip(self.targets, observed, strict=True)):
            diverged = False
            for j, (token, (target, winner, nll)) in enumerate(
                zip(expected, trace, strict=True)
            ):
                if (
                    target != token
                    or type(winner) is not int
                    or not 0 <= winner < 2**32
                    or not math.isfinite(nll)
                    or nll < 0
                ):
                    raise ValueError("invalid planning replay")
                if winner == token and token not in changed:
                    continue
                if diverged:
                    forced += 1
                    continue
                diverged = True
                first += j == 0
                later += j != 0
                selected += (i, j) in self.chosen
        return {
            "prompts": len(self.targets),
            "decisions": sum(map(len, self.targets)),
            "selected": len(self.chosen),
            "first": first,
            "later": later,
            "selected_divergences": selected,
            "unselected_divergences": first + later - selected,
            "additional_forced_differences": forced,
            "passed": first + later == 0,
        }
