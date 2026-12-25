"""Opt-in local coding sessions. Only the trusted host owns the checker and worker."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from os import fsdecode
from pathlib import Path

from .evaluation.engine import sha
from .secret_exclusion import excluded


@dataclass(frozen=True)
class Verdict:
    passed: bool
    feedback: str = field(default="", repr=False)


@dataclass(frozen=True)
class CodingRequest:
    prompt: str = field(repr=False)
    check: Callable[[str, str], Verdict] = field(repr=False)
    scope: str
    public: bool = False


@dataclass(frozen=True)
class Experience:
    prompt: str = field(repr=False)
    answer: str = field(repr=False)
    repair: bool


def complete(engine, prompt, *, attempt=0):
    """One expression on an exclusively owned local engine or replica."""
    request = engine.submit(
        prompt, 32, temperature=0 if attempt < 2 else 0.65, seed=42 + attempt
    )
    data = bytearray()
    for _ in range(256):
        for event in engine.tick():
            if event.id != request:
                raise RuntimeError("dedicated replica required")
            data.extend(event.piece)
            if event.finish or b"\n" in data:
                if not event.finish and not engine.cancel(event.id):
                    raise RuntimeError("cancel failed")
                return bytes(data).split(b"\n", 1)[0].decode("utf8", "replace")
    engine.cancel(request)
    raise RuntimeError("generation stalled")


class SessionController:
    """Single host-owned session. No client-supplied code, tests or verdicts."""

    def __init__(self, engine, *, scope, parent, mode="off", capacity=8, attempts=6):
        if mode not in ("off", "observe", "assisted") or not scope or not parent:
            raise ValueError("missing binding or invalid mode")
        if (
            type(capacity) is not int
            or not 2 <= capacity <= 64
            or type(attempts) is not int
            or not 1 <= attempts <= 12
        ):
            raise ValueError("invalid session bounds")
        if mode != "off" and sha(Path(fsdecode(engine._checkpoint_path))) != parent:
            raise ValueError("wrong source checkpoint")
        self.engine = engine
        self.scope = scope
        self.mode = mode
        self.parent = parent
        self.capacity = capacity
        self.attempts = attempts
        self._buffer = OrderedDict()
        self.closed = False

    def _eligible(self, request):
        return (
            type(request) is CodingRequest
            and request.public is True
            and request.scope == self.scope
            and type(request.prompt) is str
            and 0 < len(request.prompt.encode()) <= 1024
            and not excluded(request.prompt)
        )

    def _judge(self, request, answer, stage):
        if not answer.strip() or len(answer.encode()) > 512:
            return Verdict(False, "Return one nonempty Python expression.")
        if excluded(request.prompt, answer.encode()):
            raise PermissionError("excluded completion")
        result = request.check(answer, stage)
        if (
            type(result) is not Verdict
            or type(result.passed) is not bool
            or type(result.feedback) is not str
        ):
            raise ValueError("untrusted verdict")
        return result

    def solve(self, request, *, observe_only=False):
        if self.closed:
            raise RuntimeError("session closed")
        if self.mode == "off":
            return complete(self.engine, request.prompt), ()
        if not self._eligible(request):
            raise PermissionError("request outside learning scope")
        self._buffer.pop(request.prompt, None)
        trace = []
        prompt = request.prompt
        for i in range(1 if observe_only else self.attempts):
            answer = complete(
                self.engine, prompt if i % 2 else request.prompt, attempt=i
            )
            verdict = self._judge(request, answer, "development")
            if verdict.passed:
                verdict = self._judge(request, answer, "confirmation")
                if not verdict.passed:
                    return None, tuple(trace + [Verdict(False, "confirmation failed")])
                self._buffer[request.prompt] = (
                    request,
                    Experience(request.prompt, answer, i > 0),
                )
                if len(self._buffer) > self.capacity:
                    self._buffer.popitem(last=False)
                return answer, tuple(trace + [Verdict(True)])
            feedback = " ".join(verdict.feedback.split())[:240]
            if excluded(request.prompt, feedback.encode()):
                raise PermissionError("excluded feedback")
            trace.append(Verdict(False, feedback))
            previous = " ".join(answer.split())[:200]
            prompt = (
                f"# Previous return expression: {previous}\n"
                + request.prompt.rsplit("\n", 1)[0]
                + f"\n    # Test failure: {feedback}\n    # Fix this using a single expression.\n"
                + request.prompt.rsplit("\n", 1)[-1]
            )
        return None, tuple(trace)

    def finish(self, worker):
        if self.closed:
            raise RuntimeError("session closed")
        self.closed = True
        try:
            if self.mode != "assisted":
                return "disabled"
            if sha(Path(fsdecode(self.engine._checkpoint_path))) != self.parent:
                raise ValueError("source checkpoint changed")
            evidence = []
            for request, row in self._buffer.values():
                if (
                    not self._eligible(request)
                    or not self._judge(request, row.answer, "confirmation").passed
                ):
                    raise PermissionError("stale evidence")
                if row.repair:
                    baseline = complete(self.engine, row.prompt)
                    if self._judge(request, baseline, "development").passed:
                        continue
                evidence.append(row)
            if not any(r.repair for r in evidence):
                return "no_verified_repair"
            if not any(not r.repair for r in evidence):
                return "no_protected_success"
            return worker(self.parent, self.scope, tuple(evidence))
        finally:
            self._buffer.clear()


def assess_session(before, after, repairs, transfer):
    """Per-case gate. No score increase can offset losing a protected case."""
    if (
        not before
        or before.keys() != after.keys()
        or not repairs
        or not transfer
        or not (repairs | transfer) <= before.keys()
        or repairs & transfer
        or any(type(x) is not bool for x in [*before.values(), *after.values()])
    ):
        raise ValueError("invalid evaluation rows")
    lost = sorted(k for k in before if before[k] and not after[k])
    recovered = sorted(k for k in repairs if after[k] and not before[k])
    gained = sorted(k for k in transfer if after[k] and not before[k])
    return {
        "lost": lost,
        "recovered": recovered,
        "transfer_gains": gained,
        "decision": "ready_for_review"
        if not lost and len(recovered) == len(repairs) and gained
        else "withhold",
    }
