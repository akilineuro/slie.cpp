"""Independent checkpoint replay. Only a trusted external reviewer may approve."""

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from hashlib import sha256
from pathlib import Path

from .evaluation.checkpoint import Assessment, canonical
from .evaluation.engine import sha
from .releases import ReleaseEvidence, _digest, _unique, _validate, _validate_scores
from .shadow import ShadowPanel


class ReviewDecision(Enum):
    """Only an explicit terminal refusal is durable. None withholds approval."""
    REJECT = "reject"


@dataclass(frozen=True)
class ReviewRequest:
    """Immutable measurements and proposed journal fields, without attestations."""

    inputs: bytes
    measurements: bytes
    fields: bytes
    shadow: bytes

    def report(self, *, consent, redacted, independent, shadow_passed):
        if not all(x is True for x in (consent, redacted, independent, shadow_passed)):
            raise PermissionError("missing release attestations")
        return canonical(
            dict(
                json.loads(self.fields),
                consent=consent,
                redacted=redacted,
                independent=independent,
                shadow_passed=shadow_passed,
            )
        )


@dataclass(frozen=True, kw_only=True)
class IndependentReview:
    """CheckpointWorker evaluator. Pin the policy before any candidate is measured.

    authorize() must confirm live review authority. approve(request) must return
    ReleaseEvidence over request.report(...), ReviewDecision.REJECT for a final
    refusal, or None to withhold without a durable decision.
    Neither a successful replay nor the worker itself supplies approval.
    """

    assessment: Assessment
    shadow: ShadowPanel
    shadow_id: str = field(init=False)
    manifest: bytes
    build: Path
    parent: str
    scope: str
    generation: int
    expires: int
    authorize: Callable[[], bool]
    approve: Callable[[ReviewRequest], ReleaseEvidence | ReviewDecision | None]

    def __post_init__(self):
        _digest(self.parent)
        if (
            type(self.assessment) is not Assessment
            or type(self.shadow) is not ShadowPanel
            or self.shadow.parent != self.parent
            or type(self.manifest) is not bytes
            or self.manifest != self.assessment.manifest
            or type(self.scope) is not str
            or not self.scope
            or type(self.generation) is not int
            or self.generation < 1
            or type(self.expires) is not int
            or not 0 < self.expires < 2**63
            or not callable(self.authorize)
            or not callable(self.approve)
        ):
            raise ValueError("invalid review policy")
        self.shadow.separate(self.assessment.encoded[1:])
        object.__setattr__(self, "shadow_id", self.shadow.identity)

    def __call__(self, parent, candidate, generation):
        return self.replay(parent, candidate, generation)[1]

    def _guard(self, generation, guard):
        def check():
            if guard is not None:
                guard()
            if (
                type(generation) is not int
                or generation != self.generation
                or time.time() >= self.expires
                or self.authorize() is not True
                or self.assessment.manifest != self.manifest
                or self.shadow.identity != self.shadow_id
            ):
                raise PermissionError("stale review")
            if guard is not None:
                guard()

        return check

    def preflight(self, parent, generation, *, guard=None):
        check = self._guard(generation, guard)
        check()
        return self.shadow.preflight(self.build, (Path(parent), self.parent), authorize=check)

    def replay(self, parent, candidate, generation, *, guard=None, expected=None):
        check = self._guard(generation, guard)
        check()
        parent, candidate = Path(parent), Path(candidate)
        if sha(parent) != self.parent:
            raise PermissionError("wrong review parent")
        digest = sha(candidate)
        if digest == self.parent:
            raise PermissionError("unchanged candidate")
        models = {
            "original": self.assessment.original,
            "parent": self.parent,
            "candidate": digest,
        }
        measured = self.assessment.measure(
            self.build, (parent, self.parent), (candidate, digest), authorize=check
        )
        check()
        inputs = sha256(self.manifest).hexdigest()
        if measured["models"] != models or measured["inputs"] != inputs:
            raise PermissionError("replay identity changed")
        self.assessment.check_domain_evidence(measured)
        if expected is not None and canonical(measured) != expected:
            raise PermissionError("independent measurements disagree")
        if measured["passed"] is not True:
            return measured, None

        def verify_files():
            check()
            if any(
                sha(path) != models[role]
                for role, path in (
                    ("original", self.assessment.bank.original),
                    ("parent", parent),
                    ("candidate", candidate),
                )
            ):
                raise PermissionError("review artifact changed")
            check()

        complete = self.assessment.completion is not None

        def scores(role):
            result = {"results": measured["comparisons"][role]}
            if complete:
                result["first_token"] = measured["first_token"][role]
            _validate_scores(result, complete=complete)
            return result

        scores("original")
        fields = dict(
            parent=self.parent,
            candidate=digest,
            scope=self.scope,
            generation=generation,
            inputs=inputs,
            expires=self.expires,
            **scores("parent"),
        )
        shadow = self.shadow.replay(
            self.build, (parent, self.parent), (candidate, digest), authorize=check
        )
        check()
        reviewed = {**measured, "shadow": shadow, "passed": shadow["passed"] is True}
        if not reviewed["passed"]:
            return reviewed, None
        payload = canonical(shadow)
        fields["shadow_digest"] = sha256(payload).hexdigest()
        request = ReviewRequest(
            self.manifest, canonical(measured), canonical(fields), payload
        )
        verify_files()
        evidence = self.approve(request)
        if evidence is ReviewDecision.REJECT:
            verify_files()
            return reviewed, evidence
        if evidence is None:
            return reviewed, None
        if (
            type(evidence) is not ReleaseEvidence
            or type(evidence.report) is not bytes
            or type(evidence.inputs) is not bytes
            or evidence.inputs != self.manifest
            or _digest(evidence.approved_sha256) != sha256(evidence.report).hexdigest()
        ):
            raise PermissionError("review identity mismatch")
        report = json.loads(evidence.report, object_pairs_hook=_unique)
        _validate(
            report,
            self.parent,
            digest,
            self.scope,
            generation,
            inputs,
            complete=complete,
        )
        if canonical({key: report[key] for key in fields}) != request.fields:
            raise PermissionError("review disagrees with replay")
        verify_files()
        return reviewed, evidence
