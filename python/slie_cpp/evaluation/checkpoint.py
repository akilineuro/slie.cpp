"""Frozen greedy GGUF assessments. Measurement carries no release authority."""

import hashlib
import json
from dataclasses import dataclass, field

from ..calibration import Calibration
from . import assignment, contrasts, domains, gains, instructions
from .completion import SCORER, Completion, capture
from .engine import sha

_GROUPS = ("repair", "retention", "held_out")
_SCORER = "q8-greedy-one-token-id-and-bytes-v1"


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def prefix_id(tokens):
    return hashlib.sha256(json.dumps(list(tokens)).encode()).hexdigest()


def paired(reference, edited):
    results = {}
    for mode in ("plain", "catalog"):
        results[mode] = {
            name: [
                [a, b]
                for a, b in zip(reference[mode][name], edited[mode][name], strict=True)
            ]
            for name in _GROUPS
        }
    return results


def completion_failure(initial, text, stopped, expected):
    """Classify a greedy response without interpreting or retaining its content."""
    if not initial:
        return "first_token"
    if text == expected:
        return None if stopped else "missing_stop"
    if text.startswith(expected):
        return "extra_bytes"
    if expected.startswith(text):
        return "short_answer"
    return "different_bytes"


def loss_counts(comparisons, failures):
    """Only count losses of previous successes. Never return individual decisions."""
    from collections import Counter
    return {
        role: {
            mode: {
                name: dict(Counter(
                    reason for (before, after), reason in zip(rows, failures[mode][name], strict=True)
                    if before and not after
                ))
                for name, rows in groups.items()
            }
            for mode, groups in modes.items()
        }
        for role, modes in comparisons.items()
    }


def counts(comparisons):
    """Journal aggregate outcomes without prompts, targets or individual decisions."""
    return {
        ref: {
            mode: {
                name: {
                    "count": len(rows),
                    "kept": sum(a and b for a, b in rows),
                    "gains": sum(not a and b for a, b in rows),
                    "losses": sum(a and not b for a, b in rows),
                }
                for name, rows in groups.items()
            }
            for mode, groups in results.items()
        }
        for ref, results in comparisons.items()
    }


def eligible(results):
    """Require zero losses, a preserved retention pass and gains on both other panels."""
    for mode in ("plain", "catalog"):
        for group in _GROUPS:
            rows = results[mode][group]
            if not rows or any(
                type(a) is not bool or type(b) is not bool or (a and not b)
                for a, b in rows
            ):
                return False
            if not any(a if group == "retention" else b and not a for a, b in rows):
                return False
    return True


@dataclass(frozen=True)
class Assessment:
    bank: Calibration
    targets: tuple[tuple[str, int, bytes], ...]
    encoded: tuple[tuple[int, ...], ...]
    original: str
    completion: Completion | None = None
    retention_domains: tuple[str, ...] | None = None

    domain_minimums: tuple[tuple[str, int], ...] | None = None
    instruction_pairs: tuple[instructions.InstructionPair, ...] | None = None

    assignment_pairs: tuple[tuple[int, int], ...] | None = None

    contrast: contrasts.Contrast | None = field(init=False, repr=False)

    @classmethod
    def freeze(
        cls,
        original,
        build,
        header,
        groups,
        *,
        slots=4096,
        completion=None,
        retention_domains=None,
        domain_minimums=None,
        instruction_pairs=None,
        assignment_pairs=None,
    ):
        if set(groups) != set(_GROUPS) or not all(groups.values()):
            raise ValueError("missing assessment group")
        prompts = []
        targets = []
        for name in _GROUPS:
            for text, token, piece in groups[name]:
                prompts.append(text)
                targets.append((name, token, piece))
        if instruction_pairs is not None:
            if type(completion) is not Completion:
                raise ValueError("matched instructions require a completion policy")
            instructions.bind(instruction_pairs, targets, prompts, completion)
        bank = Calibration(original, tuple(prompts), header, slots)
        digest = sha(original)
        encoded = bank.encode(original, build)
        if sha(original) != digest:
            raise PermissionError("assessment source changed")
        return cls(
            bank,
            tuple(targets),
            encoded,
            digest,
            completion,
            retention_domains,
            domain_minimums,
            instruction_pairs,
            assignment_pairs,
        )

    def __post_init__(self):
        if (
            type(self.bank) is not Calibration
            or self.bank.continuation is not None
            or type(self.targets) is not tuple
            or len(self.targets) != len(self.bank.prompts)
            or any(
                type(row) is not tuple
                or len(row) != 3
                or type(row[1]) is not int
                or not 0 <= row[1] < 2**32
                or type(row[2]) is not bytes
                for row in self.targets
            )
            or {row[0] for row in self.targets} != set(_GROUPS)
            or type(self.encoded) is not tuple
            or len(self.encoded) != 2 * len(self.targets) + 1
            or any(
                type(x) is not tuple
                or not x
                or any(type(t) is not int or not 0 <= t < 2**32 for t in x)
                for x in self.encoded
            )
            or len(set(self.encoded)) != len(self.encoded)
            or len(self.encoded[0]) < 64
        ):
            raise ValueError("invalid frozen assessment")

        if self.retention_domains is not None:
            domains.validate(
                self.retention_domains,
                sum(k == "retention" for k, _, _ in self.targets),
            )
        if self.domain_minimums is not None:
            domains.validate_minimums(self.retention_domains, self.domain_minimums)
        policy = self.completion
        if policy is not None and (
            type(policy) is not Completion
            or len(policy.answers) != len(self.targets)
            or any(
                len(x) + policy.max_tokens > self.bank.slots for x in self.encoded[1:]
            )
            or any(
                not piece
                or not (
                    answer.startswith(piece)
                    or (policy.stop == "line" and piece.startswith(answer + b"\n"))
                )
                for answer, (_, _, piece) in zip(
                    policy.answers, self.targets, strict=True
                )
            )
        ):
            raise ValueError("incompatible completion targets or capacity")

        if self.instruction_pairs is not None:
            self._pair_indices()
        if self.assignment_pairs is not None:
            assignment.bind(self)
        object.__setattr__(self, "contrast", contrasts.bind(self))

    def _pair_indices(self):
        return instructions.bind(self.instruction_pairs, self.targets, self.bank.prompts, self.completion)

    @property
    def manifest(self):
        protocol = {
            "scorer": _SCORER,
            "original": self.original,
            "header": self.bank.header,
            "header_ids": self.encoded[0],
            "slots": self.bank.slots,
            "cached_tokens": len(self.encoded[0]) // 64 * 64,
            "cases": [
                (p, k, t, b.hex())
                for p, (k, t, b) in zip(self.bank.prompts, self.targets, strict=True)
            ],
        }
        if self.retention_domains is not None:
            protocol["retention_domains"] = self.retention_domains
        if self.domain_minimums is not None:
            protocol["domain_minimums"] = dict(self.domain_minimums)
        if self.completion is not None:
            protocol["completion"] = self.completion.protocol()
        if self.instruction_pairs is not None:
            protocol["matched_v1"] = [
                (p.control, p.challenge, p.operand) for p in self.instruction_pairs
            ]
        if self.assignment_pairs is not None:
            protocol["assignment_line_q8_v1"] = assignment.bind(self)
        if self.contrast is not None:
            protocol["binary_contrast_v1"] = [self.contrast.summary(), self.contrast.pairs]
        data = {"protocol": hashlib.sha256(canonical(protocol)).hexdigest()}
        data[gains.KEY] = gains.targets(self)
        data[gains.DEMO] = gains.targets(self, demonstrations=True)
        if self.instruction_pairs is not None:
            data["instruction_pairs"] = self._pair_indices()
        for mode, off in (("plain", 1), ("catalog", 1 + len(self.targets))):
            panels = {name: [] for name in _GROUPS}
            for i, (name, _, _) in enumerate(self.targets):
                panels[name].append(prefix_id(self.encoded[off + i]))
            data[mode] = panels
        if self.completion is not None:
            data["completion"] = SCORER
        return canonical(data)

    @property
    def repair_roots(self):
        return frozenset(
            self.encoded[i + 1]
            for i, (group, _, _) in enumerate(self.targets)
            if group == "repair"
        )

    def check_repairs(self, rows):
        truth = {tuple(r["x"]): r["target"] for r in rows}
        for i, (name, target, _) in enumerate(self.targets):
            if name == "repair" and truth.get(self.encoded[1 + i]) != target:
                raise PermissionError("assessment target disagrees with verified batch")

    def _capture(self, build, parent, candidate, authorize, *, assignments=None, failures=None):
        captures = {}
        first = {}
        models = {}
        sources = {"original": (self.bank.original, self.original), "parent": parent}
        if candidate is not None:
            sources["candidate"] = candidate
        for role, (path, digest) in sources.items():
            if authorize:
                authorize()
            if sha(path) != digest:
                raise PermissionError("assessment model changed")
            models[role] = digest
            if digest in captures:
                continue
            if self.bank.encode(path, build) != self.encoded:
                raise PermissionError("assessment tokenizer changed")
            if self.completion is None:
                raw = self.bank.capture(
                    path, self.encoded, authorize, modes=("plain", "cached")
                )
            else:
                raw = capture(path, self.bank, self.encoded, self.completion, authorize)
            if assignments is not None:
                assignments[digest] = assignment.capture_pairs(self, path, build, raw, authorize)
            if sha(path) != digest:
                raise PermissionError("assessment model changed")
            if failures is not None:
                failures[digest] = {}
            captures[digest] = {}
            first[digest] = {}
            for mode, tag in (("plain", "plain"), ("catalog", "cached")):
                if failures is not None:
                    failures[digest][mode] = {name: [] for name in _GROUPS}
                panels = {name: [] for name in _GROUPS}
                starts = {name: [] for name in _GROUPS}
                for i, ((name, token, piece), answer) in enumerate(
                    zip(self.targets, raw[tag], strict=True)
                ):
                    if self.completion is None:
                        correct = answer == (token, piece)
                    else:
                        tokens, pieces, _, text, stopped = answer
                        initial = (tokens[0], pieces[0]) == (token, piece)
                        starts[name].append(initial)
                        if failures is not None:
                            failures[digest][mode][name].append(completion_failure(
                                initial, text, stopped, self.completion.answers[i]))
                        correct = (
                            initial and stopped and text == self.completion.answers[i]
                        )
                    panels[name].append(correct)
                captures[digest][mode] = panels
                first[digest][mode] = starts

        return models, captures, first

    def readiness(self, build, parent, *, authorize=None, prior_gains=None, prior_demos=None):
        """Count necessary opportunities for preservation and gains before fitting."""
        manifest = self.manifest
        models, captures, first = self._capture(build, parent, None, authorize)
        if authorize:
            authorize()
        if (
            self.manifest != manifest
            or sha(self.bank.original) != self.original
            or sha(parent[0]) != parent[1]
        ):
            raise PermissionError("assessment references changed")
        levels = {"first_token": captures}
        if self.completion is not None:
            levels = {"first_token": first, "complete": captures}
        panels = {}
        blockers = []
        for level, scores in levels.items():
            panels[level] = {}
            for role, digest in models.items():
                panels[level][role] = {}
                for mode, groups in scores[digest].items():
                    counts = {}
                    panels[level][role][mode] = counts
                    for name, passes in groups.items():
                        correct = sum(passes)
                        counts[name] = {"count": len(passes), "correct": correct}
                        if name == "retention":
                            if not correct:
                                blockers.append(
                                    [level, role, mode, name, "no_correct_reference"]
                                )
                        elif correct == len(passes):
                            blockers.append(
                                [level, role, mode, name, "no_possible_gain"]
                            )
        for required, demos in ((prior_gains, False), (prior_demos, True)):
            if required is not None:
                blockers.extend(gains.parent_blockers(
                    json.loads(manifest), required, levels, models["parent"], demonstrations=demos))
        if authorize:
            authorize()
        result = {
            "models": models,
            "inputs": hashlib.sha256(manifest).hexdigest(),
            "panels": panels,
            "blockers": blockers,
            "passed": not blockers,
        }

        if self.retention_domains is not None:
            result["retention_domains"] = {
                level: {
                    role: {
                        mode: domains.summarize(
                            self.retention_domains, groups["retention"]
                        )
                        for mode, groups in scores[digest].items()
                    }
                    for role, digest in models.items()
                }
                for level, scores in levels.items()
            }
        if self.instruction_pairs is not None:
            evidence = {
                role: {
                    mode: instructions.readiness(self.instruction_pairs, groups)
                    for mode, groups in captures[digest].items()
                }
                for role, digest in models.items()
            }
            result["instruction_pairs"] = evidence
            for role, modes in evidence.items():
                for mode, stats in modes.items():
                    for key in ("control_correct", "challenge_incorrect"):
                        if stats[key] != stats["count"]:
                            blockers.append(["complete", role, mode, "instruction_pairs", key])
            result["passed"] = not blockers
        if self.contrast is not None:
            result["contrast"] = self.contrast.summary()
            blockers.extend(["complete", "design", "both", "held_out", reason]
                            for reason in self.contrast.blockers)
            result["passed"] &= not self.contrast.blockers
        self._apply_coverage(result)
        return result

    def _apply_coverage(self, result):
        if self.domain_minimums is None:
            return
        failures = domains.shortfalls(
            result["retention_domains"],
            self.domain_minimums,
            self.completion is not None,
        )
        result["domain_shortfalls"] = failures
        if "blockers" in result:
            result["blockers"].extend(
                [level, role, mode, field, "insufficient_domain_coverage"]
                for level, role, mode, field, _, _ in failures
            )
        result["passed"] &= not failures

    def measure(self, build, parent, candidate, *, authorize=None):
        records = {} if self.assignment_pairs is not None else None
        failures = {} if self.completion is not None else None
        models, captures, first = self._capture(
            build, parent, candidate, authorize, assignments=records, failures=failures)

        def compare(records):
            return {
                role: paired(records[models[role]], records[candidate[1]])
                for role in ("original", "parent")
            }

        comparisons = compare(captures)
        result = {
            "models": models,
            "inputs": hashlib.sha256(self.manifest).hexdigest(),
            "comparisons": comparisons,
            "passed": all(eligible(v) for v in comparisons.values()),
        }
        if self.completion is not None:
            result["completion_losses"] = loss_counts(comparisons, failures[candidate[1]])
            starts = compare(first)
            result["first_token"] = starts
            result["passed"] &= all(eligible(v) for v in starts.values())
        if self.retention_domains is not None:
            result["retention_domains"] = self.domain_evidence(result)
        if self.instruction_pairs is not None:
            evidence, passed = self._pair_evidence(result)
            result["instruction_pairs"] = evidence
            result["passed"] &= passed
        if records is not None:
            result["assignments"] = assignment.report(self, records, models, comparisons)
        if self.contrast is not None:
            result["contrast"], passed = self.contrast.evidence(comparisons)
            result["passed"] &= passed
        self._apply_coverage(result)
        return result

    def _pair_evidence(self, measured):
        indices = self._pair_indices()
        evidence = {
            role: {
                mode: instructions.summarize(indices, measured["comparisons"][role][mode])
                for mode in ("plain", "catalog")
            }
            for role in ("original", "parent")
        }
        return evidence, all(instructions.passed(s) for m in evidence.values() for s in m.values())

    def domain_evidence(self, measured):
        if self.retention_domains is None:
            raise ValueError("assessment has no domain labels")
        levels = (
            {"first_token": "comparisons"}
            if self.completion is None
            else {"first_token": "first_token", "complete": "comparisons"}
        )
        return {
            level: domains.paired_domains(self.retention_domains, measured[key])
            for level, key in levels.items()
        }

    def check_domain_evidence(self, measured):
        if self.retention_domains is not None and canonical(
            measured.get("retention_domains")
        ) != canonical(self.domain_evidence(measured)):
            raise PermissionError("retention domain evidence disagrees with decisions")
        self.check_coverage(measured)

    def check_coverage(self, measured):
        if self.contrast is not None:
            if "comparisons" in measured:
                expected, passed = self.contrast.evidence(measured["comparisons"])
            else:
                expected, passed = self.contrast.summary(), not self.contrast.blockers
            if canonical(measured.get("contrast")) != canonical(expected) or (
                    not passed and measured["passed"] is not False):
                raise PermissionError("invalid binary contrast evidence")
        if self.instruction_pairs is not None:
            reported = measured.get("instruction_pairs")
            if "comparisons" in measured:
                expected, passed = self._pair_evidence(measured)
                if canonical(reported) != canonical(expected):
                    raise PermissionError("instruction evidence disagrees with decisions")
            else:
                passed = instructions.ready(reported, len(self.instruction_pairs))
            if not passed and measured["passed"] is not False:
                raise PermissionError("invalid instruction verdict")
        if self.domain_minimums is not None:
            failures = domains.shortfalls(
                measured["retention_domains"],
                self.domain_minimums,
                self.completion is not None,
            )
            if canonical(measured.get("domain_shortfalls")) != canonical(failures) or (
                failures and measured["passed"] is not False
            ):
                raise PermissionError("invalid domain coverage verdict")
