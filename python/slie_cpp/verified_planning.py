"""Host-bound, verified-only selection for local public planning."""

from dataclasses import dataclass, field, replace
from hashlib import sha256

from .calibration import Calibration
from .evaluation import domains
from .evaluation.checkpoint import canonical
from .evaluation.engine import sha
from .evaluation.verified_changes import LineEvidence, classify
from .planning_guards import PlanningBank, _Plan
from .profile_inputs import verify_inputs
from .secret_exclusion import excluded


def _stream(row):
    return row.ids, row.pieces, row.finish, row.stopped


@dataclass(frozen=True)
class VerifiedPlanning:
    bank: PlanningBank
    generation: int
    calibration: Calibration = field(repr=False)
    inputs: str
    labels: tuple[str, ...]
    evidence: tuple[LineEvidence, ...] = field(repr=False)
    minimums: tuple[tuple[str, int], ...]
    paired_contexts: bool = False
    single_context_slots: int = 0
    parent_grades: str | None = None
    require_all_fields: bool = False
    complete_decision_cap: int | None = None

    def _quotas(self, *, all_fields=False):
        quotas = dict(self.minimums)
        if all_fields or self.require_all_fields:
            for label in self.labels:
                quotas.setdefault(label, 1)
        return quotas

    @property
    def prompt_limit(self):
        return (self.bank.limit - self.single_context_slots) // (2 if self.paired_contexts else 1)

    def __post_init__(self):
        if (
            type(self.bank) is not PlanningBank
            or self.bank.max_tokens < 2
            or type(self.generation) is not int
            or self.generation < 0
            or type(self.calibration) is not Calibration
            or self.calibration.continuation is None
            or self.calibration.continuation.stop != "line"
            or self.calibration.continuation.max_tokens < self.bank.max_tokens
            or len(self.calibration.prompts) != len(self.bank.prefixes)
            or type(self.inputs) is not str
            or len(self.inputs) != 64
            or type(self.evidence) is not tuple
            or len(self.evidence) != len(self.bank.prefixes)
            or any(type(x) is not LineEvidence for x in self.evidence)
        ):
            raise ValueError("invalid verified planning policy")
        cap = self.complete_decision_cap
        if cap is not None and (type(cap) is not int or not self.paired_contexts
                                or not self.bank.limit <= cap <= 32):
            raise ValueError("invalid complete response decision cap")
        if type(self.require_all_fields) is not bool:
            raise ValueError("invalid field coverage policy")
        domains.validate(self.labels, len(self.bank.prefixes))
        domains.validate_minimums(self.labels, self.minimums)
        if self.parent_grades is not None and (
            not self.paired_contexts or type(self.parent_grades) is not str
            or len(self.parent_grades) != 64 or any(c not in "0123456789abcdef" for c in self.parent_grades)
        ):
            raise ValueError("invalid parent grade binding")
        slots = self.single_context_slots
        if (type(slots) is not int or not 0 <= slots < self.bank.limit
                or (slots and not self.paired_contexts)):
            raise ValueError("single-context slots require paired planning and a remaining pair")
        if type(self.paired_contexts) is not bool or (self.paired_contexts and (self.bank.limit - slots) % 2):
            raise ValueError("paired contexts require an even decision budget")
        if self.paired_contexts and any(
            excluded(self.calibration.header, prompt.encode())
            for prompt in self.calibration.prompts
        ):
            raise PermissionError("public planning context excluded")
        if sum(n for _, n in self.minimums) > self.prompt_limit:
            raise ValueError("verified minimums exceed selection budget")

    def input_id(self):
        keys = [
            (
                x.unique,
                *[
                    v.hex() if v is not None else None
                    for v in (x.expected, x.independent)
                ],
            )
            for x in self.evidence
        ]
        b = self.bank
        return sha256(
            canonical(
                [
                    "verified-planning-paired-v1" if self.paired_contexts else "verified-planning-v1",
                    b.scope,
                    b.parent,
                    b.profile,
                    self.generation,
                    b.limit,
                    b.max_tokens,
                    self.inputs,
                    self.labels,
                    keys,
                    sorted(self.minimums),
                    *([["complete-decisions-v1", self.complete_decision_cap]] if self.complete_decision_cap else []),
                    *(["all-fields-v1"] if self.require_all_fields else []),
                    *([["parent-grades-v1", self.parent_grades]] if self.parent_grades else []),
                    *([["single-context-v1", self.single_context_slots]] if self.single_context_slots else []),
                ]
            )
        ).hexdigest()

    def bind(self, bank, generation, header):
        if (
            bank != self.bank
            or generation != self.generation
            or header != self.calibration.header
        ):
            raise PermissionError("stale verified planning policy")

    def _encode(self, path, build):
        encoded = self.calibration.encode(path, build)
        n = len(self.bank.prefixes)
        if (
            self.calibration.input_id(encoded) != self.inputs
            or encoded[1 : n + 1] != self.bank.prefixes
        ):
            raise PermissionError("verified planning input drift")
        return encoded

    def _grade(self, path, encoded, check):
        captures = self.calibration.capture(path, encoded, check)
        if captures["cached"] != captures["header"]:
            raise ValueError("verified planning cache mismatch")
        outcomes = {}
        for mode in ("plain", "cached"):
            grades = []
            for row, key in zip(captures[mode], self.evidence, strict=True):
                stream = _stream(row)
                verdict = classify(
                    stream, stream, key, limit=self.calibration.continuation.max_tokens
                )
                grades.append(verdict["reason"] or verdict["outcome"])
            outcomes[mode] = grades
        return outcomes, captures

    def _parent(
        self, parent, profile, build, authorize, *, reserved, scope, generation
    ):
        bank = self.bank

        def check():
            if authorize() is False:
                raise PermissionError("planning revoked")
            bank.authorize(scope, bank.parent, bank.profile)

        def verify():
            check()
            if (
                generation != self.generation
                or sha(parent) != bank.parent
                or sha(profile) != bank.profile
            ):
                raise PermissionError("stale verified planning sources")
            check()

        verify()
        verify_inputs(profile, bank.parent, bank.prefixes)
        encoded = self._encode(parent, build)
        if not reserved:
            raise PermissionError("missing reserved prompts")
        other = tuple(map(tuple, reserved))
        if not other or not all(other):
            raise PermissionError("empty exclusion")
        bank.check_separation(other)
        header = replace(bank, prefixes=encoded[len(bank.prefixes) + 1 :])
        header.check_separation(other + bank.prefixes)
        check()
        grades, captures = self._grade(parent, encoded, check)
        verify()
        if self.parent_grades and self.parent_grades != sha256(canonical(grades)).hexdigest():
            raise PermissionError("verified parent grades changed")
        return grades, captures, header, other, verify, check

    def cover_single_contexts(
        self, parent, profile, build, authorize, *, reserved, scope, generation, max_decisions
    ):
        """Size a paired policy from approved parent outcomes before any training."""
        if (not self.paired_contexts or self.single_context_slots or self.parent_grades
                or type(max_decisions) is not int or not self.bank.limit <= max_decisions <= 32):
            raise ValueError("expected unsized paired policy and bounded decision budget")
        grades, *_ = self._parent(parent, profile, build, authorize, reserved=reserved,
                                  scope=scope, generation=generation)
        _, report = self.coverage(grades)
        slots = sum(1 for _ in self._single_successes(grades))
        required = max(self.bank.limit, 2 * sum(self._quotas().values())) + slots
        limit = min(max_decisions, len(self.bank.prefixes))
        sized = None
        if required <= limit:
            sized = replace(self, bank=replace(self.bank, limit=required), single_context_slots=slots,
                            parent_grades=sha256(canonical(grades)).hexdigest())
            _, report = sized.coverage(grades)
        else:
            full = report["all_fields"]
            full["minimum_decisions"] += slots
            full.update(budget_gap=max(0, full["minimum_decisions"] - limit), feasible=False)
        report.update(required=required, capacity=limit, single_required=slots,
                      passed=report["passed"] and required <= limit)
        return (sized if report["passed"] else None), report

    def prepare(
        self, parent, profile, build, authorize, *, reserved, scope, generation, preview_windows=False
    ):
        if type(preview_windows) is not bool or (preview_windows and not self.paired_contexts):
            raise ValueError("window preview requires paired verified planning")
        bank = self.bank
        grades, captures, header, other, verify, check = self._parent(
            parent, profile, build, authorize, reserved=reserved, scope=scope, generation=generation
        )
        eligible, report = self.coverage(grades)
        if not report["passed"]:
            return None, report
        traces = bank.trace(parent, build, check, reserved=other)
        prefixed = None
        if self.paired_contexts:
            prefixed = header.trace(parent, build, check, reserved=other + bank.prefixes)

        def position(mode, i, trace):
            response = captures[mode][i]
            if self.paired_contexts:
                header_text = self.calibration.header if mode == "cached" else ""
                if excluded(header_text + self.calibration.prompts[i], b"".join(response.pieces)):
                    raise PermissionError("public planning response excluded")
            if tuple(t for t, _ in trace) != response.ids[: bank.max_tokens]:
                raise ValueError("planning trace disagrees with verified generation")
            j = max(range(len(trace)), key=lambda k: trace[k][1])
            return j, trace[j][1]

        if preview_windows:
            # Verify even the unselected and one-context-only successes before
            # admitting any of their parent tokens to the offline scorer.
            for mode,records in (("plain",traces),("cached",prefixed)):
                for i,grade in enumerate(grades[mode]):
                    if grade == "kept":
                        position(mode,i,records[i])
        ranked = []
        for i in eligible:
            j, risk = position("plain", i, traces[i])
            k = None
            if prefixed is not None:
                k, other_risk = position("cached", i, prefixed[i])
                risk = max(risk, other_risk)
            ranked.append((-risk, i, j, k))
        ranked.sort()
        chosen = []
        for label, n in sorted(self._quotas().items()):
            chosen.extend([r for r in ranked if self.labels[r[1]] == label][:n])
        for row in ranked:
            if len(chosen) == self.prompt_limit:
                break
            if row not in chosen:
                chosen.append(row)
        if len(chosen) != self.prompt_limit:
            raise ValueError("incomplete verified selection")
        if self.single_context_slots:
            # Only the correctly completed context supplies a target. Preserve
            # the paired quota and domain minima before adding these rows.
            singles = []
            for mode, i in self._single_successes(grades):
                trace = traces[i] if mode == "plain" else prefixed[i]
                j, risk = position(mode, i, trace)
                singles.append((-risk, i, j if mode == "plain" else None,
                                j if mode == "cached" else None))
            chosen.extend(sorted(singles)[:self.single_context_slots])
        verify()

        cap = self.complete_decision_cap
        if cap is not None:
            required = truncated = 0
            by_mode = {}
            for mode, column in (("plain", 2), ("cached", 3)):
                lengths = [len(captures[mode][r[1]].ids) for r in chosen if r[column] is not None]
                required += sum(lengths)
                truncated += sum(n > bank.max_tokens for n in lengths)
                by_mode[mode] = dict(responses=len(lengths), decisions=sum(lengths),
                                     later=sum(lengths) - len(lengths))
            report["complete_responses"] = dict(
                contexts=by_mode, required=required, cap=cap, truncated=truncated,
                budget_gap=max(0, required - cap),
            )
            if truncated or required > cap:
                report["passed"] = False
                return None, report

        def make_plan(source, records, column):
            return _Plan(
                source, tuple(tuple(token for token, _ in t) for t in records),
                tuple((r[1], j) for r in chosen if r[column] is not None
                      for j in (range(len(records[r[1]])) if cap else (r[column],))),
            )

        plan = make_plan(bank, traces, 2)
        paired = make_plan(header, prefixed, 3) if prefixed is not None else None
        selected = {name: dict(plain=0, cached=0, paired=0) for name in report["fields"]}
        for _, i, j, k in chosen:
            counts = selected[self.labels[i]]
            counts["plain"] += int(j is not None)
            counts["cached"] += int(k is not None)
            counts["paired"] += int(j is not None and k is not None)
        column = "paired" if self.paired_contexts else "plain"
        if any(selected[label][column] < n for label,n in self._quotas().items()):
            raise ValueError("verified selection missed required fields")
        report["selected"] = selected
        report["unrepresented"] = sorted(k for k,v in selected.items() if not v[column])
        anchors = ()
        if cap:
            anchors = tuple(tuple((r[1], r[c]) for r in chosen if r[c] is not None) for c in (2, 3))
        return _VerifiedPlan(self, plan, grades, paired, preview_windows, anchors), report

    @staticmethod
    def _single_successes(grades):
        for i, pair in enumerate(zip(grades["plain"], grades["cached"], strict=True)):
            if pair == ("kept", "both_incorrect"):
                yield "plain", i
            elif pair == ("both_incorrect", "kept"):
                yield "cached", i

    def coverage(self, grades):
        fields = {}
        eligible = []
        for i, (label, a, b) in enumerate(
            zip(self.labels, grades["plain"], grades["cached"], strict=True)
        ):
            row = fields.setdefault(label, {"plain": {}, "cached": {}, "paired": 0})
            for mode, value in (("plain", a), ("cached", b)):
                key = {"kept": "correct", "both_incorrect": "incorrect"}.get(
                    value, value
                )
                row[mode][key] = row[mode].get(key, 0) + 1
            if a == b == "kept":
                eligible.append(i)
                row["paired"] += 1
        quotas = self._quotas()
        shortfalls = [name for name, n in quotas.items() if fields[name]["paired"] < n]
        full = self._quotas(all_fields=True)
        missing = sorted(name for name,n in full.items() if fields[name]["paired"] < n)
        needed = sum(full.values()) * (2 if self.paired_contexts else 1) + self.single_context_slots
        gap = max(0, needed - self.bank.limit)
        report = {
            "fields": fields,
            "eligible": len(eligible),
            "budget": self.bank.limit,
            "shortfalls": shortfalls,
            "prompt_limit": self.prompt_limit,
            "all_fields": dict(required=self.require_all_fields, minimum_decisions=needed,
                               budget_gap=gap, shortfalls=missing),
            "passed": (not shortfalls and len(eligible) >= self.prompt_limit
                       and sum(quotas.values()) <= self.prompt_limit),
        }
        if self.single_context_slots:
            available = sum(1 for _ in self._single_successes(grades))
            report.update(single_available=available, single_required=self.single_context_slots,
                          passed=report["passed"] and available >= self.single_context_slots)
        report["all_fields"]["feasible"] = report["passed"] and not gap and not missing
        return eligible, report


@dataclass(frozen=True)
class _VerifiedPlan:
    policy: VerifiedPlanning
    plan: _Plan = field(repr=False)
    grades: dict = field(repr=False)
    paired: _Plan | None = field(default=None, repr=False)

    preview_windows: bool = False

    anchors: tuple = field(default=(), repr=False)

    def anchor_rows(self):
        """Preserve the original risk-selected group mean as a separate veto."""
        rows = []
        for plan, chosen in zip((self.plan, self.paired), self.anchors, strict=True):
            if not set(chosen) <= set(plan.chosen):
                raise ValueError("missing risk-selected decision")
            rows.extend(replace(plan, chosen=chosen).rows())
        if len(rows) != self.policy.bank.limit:
            raise ValueError("incomplete risk-selected group")
        return rows

    def windows(self):
        if not self.preview_windows or self.paired is None:
            raise PermissionError("planning preview unavailable")
        b = self.policy.bank
        b.authorize(b.scope,b.parent,b.profile)
        groups = {}
        for mode,plan in (("plain",self.plan),("header",self.paired)):
            selected = dict(plan.chosen)
            grades = self.grades["plain" if mode=="plain" else "cached"]
            groups[mode] = [
                dict(x=list(x),y=list(y),selected="all" if self.policy.complete_decision_cap and i in selected else selected.get(i))
                for i,(x,y,grade) in enumerate(zip(plan.bank.prefixes,plan.targets,grades,strict=True))
                if grade=="kept"
            ]
        return dict(groups=groups,plan=self.input_id(),expires=b.expires)

    def rows(self):
        rows = self.plan.rows()
        if self.paired is not None:
            rows.extend(self.paired.rows())
        cap = self.policy.complete_decision_cap
        if cap is not None:
            responses = 0
            for plan in (self.plan, self.paired):
                indices = {i for i, _ in plan.chosen}
                responses += len(indices)
                expected = {(i, j) for i in indices for j in range(len(plan.targets[i]))}
                if len(plan.chosen) != len(expected) or set(plan.chosen) != expected:
                    raise ValueError("partial verified response")
            if responses != self.policy.bank.limit or len(rows) > cap:
                raise ValueError("invalid complete response budget")
        elif len(rows) != self.policy.bank.limit:
            raise ValueError("incomplete verified guard budget")
        return rows

    def input_id(self):
        inputs = [self.policy.input_id(), self.plan.input_id(), self.grades]
        if self.paired is not None:
            inputs.append(self.paired.input_id())
        if self.anchors:
            inputs.append(self.anchors)
        return sha256(canonical(inputs)).hexdigest()

    def single_context_outcomes(self, current):
        """Count complete verified answers, independently of selected token drift."""
        selected = {"plain": {i for i,_ in self.plan.chosen}, "cached": set()}
        if self.paired is not None:
            selected["cached"] = {i for i,_ in self.paired.chosen}
        report = {}
        for mode in selected:
            if len(current[mode]) != len(self.grades[mode]):
                raise ValueError("incomplete context grades")
            report[mode] = dict(eligible=0, selected=0, lost_selected=0, lost_unselected=0)
        for mode, i in self.policy._single_successes(self.grades):
            group = report[mode]
            chosen = i in selected[mode]
            group["eligible"] += 1
            group["selected"] += int(chosen)
            if current[mode][i] != "kept":
                group["lost_selected" if chosen else "lost_unselected"] += 1
        return report

    def review(self, parent, candidate, digest, build, authorize):
        def check():
            if authorize() is False:
                raise PermissionError("planning revoked")
            b = self.policy.bank
            b.authorize(b.scope, b.parent, b.profile)

        check()
        report = self.plan.review(parent, candidate, digest, build, check)
        if self.paired is not None:
            header = self.paired.review(parent, candidate, digest, build, check)
            report = {**report, "header": header, "passed": report["passed"] and header["passed"]}
        encoded = self.policy._encode(candidate, build)
        current, _ = self.policy._grade(candidate, encoded, check)
        losses = {
            mode: sum(
                a == "kept" and b != "kept"
                for a, b in zip(old, current[mode], strict=True)
            )
            for mode, old in self.grades.items()
        }
        check()
        if sha(parent) != self.policy.bank.parent or sha(candidate) != digest:
            raise PermissionError("verified planning model changed")
        check()
        return {
            **report,
            "verified_losses": losses,
            "single_context": self.single_context_outcomes(current),
            "passed": report["passed"] and not any(losses.values()),
        }
