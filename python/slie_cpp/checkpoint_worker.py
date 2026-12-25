"""Local single-generation GGUF training from authorized, public token decisions."""

import hashlib
import json
import math
import os
import stat
import subprocess
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

from .calibration import Calibration, ReferenceCache
from .checkpoints import CPU_Q8_FP32_KV, CheckpointPair, require_execution
from .conversion_audit import validate_evidence
from .deployment import Deployment, EvidenceRejected
from .evaluation import gains
from .evaluation.checkpoint import Assessment, canonical, counts, eligible, prefix_id
from .evaluation.completion import SCORER as COMPLETION_SCORER
from .evaluation.engine import sha
from .evaluation.instructions import validate_indices
from .guard_audit import audit, guard_passed
from .planning_guards import PlanningBank
from .profile_inputs import verify_inputs
from .releases import ReleaseEvidence, _unique
from .review import IndependentReview, ReviewDecision
from .replay_context import ReplayContext, ReplayInfeasible
from .sequence_targets import check_boundaries, expand, interiors
from .secret_exclusion import screen_repair
from .training_scratch import NO_IMPROVEMENT, training_directory
from .verified_planning import VerifiedPlanning


class _GuardRegression(EvidenceRejected):
    """Carry validated aggregate evidence to the worker's authorization boundary."""

    def __init__(self, path, digest, counts):
        super().__init__("native guard regression")
        self.path = path
        self.digest = digest
        self.counts = counts


def _guard_counts(rows, report):
    # Never serialize subprocess JSON directly. Retain no case indices or tokens.
    counts = Counter(row["guard"] for row in rows if "guard" in row)
    if not counts or set(counts) != set(report):
        raise EvidenceRejected("native guard regression: mismatched groups")
    result = {}
    for name, n in counts.items():
        vote = report[name]
        lost = vote.get("lost")
        mean = vote.get("mean_nll_increase")
        if (
            name not in ("confidence", "profile")
            or type(vote.get("count")) is not int
            or vote["count"] != n
            or type(lost) is not list
            or any(type(i) is not int or not 0 <= i < n for i in lost)
            or len(set(lost)) != len(lost)
            or type(mean) not in (int, float)
            or not math.isfinite(mean)
            or vote.get("passed") is not guard_passed(lost, mean)
        ):
            raise EvidenceRejected("native guard regression: inconsistent counts")
        result[name] = {"count": n, "losses": len(lost), "passed": vote["passed"]}
    return result


class ShadowRejected(EvidenceRejected):
    """A separate synthetic serving replay changed before independent approval."""


class PreviouslyRejected(EvidenceRejected):
    """Unchanged authorized batch already vetoed in this generation."""


class AssessmentRejected(EvidenceRejected):
    """Frozen independent panels failed before approval."""


class AssessmentInfeasible(EvidenceRejected):
    """The references cannot satisfy the frozen release criteria."""


class ReferenceConflict(EvidenceRejected):
    """Protected reference behaviors disagree before fitting."""


class PlanningRejected(EvidenceRejected):
    """A parent decision changed within the authorized planning window."""


class CalibrationRejected(EvidenceRejected):
    """A native winner or cached response changed on protected public prompts."""


def check_manifest(raw, rows, calibration=(), *, prior_gains=None, prior_demos=None):
    panels = json.loads(raw, object_pairs_hook=_unique)
    tracked = type(panels) is dict and gains.KEY in panels
    complete = type(panels) is dict and "completion" in panels
    if tracked:
        bindings = panels.pop(gains.KEY)
    demos = type(panels) is dict and gains.DEMO in panels
    if demos:
        demo_bindings = panels.pop(gains.DEMO)
    paired = type(panels) is dict and "instruction_pairs" in panels
    if paired:
        indices = panels.pop("instruction_pairs")
    if (
        type(panels) is dict
        and "completion" in panels
        and panels.pop("completion") != COMPLETION_SCORER
    ):
        raise ValueError("unknown completion protocol")
    if type(panels) is not dict or set(panels) != {"plain", "catalog", "protocol"}:
        raise ValueError("both contexts required")
    protocol = panels.pop("protocol")
    if (
        type(protocol) is not str
        or len(protocol) != 64
        or any(c not in "0123456789abcdef" for c in protocol)
    ):
        raise ValueError("invalid protocol digest")
    if paired:
        validate_indices(indices, complete, panels)
    train = {prefix_id(r["x"]) for r in rows}
    repairs = {prefix_id(r["x"]) for r in rows if r["repair"]}
    seen = {prefix_id(x) for x in calibration}
    if seen & train:
        raise PermissionError("calibration overlaps training")
    for mode, groups in panels.items():
        if type(groups) is not dict or set(groups) != {
            "repair",
            "retention",
            "held_out",
        }:
            raise ValueError("missing evaluation panel")
        for name, items in groups.items():
            if (
                type(items) is not list
                or not items
                or any(type(x) is not str or len(x) != 64 for x in items)
            ):
                raise ValueError("invalid case list")
            ids = set(items)
            if (
                len(ids) != len(items)
                or seen & ids
                or (name != "repair" and ids & train)
            ):
                raise PermissionError("evaluation overlap")
            if mode == "plain" and name == "repair" and not repairs <= ids <= train:
                raise PermissionError("repair panel does not cover batch")
            seen.update(ids)
    if tracked:
        gains.coverage(panels, bindings, complete, [] if prior_gains is None else prior_gains)
    elif prior_gains:
        raise ValueError("missing prior gain evidence")
    if demos:
        gains.coverage(panels, demo_bindings, complete,
                       [] if prior_demos is None else prior_demos, demonstrations=True)
    elif prior_demos:
        raise ValueError("missing prior demonstration evidence")


def _check_prefixed_demos(assessment, required, context):
    """Require authorized coverage even if the plain prompt still needs repair."""
    if not required:
        return
    pending = gains.replay_obligations(json.loads(assessment.manifest), required, context="catalog")
    roots = context.encoded[1 + len(context.targets):]
    for root, tokens, protected in zip(roots, context.targets, context.protected, strict=True):
        level = pending.pop(prefix_id(root), None)
        if level is None:
            continue
        if not protected or (level and protected != len(tokens)):
            raise ReplayInfeasible("incomplete prefixed demonstration protection")
        # Expansion already checked multi-token grants against the frozen
        # answer and stop. A single token must itself finish the answer.
        if level and len(tokens) == 1:
            i = assessment.encoded.index(root) - 1 - len(assessment.targets)
            try:
                _check_single_answer(assessment, i, tokens)
            except PermissionError as exc:
                raise ReplayInfeasible("incomplete prefixed demonstration grant") from exc
    if pending:
        raise ReplayInfeasible("missing prefixed demonstration grant")


def _check_single_answer(assessment, i, tokens):
    from .sequence_targets import answer
    _, token, piece = assessment.targets[i]
    policy = assessment.completion
    text = answer(tokens, {token: (False, piece)}, policy.stop)
    if text != policy.answers[i]:
        raise PermissionError("incomplete demonstration replay")


def _check_demo_replay(assessment, required, records, rows, expanded):
    """A plain success must be guarded under a live grant, even in direct worker calls."""
    if not required:
        return
    obligations = gains.replay_obligations(json.loads(assessment.manifest), required)
    guards = {tuple(row["x"]) for row in rows
              if not row["repair"] and row.get("guard") == "confidence"}
    guards.difference_update(tuple(row["x"]) for row in rows if row["repair"])
    for record in records:
        root = record.ids[:record.first]
        level = obligations.pop(prefix_id(root), None)
        if level is None:
            continue
        if root not in guards:
            raise PermissionError("prior demonstration requires a protected first token")
        if level:
            if not record.replay_only:
                raise PermissionError("prior demonstration requires verified complete replay")
            if not expanded:
                # A single-token replay can cover a full response only when
                # its measured piece contains the answer and line ending.
                i = assessment.encoded.index(root) - 1
                _check_single_answer(assessment, i, record.ids[record.first:])
    if obligations:
        raise PermissionError("missing prior demonstration grant")


def _assessment_veto(assessment, measured):
    """Share the worker's pre-approval decision with stored row preflight."""
    levels = ["comparisons"]
    if assessment.completion is not None:
        levels.append("first_token")
    inherited = {}
    passed = measured["passed"] is True
    for level in levels:
        pairs = measured[level]
        for role in ("original", "parent"):
            passed &= eligible(pairs[role])
        losses = {}
        for mode in ("plain", "catalog"):
            for group in ("repair", "retention", "held_out"):
                before = pairs["original"][mode][group]
                previous = pairs["parent"][mode][group]
                if len(before) != len(previous):
                    raise EvidenceRejected("unaligned assessment panels")
                for (original, edited), (parent, current) in zip(before, previous, strict=True):
                    if edited != current:
                        passed = False
                    elif not original and parent and not current:
                        key = losses.setdefault(mode, {})
                        key[group] = key.get(group, 0) + 1
        if losses:
            inherited[level] = losses
    if passed:
        return None
    summary = counts(measured["comparisons"])
    if "contrast" in measured:
        summary["contrast"] = measured["contrast"]
    if inherited:
        summary["inherited_losses"] = inherited
    if assessment.instruction_pairs is not None:
        summary["instruction_pairs"] = measured["instruction_pairs"]
    if assessment.retention_domains is not None:
        summary["retention_domains"] = measured["retention_domains"]
    if assessment.domain_minimums is not None:
        summary["domain_shortfalls"] = measured["domain_shortfalls"]
    if assessment.completion is not None:
        summary["first_token"] = counts(measured["first_token"])
        if "completion_losses" in measured:
            summary["completion_losses"] = measured["completion_losses"]
    return summary


class CheckpointWorker:
    """Train in a separate interpreter. Only an independent host can approve a release."""

    protect = True

    @staticmethod
    def screen_rows(build, parent, candidate, *, targets, calibration, encoded,
                    assessment, authorize):
        """Read-only preflight of approved Q8 output rows. Never grants release."""
        from .row_audit import verify_export

        authorize()
        if assessment.completion is None or calibration.original != assessment.bank.original:
            raise EvidenceRejected("complete assessment with matching original required")
        manifest = assessment.manifest
        scope = verify_export(parent[0], candidate[0], parent[1], candidate[1], targets)
        report = calibration.replay(build, encoded, assessment.original, parent, candidate,
                                    authorize=authorize)
        if report["passed"] is not True:
            raise CalibrationRejected("native calibration regression")
        measured = assessment.measure(build, parent, candidate, authorize=authorize)
        assessment.check_domain_evidence(measured)
        authorize()
        if (assessment.manifest != manifest
                or measured["inputs"] != hashlib.sha256(manifest).hexdigest()
                or measured["models"] != report["models"]
                or sha(parent[0]) != parent[1] or sha(candidate[0]) != candidate[1]
                or sha(calibration.original) != assessment.original):
            raise EvidenceRejected("row review inputs changed")
        veto = _assessment_veto(assessment, measured)
        authorize()
        return dict(scope=scope, calibration=report, measured=measured, veto=veto)

    def __init__(
        self,
        deployment,
        model,
        directory,
        *,
        python,
        build,
        profile,
        budget,
        batch_size,
        evaluate,
        assessment,
        calibration,
        planning=None,
        verified_planning=None,
        edit_radius=None,
        factor_bytes=None,
        restore_confidence=False,
        align_native=False,
        cpu_fit=False,
        paired_replay=False,
    ):
        if (
            not isinstance(deployment, Deployment)
            or deployment._shared
            or len(deployment.workers) != 1
        ):
            raise ValueError("requires local checkpoint deployment")
        pair = deployment.workers[0].engine
        if (
            not isinstance(pair, CheckpointPair)
            or pair._journal is None
            or pair._journal.scope != deployment._scope
        ):
            raise ValueError("requires matching release journal")
        if (
            not callable(evaluate)
            or type(assessment) is not Assessment
            or assessment.original != pair._journal.initial
            or type(batch_size) is not int
            or not 0 < batch_size < deployment._max_records
            or type(restore_confidence) is not bool
            or type(cpu_fit) is not bool
            or type(paired_replay) is not bool
            or type(align_native) is not bool
            or ((restore_confidence or align_native) and edit_radius is not None)
            or type(budget) is not int
            or (factor_bytes is not None and (type(factor_bytes) is not int or factor_bytes < 1))
            or (
                edit_radius is not None
                and (
                    type(edit_radius) not in (int, float)
                    or not math.isfinite(edit_radius)
                    or edit_radius <= 0
                )
            )
            or budget < 1
        ):
            raise ValueError("invalid checkpoint worker policy")
        if len(assessment.repair_roots) > deployment._max_records:
            raise ValueError("repair panel exceeds record_capacity")
        if batch_size > len(assessment.repair_roots):
            raise ValueError("repair batch exceeds frozen panel")
        with pair._lock:
            pair._check()
            require_execution(pair._live.engine, CPU_Q8_FP32_KV)
        self._deployment = deployment
        self.pair = pair
        self.model = Path(model)
        self.parent = sha(self.model)
        self.generation = pair.release_generation
        self.directory = Path(directory)
        self.python = python
        self.build = Path(build)
        self.profile = Path(profile)
        self.profile_hash = sha(self.profile)
        self.budget = budget
        self._factor_bytes = factor_bytes
        self._restore_confidence = restore_confidence
        self._cpu_fit = cpu_fit
        self._paired_replay = paired_replay
        self.last_replay_context = None
        self._align_native = align_native
        self._edit_radius = edit_radius
        self._batch_size = batch_size
        self.evaluate = evaluate
        if (
            sha(assessment.bank.original) != assessment.original
            or assessment.bank.encode(assessment.bank.original, self.build)
            != assessment.encoded
        ):
            raise PermissionError("unverified assessment inputs")
        self._assessment = assessment
        self.manifest = assessment.manifest
        self._prior_gains, self._prior_demos = pair._journal.prior_obligations(self.parent)
        panels = json.loads(self.manifest)
        for required, key in ((self._prior_gains, gains.KEY), (self._prior_demos, gains.DEMO)):
            if required:
                gains.coverage(panels, panels[key], "completion" in panels, required,
                               demonstrations=key == gains.DEMO)
        # A previously correct opening can still need a suffix repair if
        # the successor grades complete responses for the first time.
        mandatory = gains.replay_obligations(panels, self._prior_demos)
        replay_count = sum(level == 1 or assessment.completion is None
                           for level in mandatory.values())
        if batch_size + replay_count > len(assessment.repair_roots):
            raise ValueError("prior replay leaves too few repair roots")
        self.last_assessment = None
        self.last_conversion = None
        self.last_attribution = None
        if (
            type(calibration) is not Calibration
            or calibration.header != assessment.bank.header
            or sha(calibration.original) != pair._journal.initial
        ):
            raise PermissionError(
                "requires public calibration on the original checkpoint"
            )
        self._calibration = calibration
        if planning is not None:
            if type(planning) is not PlanningBank:
                raise TypeError("expected host planning bank")
            planning.authorize(deployment._scope, self.parent, self.profile_hash)
            verify_inputs(self.profile, self.parent, planning.prefixes)
        if verified_planning is not None:
            if type(verified_planning) is not VerifiedPlanning:
                raise TypeError("expected verified planning policy")
            verified_planning.bind(planning, self.generation, calibration.header)
        self._verified_planning = verified_planning
        self._verified_id = verified_planning.input_id() if verified_planning else None
        self.last_verified_coverage = None
        self.last_step_rejection = None
        self._planning = planning
        self._references = ReferenceCache()
        self.last_preflight = None
        self.last_shadow_preflight = None
        self.last_readiness = None
        self._encoded = calibration.encode(calibration.original, self.build)
        self.last_calibration = None
        self.last_planning = None
        self._veto_cases = None
        self.closed = False
        if not self.current():
            raise PermissionError("wrong checkpoint parent")

    @property
    def calibration(self):
        return self._calibration

    def _current_locked(self):
        return (
            not self.closed
            and self.pair._state == "single"
            and not self.pair._live.failed
            and self.pair._live.digest == self.parent
            and self.pair._journal.generation == self.generation
        )

    def current(self, *, blocking=True):
        if not self.pair._lock.acquire(blocking=blocking):
            return False
        try:
            return self._current_locked()
        finally:
            self.pair._lock.release()

    def _fit_input(self, rows):
        return {"model": self.parent, "rows": rows}

    def _train_checked(self, root, rows, context, authorize):
        return self._train(root, rows)

    def _train(self, root, rows):
        source = root / "decisions.json"
        payload = self._fit_input(rows)
        windows = getattr(self, "_trainer_windows", None)
        window_id = None
        if windows is not None:
            from .window_preview import bind_rows
            window_id = bind_rows(windows, rows)
            payload["planning_windows"] = windows
        source.write_text(json.dumps(payload))
        out = root / "fit"
        failed = None
        try:
            subprocess.run(
                [
                    self.python,
                    "-m",
                    "slie_cpp.internal_debug",
                    self.model,
                    source,
                    out,
                    "--build",
                    self.build,
                    "--profile",
                    self.profile,
                    "--budget-per-matrix",
                    str(self.budget),
                    "--protect-rivals",
                    "--audit-conversion",
                    *(["--align-native"] if self._align_native else []),
                    *(["--restore-confidence"] if self._restore_confidence else []),
                    *(["--cpu-fit"] if self._cpu_fit else []),
                    *(
                        ["--factor-bytes", str(self._factor_bytes)]
                        if self._factor_bytes is not None
                        else []
                    ),
                    *(
                        ["--edit-radius", str(self._edit_radius)]
                        if self._edit_radius is not None
                        else []
                    ),
                ],
                check=True,
                timeout=self._deployment._deadline,
                pass_fds=getattr(self, "_trainer_fds", ()),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except subprocess.CalledProcessError as exc:
            if (exc.returncode == NO_IMPROVEMENT and (out / "fit_rejected.json").is_file()
                    and not (out / "candidate.gguf").exists() and not (out / "edits").exists()):
                from .step_rejection import diagnostic
                self.last_step_rejection = diagnostic(
                    out / "fit_rejected.json", rows, restore_confidence=self._restore_confidence
                )
                raise PlanningRejected("no improving protected step") from exc
            if not (out / "guard_audit.json").exists():
                raise
            failed = exc
        meta = json.loads((out / "training.json").read_text())
        path = out / "candidate.gguf"
        candidate_id = sha(path)
        if (
            meta.get("window_id") != window_id
            or meta.get("answer_pairs") != payload.get("answer_pairs")
            or meta.get("selection_groups") != payload.get("selection_groups")
            or meta.get("challengers", False) is not False
            or meta.get("normalized", False) is not False
            or meta.get("project_replay", False) is not False
            or meta.get("restore_confidence", False) is not self._restore_confidence
            or meta.get("cpu_fit", False) is not self._cpu_fit
            or meta.get("align_native", False) is not self._align_native
            or meta.get("edit_radius") != self._edit_radius
            or meta.get("bounded_backtrack", False)
            is not (self._edit_radius is not None)
            or meta["model"] != self.parent
            or meta["rows"] != rows
            or meta["profile_sha256"] != self.profile_hash
            or meta["budget"] != self.budget
            or meta.get("factor_bytes") != self._factor_bytes
            or type(meta.get("factor_bytes")) is not type(self._factor_bytes)
            or candidate_id != (out / "candidate.sha256").read_text().strip()
        ):
            raise PermissionError("fit provenance mismatch")
        report = json.loads(
            (out / "guard_audit.json").read_text(), object_pairs_hook=_unique
        )
        evidence = json.loads(
            (out / "conversion.json").read_text(), object_pairs_hook=_unique
        )
        validate_evidence(evidence, self.parent, candidate_id, rows, report)
        self.last_conversion = evidence
        if not all(g["passed"] is True for g in report.values()):
            raise _GuardRegression(
                path, candidate_id, _guard_counts(rows, report)
            ) from None
        if failed is not None:
            raise failed
        return path

    def _conversion_credit(self, assessment, measured, path, candidate, authorize, *, check_groups=None):
        """Reconstruct the trainer's verified zero export before independent approval."""
        from .conversion_audit import conversion_control
        from .evaluation.conversion import attribution

        evidence = self.last_conversion
        if (not evidence or evidence["parent"] != self.parent
                or evidence["candidate"] != candidate):
            raise EvidenceRejected("missing conversion evidence")
        authorize()
        edits = {p.stem: p.stat().st_size for p in (path.parent / "edits").glob("*.bin")}
        with conversion_control(self.model, edits, self.build, path.parent) as control:
            if control[1] != evidence["control"]:
                raise EvidenceRejected("unmatched zero export")
            converted = assessment.measure(
                self.build, (self.model, self.parent), control, authorize=authorize)
            authorize()
            if sha(control[0]) != control[1] or sha(path) != candidate:
                raise EvidenceRejected("changed conversion inputs")
        credit = attribution(measured, converted, parent=self.parent, candidate=candidate,
                             control=control[1], inputs=hashlib.sha256(self.manifest).hexdigest())
        if check_groups is not None:
            credit["sufficient"] &= check_groups(assessment, measured, converted)
        return credit

    def _batch_fingerprint(self, records):
        """Expiry and arrival order are not changes to the training evidence."""
        bank = self._planning
        reviewer = self.evaluate
        spec = dict(
            version=1, trainer=[type(self).__module__, type(self).__qualname__],
            scope=self._deployment._scope, parent=self.parent, generation=self.generation,
            assessment=hashlib.sha256(self.manifest).hexdigest(),
            calibration=self.calibration.input_id(self._encoded),
            shadow=reviewer.shadow_id if isinstance(reviewer, IndependentReview) else None,
            profile=self.profile_hash, verified=self._verified_id,
            planning=[bank.prefixes, bank.limit, bank.max_tokens] if bank else None,
            options=[self.budget, self._factor_bytes, self._edit_radius,
                     self._restore_confidence, self._align_native, self._cpu_fit],
            records=sorted((r.replay_only, r.first, r.ids) for r in records),
        )
        if self._paired_replay:
            spec["paired_replay"] = 1
        return hashlib.sha256(canonical(spec)).hexdigest()

    def _record_veto(self, action, report, candidate=None, *, inputs=None):
        with self.pair._lock:
            journal = self.pair._journal
            if (
                self.pair._live.failed
                or self.pair._live.digest != self.parent
                or journal.live != self.parent
                or journal.generation != self.generation
                or self.pair._state != "single"
            ):
                raise PermissionError("stale checkpoint rejection")
            journal._append(
                action,
                journal.live,
                journal.fallback,
                journal.generation,
                inputs=self.calibration.input_id(self._encoded)
                if inputs is None
                else inputs,
                counts=report,
                reviewed=candidate,
                rejected_batch=self._attempt,
            )

    @property
    def veto_cases(self):
        """Local bank positions for the current authorized calibration veto only."""
        d = self._deployment
        with d._lock:
            d._purge()
            if self._veto_cases is None:
                return None
            revision, expires, detail = self._veto_cases
            if (
                revision != d._revision
                or expires <= time.time()
                or d._paused
                or d._mode != "auto"
                or not self.current()
            ):
                self._veto_cases = None
                return None
            return deepcopy(detail)

    def _evidence_current(self, records):
        """A selected repair or mandatory replay must belong to this exact parent."""
        return all(
            r.checkpoint_parent == self.parent
            and (r.fact_grant is None or r.fact_grant.parent == self.parent)
            for r in records
        )

    def _panel_repairs(self, now):
        """Preserve FIFO among repairs for this assessment. Caller holds d._lock."""
        d = self._deployment
        roots = self._assessment.repair_roots
        keys = []
        for key in d._pending:
            r = d._records[key]
            if r.expires > now and r.ids[: r.first] in roots:
                keys.append(key)
                if len(keys) == self._batch_size:
                    break
        return tuple(keys)

    def poll(self):
        d = self._deployment
        with d._lock:
            d._purge()
            if d._mode != "auto" or not self.current():
                raise PermissionError(
                    "checkpoint worker requires current automatic authorization"
                )
            if d._paused or d._fit_busy() or len(d._pending) < self._batch_size:
                return None
            repairs = self._panel_repairs(time.time())
            if len(repairs) < self._batch_size:
                # Direct worker calls retain explicit manifest rejection for
                # incompatible batches. Never fit an unrelated repair.
                raise PermissionError("repair panel does not cover batch")
            guards = tuple(k for k, r in d._records.items() if r.replay_only)
            if not guards:
                return None
            revision = d._revision
            keys = repairs + guards
            d._authorized(revision, keys)
            records = tuple(d._records[k] for k in keys)
            if not self._evidence_current(records):
                raise PermissionError("learning evidence belongs to another checkpoint")
            rows = []
            for r in records:
                row = {
                    "x": list(r.ids[: r.first]),
                    "target": r.ids[r.first],
                    "repair": not r.replay_only,
                }
                if r.replay_only:
                    row["guard"] = "confidence"
                rows.append(row)
            if len({r.ids[: r.first] for r in records}) != len(records):
                raise PermissionError("conflicting training prefixes")
            paired_replay = self._paired_replay
            planning = self._planning
            verified = self._verified_planning
            if (verified.input_id() if verified else None) != self._verified_id:
                raise PermissionError("verified planning evidence changed")
            if verified is not None:
                verified.bind(planning, self.generation, self.calibration.header)
            calibration = self.calibration
            reserved = self._encoded[1:]
            if planning is not None:
                planning.authorize(d._scope, self.parent, self.profile_hash)
                if set(planning.prefixes).intersection(reserved):
                    raise PermissionError("planning overlaps calibration")
                reserved += planning.prefixes
            assessment = self._assessment
            manifest = self.manifest
            reviewer = self.evaluate
            if isinstance(reviewer, IndependentReview) and (
                reviewer.scope != d._scope
                or reviewer.parent != self.parent
                or reviewer.generation != self.generation
                or reviewer.manifest != manifest
                or reviewer.expires <= time.time()
            ):
                raise PermissionError("review policy does not match worker")
            if isinstance(reviewer, IndependentReview):
                reviewer.shadow.separate(reserved)
                reserved += reviewer.shadow.encoded[1:]
            if assessment.manifest != manifest:
                raise PermissionError("frozen assessment changed")
            extra = interiors(records, assessment.completion)
            if len(set(extra)) != len(extra) or set(extra).intersection(reserved):
                raise PermissionError("sequence prefix overlap")
            check_manifest(manifest, rows, reserved + extra,
                           prior_gains=self._prior_gains, prior_demos=self._prior_demos)
            if (
                extra
                or calibration.continuation is not None
                or isinstance(reviewer, IndependentReview)
            ):
                check_boundaries(records, assessment, reserved)
            planning_reserved = None
            if planning is not None and planning.max_tokens > 1:
                planning_reserved = (
                    self._encoded[1:]
                    + assessment.encoded[1:]
                    + (
                        reviewer.shadow.encoded[1:]
                        if isinstance(reviewer, IndependentReview)
                        else ()
                    )
                    + extra
                    + tuple(r.ids[: r.first] for r in records)
                )
                planning.check_separation(planning_reserved)
            assessment.check_repairs(rows)
            self.last_assessment = None
            self.last_conversion = None
            self.last_attribution = None
            self.last_calibration = None
            self.last_planning = None
            self.last_verified_coverage = None
            self.last_step_rejection = None
            self._veto_cases = None
            self.last_preflight = None
            self.last_shadow_preflight = None
            self.last_replay_context = None
            self.last_readiness = None
            self._attempt = None
            d._training = True

        def check():
            d._authorized(revision, keys)
            if planning is not None:
                planning.authorize(d._scope, self.parent, self.profile_hash)
            if self.calibration is not calibration:
                raise PermissionError("calibration authority changed")
            if self.evaluate is not reviewer:
                raise PermissionError("reviewer changed")
            if self._assessment is not assessment or self.manifest != manifest:
                raise PermissionError("assessment changed")
            if (
                self._paired_replay is not paired_replay
                or self._planning is not planning
                or self._verified_planning is not verified
            ):
                raise PermissionError("planning authority changed")
            if (
                self.closed
                or d._mode != "auto"
                or any(
                    d._records[k] is not r for k, r in zip(keys, records, strict=True)
                )
            ):
                raise PermissionError("stale checkpoint batch")

        def authorize_calibration():
            with d._lock:
                check()
                if not self.current():
                    raise PermissionError("stale checkpoint during calibration")

        try:
            # Retained replay IDs can outlive the engine that admitted them.
            # Recheck the actual active tokenizer before opening training scratch.
            authorize_calibration()
            source = self.pair._live.engine
            for record in records:
                screen_repair(source, record.ids, record.first)
            authorize_calibration()
            fingerprint = self._batch_fingerprint(records)
            with self.pair._lock:
                if not self._current_locked():
                    raise PermissionError("stale batch before fit")
                if self.pair._journal.rejected_batch(fingerprint):
                    raise PreviouslyRejected("unchanged batch previously rejected")
                self._attempt = fingerprint
            if assessment.contrast is not None and assessment.contrast.blockers:
                with d._lock:
                    check()
                    self._record_veto("assessment_infeasible",
                                      {"contrast": assessment.contrast.summary()},
                                      inputs=hashlib.sha256(manifest).hexdigest())
                raise AssessmentInfeasible("unreliable binary transfer design")
            if isinstance(reviewer, IndependentReview):
                control = reviewer.preflight(self.model, self.generation, guard=authorize_calibration)
                with d._lock:
                    authorize_calibration()
                    self.last_shadow_preflight = control
                    if control["passed"] is not True:
                        self._record_veto("shadow_infeasible", control, inputs=reviewer.shadow_id)
                        raise ShadowRejected("incomplete or inconsistent parent shadow replay")
            with training_directory(self.pair, self.directory) as (temp, lease):
                if planning is not None:
                    if sha(self.profile) != self.profile_hash:
                        raise PermissionError("planning profile changed")
                    verify_inputs(self.profile, self.parent, planning.prefixes)
                preflight = calibration.preflight(
                    self.build,
                    self._encoded,
                    self.pair._journal.initial,
                    (self.model, self.parent),
                    references=self._references,
                    generation=self.generation,
                    authorize=authorize_calibration,
                )
                if sha(self.profile) != self.profile_hash:
                    raise PermissionError("training source changed")
                with d._lock:
                    check()
                    if not self.current():
                        raise PermissionError("stale checkpoint after preflight")
                    self.last_preflight = preflight
                    if preflight["passed"] is not True:
                        self._record_veto("reference_conflict", preflight)
                        raise ReferenceConflict("inconsistent calibration references")
                readiness = assessment.readiness(
                    self.build,
                    (self.model, self.parent),
                    prior_gains=self._prior_gains,
                    prior_demos=self._prior_demos,
                    authorize=authorize_calibration,
                )
                if sha(self.profile) != self.profile_hash:
                    raise PermissionError(
                        "training source changed during assessment readiness"
                    )
                with d._lock:
                    check()
                    if (
                        not self.current()
                        or readiness["inputs"] != hashlib.sha256(manifest).hexdigest()
                    ):
                        raise PermissionError("stale assessment readiness")
                    assessment.check_coverage(readiness)
                    self.last_readiness = readiness
                    if readiness["passed"] is not True:
                        self._record_veto(
                            "assessment_infeasible",
                            readiness,
                            inputs=readiness["inputs"],
                        )
                        raise AssessmentInfeasible("unattainable frozen assessment")
                if extra:
                    rows = expand(
                        self.model,
                        self.build,
                        records,
                        assessment,
                        authorize_calibration,
                        mark_responses=self._align_native,
                    )
                    if (
                        sha(self.model) != self.parent
                        or sha(self.profile) != self.profile_hash
                    ):
                        raise PermissionError("sequence source changed")
                    authorize_calibration()
                _check_demo_replay(assessment, self._prior_demos, records, rows, bool(extra))
                plan = None
                if planning is not None:
                    if verified is None:
                        plan = planning.prepare(
                            self.model,
                            self.build,
                            authorize_calibration,
                            reserved=planning_reserved,
                        )
                    else:
                        plan, coverage = verified.prepare(
                            self.model,
                            self.profile,
                            self.build,
                            authorize_calibration,
                            reserved=planning_reserved,
                            scope=d._scope,
                            generation=self.generation,
                            preview_windows=self._align_native and verified.paired_contexts,
                        )
                        with d._lock:
                            authorize_calibration()
                            self.last_verified_coverage = coverage
                            if plan is None or coverage["passed"] is not True:
                                self._record_veto(
                                    "planning_infeasible",
                                    coverage,
                                    inputs=self._verified_id,
                                )
                                if "complete_responses" in coverage:
                                    raise PlanningRejected("verified response exceeds planning window or decision cap")
                                if verified.require_all_fields and coverage["all_fields"]["budget_gap"]:
                                    raise PlanningRejected("insufficient verified planning budget for all fields")
                                raise PlanningRejected("insufficient verified parent successes")
                    protected = plan.rows()
                    expected_profile = planning.limit
                    if verified is not None and verified.complete_decision_cap is not None:
                        expected_profile = coverage["complete_responses"]["required"]
                        if len(protected) != expected_profile:
                            raise PlanningRejected("incomplete verified responses")
                    rows.extend(protected)
                    if (
                        sha(self.model) != self.parent
                        or sha(self.profile) != self.profile_hash
                    ):
                        raise PermissionError("planning source changed")
                    authorize_calibration()

                context = None
                paired_rows = []
                if paired_replay:
                    try:
                        context = ReplayContext.prepare(
                            source, self.model, self.parent, self.build, records, assessment,
                            reserved, rows, authorize_calibration)
                        _check_prefixed_demos(assessment, self._prior_demos, context)
                    except ReplayInfeasible as exc:
                        with d._lock:
                            authorize_calibration()
                            self._record_veto("replay_infeasible", {"replays": len(guards)},
                                              inputs=hashlib.sha256(manifest).hexdigest())
                        raise PlanningRejected("paired replay infeasible") from exc
                    paired_rows = context.rows()
                    authorize_calibration()

                def record_guard(path, digest, groups, stage):
                    if (
                        sha(self.model) != self.parent
                        or sha(self.profile) != self.profile_hash
                        or sha(path) != digest
                    ):
                        raise PermissionError("native guard source changed")
                    with d._lock:
                        authorize_calibration()
                        self._record_veto(
                            "reject_guard",
                            {"stage": stage, "groups": groups},
                            digest,
                            inputs=plan.input_id()
                            if plan is not None
                            else self.profile_hash,
                        )

                fit_rows = rows + paired_rows if paired_rows else rows
                try:
                    self._trainer_fds = (lease,)
                    try:
                        if self._align_native and verified is not None and verified.paired_contexts:
                            self._trainer_windows = plan.windows()
                        path = self._train_checked(temp, fit_rows, context, authorize_calibration)
                    finally:
                        self._trainer_windows = None
                        self._trainer_fds = ()
                    if extra and self._align_native:
                        from .projection_preview import verify_export

                        if not verify_export(path, rows, self.build, authorize_calibration):
                            raise PlanningRejected("incomplete response after native export")
                except PlanningRejected:
                    with d._lock:
                        authorize_calibration()
                        self._record_veto(
                            "reject_step",
                            {"repairs": sum(row["repair"] for row in rows),
                             "protected": sum(not row["repair"] for row in fit_rows)},
                            inputs=plan.input_id() if plan is not None else self.profile_hash,
                        )
                    raise
                except _GuardRegression as veto:
                    record_guard(veto.path, veto.digest, veto.counts, "fit")
                    raise
                candidate = sha(path)
                with d._lock:
                    check()
                    if not self.current():
                        raise PermissionError("stale checkpoint parent")
                report = audit(
                    self.model, path, rows, self.build, authorize=authorize_calibration
                )
                if (
                    set(report) != {row["guard"] for row in rows if "guard" in row}
                    or not all(v["passed"] is True for v in report.values())
                    or (
                        extra
                        and report["confidence"]["count"]
                        != sum(row.get("guard") == "confidence" for row in rows)
                    )
                    or (
                        planning is not None
                        and report["profile"]["count"] != expected_profile
                    )
                ):
                    record_guard(path, candidate, _guard_counts(rows, report), "replay")
                    raise EvidenceRejected("native guard regression")
                if context is not None:
                    # Keep the two confidence means separate so extra successes
                    # cannot dilute a regression on the original plain controls.
                    if paired_rows:
                        paired_votes = audit(self.model, path, paired_rows, self.build,
                                             authorize=authorize_calibration)
                        paired_counts = _guard_counts(paired_rows, paired_votes)
                        if not paired_counts["confidence"]["passed"]:
                            record_guard(path, candidate, paired_counts, "prefixed_replay")
                            raise EvidenceRejected("prefixed replay guard regression")
                    coverage = context.review(path, candidate, self.build, authorize_calibration)
                    with d._lock:
                        authorize_calibration()
                        self.last_replay_context = coverage
                        if coverage["passed"] is not True:
                            self._record_veto("reject_replay_context", coverage, candidate,
                                              inputs=context.bank.input_id(context.encoded))
                            raise EvidenceRejected("cached replay regression")
                if verified is not None and verified.complete_decision_cap is not None:
                    anchors = plan.anchor_rows()
                    original_vote = audit(self.model, path, anchors, self.build,
                                          authorize=authorize_calibration)
                    counts_by_group = _guard_counts(anchors, original_vote)
                    if not counts_by_group["profile"]["passed"]:
                        record_guard(path, candidate, counts_by_group, "risk_replay")
                        raise EvidenceRejected("native risk-selected guard regression")
                if plan is not None:
                    review = plan.review(
                        self.model, path, candidate, self.build, authorize_calibration
                    )
                    if sha(self.profile) != self.profile_hash:
                        raise PermissionError("planning profile changed during review")
                    with d._lock:
                        check()
                        if not self.current():
                            raise PermissionError(
                                "stale checkpoint after planning review"
                            )
                        self.last_planning = review
                        if review["passed"] is not True:
                            self._record_veto(
                                "reject_planning",
                                review,
                                candidate,
                                inputs=plan.input_id(),
                            )
                            raise PlanningRejected("native planning regression")
                replay, detail = calibration.replay_detailed(
                    self.build,
                    self._encoded,
                    self.pair._journal.initial,
                    (self.model, self.parent),
                    (path, candidate),
                    authorize=authorize_calibration,
                    stop_on_veto=True,
                    references=self._references,
                    generation=self.generation,
                )
                with d._lock:
                    check()
                    if not self.current():
                        raise PermissionError("stale checkpoint after calibration")
                    self.last_calibration = replay
                    if replay["passed"] is not True:
                        self._record_veto("reject_calibration", replay, candidate)
                        self._veto_cases = (
                            revision,
                            min(r.expires for r in records),
                            {
                                "inputs": self.calibration.input_id(self._encoded),
                                "candidate": candidate,
                                "cases": detail,
                            },
                        )
                        raise CalibrationRejected("native calibration regression")
                measured = assessment.measure(
                    self.build,
                    (self.model, self.parent),
                    (path, candidate),
                    authorize=authorize_calibration,
                )
                assessment.check_domain_evidence(measured)
                summary = _assessment_veto(assessment, measured)
                credit = None
                if summary is None:
                    credit = self._conversion_credit(
                        assessment, measured, path, candidate, authorize_calibration)
                snapshot = canonical(measured)
                expected = canonical(measured["comparisons"]["parent"])
                expected_first = None
                if assessment.completion is not None:
                    if (
                        assessment.manifest != manifest
                        or measured["inputs"] != hashlib.sha256(manifest).hexdigest()
                    ):
                        raise EvidenceRejected("completion manifest changed")
                    expected_first = canonical(measured["first_token"]["parent"])
                with d._lock:
                    check()
                    if not self.current():
                        raise PermissionError("stale checkpoint after assessment")
                    self.last_assessment = measured
                    self.last_attribution = credit
                    if summary is None and credit["sufficient"] is not True:
                        self._record_veto("reject_assessment", {"conversion":credit},
                                          candidate, inputs=measured["inputs"])
                        raise AssessmentRejected("insufficient gains beyond conversion")
                    if summary is not None:
                        self._record_veto(
                            "reject_assessment",
                            summary,
                            candidate,
                            inputs=measured["inputs"],
                        )
                        raise AssessmentRejected("independent assessment failed")
                if isinstance(reviewer, IndependentReview):
                    reviewed, evidence = reviewer.replay(
                        self.model,
                        path,
                        self.generation,
                        guard=authorize_calibration,
                        expected=snapshot,
                    )
                    shadow = reviewed["shadow"]
                    if shadow["passed"] is not True:
                        with d._lock:
                            check()
                            self._record_veto(
                                "reject_shadow",
                                shadow,
                                candidate,
                                inputs=shadow["policy"],
                            )
                        raise ShadowRejected(
                            "shadow response drift or incomplete control"
                        )
                else:
                    evidence = reviewer(self.model, path, self.generation)
                if evidence is ReviewDecision.REJECT:
                    if sha(self.model) != self.parent or sha(path) != candidate:
                        raise PermissionError("checkpoint changed during refusal")
                    with d._lock:
                        check()
                        self._record_veto("reject_review", {"declined": True}, candidate,
                                          inputs=hashlib.sha256(manifest).hexdigest())
                    raise EvidenceRejected("reviewer declined checkpoint")
                if type(evidence) is not ReleaseEvidence or evidence.inputs != manifest:
                    raise EvidenceRejected("missing independent checkpoint approval")
                try:
                    approved = json.loads(evidence.report, object_pairs_hook=_unique)
                    if expected_first is not None and (
                        assessment.manifest != manifest
                        or canonical(approved["first_token"]) != expected_first
                    ):
                        raise ValueError("mismatched first-token assessment")
                    if canonical(approved["results"]) != expected:
                        raise ValueError("mismatched assessment")
                except (KeyError, ValueError, TypeError, RecursionError):
                    raise EvidenceRejected(
                        "approval disagrees with measured outcomes"
                    ) from None
                if sha(self.model) != self.parent or sha(path) != candidate:
                    raise PermissionError("checkpoint changed during evaluation")
                target = self.directory / (candidate + ".gguf")
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
                try:
                    os.link(path, target)
                    created = True
                except FileExistsError:
                    # A crash can leave the link durable before journal commit.
                    # stage() hashes the actual file against the reviewed digest.
                    if not stat.S_ISREG(target.lstat().st_mode):
                        raise
                    created = False
                    with target.open("rb") as existing:
                        os.fsync(existing.fileno())
                try:
                    fd = os.open(self.directory, os.O_RDONLY)
                    try:
                        os.fsync(fd)
                    finally:
                        os.close(fd)
                    self.pair.stage(target, expected=candidate)
                    try:
                        with d._lock:
                            check()
                            if self.pair.release_generation != self.generation:
                                raise PermissionError("stale release generation")
                            deadlines = [record.expires for record in records]
                            if planning is not None:
                                deadlines.append(planning.expires)
                            if isinstance(reviewer, IndependentReview):
                                deadlines.append(reviewer.expires)
                            self.pair.activate(
                                parent=self.parent,
                                candidate=candidate,
                                evidence=evidence,
                                execution=CPU_Q8_FP32_KV,
                                learning_expires=min(deadlines),
                            )
                    except BaseException:
                        self.pair.retire(digest=candidate)
                        raise
                except BaseException:
                    if (
                        created
                        and self.pair.active_digest != candidate
                        and path.samefile(target)
                    ):
                        target.unlink()
                    raise
                return candidate
        finally:
            with d._lock:
                self._attempt = None
                d._training = False
                # Single attempt per batch, including terminal rejection.
                for k, r in zip(repairs, records[: len(repairs)], strict=True):
                    if d._records.get(k) is r:
                        d._pending.pop(k, None)
