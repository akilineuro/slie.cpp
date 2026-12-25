"""Opt-in shared internal edits under the checkpoint worker's ordinary release gates."""

import hashlib
import json
import stat
import struct
import subprocess

from . import Engine, window_preview
from .acquisition import eligible_projections
from .acquisition_bank import AcquisitionBank, identity, separate
from .checkpoint_worker import (
    CheckpointWorker,
    PlanningRejected,
    _guard_counts,
    _GuardRegression,
)
from .conversion_audit import audit_export, conversion_control, validate_evidence
from .deployment import EvidenceRejected
from .evaluation.checkpoint import canonical
from .evaluation.engine import sha
from .prefixed_repairs import expand as prefixed_repairs
from .projection_preview import encode, evaluate, responses
from .projection_status import REASONS
from .releases import _unique
from .review import IndependentReview
from .shared_checks import capacity, partition, preview, qualified, repair_openings
from .suffix_protection import dependent_guards


class SharedProjectionWorker(CheckpointWorker):
    """The trusted host binds one debugger-selected tensor and frozen transfer groups."""

    def __init__(
        self, *args, projection=None, acquisition=None, transfer_sizes=None, **kwargs
    ):
        if (projection is None) == (acquisition is None):
            raise ValueError("choose one projection source")
        self._acquisition = None
        if any(
            kwargs.setdefault(k, True) is not True
            for k in ("paired_replay", "align_native")
        ):
            raise ValueError("shared projections require native and paired replay")
        super().__init__(*args, **kwargs)
        policy = self._assessment.completion
        if (
            policy is None
            or policy.stop != "line"
            or policy.max_tokens > 64
            or self._planning is None
            or self._factor_bytes is not None
            or self._edit_radius is not None
            or self._restore_confidence
            or self._cpu_fit
        ):
            raise ValueError(
                "expected planned line completions and shared projection options"
            )
        self._sizes = partition(self._assessment, transfer_sizes)
        with Engine(self.model) as engine:
            layout = engine.model_layout()
        eligible = eligible_projections(layout, self.budget)
        self._eligible = eligible
        self.last_selection = None
        self._projection = projection
        self._source = projection
        if acquisition is None:
            if projection not in eligible:
                raise ValueError("unknown or over-budget shared projection")
            self._elements = eligible[projection]
        else:
            if type(acquisition) is not AcquisitionBank or not eligible:
                raise ValueError("invalid acquisition bank or budget")
            acquisition.authorize(self._deployment._scope, self.parent, self.generation)
            panels = acquisition.encode(self.model, self.build, self.calibration.header)
            reserved = (
                self._assessment.encoded[1:]
                + self._encoded[1:]
                + self._planning.prefixes
            )
            if isinstance(self.evaluate, IndependentReview):
                reserved += self.evaluate.shadow.encoded[1:]
            separate(panels, reserved)
            self._panels = panels
            self._acquisition = acquisition
            self._source = {"acquisition": identity(panels)}
            self._elements = 0
        self.last_capacity = self.last_preview = None
        self.last_prefixed_repairs = None

    def _batch_fingerprint(self, records):
        prior = super()._batch_fingerprint(records)
        return hashlib.sha256(canonical([prior, self._source, self._sizes])).hexdigest()

    def _current_locked(self):
        if self._acquisition is not None:
            try:
                self._acquisition.authorize(
                    self._deployment._scope, self.parent, self.generation
                )
            except PermissionError:
                return False
        return super()._current_locked()

    def _select(self, root, rows, context, check):
        self._projection = None
        self._elements = 0
        self.last_selection = None
        check()
        if identity(self._panels) != self._source["acquisition"]:
            raise PermissionError("changed acquisition evidence")
        separate(self._panels, [r["x"] for r in rows] + list(context.encoded[1:]))
        payload = canonical(
            {
                "parent": self.parent,
                "budget": self.budget,
                "panels": self._panels,
                "binding": self._source,
                "generation": self.generation,
                "profile": self.profile_hash,
                "assessment": hashlib.sha256(self.manifest).hexdigest(),
                "scope": self._deployment._scope,
            }
        )
        raw = subprocess.check_output(
            [
                self.python,
                "-m",
                "slie_cpp.acquisition_child",
                self.model,
                self.build,
                root,
            ],
            input=payload,
            timeout=self._deployment._deadline,
            pass_fds=self._trainer_fds,
            stderr=subprocess.DEVNULL,
        )
        check()
        result = json.loads(raw, object_pairs_hook=_unique)
        if (
            type(result) is not dict
            or set(result) != {"projection", "reason", "request"}
            or result["request"] != hashlib.sha256(payload).hexdigest()
        ):
            raise EvidenceRejected("unbound acquisition result")
        key = result["projection"]
        reason = result["reason"]
        if key is None and reason in (
            "budget_or_architecture",
            "no_common_direction",
            "dense_confirmation_failed",
            "unstable_native_response",
        ):
            self.last_selection = result
            self.last_step_rejection = {"selection": reason}
            raise PlanningRejected(reason)
        if type(key) is not str or key not in self._eligible or reason != "supported":
            raise EvidenceRejected("invalid acquisition recommendation")
        self.last_selection = result
        self._projection = key
        self._elements = self._eligible[key]

    def _propose(self, root, rows):
        data = canonical(
            {
                "rows": rows,
                "parent": self.parent,
                "projection": self._projection,
                "budget": self.budget,
                "generation": self.generation,
                "profile": self.profile_hash,
            }
        )
        request = hashlib.sha256(data).hexdigest()
        source = root / "shared.json"
        with source.open("xb") as stream:
            stream.write(data)
        proc = subprocess.run(
            [
                self.python,
                "-m",
                "slie_cpp.shared_trainer",
                self.model,
                self.build,
                source,
                request,
            ],
            check=False,
            timeout=self._deployment._deadline,
            pass_fds=self._trainer_fds,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode in REASONS:
            reason = REASONS[proc.returncode]
            self.last_step_rejection = {
                "solver": reason,
                "prefixed_repairs": self.last_prefixed_repairs,
            }
            raise PlanningRejected(reason)
        proc.check_returncode()
        path = root / "proposal.bin"
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size != 4 * self._elements
            or source.read_bytes() != data
        ):
            raise EvidenceRejected("unbound shared edit")
        raw = path.read_bytes()
        receipt = json.loads(
            (root / "receipt.json").read_bytes(), object_pairs_hook=_unique
        )
        if receipt != {"request": request, "delta": hashlib.sha256(raw).hexdigest()}:
            raise EvidenceRejected("wrong shared edit receipt")
        return raw

    def _train_checked(self, root, rows, context, authorize):
        self.last_capacity = self.last_preview = None
        self.last_prefixed_repairs = None
        if context is None or not responses(rows):
            raise PlanningRejected("shared edit requires complete authorized sequences")

        def check():
            authorize()
            if sha(self.profile) != self.profile_hash or sha(self.model) != self.parent:
                raise PermissionError("changed shared training source")

        check()
        if self._acquisition is not None:
            self._select(root, rows, context, check)
        key = self._projection
        edits = {key: 4 * self._elements}
        with conversion_control(self.model, edits, self.build, root) as control:
            converted = self._assessment.measure(
                self.build, (self.model, self.parent), control, authorize=authorize
            )
            self._assessment.check_domain_evidence(converted)
            self.last_capacity = capacity(
                self._assessment, converted, self.parent, control[1], self._sizes
            )
        check()
        if not self.last_capacity["passed"]:
            raise PlanningRejected("no joint transfer headroom")
        n = len(context.targets)
        seq = [
            (list(x), list(y))
            for x, y in zip(context.encoded[1:], context.targets * 2, strict=True)
        ]
        paired = context.rows()
        plain = rows[: -len(paired)] if paired else rows
        if responses(rows) != seq[:n] or (paired and rows[-len(paired) :] != paired):
            raise PermissionError("mismatched teaching sequences")
        openings = repair_openings(self._assessment, converted, seq)
        windows = getattr(self, "_trainer_windows", None)
        if windows is not None:
            binding = window_preview.bind_rows(windows, rows)
        extra = prefixed_repairs(
            self.model, self.build, context, rows, openings, authorize
        )
        self.last_prefixed_repairs = len(extra)
        check()
        training = rows + extra
        raw = self._propose(root, training)
        check()
        delta = struct.unpack(f"<{self._elements}f", raw)
        self.last_preview = preview(
            self.model,
            self.build,
            key,
            delta,
            seq,
            self._assessment.completion.max_tokens,
            authorize,
            openings=openings,
            suffixes={
                (tuple(training[i]["x"]), training[i]["target"])
                for i in dependent_guards(training)
            },
            repairs={(tuple(r["x"]), r["target"]) for r in training if r["repair"]},
        )
        check()
        if not self.last_preview["passed"] or not self.last_preview.get(
            "openings", {}
        ).get("passed"):
            self.last_step_rejection = {
                "lost": self.last_preview["lost"],
                "openings": self.last_preview.get("openings", {}).get("groups", {}),
                "margins": self.last_preview.get("margins"),
                "suffix_checks": self.last_preview.get("suffix_checks", {}),
            }
        if any(self.last_preview["lost"].values()):
            raise PlanningRejected("shared edit loses prior response")
        if not self.last_preview["openings"]["passed"]:
            raise PlanningRejected(
                "insufficient first-token gains or prior opening lost"
            )
        if not self.last_preview["passed"]:
            raise PlanningRejected("dependent suffix regression")
        # Keep confidence groups separate. The ordinary worker independently
        # audits both sets again after storage and before release.
        masks = {key: range(self._elements)}
        if not evaluate(self.model, plain, self.build, masks, delta)["feasible"]:
            raise PlanningRejected("shared native preview infeasible")
        if paired or extra:
            repairs = [
                {"x": r["x"], "target": r["target"], "repair": True}
                for r in plain
                if r["repair"]
            ]
            guards = paired or [
                {k: v for k, v in r.items() if k != "response_length"}
                for r in plain
                if not r["repair"]
            ]
            check()
            if not evaluate(
                self.model, repairs + extra + guards, self.build, masks, delta
            )["feasible"]:
                raise PlanningRejected("prefixed confidence regression")
        if windows is not None:
            vote = window_preview.evaluate(
                self.model,
                self.build,
                windows,
                encode(masks, delta),
                authorize=authorize,
            )
            if vote["binding"] != binding or not vote["passed"]:
                raise PlanningRejected("planning window regression")
        check()
        dest = root / "edits"
        dest.mkdir()
        with (dest / (key + ".bin")).open("xb") as stream:
            stream.write(raw)
        path = root / "candidate.gguf"
        candidate = subprocess.check_output(
            [
                self.build / "slie-attention-weights",
                self.model,
                dest,
                path,
                "--internal",
            ],
            text=True,
            timeout=self._deployment._deadline,
        ).strip()
        check()
        if sha(path) != candidate:
            raise EvidenceRejected("changed shared export")
        report, evidence = audit_export(
            self.model, path, plain, self.build, edits, root
        )
        validate_evidence(evidence, self.parent, candidate, plain, report)
        check()
        if evidence["control"] != control[1]:
            raise EvidenceRejected("unmatched conversion")
        counts = _guard_counts(plain, report)
        if not all(group["passed"] for group in counts.values()):
            raise _GuardRegression(path, candidate, counts)
        self.last_conversion = evidence
        return path

    def _credit_groups(self, assessment, measured, converted):
        return qualified(assessment, converted, measured, self._sizes)

    def _conversion_credit(self, assessment, measured, path, candidate, authorize):
        return super()._conversion_credit(
            assessment,
            measured,
            path,
            candidate,
            authorize,
            check_groups=self._credit_groups,
        )
