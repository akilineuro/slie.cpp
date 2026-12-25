"""Opt-in output-row trainer using the normal checkpoint worker lifecycle."""
import hashlib
import json
import stat
import subprocess

from . import Engine
from .checkpoint_worker import CheckpointWorker, PlanningRejected
from .deployment import EvidenceRejected
from .evaluation.checkpoint import canonical
from .evaluation.conversion import attribution
from .evaluation.engine import sha
from .releases import _unique
from .row_audit import verify_export
from .row_trainer import GUARD_CHANGE, decisions
from .training_scratch import NO_IMPROVEMENT


class RowCheckpointWorker(CheckpointWorker):
    """Use approved repair targets only. Keep all standard runtime vetoes."""

    def __init__(self, *args, **kwargs):
        if kwargs.setdefault("paired_replay", True) is not True:
            raise ValueError("row edits require paired replay")
        super().__init__(*args, **kwargs)
        if (self._assessment.completion is None or self._planning is None
                or self._align_native or self._restore_confidence or self._cpu_fit
                or self._factor_bytes is not None or self._edit_radius is not None):
            raise ValueError("row training requires complete scoring, planning and no FFN options")

    def _train(self, root, rows):
        train, _ = decisions(rows)
        targets = sorted({t for _, t in train})
        with Engine(self.model) as engine:
            layout = engine.model_layout()
        tensor = layout.tensors[layout.output_tensor]
        if (layout.tied_output or tensor.dtype != "Q8_0" or layout.hidden % 32
                or "output.bias" in layout.tensors
                or tensor.shape != (layout.hidden, layout.vocab)
                or any(type(t) is not int or not 0 <= t < layout.vocab for t in targets)
                or len(targets) * layout.hidden > self.budget):
            raise PlanningRejected("unsupported or over-budget Q8 output projection")
        if not self.current() or sha(self.profile) != self.profile_hash:
            raise PermissionError("stale row plan")
        payload = canonical(dict(parent=self.parent, generation=self.generation,
                                 profile=self.profile_hash, budget=self.budget,
                                 assessment=hashlib.sha256(self.manifest).hexdigest(),
                                 rows=rows))
        request = hashlib.sha256(payload).hexdigest()
        source = root / "rows.json"
        with source.open("xb") as stream:
            stream.write(payload)
        proc = subprocess.run(
            [self.python, "-m", "slie_cpp.row_trainer", self.model, self.build, source, request],
            timeout=self._deployment._deadline, pass_fds=self._trainer_fds,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if proc.returncode == GUARD_CHANGE:
            self.last_step_rejection = {"predicted_guard_change": True}
            raise PlanningRejected("predicted protected Q8 winner change")
        if proc.returncode == NO_IMPROVEMENT:
            raise PlanningRejected("no improving Q8 row proposal")
        proc.check_returncode()
        path = root / "candidate.gguf"
        receipt = json.loads((root / "receipt.json").read_bytes(), object_pairs_hook=_unique)
        if (not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_nlink != 1
                or source.read_bytes() != payload
                or receipt != dict(request=request, candidate=sha(path))):
            raise EvidenceRejected("unbound row export")
        scope = verify_export(self.model, path, self.parent, receipt["candidate"], targets)
        if not self.current() or sha(self.profile) != self.profile_hash:
            raise PermissionError("stale row export")
        self.last_conversion = dict(scope, request=request, generation=self.generation)
        return path

    def _conversion_credit(self, assessment, measured, path, candidate, authorize):
        # For canonical Q8 rows rounding a zero edit leaves every byte identical.
        # Replay the actual parent as the control, including complete answers.
        authorize()
        evidence = self.last_conversion
        if (not evidence or evidence["parent"] != self.parent
                or evidence["generation"] != self.generation
                or evidence["candidate"] != candidate or evidence["control"] != self.parent
                or sha(self.model) != self.parent or sha(path) != candidate):
            raise EvidenceRejected("unmatched row conversion evidence")
        parent = (self.model, self.parent)
        converted = assessment.measure(self.build, parent, parent, authorize=authorize)
        assessment.check_domain_evidence(converted)
        authorize()
        if sha(self.model) != self.parent or sha(path) != candidate:
            raise EvidenceRejected("changed row conversion inputs")
        return attribution(measured, converted, parent=self.parent, candidate=candidate,
                           control=self.parent, inputs=hashlib.sha256(self.manifest).hexdigest())
