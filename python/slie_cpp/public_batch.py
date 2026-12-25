"""Prepare one immutable, host-authorized public training bank before assessment."""

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from .evaluation.checkpoint import Assessment, Completion, prefix_id
from .evaluation.engine import sha
from .evaluation.instructions import _single_input
from .learning_runtime import LearningRuntime, PublicTask
from .secret_exclusion import excluded
from .constant_boolean import BooleanVerdict
from .semantic_intake import IntegerVerdict, classify
from .skill_preflight import SkillPolicy, SkillReport, inspect_skills
from .sequence_targets import answer, bind_task_tokens, capacity_status, pieces


def _role(check, task, canonical, output):
    if excluded(task.prompt, canonical) or (type(output) is bytes and excluded(task.prompt, output)):
        raise PermissionError("public lesson excluded")
    reference = check(task, canonical)
    if classify(reference) not in ("equivalent", "domain_pass"):
        raise PermissionError("unverified canonical answer")
    if type(output) is not bytes or not 0 < len(output) <= 4096:
        return "unproven"
    if output == canonical:
        return "replay"
    observed = check(task, output)
    # A scalar counterexample must refer to the same contract as the verified key.
    if type(reference) in (BooleanVerdict, IntegerVerdict) or type(observed) in (
        BooleanVerdict, IntegerVerdict
    ):
        if type(reference) is not type(observed) or reference.expected != observed.expected:
            return "unproven"
    return classify(observed) or "repair"


@dataclass(frozen=True)
class TrainingPair:
    """Indices into the approved task tuple, independent of evaluation rows."""

    replay: int
    repair: int
    operand: str = field(repr=False)


def _validate_pairs(tasks, pairs):
    if type(pairs) is not tuple or not 1 <= len(pairs) <= len(tasks) // 2:
        raise ValueError("expected nonempty frozen training pairs")
    used = set()
    for pair in pairs:
        if type(pair) is not TrainingPair:
            raise ValueError("invalid training pair")
        x = pair.operand
        if type(x) is not str or not x.strip() or "\0" in x:
            raise ValueError("invalid training input")
        for i in (pair.replay, pair.repair):
            if type(i) is not int or not 0 <= i < len(tasks) or i in used:
                raise ValueError("invalid or reused training index")
            if not _single_input(tasks[i].prompt, x):
                raise ValueError("expected one shared training input")
            used.add(i)


@dataclass(frozen=True)
class PublicBatch:
    parent: str
    original: str
    original_model: Path = field(repr=False)
    scope: str
    selected: tuple[tuple[PublicTask, str, bytes, bytes, bytes], ...] = field(
        repr=False
    )
    training_roots: frozenset[str] = field(repr=False)
    outcomes: tuple[str, ...]
    reproduce: Callable[[PublicTask, str], bytes] = field(repr=False)
    check: Callable[[PublicTask, bytes], object] = field(repr=False)
    authorize: Callable[[PublicTask, str], bool] = field(repr=False)
    skill_report: SkillReport | None = None

    @property
    def batch_size(self):
        return self.outcomes.count("repair")

    def _ready(self):
        if self.skill_report is not None and not self.skill_report.ready:
            raise PermissionError("insufficient public skill coverage")
        if not self.batch_size or "replay" not in self.outcomes:
            raise PermissionError("need witnessed repairs and exact replay")
        for task, *_ in self.selected:
            if (
                task.expires <= time.time()
                or self.authorize(task, self.parent) is not True
            ):
                raise PermissionError("withdrawn public evidence")

    def freeze(self, model, build, header, *, retention, held_out, **options):
        """Independent rows are (prompt, first id, first piece, answer without stop)."""
        self._ready()
        if self.skill_report is not None:
            self.skill_report.check_header(header)
        if sha(model) != self.parent:
            raise PermissionError("preparation parent changed")
        rows = [
            (task.prompt, task.canonical[task.canonical[0] + 1], first, line)
            for task, _, _, first, line in self.selected
        ]
        groups = {}
        answers = []
        for role, cases in (
            ("repair", rows),
            ("retention", retention),
            ("held_out", held_out),
        ):
            groups[role] = []
            for prompt, token, piece, text in cases:
                groups[role].append((prompt, token, piece))
                answers.append(text)
        if self.original != self.parent and sha(self.original_model) != self.original:
            raise PermissionError("assessment original changed")
        panel = Assessment.freeze(
            self.original_model,
            build,
            header,
            groups,
            completion=Completion(
                tuple(answers), self.selected[0][0].max_tokens, "line"
            ),
            **options,
        )
        if self.original != self.parent:
            if panel.bank.encode(model, build) != panel.encoded:
                raise PermissionError("parent assessment tokenizer changed")
            if sha(model) != self.parent:
                raise PermissionError("preparation parent changed")
        self._ready()
        self._validate_panel(panel)
        return panel

    def _validate_panel(self, panel):
        # Recheck at runtime even if the host supplied a separately built panel.
        if (
            panel.completion is None
            or panel.completion.stop != "line"
            or panel.completion.max_tokens != self.selected[0][0].max_tokens
        ):
            raise PermissionError("incompatible completion policy")
        if self.training_roots.intersection(
            map(prefix_id, panel.encoded[1 + len(self.selected) :])
        ):
            raise PermissionError("independent assessment overlaps preparation")
        if self.skill_report is not None:
            self.skill_report.check_header(panel.bank.header)
        if panel.original != self.original:
            raise PermissionError("changed checkpoint")

    def runtime(self, worker, verify, *, capacity=32):
        """Fresh reproduction and host verification are required on each admission."""
        self._ready()
        self._validate_panel(worker._assessment)
        bound = {
            task: (role, canonical) for task, role, canonical, _, _ in self.selected
        }
        if (
            worker.parent != self.parent
            or worker._batch_size != self.batch_size
            or worker._deployment._scope != self.scope
            or worker._assessment.repair_roots
            != {task.canonical[1 : 1 + task.canonical[0]] for task in bound}
            or not callable(verify)
        ):
            raise PermissionError("worker does not match prepared batch")

        def fresh(task, output, parent):
            if parent != self.parent or self.authorize(task, parent) is not True:
                return None
            role, canonical = bound[task]
            observed = self.reproduce(task, parent)
            if (
                type(observed) is not bytes
                or observed != output
                or _role(self.check, task, canonical, observed) != role
            ):
                return None
            record = verify(task, output, parent)
            if (
                record is None
                or record.replay_only is not (role == "replay")
                or self.authorize(task, parent) is not True
            ):
                return None
            return record

        runtime = LearningRuntime(
            worker, tuple(bound), fresh, repair_check=self.check, capacity=capacity
        )
        if any(
            runtime._sequence_roles.get(t) is not (role == "replay")
            for t, (role, _) in bound.items()
        ):
            raise PermissionError("parent disagrees with prepared roles")
        self._ready()
        return runtime


def prepare(
    model, build, tasks, *, scope, parent, authorize, reproduce, check,
    training_pairs=None, original_model=None, skill_policy=None,
):
    """Partition approved line completions. No evaluation bank is accepted here."""
    if (
        type(tasks) is not tuple
        or not 1 <= len(tasks) <= 128
        or not all(map(callable, (authorize, reproduce, check)))
    ):
        raise ValueError("expected bounded public tasks and host callbacks")
    prompts = set()
    targets = []
    for t in tasks:
        if (
            type(t) is not PublicTask
            or not t.authorized_for(scope)
            or type(t.prompt) is not str
            or not 0 < len(t.prompt.encode()) <= 65536
            or t.prompt in prompts
            or type(t.expires) not in (int, float)
            or not math.isfinite(t.expires)
            or type(t.max_tokens) is not int
            or not 2 <= t.max_tokens <= 256
            or t.max_tokens != tasks[0].max_tokens
        ):
            raise PermissionError("invalid public task")
        if excluded(t.prompt):
            raise PermissionError("public lesson excluded")
        prompts.add(t.prompt)
        first = t.canonical[0]
        ids = t.canonical[1 + first :]
        if not 2 <= len(ids) <= t.max_tokens:
            raise PermissionError("invalid public continuation")
        targets.append(ids)
    shapes = ((t.canonical[0], len(ids)) for t,ids in zip(tasks,targets,strict=True))
    if capacity_status(shapes, tasks[0].max_tokens):
        raise ValueError("public sequence budget exceeded")

    if skill_policy is not None:
        if type(skill_policy) is not SkillPolicy:
            raise ValueError("expected public skill policy")
        skill_policy.validate(len(tasks))
        if any(excluded(skill_policy.header, t.prompt.encode()) for t in tasks):
            raise PermissionError("public lesson excluded")
    if training_pairs is not None:
        _validate_pairs(tasks, training_pairs)

    def current():
        if any(
            t.expires <= time.time() or authorize(t, parent) is not True for t in tasks
        ):
            raise PermissionError("unauthorized public task")

    current()
    if sha(model) != parent:
        raise PermissionError("preparation parent changed")
    # The journal baseline remains fixed even after the active parent advances.
    source = Path(model if original_model is None else original_model)
    original = parent if original_model is None else sha(source)
    bind_task_tokens(model, build, tasks, tasks[0].max_tokens, authorize=current)
    current()
    table = pieces(model, build, {i for ids in targets for i in ids})
    selected = []
    outcomes = []
    probes = []
    for task, ids in zip(tasks, targets, strict=True):
        current()
        line = answer(ids, table, "line")
        canonical = b"".join(table[i][1] for i in ids)
        if (
            not canonical.endswith(b"\n")
            or len(canonical) > 4096
            or any(table[i][0] for i in ids)
        ):
            raise PermissionError("expected explicit line termination")
        if excluded(task.prompt, canonical):
            raise PermissionError("public lesson excluded")
        observed = reproduce(task, parent)
        current()
        role = _role(check, task, canonical, observed)
        if skill_policy is not None:
            probes.append((task, canonical, observed, role))
        outcomes.append(role)
        if role in ("repair", "replay"):
            selected.append((task, role, canonical, table[ids[0]][1], line))
    report = None
    if skill_policy is not None:
        def classify_probe(task, canonical, output):
            current()
            return _role(check, task, canonical, output)

        report = inspect_skills(model, build, skill_policy, probes, classify_probe, current)
    if sha(model) != parent:
        raise PermissionError("preparation parent changed")
    current()
    if training_pairs is not None:
        lines = {task: line for task, _, _, _, line in selected}
        for pair in training_pairs:
            a, b = pair.replay, pair.repair
            if outcomes[a] != "replay" or outcomes[b] != "repair":
                raise PermissionError("missing exact replay or witnessed repair in training pair")
            if lines[tasks[a]] == lines[tasks[b]]:
                raise PermissionError("training pair needs distinct answers")
    roots = frozenset(prefix_id(t.canonical[1 : 1 + t.canonical[0]]) for t in tasks)
    if len(roots) != len(tasks):
        raise PermissionError("duplicate task root")
    return PublicBatch(
        parent,
        original,
        source,
        scope,
        tuple(selected),
        roots,
        tuple(outcomes),
        reproduce,
        check,
        authorize,
        report,
    )
