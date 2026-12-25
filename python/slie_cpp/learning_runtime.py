"""Trusted local completion feedback. HTTP input can neither grant consent nor supply proof."""

import asyncio
import math
import time
import weakref
from collections import Counter
from dataclasses import dataclass, field

from .checkpoint_worker import (
    AssessmentInfeasible,
    AssessmentRejected,
    CalibrationRejected,
    CheckpointWorker,
    PlanningRejected,
    PreviouslyRejected,
    ReferenceConflict,
    ShadowRejected,
)
from .deployment import EvidenceRejected, LearningWorker, Repair
from .evaluation.engine import sha
from .secret_exclusion import excluded
from .semantic_intake import classify
from .sequence_targets import bind_tasks, capacity_status, sequence_roles


@dataclass(frozen=True)
class PublicTask:
    """An operator-authorized, canonical public prompt and its deterministic generation budget."""

    prompt: str = field(repr=False)
    max_tokens: int
    expires: float
    consent: bool = False
    scope: str = ""
    # Host-generated (prefix length, prefix IDs..., verified continuation IDs...).
    canonical: tuple[int, ...] = field(default=(), repr=False)

    def authorized_for(self, scope):
        row = self.canonical
        return (
            self.consent is True
            and type(self.scope) is str
            and self.scope == scope
            and type(row) is tuple
            and 3 <= len(row) <= 32769
            and all(type(i) is int and 0 <= i < 2**32 for i in row)
            and 0 < row[0] < len(row) - 1
        )


@dataclass
class _Observation:
    task: PublicTask
    stamp: tuple
    pieces: bytearray = field(default_factory=bytearray)
    overflow: bool = False

    def append(self, piece):
        if len(self.pieces) + len(piece) > 4096:
            self.overflow = True
        elif not self.overflow:
            self.pieces.extend(piece)


class LearningRuntime:
    """Single-host, bounded, nonblocking admission. Only the trusted verifier constructs repairs.

    verify(task, generated_bytes, parent_digest) independently reproduces and validates
    a failure and canonical correction. Return None to abstain. Never execute generated text.
    Optional repair_check(task, generated_bytes) is an additional trusted veto
    for non-replay observations. Only a witnessed error may proceed to collection.
    """

    def __init__(self, worker, tasks, verify, *, capacity=32, repair_check=None):
        if repair_check is not None and not callable(repair_check):
            raise TypeError("expected a trusted repair checker")
        if not isinstance(worker, (LearningWorker, CheckpointWorker)) or not callable(
            verify
        ):
            raise TypeError("expected learning worker and trusted verifier")
        self.worker = worker
        self.checkpoint = isinstance(worker, CheckpointWorker)
        self.serving = worker.pair if self.checkpoint else worker._deployment
        self.deployment = worker._deployment
        if (
            self.deployment._shared
            or type(capacity) is not int
            or not 1 <= capacity <= 1024
        ):
            raise ValueError("requires a local deployment and bounded capacity")
        self.verify = verify
        self._repair_check = repair_check
        self._excluded = {}
        self._tasks = {}
        self._sequence_roles = {}
        self._panel_tasks = set()
        self._panel_withdrawn = False
        for task in tasks:
            if (
                type(task) is not PublicTask
                or not task.authorized_for(self.deployment._scope)
                or type(task.prompt) is not str
                or not 0 < len(task.prompt.encode()) <= 65536
                or task.prompt in self._tasks
                or type(task.max_tokens) is not int
                or not 1 <= task.max_tokens <= 256
                or type(task.expires) not in (float, int)
                or not math.isfinite(task.expires)
                or task.expires <= time.time()
                or len(self._tasks) >= self.deployment._max_records
            ):
                raise ValueError(
                    "invalid, duplicate, expired or unauthorized public task"
                )
            if excluded(task.prompt):
                raise PermissionError("public lesson excluded")
            self._tasks[task.prompt] = task
        if not self._tasks:
            raise ValueError("no authorized public tasks")
        if self.checkpoint:
            self._bind_checkpoint_tasks()
        else:
            self._bind_adapter_tasks()
        self.queue = asyncio.Queue(capacity)
        self.counts = Counter()
        self._seen = {}
        self._collected = {}
        self._runner = None
        self._closing = False
        self._retry = False
        self._busy = False
        self.review = None

    @staticmethod
    def _screen_answer(source, task):
        answer = source.answer_bytes(task.canonical[1 + task.canonical[0]:])
        if excluded(task.prompt, answer):
            raise PermissionError("public lesson excluded")

    def _bind_adapter_tasks(self):
        worker, deployment = self.worker, self.deployment
        tasks = tuple(self._tasks.values())
        expires = min(t.expires for t in tasks)
        with deployment._lock:
            revision = deployment._revision
            source = deployment.workers[0].engine

        def authorize():
            if (
                deployment._revision != revision
                or expires <= time.time()
                or worker._source is not source
                or deployment.workers[0].engine is not source
                or any(w.failed for w in deployment.workers)
            ):
                raise PermissionError("stale adapter registration")
            worker._check_source(worker._model)

        for task in tasks:
            with deployment._lock:
                authorize()
                if not task.authorized_for(deployment._scope):
                    raise PermissionError("stale adapter scope")
            # The engine holds its own lock while tokenizing. Do not hold the deployment lock.
            if (
                source.prompt_matches(
                    task.prompt, task.canonical[1 : 1 + task.canonical[0]]
                )
                is not True
            ):
                raise PermissionError("unbound adapter prompt")
            self._screen_answer(source, task)
        with deployment._lock:
            authorize()
            worker._bound_runtime = True

    def _bind_checkpoint_tasks(self):
        worker = self.worker
        deployment = self.deployment
        tasks = tuple(self._tasks.values())
        expires = min(task.expires for task in tasks)
        with deployment._lock:
            revision = deployment._revision
            scope = deployment._scope
            model, parent = worker.model, worker.parent
            assessment = worker._assessment
            source = self.serving._live.engine

        def authorize():
            with deployment._lock:
                if (
                    deployment._revision != revision
                    or deployment._scope != scope
                    or expires <= time.time()
                    or worker.model != model
                    or worker.parent != parent
                    or worker._assessment is not assessment
                    or not worker.current()
                ):
                    raise PermissionError("stale checkpoint registration")

        # The frozen repair panel can include examples the parent already gets
        # right. These arrive as replay records and never enter the pending FIFO.
        roots = assessment.repair_roots
        self._panel_tasks = {
            task for task in tasks if task.canonical[1 : task.canonical[0] + 1] in roots
        }
        limit = assessment.completion.max_tokens if assessment.completion else None
        required = ((t.canonical[0],len(t.canonical)-1-t.canonical[0])
                    for t in self._panel_tasks)
        status = capacity_status(required, limit)
        if status:
            raise ValueError(f"checkpoint sequence budget: {status}")

        # File reads and native tokenization stay outside the serving lock.
        authorize()
        if sha(model) != parent:
            raise PermissionError("checkpoint changed before registration")
        bind_tasks(
            model, worker.build, tasks, assessment.completion, authorize=authorize
        )
        for task in tasks:
            authorize()
            self._screen_answer(source, task)
        authorize()
        self._sequence_roles = sequence_roles(
            model, worker.build, tasks, assessment, authorize
        )
        known = [self._sequence_roles[t] for t in self._panel_tasks if t in self._sequence_roles]
        if not len(known) - sum(known) <= worker._batch_size <= len(roots) - sum(known):
            raise ValueError("checkpoint batch incompatible with verified repair and replay roles")
        if sha(model) != parent:
            raise PermissionError("checkpoint changed during registration")
        authorize()

    def _panel_status(self, *, blocking=True):
        """Registered repair-panel evidence only. Caller holds the deployment lock."""
        if self._panel_withdrawn:
            return "withdrawn"
        if not self.worker.pair._lock.acquire(blocking=blocking):
            return "busy"
        try:
            if not self.worker._current_locked():
                return "inactive_checkpoint"
        finally:
            self.worker.pair._lock.release()
        now = time.time()
        if any(task.expires <= now for task in self._panel_tasks):
            return "expired"
        stamp = (self.deployment._revision, self.worker.parent)
        if stamp in self._excluded.values():
            return "excluded"
        records = self.deployment._records
        repairs = self.worker._panel_repairs(now)
        # Include every active replay record, even when provided outside
        # this runtime. Unrelated pending repairs occupy slots but do not fit.
        selected = [records[k] for k in repairs]
        live = [r for r in records.values() if r.expires > now]
        selected.extend(r for r in live if r.replay_only)
        if not self.worker._evidence_current(selected):
            return "stale_evidence"
        roles = {(r.first, r.ids): r.replay_only for r in selected}
        shapes = [(r.first, len(r.ids)-r.first) for r in selected]
        covered = {r.ids[:r.first] for r in selected}
        missing = 0
        for task in self._panel_tasks:
            first, ids = task.canonical[0], task.canonical[1:]
            key = (first, ids)
            if key not in roles or roles[key] != self._sequence_roles.get(task, roles[key]):
                missing += 1
                shapes.append((first, len(ids)-first))
                covered.add(ids[:first])
        assessment = self.worker._assessment
        missing += len(assessment.repair_roots - covered)
        # Unknown roles may fill missing repair and guard slots. Count only
        # the unavoidable shortfall until their evidence is available.
        needed = self.worker._batch_size - len(repairs) + int(len(selected) == len(repairs))
        if len(live) + max(missing, needed) > self.deployment._max_records:
            return "record_capacity"
        limit = assessment.completion.max_tokens if assessment.completion else None
        status = capacity_status(shapes, limit)
        if status:
            return status
        if missing or needed:
            return "waiting"
        return "complete"

    def _panel_snapshot(self):
        if not self.deployment._lock.acquire(blocking=False):
            return "busy"
        try:
            return self._panel_status(blocking=False)
        finally:
            self.deployment._lock.release()

    def revoke(self, prompt):
        """Withdraw a task and its collected record. This does not unlearn a deployed version."""
        d = self.deployment
        with d._lock:
            task = self._tasks.pop(prompt, None)
            if task is None:
                return False
            self._seen.pop(task, None)
            self._excluded.pop(task, None)
            self._sequence_roles.pop(task, None)
            if task in self._panel_tasks:
                # Withdrawal cannot shrink the assessment the host approved.
                self._panel_tasks.remove(task)
                self._panel_withdrawn = True
            entry = self._collected.pop(task, None)
            if entry is not None:
                key, ref = entry
                if key in d._records and d._records[key] is ref():
                    d.forget(key)
                self.review = None
            return True

    def _stamp(self, task, *, blocking=True):
        d = self.deployment
        if (
            self._closing
            or self._tasks.get(task.prompt) is not task
            or d._mode == "off"
            or d._paused
            or d._trial is not None
            or task.expires <= time.time()
            or any(w.failed for w in d.workers)
        ):
            return None
        if self.checkpoint:
            if not self.worker.current(blocking=blocking):
                return None
            return d._revision, self.worker.parent
        return d._revision, d._active[1]

    def begin(self, args, stops):
        if (
            not self._runner
            or self._closing
            or args["special"]
            or stops
            or args["temperature"] != 0
        ):
            return None
        task = self._tasks.get(args["prompt"])
        if task is None or args["max_tokens"] != task.max_tokens:
            return None
        d = self.deployment
        if not d._lock.acquire(blocking=False):
            self.counts["dropped"] += 1
            return None
        try:
            stamp = self._stamp(task, blocking=False)
        finally:
            d._lock.release()
        return _Observation(task, stamp) if stamp is not None else None

    def complete(self, obs):
        if self._closing or not self._runner or obs.overflow or not obs.pieces:
            self.counts["dropped"] += 1
            return
        if excluded(obs.task.prompt, bytes(obs.pieces)):
            obs.pieces.clear()
            self.counts["excluded"] += 1
            return
        d = self.deployment
        if not d._lock.acquire(blocking=False):
            self.counts["dropped"] += 1
            return
        try:
            if self._tasks.get(obs.task.prompt) is not obs.task:
                self.counts["dropped"] += 1
                return
            entry = self._collected.get(obs.task)
            record = d._records.get(entry[0]) if entry else None
            expired = entry is not None and (
                record is None or record is not entry[1]() or record.expires <= time.time()
            )
            if self._seen.get(obs.task) == obs.stamp and not expired:
                self.counts["duplicates"] += 1
                return
            try:
                self.queue.put_nowait(obs)
            except asyncio.QueueFull:
                self.counts["dropped"] += 1
                return
            if expired:
                self._collected.pop(obs.task)
            self._seen[obs.task] = obs.stamp
            self.counts["queued"] += 1
        finally:
            d._lock.release()

    def _verify(self, obs):
        d = self.deployment
        with d._lock:
            if self._stamp(obs.task) != obs.stamp:
                return "stale"
        output = bytes(obs.pieces)
        if excluded(obs.task.prompt, output):
            return "excluded"
        repair = self.verify(obs.task, output, obs.stamp[1])
        if repair is None:
            return "skipped"
        with d._lock:
            if self._stamp(obs.task) != obs.stamp:
                return "stale"
            if (
                type(repair) is not Repair
                or type(repair.ids) is not tuple
                or repair.first != obs.task.canonical[0]
                or repair.ids != obs.task.canonical[1:]
                or (
                    obs.task in self._sequence_roles
                    and repair.replay_only is not self._sequence_roles[obs.task]
                )
                or (repair.replay_only and not self.worker.protect)
                or repair.expires > obs.task.expires
            ):
                raise PermissionError("invalid repair authority")
            if self._repair_check is not None:
                d._validate_repair(repair)
        # Run host code off the serving lock. A verdict cannot supply a repair,
        # waive a verifier check, or turn a different token sequence into replay.
        exclusion = None
        if self._repair_check is not None and not repair.replay_only:
            exclusion = classify(self._repair_check(obs.task, output))
        if exclusion is None:
            commit = d._prepare_collection(
                repair, verified_parent=obs.stamp[1] if self.checkpoint else None
            )
        with d._lock:
            if self._stamp(obs.task) != obs.stamp:
                return "stale"
            if exclusion is not None:
                if obs.task in self._panel_tasks:
                    self._excluded[obs.task] = obs.stamp
                return exclusion
            self._excluded.pop(obs.task, None)
            d._purge()
            entry = self._collected.get(obs.task)
            if entry and entry[0] in d._records:
                return "duplicates"
            key = commit()
            # A new checkpoint may reverify identical token IDs under the same key.
            # Withdrawal must only remove the record this runtime collected.
            self._collected[obs.task] = (key, weakref.ref(d._records[key]))
            return "protected" if repair.replay_only else "collected"

    def _poll(self):
        d = self.deployment
        with d._lock:
            if (
                self._closing
                or d._paused
                or d._mode not in ("assisted", "auto")
                or any(w.failed for w in d.workers)
            ):
                return "idle"
            d._purge()
            if self.checkpoint and (
                d._mode != "auto" or not any(r.replay_only for r in d._records.values())
            ):
                return "idle"
            if len(d._pending) < self.worker._batch_size:
                return "idle"
            if self.checkpoint and self._panel_status() != "complete":
                # Fresh evidence wakes the runner. Withdrawal requires a new
                # host-approved panel. Neither case warrants timed polling.
                return "idle"
        result = self.worker.poll()
        if result is None:
            return "deferred"
        with d._lock:
            if d._mode == "assisted":
                self.review = result
                return "review"
        return "activated" if self.checkpoint else "staged"

    async def _run(self):
        while not self._closing:
            try:
                obs = (
                    await asyncio.wait_for(self.queue.get(), 0.25)
                    if self._retry
                    else await self.queue.get()
                )
            except TimeoutError:
                obs = None
            if self._closing:
                return
            self._busy = True
            retrying = self._retry
            self._retry = False
            try:
                if obs is not None:
                    status = await asyncio.to_thread(self._verify, obs)
                    self.counts[status] += 1
                    if (
                        status != "collected"
                        and not retrying
                        and not (self.checkpoint and status == "protected")
                    ):
                        continue
                outcome = await asyncio.to_thread(self._poll)
                if outcome == "deferred":
                    self._retry = True
                elif outcome != "idle":
                    self.counts[outcome] += 1
            except PreviouslyRejected:
                self.counts["previously_rejected"] += 1
            except AssessmentInfeasible:
                self.counts["rejected"] += 1
                self.counts["assessment_infeasible"] += 1
            except ShadowRejected:
                self.counts["rejected"] += 1
                self.counts["shadow_rejected"] += 1
            except AssessmentRejected:
                self.counts["rejected"] += 1
                self.counts["assessment_rejected"] += 1
            except ReferenceConflict:
                self.counts["rejected"] += 1
                self.counts["reference_conflict"] += 1
            except PlanningRejected:
                self.counts["rejected"] += 1
                self.counts["planning_rejected"] += 1
            except CalibrationRejected:
                self.counts["rejected"] += 1
                self.counts["calibration_rejected"] += 1
            except EvidenceRejected:
                self.counts["rejected"] += 1
            except PermissionError:
                self.counts["denied"] += 1
            except Exception:  # noqa: BLE001 - a host plugin must not take down inference
                # Never expose verifier data, prompt content, filenames or exception messages.
                self.counts["errors"] += 1
            finally:
                self._busy = False

    def snapshot(self):
        return {
            **(
                {
                    "checkpoint": self.worker.parent,
                    "panel_status": self._panel_snapshot(),
                }
                if self.checkpoint
                else {"model": self.worker.layout.summary()}
                if self.worker.protect
                else {}
            ),
            "counts": dict(self.counts),
            "queued": self.queue.qsize(),
            "busy": self._busy,
            "deferred": self._retry,
        }

    def start(self):
        if self._runner is not None or self._closing:
            raise RuntimeError("runtime already used")
        self._runner = asyncio.create_task(self._run())

    async def close(self):
        if self._closing:
            return
        self._closing = True
        if self.checkpoint:
            with self.deployment._lock:
                self.worker.closed = True
        while not self.queue.empty():
            self.queue.get_nowait()
        if self._runner:
            self.queue.put_nowait(None)
            await self._runner
