"""Trusted local full-GGUF handoff. No HTTP management or automatic promotion."""
from dataclasses import dataclass, field, replace
from hashlib import sha256
from sqlite3 import Error as SQLiteError
from threading import Lock
from pathlib import Path
from . import Engine, _checkpoint_stamp


# Execution contract of the current automatic assessment and shadow scorers.
CPU_Q8_FP32_KV = "cpu-q8-fp32-kv-v1"


def require_execution(engine, execution):
    layout = engine.model_layout()
    if (execution != CPU_Q8_FP32_KV or layout.cpu_q8 is not True
            or layout.cpu_fp32_kv is not True):
        raise PermissionError("serving execution differs from checkpoint assessment")


class CheckpointTickError(RuntimeError):
    """Failed request IDs and successful sibling events from one tick."""
    def __init__(self, failed, events):
        super().__init__('checkpoint inference failed')
        self.failed = tuple(failed)
        self.events = tuple(events)


@dataclass
class _Slot:
    engine: Engine
    digest: str
    requests: dict = field(default_factory=dict)
    failed: bool = False


def _open(path, config, expected=None):
    path = Path(path).resolve(strict=True)
    stamp = _checkpoint_stamp(path)
    digest = sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    identity = digest.hexdigest()
    if expected is not None and identity != expected:
        raise ValueError('checkpoint digest mismatch')
    engine = Engine(path, **config)
    try:
        if getattr(engine, "frozen_only", False) is True:
            raise ValueError("model supports frozen inference only, checkpoint handoff unavailable")
        if stamp is None or stamp != _checkpoint_stamp(path):
            raise RuntimeError('checkpoint changed during loading')
        return _Slot(engine, identity)
    except BaseException:
        engine.close()
        raise


# Keep work counters monotonic when the inactive KV pool is released.
_TOTALS = ("hits", "batches", "processed", "cancelled_queued", "cancelled_prefill",
           "cancelled_decode", "cancelled_prompt_tokens", "cancelled_generated_tokens")


class CheckpointPair:
    """Two isolated engines for one trusted data scope. Pin at native submit.

    Files must remain immutable. The caller owns model compatibility and release
    review. The review callback runs outside the request lock on two SHA-256 IDs.
    A switched-out engine stays pinned until retirement or explicit rollback.
    """
    def __init__(self, path, *, _journal=None, shared_serving=False, **config):
        if type(shared_serving) is not bool:
            raise ValueError("shared_serving must be boolean")
        self._shared_serving = shared_serving
        self._retired_counts = {}
        if config.get('public_snapshot') is not None:
            raise ValueError('checkpoint handoff requires independent KV pools')
        self._journal = _journal
        self._config = config
        self._lock = Lock()
        self._operator = Lock()
        self._live = _open(path, config)
        self._other = None
        self._state = 'single'
        self._routes = {}
        self._last = 0
        self._switches = 0
        self._rollbacks = 0

    @property
    def shared_serving(self):
        return self._shared_serving

    def _check(self):
        if self._state == 'closed':
            raise RuntimeError('closed checkpoint pair')

    @property
    def active_digest(self):
        with self._lock:
            self._check()
            return self._live.digest

    @property
    def release_generation(self):
        with self._lock:
            self._check()
            return self._journal.generation if self._journal is not None else None

    def stage(self, path, *, expected):
        """Load one immutable artifact without holding up native submissions."""
        if type(expected) is not str or len(expected) != 64:
            raise ValueError('expected SHA-256 digest')
        with self._operator:
            with self._lock:
                self._check()
                if self._other or expected == self._live.digest:
                    raise RuntimeError('checkpoint slot unavailable or duplicate')
                parent = self._live
            other = _open(path, self._config, expected)
            try:
                if (parent.engine.shares_model(other.engine) or
                        parent.engine.shared_public_tokens(other.engine)):
                    raise RuntimeError('checkpoint resources overlap')
                with self._lock:
                    self._other = other
                    self._state = 'staged'
            except BaseException:
                other.engine.close()
                raise

    def activate(self, *, parent, candidate, review=None, evidence=None, execution=None,
                 learning_expires=None):
        if learning_expires is not None and self._journal is None:
            raise PermissionError("learning deadline requires a journal")
        with self._operator:
            with self._lock:
                self._check()
                if (self._state != 'staged' or self._live.digest != parent or
                        self._other.digest != candidate):
                    raise RuntimeError('stale checkpoint transition')
            if execution is not None:
                if self._journal is None:
                    raise PermissionError("execution binding requires a journal")
                # The operator lock pins both slots while serving continues.
                require_execution(self._live.engine, execution)
                require_execution(self._other.engine, execution)
            if self._journal is not None:
                if review is not None:
                    raise PermissionError('journal requires pinned evidence')
                decision = self._journal.evaluate(parent, candidate, evidence, execution=execution)
            elif review is None or review(parent, candidate) is not True:
                raise PermissionError('checkpoint release review failed')
            with self._lock:
                if self._live.failed:
                    raise RuntimeError('incumbent failed during review')
                if self._journal is not None:
                    self._journal.activate(parent, candidate, decision, learning_expires=learning_expires)
                self._live, self._other = self._other, self._live
                self._state = 'switched'
                self._switches += 1

    def rollback(self, *, candidate):
        with self._operator, self._lock:
            if self._state != 'switched' or self._live.digest != candidate or self._other.failed:
                raise RuntimeError('no matching checkpoint to roll back')
            self._restore()

    def _restore(self, reason='rollback'):
        if self._journal is not None:
            self._journal.transition(reason, self._live.digest, self._other.digest)
        self._live, self._other = self._other, self._live
        self._state = 'rolled_back'
        self._rollbacks += 1

    def retire(self, *, digest):
        with self._operator:
            with self._lock:
                if not self._other or self._other.digest != digest:
                    raise RuntimeError('unknown inactive checkpoint')
                if self._other.requests:
                    raise RuntimeError('checkpoint has outstanding requests')
                if self._state == 'switched' and self._live.failed:
                    raise RuntimeError('cannot retire fallback while active checkpoint failed')
                retired = self._other.engine.stats()
                if self._journal is not None and self._state == 'switched':
                    self._journal.transition('retire', self._live.digest, digest)
                for key in _TOTALS:
                    if key in retired:
                        self._retired_counts[key] = self._retired_counts.get(key, 0) + retired[key]
                old, self._other = self._other, None
                self._state = 'single'
            old.engine.close()

    def submit(self, *args, **kwargs):
        with self._lock:
            self._check()
            slot = self._live
            if slot.failed:
                raise RuntimeError("checkpoint unavailable")
            if self._journal is not None:
                self._journal.begin_serving()
            local = slot.engine.submit(*args, **kwargs)
            self._last += 1
            slot.requests[local] = self._last
            self._routes[self._last] = (slot, local)
            return self._last

    def cancel(self, key):
        with self._lock:
            self._check()
            if key not in self._routes:
                return False
            slot, local = self._routes[key]
            if not slot.engine.cancel(local):
                return False
            del slot.requests[local], self._routes[key]
            return True

    def tick(self):
        with self._lock:
            self._check()
            events = []
            failed = []
            # Drain both slots first. The fallback can fail in this same tick.
            live_fault = False
            for slot in (self._live, self._other):
                if not slot or not slot.requests:
                    continue
                try:
                    batch = slot.engine.tick()
                except RuntimeError:
                    slot.failed = True
                    if slot is self._live:
                        live_fault = True
                    for local, key in slot.requests.items():
                        slot.engine.cancel(local)
                        failed.append(key)
                        del self._routes[key]
                    slot.requests.clear()
                    continue
                for event in batch:
                    events.append(replace(event, id=slot.requests[event.id]))
            for event in events:
                if event.finish:
                    slot, local = self._routes.pop(event.id)
                    del slot.requests[local]
            if failed:
                failure = CheckpointTickError(failed, events)
                if live_fault and self._state == 'switched' and not self._other.failed:
                    try:
                        self._restore("fault")
                    except (SQLiteError, RuntimeError, OSError) as error:
                        # Keep admissions closed until a durable operator rollback.
                        # The dispatcher still needs the sibling's completed events.
                        raise failure from error
                raise failure
            return events

    def stats(self):
        with self._lock:
            self._check()
            stats = self._live.engine.stats()
            for key, count in self._retired_counts.items():
                stats[key] += count
            if self._other:
                other = self._other.engine.stats()
                for key in ('queued','active','reserved','resident','capacity','pending_prefill', *_TOTALS):
                    if key in stats:
                        stats[key] += other[key]
            return dict(stats, checkpoint_failed=self._live.failed, checkpoint_state=self._state, checkpoint_switches=self._switches,
                        checkpoint_rollbacks=self._rollbacks, pinned_requests=len(self._routes))

    def close(self):
        with self._operator, self._lock:
            if self._state != 'closed':
                for slot in (self._live, self._other):
                    if slot:
                        slot.engine.close()
                        slot.requests.clear()
                self._routes.clear()
                self._state = 'closed'
                if self._journal is not None:
                    try:
                        if not self._live.failed and not (self._state == 'switched' and self._other.failed):
                            self._journal.end_serving()
                    finally:
                        self._journal.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
