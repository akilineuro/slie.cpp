"""Opt-in fit admission for deployments that need time to recover from slow streams."""
from time import monotonic_ns

from .deployment import Deployment
from .pressure import FitPressure


class QuietDeployment(Deployment):
    """Apply a quiet interval to every fit, including manual fits, across all replicas."""

    def __init__(self, engine, scope, *, max_gap_ms, quiet_ms, max_requests_at_fit=0, **options):
        super().__init__(engine, scope, max_requests_at_fit=max_requests_at_fit, **options)
        self._pressure = FitPressure(max_pending=max_requests_at_fit, max_gap_ms=max_gap_ms,
                                     quiet_ms=quiet_ms, clock=monotonic_ns)
        self._last_tokens = [{} for _ in self.workers]
        self._dispatching = 0

    def _sample(self, gap=0):
        self._pressure.observe(sum(len(w.requests) for w in self.workers), gap)

    def _fit_busy(self):
        # Called under the deployment lock by both LearningWorker.poll and _fit.
        # Recheck counts here too, since cancellations need not produce a tick.
        now = monotonic_ns()
        longest = max((now - last[key] for worker, last in zip(self.workers, self._last_tokens)
                       for key in worker.requests if key in last), default=0)
        self._sample(longest)
        return self._dispatching > 0 or not self._pressure.ready() or super()._fit_busy()

    def _admit(self, worker, base_only, prompt, /, *args, **kwargs):
        with self._lock:
            key = super()._admit(worker, base_only, prompt, *args, **kwargs)
            self._last_tokens[worker.index].pop(key, None)
            self._sample()
            return key

    def _tick_on(self, worker):
        with self._lock:
            self._dispatching += 1
        try:
            events = super()._tick_on(worker)
            with self._lock:
                at = monotonic_ns()
                last = self._last_tokens[worker.index]
                gap = max((at-last[e.id] for e in events if e.id in last), default=0)
                # Discard cancelled and finished IDs. No prompt or token bytes retained.
                for key in last.keys() - worker.requests.keys():
                    del last[key]
                for event in events:
                    if not event.finish:
                        last[event.id] = at
                self._sample(gap)
            return events
        finally:
            with self._lock:
                self._dispatching -= 1
