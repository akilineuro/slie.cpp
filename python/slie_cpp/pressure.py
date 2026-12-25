"""Optional quiet period before background fitting. No prompt or token storage."""
from threading import Lock
from time import monotonic_ns


class FitPressure:
    """Supply post-tick counts and the largest observed inter-token gap in nanoseconds."""

    def __init__(self, *, max_pending, max_gap_ms, quiet_ms, clock=monotonic_ns):
        if (any(type(n) is not int for n in (max_pending, max_gap_ms, quiet_ms))
                or max_pending < 0 or min(max_gap_ms, quiet_ms) <= 0 or not callable(clock)):
            raise ValueError("invalid fit pressure settings")
        self._limit = max_pending
        self._gap = max_gap_ms * 1_000_000
        self._quiet = quiet_ms * 1_000_000
        self._clock = clock
        self._lock = Lock()
        self._until = clock() + self._quiet
        self._busy = False

    def observe(self, pending, gap_ns):
        if any(type(n) is not int or n < 0 for n in (pending, gap_ns)):
            raise ValueError("invalid pressure sample")
        with self._lock:
            busy = pending > self._limit
            if busy or self._busy or gap_ns > self._gap:
                self._until = self._clock() + self._quiet
            self._busy = busy

    def ready(self):
        with self._lock:
            return not self._busy and self._clock() >= self._until
