"""Optional aggregate measurements for the trusted first-line retry iterator."""
from collections import deque
import math
from threading import Lock
from .retries import Result


class RetryMonitor:
    """Count completed results across dedicated engines without retaining any text."""

    def __init__(self):
        self._lock = Lock()
        self._elapsed = deque(maxlen=256)
        self._completed = self._retried = self._attempts = self._repaired = 0
        self._extra_tokens = 0

    def record(self, result):
        if type(result) is not Result or type(result.accepted) is not bool:
            raise ValueError("expected a retry result")
        if result.retry is None and (result.accepted or result.previous_retries):
            raise ValueError("missing retry")
        attempts = result.attempts
        previous = result.initial.submitted_ns
        for attempt in attempts:
            if not (type(attempt.submitted_ns) is int and type(attempt.finished_ns) is int
                    and 0<=previous<=attempt.submitted_ns<=attempt.finished_ns):
                raise ValueError("invalid attempt timing")
            previous = attempt.finished_ns
        if type(result.ready_ns) is not int or result.ready_ns<previous:
            raise ValueError("invalid completion time")
        elapsed = (result.ready_ns-result.initial.submitted_ns)/1e6
        extra = sum(len(a.tokens) for a in attempts[1:])
        with self._lock:
            self._completed += 1
            self._retried += int(result.retry is not None)
            self._attempts += len(attempts)-1
            self._repaired += int(result.accepted)
            self._extra_tokens += extra
            self._elapsed.append(elapsed)

    def snapshot(self):
        with self._lock:
            times = sorted(self._elapsed)
            return dict(completed=self._completed,retried=self._retried,
                        extra_attempts=self._attempts,repaired=self._repaired,
                        extra_tokens=self._extra_tokens,samples=len(times),
                        ready_ms=round(times[math.ceil(.95*len(times))-1],2) if times else None)
