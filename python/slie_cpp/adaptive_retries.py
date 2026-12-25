"""Opt-in, single-consumer concurrency control for checked first-line requests."""
from contextlib import closing
from queue import Empty, Queue

from .retries import first_lines


class AdaptiveWidth:
    """Bound active work using non-overlapping groups of service-time samples.

    Increase by one when the host has waiting work and every recent result
    was comfortably inside the service budget. Back off on a slow result.
    The budget excludes time in the producer queue. Use a fresh instance per
    stream. The host sets both bounds within the engine and KV capacity.
    """

    def __init__(self, minimum, maximum, *, service_ms, window=16):
        if (any(type(n) is not int or n<1 for n in (minimum,maximum,service_ms,window))
                or minimum>maximum):
            raise ValueError("expected positive limits and minimum <= maximum")
        self.minimum = minimum
        self.maximum = maximum
        self.budget_ns = service_ms*1_000_000
        self.window = window
        self._width = minimum
        self._samples = self._worst = 0
        self._waiting = False

    @property
    def width(self):
        return self._width

    def observe(self, service_ns, waiting):
        if any(type(n) is not int or n<0 for n in (service_ns,waiting)):
            raise ValueError("expected nonnegative service time and queue depth")
        self._worst = max(self._worst,service_ns)
        self._waiting |= waiting>0
        self._samples += 1
        if self._samples==self.window:
            if self._worst>self.budget_ns:
                self._width = max(self.minimum,self._width-max(1,self._width//5))
            elif self._waiting and 5*self._worst<=4*self.budget_ns:
                self._width = min(self.maximum,self._width+1)
            self._samples = self._worst = 0
            self._waiting = False
        return self._width


class _Admission(Queue):
    """Consumer view. Leave the producer's bounded queue and accounting intact."""

    def __init__(self, source, policy):
        super().__init__()
        self.source = source
        self.policy = policy
        self.outstanding = 0

    def get(self, block=True, timeout=None):
        if self.outstanding>=self.policy.width:
            raise Empty
        value = self.source.get(block=block,timeout=timeout)
        self.outstanding += 1
        return value

    def task_done(self):
        self.source.task_done()
        self.outstanding -= 1


def adaptive_first_lines(engine, inbox, policy, *, verify=None, alternative=None,
                         max_tokens=16, reuse_prompt=False, observe=None, continue_retry=None):
    """Like first_lines for a FIFO ending in None. Existing work always drains.

    Optional observe(index, service_ns, waiting, width) runs on the consumer
    thread. The advisory queue depth can include the end marker. Close this
    iterator on early exit. Queued items remain with their owner.
    """
    if not isinstance(inbox,Queue) or not isinstance(policy,AdaptiveWidth):
        raise ValueError("expected a Queue and AdaptiveWidth")
    if observe is not None and not callable(observe):
        raise ValueError("expected a callable observer")
    view = _Admission(inbox,policy)
    with closing(first_lines(engine,view,width=policy.maximum,verify=verify,
                             alternative=alternative,max_tokens=max_tokens,
                             reuse_prompt=reuse_prompt,continue_retry=continue_retry)) as stream:
        for result in stream:
            service = result.ready_ns-result.initial.submitted_ns
            waiting = inbox.qsize()
            width = policy.observe(service,waiting)
            if observe is not None:
                observe(result.index,service,waiting,width)
            yield result
