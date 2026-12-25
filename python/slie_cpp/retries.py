"""Bounded first-line inference for an exclusively owned local engine.

The host supplies trusted verification and retry callbacks. No automatic
training, persistence or publication. Raw traces can contain private text.
"""
from dataclasses import dataclass
import ctypes
from . import _uint
from sys import float_info
from time import perf_counter_ns
from queue import Empty, Queue


@dataclass(frozen=True)
class Retry:
    """A trusted local version and prompt, optionally with sampled decoding."""
    version: int
    prompt: str
    temperature: float = 0
    seed: int = 42

    def __post_init__(self):
        if type(self.version) is not int or not 0<=self.version<2**64:
            raise ValueError("expected a local version number")
        if type(self.prompt) is not str or not self.prompt:
            raise ValueError("expected a nonempty retry prompt")
        if type(self.temperature) not in (int,float) or not 0<=self.temperature<=float_info.max:
            raise ValueError("invalid retry temperature")
        if type(self.seed) is not int or not 0<=self.seed<2**64:
            raise ValueError("expected an unsigned 64-bit seed")


@dataclass(frozen=True)
class RetryPlan:
    """Finite alternatives in priority order. Stop on the first verified pass."""
    choices: tuple[Retry, ...]

    def __post_init__(self):
        if type(self.choices) is not tuple or not all(type(c) is Retry for c in self.choices):
            raise ValueError("expected a tuple of Retry choices")


@dataclass(frozen=True)
class Attempt:
    raw: bytes
    tokens: tuple[int, ...]
    prompt_tokens: int
    cached_tokens: int
    submitted_ns: int
    finished_ns: int


@dataclass(frozen=True)
class Result:
    index: int
    initial: Attempt
    retry: Attempt | None
    accepted: bool
    ready_ns: int
    previous_retries: tuple[Attempt, ...] = ()

    @property
    def attempts(self):
        """Chronological attempts including the initial answer."""
        if self.retry is None:
            return (self.initial,)
        return (self.initial,*self.previous_retries,self.retry)

    @property
    def line(self):
        """Return only the first line. An unchanged answer may still be wrong."""
        raw = (self.retry if self.accepted else self.initial).raw
        line,sep,_ = raw.partition(b"\n")
        return line+sep


def retry_metal_page(engine, key, version):
    """Retry an unfinished greedy request by replaying its last private page fragment."""
    with engine._lock:
        if not hasattr(engine._lib,"slie_retry_metal_page"):
            return False
        fn = engine._lib.slie_retry_metal_page
        fn.argtypes = [ctypes.c_void_p,ctypes.c_uint64,ctypes.c_uint64]
        fn.restype = ctypes.c_int
        return bool(fn(engine._ptr,_uint(key),_uint(version)))


def first_lines(engine, prompts, *, width, refill=1, burst_width=None, verify=None, alternative=None, max_tokens=16, reuse_prompt=False, initial_version=0, replay_final_page=False, continue_retry=None):
    """Yield results in completion order. Own the engine until exhausted or closed.

    Supply an iterable of immediately available prompts or a queue.Queue of
    strings ending with None. Only wait on the queue when no work is active.
    Close cancels consumed jobs and leaves unread queue entries to the owner.
    Refill the window with new prompts when at least refill slots are free.
    With a queue and burst_width, temporarily expand after two excess arrivals.
    Retries keep their original slot and never wait for a refill.
    verify(index, line_bytes) returns 'fail', 'pass' or 'unknown'. On a definite
    failure alternative(index) returns None, (local_version, prompt), or a
    RetryPlan. Only a pass selects a replacement. Exhaustion preserves the
    original even after a truncated or unsupported retry.
    With a remaining plan choice after an unsuccessful retry, the optional
    continue_retry(index, initial, latest, status) returns a bool. False
    ends the plan with the original answer. The hook cannot authorize the
    first retry or select an unverified answer. Status is fail or unknown.
    Version zero denotes the base. initial_version selects the first attempt for every
    prompt. Keep staged versions alive until this iterator closes.
    With reuse_prompt=True a same-text greedy CPU or Metal retry may retain its
    private KV reservation and replay only the final prompt position. All
    other retries use ordinary submission. With replay_final_page=True,
    reuse is Metal-only and repeats up to 64 private tokens. This keeps the initial prompt
    in memory until the first verdict. No reuse between requests.
    Use contextlib.closing when stopping early. Timestamps use perf_counter_ns.
    """
    if type(replay_final_page) is not bool or (replay_final_page and reuse_prompt is not True):
        raise ValueError("replay_final_page requires prompt reuse")
    if type(initial_version) is not int or not 0<=initial_version<2**64:
        raise ValueError("expected a local initial version number")
    if type(reuse_prompt) is not bool:
        raise ValueError("reuse_prompt must be boolean")
    if type(width) is not int or width<1 or type(max_tokens) is not int or max_tokens<1:
        raise ValueError("expected positive integer width and token limit")
    if type(refill) is not int or not 1<=refill<=width:
        raise ValueError("refill must be an integer between one and width")
    if (verify is not None or alternative is not None) and not (callable(verify) and callable(alternative)):
        raise ValueError("supply both verification and retry callbacks")
    if continue_retry is not None and (not callable(continue_retry) or verify is None):
        raise ValueError("continue_retry requires a callable and verification callbacks")
    stats = engine.stats()
    if stats["active"] or stats["queued"]:
        raise ValueError("first_lines needs a dedicated idle engine")
    inbox = prompts if isinstance(prompts,Queue) else None
    if burst_width is not None and (inbox is None or refill!=1 or
                                    type(burst_width) is not int or burst_width<=width):
        raise ValueError("burst_width needs a queue, immediate refill and a higher integer limit")
    source = None if inbox is not None else enumerate(prompts)
    received = 0
    outstanding = 0
    pending = {}
    exhausted = False

    def submit(index,slot,text,history=None,choices=None,**sampling):
        start = perf_counter_ns()
        key = engine._submit(slot,text,max_tokens,**sampling)
        pending[key] = (index,history,choices,bytearray(),[],start,text if reuse_prompt and history is None else None)

    try:
        while True:
            limit = width
            # Queue size is advisory (and may include the end marker). The
            # explicit limit below still bounds admissions under producer races.
            if burst_width is not None and (len(pending)>width or len(pending)+inbox.qsize()>=width+2):
                limit = burst_width
            available = limit-len(pending)
            while not exhausted and available>=refill and len(pending)<limit:
                if inbox is None:
                    item = next(source,None)
                else:
                    try:
                        text = inbox.get(block=not pending)
                    except Empty:
                        break
                    if text is None:
                        inbox.task_done()
                        exhausted = True
                        break
                    outstanding += 1
                    item = received,text
                    received += 1
                if item is None:
                    exhausted = True
                    break
                index,text = item
                submit(index,initial_version,text)
            if not pending:
                return
            ready = []
            for event in engine.tick():
                index,history,choices,raw,ids,start,original = pending[event.id]
                if event.generated!=len(ids)+1:
                    raise RuntimeError("out of order native stream")
                raw.extend(event.piece)
                ids.append(event.token)
                if not event.finish and b"\n" not in event.piece:
                    continue
                retain = original is not None and not event.finish
                if not retain:
                    if not event.finish and not engine.cancel(event.id):
                        raise RuntimeError("could not stop completed line")
                    del pending[event.id]
                attempt = Attempt(bytes(raw),tuple(ids),event.prompt_tokens,event.cached_tokens,
                                  start,perf_counter_ns())
                status = "unknown"
                if verify is not None:
                    line,sep,_ = attempt.raw.partition(b"\n")
                    if sep:
                        status = verify(index,line+sep)
                        if status not in ("pass","fail","unknown"):
                            raise ValueError("invalid verification verdict")
                target = None
                if history is None and status=="fail":
                    choice = alternative(index)
                    if isinstance(choice,RetryPlan):
                        choices = iter(choice.choices)
                    elif choice is not None:
                        slot,text = choice
                        target = slot,text,{}
                if choices is not None and status!="pass":
                    retry = next(choices,None)
                    if retry is not None and history is not None and continue_retry is not None:
                        proceed = continue_retry(index,history[0],attempt,status)
                        if type(proceed) is not bool:
                            raise ValueError("expected a boolean retry decision")
                        if not proceed:
                            retry = None
                    if retry is not None:
                        target = retry.version,retry.prompt,dict(temperature=retry.temperature,seed=retry.seed)
                if retain:
                    if target is not None:
                        slot,text,sampling = target
                        begin = perf_counter_ns()
                        if (type(text) is str and type(original) is str and text==original and
                                not sampling.get("temperature") and
                                (retry_metal_page(engine,event.id,slot) if replay_final_page
                                 else engine._retry_prompt(event.id,slot))):
                            pending[event.id] = (index,[attempt],choices,bytearray(),[],begin,None)
                            continue
                    if not engine.cancel(event.id):
                        raise RuntimeError("could not stop completed line")
                    del pending[event.id]
                if target is not None:
                    slot,text,sampling = target
                    if history is None:
                        history = []
                    history.append(attempt)
                    submit(index,slot,text,history,choices,**sampling)
                    continue
                if history is None:
                    ready.append(Result(index,attempt,None,False,perf_counter_ns()))
                else:
                    ready.append(Result(index,history[0],attempt,status=="pass",
                                        perf_counter_ns(),tuple(history[1:])))
            for result in ready:
                if inbox is not None:
                    inbox.task_done()
                    outstanding -= 1
                yield result
    finally:
        try:
            for key in pending:
                engine.cancel(key)
        finally:
            for _ in range(outstanding):
                inbox.task_done()
