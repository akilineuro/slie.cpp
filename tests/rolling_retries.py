"""Exercise request cleanup and one-retry behavior with real native backends."""
from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from slie_cpp import Engine
from slie_cpp.retries import first_lines

model,backend = sys.argv[1:]
a = "def add(a, b):\n    return"
b = "def subtract(a, b):\n    return"
slow = " hello"*256+"\n"+a


def drained(engine):
    stats = engine.stats()
    assert not any(stats[k] for k in ("active","queued","reserved","resident","pending_prefill")),stats


with Engine(model,backend=backend,slots=1024,concurrency=3,prefill_budget=64) as engine:
    original,other = first_lines(engine,[a,b],width=2)
    answers = {r.index:r.line for r in (original,other)}
    assert answers[0]!=answers[1] and all(line.endswith(b"\n") for line in answers.values()),answers
    def check(i,line):
        return "pass" if line==answers[1] else "fail"
    results = list(first_lines(engine,[a,a,b],width=2,verify=check,alternative=lambda i:(0,b)))
    assert len(results)==3 and all(r.line==answers[1] for r in results)
    assert sorted(r.index for r in results if r.accepted)==[0,1]
    drained(engine)
    with closing(first_lines(engine,[a,slow,slow],width=3)) as it:
        assert next(it).index==0
        assert engine.stats()["active"]+engine.stats()["queued"]>0
    drained(engine)
    def fail(i,line):
        raise LookupError("fixture unavailable")
    try:
        list(first_lines(engine,[a,slow],width=2,verify=fail,alternative=lambda _:None))
    except LookupError:
        pass
    else:
        raise AssertionError("missing verifier error")
    drained(engine)
    key = engine.submit(a,1)
    try:
        list(first_lines(engine,[b],width=1))
    except ValueError:
        assert engine.cancel(key)
    else:
        raise AssertionError("foreign request lost")
    drained(engine)

# The next prompt is only enqueued after the first result is delivered.
# Any blocking read during decode would strand this single consumer.
from queue import Queue

class LivePrompts(Queue):
    def get(self,block=True,timeout=None):
        if block and self.empty():
            raise AssertionError("consumer waited with active prompts")
        return super().get(block,timeout)


with Engine(model,backend=backend,slots=1024,concurrency=3,prefill_budget=64) as engine:
    inbox = LivePrompts(3)
    inbox.put(a)
    with closing(first_lines(engine,inbox,width=3,verify=check,alternative=lambda i:(0,b))) as it:
        r = next(it)
        assert r.accepted and r.line==answers[1] and inbox.unfinished_tasks==0
        inbox.put(slow)
        inbox.put(b)
        inbox.put(None)
        fast = next(it)
        assert fast.index==2 and not fast.accepted and fast.line==answers[1]
    assert inbox.unfinished_tasks==0
    drained(engine)

    queued = LivePrompts(6)
    for text in (a,b,a,b,a,None):
        queued.put(text)
    burst = list(first_lines(engine,queued,width=1,burst_width=3))
    assert len(burst)==5 and all(r.line==answers[r.index%2] for r in burst)
    assert queued.unfinished_tasks==0
    drained(engine)
