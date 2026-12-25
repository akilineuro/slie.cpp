"""Change a scoped fact during decode and check two independent continuations."""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.deployment import Deployment
from slie_cpp.knowledge import Observation

name = "BATCH_LIMIT"
sources = ("spec", "runtime")
prompt = "# The numeric value of BATCH_LIMIT is"
scope = "lab"


def update(d, value, expected):
    now = time.time()
    evidence = tuple(Observation(s, value, now, now+300) for s in sources)
    return d.update_constant(name, expected, evidence, scope=scope, approved=True)


backend = "metal" if "--metal" in sys.argv else "cpu"
with Engine(sys.argv[1], backend=backend, concurrency=4, **({"q8": False} if backend == "cpu" else {})) as engine:
    d = Deployment(engine, scope, mode="manual", constant_schema={name: sources})
    outputs = {}

    def step():
        for event in d.tick():
            outputs[event.id] = outputs.get(event.id, b"") + event.piece

    def drain():
        for _ in range(100):
            if not d.workers[0].requests:
                return
            step()
        raise AssertionError("request did not finish")

    refs = [d.submit(f"{name} = {v}\n{prompt}", 8) for v in (128, 256)]
    drain()
    print("references", [outputs[r] for r in refs])
    assert [outputs[r].strip().split(b".")[0] for r in refs] == [b"128", b"256"]
    first = update(d, 128, 0)
    old, pinned = d.submit_with_constant(name, prompt, 8, scope=scope)
    for _ in range(10):
        step()
        if outputs.get(old):
            break
    assert outputs[old] and old in d.workers[0].requests
    second = update(d, 256, first.number)
    new, current = d.submit_with_constant(name, prompt, 8, scope=scope)
    assert pinned == first and current == second
    d.revoke_constant(name, second.number, scope=scope)
    try:
        d.submit_with_constant(name, prompt, scope=scope)
    except LookupError:
        pass
    else:
        raise AssertionError("revoked constant served")
    drain()
    assert outputs[old] == outputs[refs[0]] and outputs[new] == outputs[refs[1]]
    assert not d._records and not d._pending
    print("Both completions match their assigned contexts")


def pair(observed, expected, values):
    return tuple((key, expected, tuple(Observation(src, value, observed, observed+300)
                                      for src in sources))
                 for key, value in zip(names, values, strict=True))


names = ("BATCH_LIMIT", "PAGE_SIZE")
values = ((128, 16), (256, 32))
with Engine(sys.argv[1], backend=backend, concurrency=4) as engine:
    d = Deployment(engine, scope, mode="manual", constant_schema=dict.fromkeys(names, sources))
    outputs = {}
    refs = {}
    for a, b in values:
        for key in names:
            refs[a, b, key] = d.submit(f"BATCH_LIMIT = {a}\nPAGE_SIZE = {b}\n# The numeric value of {key} is", 8)
    drain()
    for key in names:
        print(key, [outputs[refs[a, b, key]] for a, b in values])
        for a, b in values:
            leading = re.match(rb"\s*([0-9]+)\b", outputs[refs[a, b, key]])
            assert leading and int(leading[1]) == (a if key == "BATCH_LIMIT" else b)
    requests = []
    for expected, (a, b) in enumerate(values):
        revisions = d.update_constants(pair(time.time(), expected, (a, b)), scope=scope, approved=True)
        for key in names:
            request, pinned = d.submit_with_constants(names, f"# The numeric value of {key} is", 8, scope=scope)
            assert pinned == revisions and tuple(r.value for r in pinned) == (a, b)
            requests.append((request, refs[a, b, key]))
        if not expected:
            step()
            assert all(k in d.workers[0].requests and outputs.get(k) for k, _ in requests)
    d.revoke_constant("PAGE_SIZE", 2, scope=scope)
    try:
        d.submit_with_constants(names, prompt, scope=scope)
        raise AssertionError("partial fact set admitted")
    except LookupError:
        pass
    drain()
    assert all(outputs[k] == outputs[ref] for k, ref in requests)
    assert not d._records and not d._pending
    print("All four requests retained their assigned pair")
