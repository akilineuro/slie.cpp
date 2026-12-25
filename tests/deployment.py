"""Isolated routing tests. Approval and evaluator data are synthetic test doubles only."""
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import Engine
from slie_cpp.knowledge import Observation
from slie_cpp.deployment import BASE, Deployment, Evidence, Repair, LearningWorker

cli, fit, model = sys.argv[1:]
prompt = "def fixed_value():\n    return"
prefix = " hello" * 16
scope = "test-only"
deadline = time.time()+600


def token_ids(text):
    return tuple(map(int, subprocess.check_output([cli, "tokenize", model, text]).split()))


def reference(n, path=None):
    extra = ["--adapter",path] if path else []
    return subprocess.check_output([cli, "generate", model, prompt, "--q8", "--max-tokens", str(n), *extra])


def deny(action, kind=PermissionError):
    try:
        action()
    except kind:
        return
    raise AssertionError("expected rejection")


def simulated(candidate):
    return Evidence(candidate.digest, candidate.parent, scope, deadline, 6, 2, 0.3, 10, 0, 0.001, 40, 1 << 30, True, True,
                    training_count=8, repaired_cases=2, training_losses=0, held_out_losses=0)


def drain(d, output):
    for _ in range(200):
        if not (d.stats()["active"] or d.stats()["queued"]):
            return
        for ev in d.tick():
            output[ev.id] += ev.piece
    raise AssertionError("scheduler stalled")


def exercise(engine, root):
    d = Deployment(engine, scope, shared=True, canary_every=2, min_canaries=1, max_p95_ms=30000,
                   constant_schema={"LIMIT": ("spec", "test")})
    tokens = token_ids(prompt+" False")
    assert tokens[:-1] == token_ids(prompt) and reference(1) != b" False"
    repair = Repair(scope, deadline, len(tokens)-1, tokens, True, True, True, True, True)
    deny(lambda: d.collect(repair))
    assert not d._records and not d._training and d.stats()["version"] == BASE
    d.configure("observe")
    for changes in ({"scope":"other"}, {"expires":0}, {"verified":False}, {"redacted":False},
                    {"reproduced":False}, {"shared_consent":False}, {"consent":False}):
        deny(lambda: d.collect(replace(repair, **changes)))
    key = d.collect(repair)
    deny(lambda: d.collect(repair), ValueError)
    train = lambda name, **kw: d.fit(fit, model, root/name, [key], **kw)
    deny(lambda: train("observe", requested=True))
    d.configure("manual")
    deny(lambda: train("manual"))
    candidate = train("manual", requested=True)
    evidence = simulated(candidate)
    deny(lambda: d.stage(candidate,evidence))
    d.configure("assisted")
    deny(lambda: d.stage(candidate,evidence,approved=True))
    candidate = train("assisted")
    evidence = simulated(candidate)
    deny(lambda: d.stage(candidate,evidence))
    d.configure("assisted", paused=True)
    deny(lambda: train("paused"))
    d.configure("auto")
    candidate = train("auto")
    evidence = simulated(candidate)
    for changes in ({"digest":BASE}, {"parent":"1"*64}, {"scope":"other"}, {"expires":0},
                    {"training_losses":1}, {"held_out_losses":1}, {"held_out_losses":False},
                    {"training_count":0}, {"repaired_cases":0}, {"repaired_cases":9},
                    {"training_losses":None}, {"lost_cases":1}, {"net_wins":0}, {"nll_gain":float("nan")},
                    {"retention_nll_increase":0.1}, {"p95_ms":40000}, {"peak_bytes":1<<34},
                    {"confirmation_passed":False}, {"shadow_passed":False}):
        deny(lambda: d.stage(candidate,replace(evidence,**changes),approved=True))
    assert d.stats()["reserved"] == 16
    deny(lambda: engine._stage(candidate.path, BASE, BASE), ValueError)
    assert d.stats()["reserved"] == 16
    # Stage alongside a live base request, promote after one completed canary.
    base_reply, version_reply = reference(6), reference(6,candidate.path)
    assert base_reply != version_reply and version_reply.startswith(b" False"), (base_reply,version_reply)
    old = d.submit(prompt,6)
    out = {old:b""}
    for ev in d.tick():
        out[ev.id] += ev.piece
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(d.stage,candidate,evidence)
        for ev in d.tick():
            out[ev.id] += ev.piece
        future.result()
    assert d.stats()["canary"] and d.stats()["reserved"] >= 32
    canary = d.submit(prompt,1)
    control = d.submit(prompt,6)
    out.update({canary:b"",control:b""})
    for ev in d.tick():
        out[ev.id] += ev.piece
    assert d.stats()["version"] == candidate.digest and not d.stats()["canary"]
    assert out[canary] == b" False"
    live = d.submit(prompt,6)
    queued = d.submit(prompt,6)
    out.update({live:b"",queued:b""})
    for ev in d.tick():
        out[ev.id] += ev.piece
    assert d.stats()["queued"] == 1
    d.configure("off")
    assert d.stats()["version"] == candidate.digest
    d.incident(candidate.digest)
    assert d.stats()["version"] == BASE and d.stats()["rollbacks"] == 1
    after = d.submit(prompt,6)
    out[after] = b""
    drain(d,out)
    assert out[old] == out[control] == out[after] == base_reply, out
    assert out[live] == out[queued] == version_reply, out
    assert d.stats()["resident"] == d.stats()["reserved"] == 16
    print("Mixed-version batch, queued and active pins, promotion, rollback and KV drain passed")

    # Cancel a rollout at a mode boundary, then exercise automatic latency rollback.
    d.configure("manual")
    c = train("pending", requested=True)
    d.stage(c,simulated(c),approved=True)
    now = time.time()
    observations = tuple(Observation(s, 137, now, now+60) for s in ("spec", "test"))
    d.update_constant("LIMIT", 0, observations, scope=scope, approved=True, shared_consent=True)
    fact, rev = d.submit_with_constant("LIMIT", prompt, 6, scope=scope, base_only=True)
    assert rev.value == 137 and d.workers[0].requests[fact][0] == 0
    answer = {fact:b""}
    drain(d, answer)
    expected = subprocess.check_output([cli, "generate", model, "LIMIT = 137\n"+prompt,
                                        "--q8", "--max-tokens", "6"])
    assert answer[fact] == expected and d.stats()["canary"] and d.workers[0].counter == 0
    pending = d.submit(prompt,6)
    d.configure("observe")
    assert not d.stats()["canary"]
    out = {pending:b""}
    drain(d,out)
    assert out[pending] == version_reply and d.stats()["version"] == BASE
    d.configure("auto")
    c = train("delay")
    d.stage(c,simulated(c))
    slow = d.submit(prompt,2)
    with patch("slie_cpp.deployment.time.monotonic",return_value=time.monotonic()+40):
        d.tick()
    assert not d.stats()["canary"] and d.stats()["rollbacks"] == 2
    d.cancel(slow)
    assert d.stats()["reserved"] == 16

    # A permission change while native staging is outside the policy lock must prevent promotion.
    started, go = Event(), Event()
    original = engine._stage
    def delayed(*args):
        version = original(*args)
        started.set()
        assert go.wait(10)
        return version
    c = train("interrupted")
    with patch.object(engine,"_stage",delayed), ThreadPoolExecutor(1) as pool:
        task = pool.submit(d.stage,c,simulated(c))
        assert started.wait(10)
        d.configure("off")
        go.set()
        deny(task.result)
    assert d.stats()["reserved"] == 16 and not d.stats()["canary"]
    d.configure("auto")
    launched = Event()
    real_popen = subprocess.Popen
    def started_worker(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        launched.set()
        return process
    with patch("slie_cpp.deployment.subprocess.Popen",started_worker), ThreadPoolExecutor(1) as pool:
        job = pool.submit(train,"cancelled",epochs=100)
        assert launched.wait(10) and d._training
        d.configure("off")
        deny(job.result)
    assert not (root/"cancelled").exists()
    d.configure("auto")
    c = train("expiring")
    d.stage(c,simulated(c))
    with patch("slie_cpp.deployment.time.time",return_value=deadline+1):
        assert not d.stats()["canary"] and d.stats()["reserved"] == 16
    key = d.collect(repair)
    d.forget(key)
    deny(lambda: train("revoked"))
    with patch("slie_cpp.deployment.time.time",return_value=deadline-2):
        d.collect(repair)
    with patch("slie_cpp.deployment.time.time",return_value=deadline+1):
        deny(lambda: train("expired"))
    assert not d._records
    assert prompt not in repr(d.audit()) and str(tokens) not in repr(d.audit())
    print("Mode table, stale evidence, expiry, scope, in-flight disable and latency rollback passed")


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    with Engine(model,concurrency=3,public_prefix=prefix,slots=128) as engine:
        exercise(engine,root)
    with Engine(model,concurrency=1,public_prefix=prefix,slots=64) as engine:
        candidate = root/"auto"
        digest = candidate.read_bytes()[-32:].hex()
        waiting = engine.submit("hi",40)
        v1 = engine._stage(candidate,digest,BASE)
        v2 = engine._stage(candidate,digest,BASE)
        deny(lambda: engine._stage(candidate,digest,BASE),ValueError)
        assert engine.stats()["reserved"] == 16 and engine.stats()["queued"] == 1
        first = engine.tick()
        assert len(first)==1 and first[0].id==waiting and first[0].cached_tokens==0
        assert engine.stats()["reserved"] == 64
        assert engine.cancel(waiting)
        assert engine._retire(v1) and engine._retire(v2)
        assert engine.stats()["reserved"] == 16
        deny(lambda: engine._submit(v1,"hello"),ValueError)
    print("Queued reservation protection, version limit and retirement passed")

with tempfile.TemporaryDirectory() as tmp, Engine(model) as engine:
    d = Deployment(engine, scope, min_canaries=1, canary_every=2, max_p95_ms=30000)
    worker = LearningWorker(d, fit, model, tmp, simulated, epochs=2)
    def sample(name):
        ids = token_ids(f"def {name}():\n    return False")
        return Repair(scope, deadline, len(ids)-1, ids, True, True, True, True)
    deny(lambda: worker.on_verified(sample("off_case")))
    d.configure("observe")
    assert worker.on_verified(sample("observed")) is None
    d.configure("manual")
    assert worker.on_verified(sample("manual_case")) is None
    d.configure("assisted", paused=True)
    assert worker.on_verified(sample("assisted_case")) is None
    assert not list(Path(tmp).iterdir())
    d.configure("assisted")
    busy = d.submit(prompt,2)
    assert worker.poll() is None
    d.cancel(busy)
    c, e = worker.poll()
    assert len(c.sources)==1 and not d.stats()["canary"]
    deny(lambda:d.stage(c,e))
    d.stage(c,e,approved=True)
    d.submit(prompt,1)
    d.tick()
    assert d.stats()["version"] == c.digest
    d.configure("auto")
    bad = LearningWorker(d,fit,model,tmp,lambda c: replace(simulated(c),lost_cases=1),epochs=2)
    deny(lambda: bad.on_verified(sample("bad_case")))
    assert not d.stats()["canary"] and d.stats()["version"] == c.digest
    child, _ = worker.on_verified(sample("auto_case"))
    assert d.stats()["canary"] and child.parent == c.digest
    d.submit(prompt,1)
    d.tick()
    assert d.stats()["version"] == child.digest
    d.incident(child.digest)
    assert d.stats()["version"] == c.digest
    d.select_base()
    assert d.stats()["version"] == BASE
    print("Automatic worker deferral, explicit assisted approval, rejection and parent recovery passed")

# Start a real fit with a request already decoding. Keep evaluator data synthetic.
with tempfile.TemporaryDirectory() as tmp, Engine(model, q8=True, concurrency=2) as engine:
    for limit in (-1, True, 1.5):
        deny(lambda: Deployment(engine, scope, max_requests_at_fit=limit), ValueError)
    d = Deployment(engine, scope, mode="assisted", max_requests_at_fit=1, max_p95_ms=30000)
    worker = LearningWorker(d, fit, model, tmp, simulated, epochs=8)
    expected = reference(6)
    old = d.submit(prompt,6)
    output = {old:b""}
    for ev in d.tick():
        output[ev.id] += ev.piece
    assert d.stats()["active"] == 1
    queued = d.submit(prompt,6)
    assert worker.on_verified(sample("concurrent_fit")) is None
    assert d.cancel(queued)
    launched = Event()
    processes = []
    spawn = subprocess.Popen
    def observe(*args, **kwargs):
        process = spawn(*args, **kwargs)
        processes.append(process)
        launched.set()
        return process
    with patch("subprocess.Popen", observe), ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker.poll)
        assert launched.wait(10)
        new = d.submit(prompt,6)
        output[new] = b""
        for ev in d.tick():
            output[ev.id] += ev.piece
        assert processes[0].poll() is None and output[new]
        drain(d, output)
        c, e = future.result(timeout=90)
    assert output == {old:expected, new:expected}
    assert d.stats()["version"] == BASE and not d.stats()["canary"]
    assert len(c.sources)==1 and c.path.is_file()
    print("Background fit admitted at one request, deferred at two, both replies matched base")

with tempfile.TemporaryDirectory() as tmp, Engine(model) as engine:
    d = Deployment(engine,scope,mode="assisted",shared=True)
    anchor = replace(sample("protected_case"),replay_only=True)
    deny(lambda: d.collect(anchor))
    deny(lambda: d.collect(replace(anchor,shared_consent=True,replay_only=1)))
    key = d.collect(replace(anchor,shared_consent=True))
    worker = LearningWorker(d,fit,model,tmp,simulated,epochs=2,replay_keys=[key])
    deny(lambda: LearningWorker(d,fit,model,tmp,simulated,replay_keys=[key,key]),ValueError)
    assert worker.poll() is None
    repair = d.collect(replace(sample("new_failure"),shared_consent=True))
    dest = Path(tmp)/"invalid.slie"
    deny(lambda: d.fit(fit,model,dest,[key]))
    deny(lambda: d.fit(fit,model,dest,[],replay_keys=[key]))
    deny(lambda: d.fit(fit,model,dest,[repair],replay_keys=[repair]))
    assert not dest.exists()
    candidate,evidence = worker.poll()
    assert candidate.sources==(repair,key) and worker.poll() is None
    assert not d.stats()["canary"]
    d.forget(key)
    deny(lambda: d.stage(candidate,evidence,approved=True))
    d.collect(replace(sample("second_failure"),shared_consent=True))
    deny(lambda: worker.poll())
    assert d.stats()["version"]==BASE and not d.stats()["canary"]
    print("Replay-only consent, source roles, worker distillation and revocation passed")

# Fresh sequence heads use the same authorization and independent evidence gates.
with tempfile.TemporaryDirectory() as tmp, Engine(model) as engine:
    d = Deployment(engine, scope, mode="manual")
    ids = token_ids(prompt+" False\n")
    first = len(token_ids(prompt))
    assert ids[:first]==token_ids(prompt) and len(ids)>first+1
    repair = d.collect(Repair(scope,deadline,first,ids,True,True,True,True))
    anchor_prompt = "def add(x, y):\n    return"
    anchor = token_ids(anchor_prompt+" x + y\n")
    replay = d.collect(Repair(scope,deadline,len(token_ids(anchor_prompt)),anchor,
                              True,True,True,True,replay_only=True))
    dest = Path(tmp)/"sequence.slie"
    def sequence(keys=(repair,), guards=(replay,), requested=True):
        return d.fit_sequence(fit,model,dest,keys,replay_keys=guards,requested=requested)
    deny(lambda: sequence(requested=False))
    deny(lambda: sequence(guards=()),ValueError)
    deny(lambda: sequence(guards=(repair,)))
    deny(lambda: sequence(keys=(repair,repair)),ValueError)
    assert not dest.exists()
    candidate = sequence()
    assert candidate.sources==(repair,replay) and candidate.parent==BASE
    assert reference(2,candidate.path)==b" False\n"
    evidence = simulated(candidate)
    deny(lambda: d.stage(candidate,replace(evidence,held_out_losses=1),approved=True))
    deny(lambda: d.stage(candidate,replace(evidence,lost_cases=1),approved=True))
    assert d.stats()["version"]==BASE and not d.stats()["canary"]
    d.forget(replay)
    deny(lambda: d.stage(candidate,evidence,approved=True))
    assert d.stats()["version"]==BASE and not d._training
    print("Sequence training, replay, failed evaluation and revocation passed")

# Exercise the opt-in quiet interval with a real queued repair and actual fit.
from slie_cpp.quiet_deployment import QuietDeployment

with tempfile.TemporaryDirectory() as tmp, Engine(model, q8=True, concurrency=2) as engine:
    with patch("slie_cpp.quiet_deployment.monotonic_ns", return_value=0) as clock:
        d = QuietDeployment(engine, scope, mode="assisted", max_requests_at_fit=1,
                            max_gap_ms=60, quiet_ms=1000)
        worker = LearningWorker(d, fit, model, tmp, simulated, epochs=8)
        d.submit(prompt, 2)
        d.tick()
        clock.return_value = 1_100_000_000
        d.tick()
        assert worker.on_verified(sample("quiet_case")) is None
        clock.return_value += 999_999_999
        assert worker.poll() is None and not list(Path(tmp).iterdir())
        clock.return_value += 1
        c, e = worker.poll()
        assert c.path.is_file() and c.parent == BASE and d.stats()["version"] == BASE
        assert worker.poll() is None
        print("Slow stream deferred a verified repair, then one private fit completed")
