"""Test real local adapter probes with simulated offline evidence and a live fault."""
import asyncio
from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch

import aiohttp
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from slie_cpp import BusyError, Engine
from slie_cpp.deployment import BASE, Deployment, Evidence, QualityProbe, Repair
from slie_cpp.server import create_app

cli, fit, model, backend = sys.argv[1:]
add = "def add(a, b):\n    return a"
fixed = "def fixed_value():\n    return"
scope = "local-quality-fixture"
probe = QualityProbe(add, 2, b" + b")


def fixture(d, path, prompt, completion):
    def encode(s):
        return tuple(map(int, subprocess.check_output([cli, "tokenize", model, s]).split()))
    ids = encode(prompt+completion)
    assert ids[:-1] == encode(prompt)
    expiry = time.time()+300
    # These test doubles deliberately authorize a negative control.
    repair = Repair(scope, expiry, len(ids)-1, ids, True, True, True, True)
    c = d.fit(fit, model, path, [d.collect(repair)])
    e = Evidence(c.digest, BASE, scope, expiry, 6, 2, .1, 10, 0, .0, 100., 1<<30, True, True,
                 training_count=8, repaired_cases=2, training_losses=0, held_out_losses=0)
    d.stage(c, e)
    assert d.stats()["quality_pending"] and not d.stats()["canary"]
    return c


def reference(prompt, n, candidate=None):
    flags = ["--adapter", candidate.path] if candidate else []
    return subprocess.check_output([cli, "generate", model, prompt, "--max-tokens", str(n),
                                    "--metal" if backend=="metal" else "--q8", *flags])


def drain(d, keys):
    outputs = {key: bytearray() for key in keys}
    for _ in range(64):
        stats = d.stats()
        if not (stats["active"] or stats["queued"] or stats["quality_pending"]):
            return outputs
        for ev in d.tick():
            assert ev.id in outputs, "private event leaked"
            outputs[ev.id].extend(ev.piece)
    raise AssertionError("failed to drain")


def rejection(root):
    with Engine(model, backend=backend, concurrency=1, queue_limit=0, kv_bytes=8<<20) as engine:
        d = Deployment(engine, scope, mode="auto", quality_probes=[probe], min_canaries=1)
        bad = fixture(d, root/"bad.slie", add, " -")
        assert reference(add,2)==probe.expected and reference(add,2,bad)!=probe.expected
        # Full queue defers the check. All public work still uses the parent.
        key = d.submit(add,2)
        assert drain(d,[key])[key]==probe.expected
        s = d.stats()
        assert s["rollbacks"]==s["quality_failed"]==1 and s["version"]==BASE
        assert not s["canary"] and not s["quality_pending"] and not s["resident"]
        assert any(row[3]=="quality-mismatch" for row in d.audit())
        assert add not in str(d.audit())


async def http_gate(d):
    runner = web.AppRunner(create_app(d))
    await runner.setup()
    try:
        await web.TCPSite(runner,"127.0.0.1",0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions"
        async with aiohttp.ClientSession() as client:
            args = dict(model="qwen",prompt=fixed,max_tokens=1,temperature=0)
            async with client.post(url,json={**args,"quality_probes":[]}) as response:
                assert response.status==400
            async with client.post(url,json=args) as response:
                assert response.status==200
                assert (await response.json())["choices"][0]["text"].encode()==reference(fixed,1)
            # Pump must finish both private probes even after the last client leaves.
            while d.stats()["quality_pending"]:
                await asyncio.sleep(.01)
            assert d.stats()["canary"] and d.stats()["version"]==BASE
            async with client.post(url,json=args) as response:
                assert response.status==200 and (await response.json())["choices"][0]["text"]==" False"
    finally:
        await runner.cleanup()


async def idle_monitor(root):
    # No public calls or controller polling between promotion and fault detection.
    with Engine(model, backend=backend, concurrency=4, kv_bytes=8<<20) as engine:
        d = Deployment(engine, scope, mode="auto", quality_probes=[probe],
                       quality_interval_ms=150, quality_timeout_ms=15000,
                       quality_every=100, min_canaries=1, max_p95_ms=30000)
        good = fixture(d, root/"idle.slie", fixed, " False")
        drain(d,[])
        key = d.submit(fixed,1)
        assert drain(d,[key])[key]==b" False"
        assert d.stats()["version"] == good.digest
        started = time.monotonic()
        runner = web.AppRunner(create_app(d))
        await runner.setup()
        try:
            tick = engine.tick
            loop = asyncio.get_running_loop()
            observed = asyncio.Event()
            times, transitions = [], []
            log = d._log
            def transition(action):
                log(action)
                if action=="quality-pass":
                    # Arm a persistent wrong answer immediately after a pass.
                    transitions.append(time.monotonic())
                elif action=="quality-mismatch":
                    transitions.append(time.monotonic())
                    loop.call_soon_threadsafe(observed.set)
            def fault():
                events = tick()
                if events and events[0].generated == 1:
                    times.append(time.monotonic()-started)
                    if transitions:
                        return [replace(events[0],piece=b" -")]
                return events
            with patch.object(engine,"tick",fault), patch.object(d,"_log",transition):
                await asyncio.wait_for(observed.wait(),30)
        finally:
            await runner.cleanup()
        stats = d.stats()
        assert stats["quality_passed"]==2 and stats["quality_failed"]==stats["rollbacks"]==1, stats
        assert stats["version"]==BASE and not stats["quality_pending"] and not stats["resident"]
        assert d.audit()[-1][3]=="quality-mismatch"
        assert times[0]>=.14 and times[1]-times[0]>=.15, times
        assert len(transitions)==2 and transitions[1]-transitions[0]>=.15
        print(backend,"idle probes first tokens after promotion (s)",times,
              "fault armed to rollback (ms)",1000*(transitions[1]-transitions[0]))


def admission_window(root):
    with Engine(model, backend=backend, concurrency=16, kv_bytes=32<<20) as engine:
        d = Deployment(engine, scope, mode="auto", quality_batch_size=2, quality_prefill_limit=2,
                       quality_decode_interval=2,
                       quality_probes=[probe,QualityProbe(fixed,1,b" False")],
                       quality_admission_limit=4, quality_timeout_ms=15000,
                       quality_every=100, min_canaries=1, max_p95_ms=30000)
        good = fixture(d,root/"window.slie",fixed," False")
        drain(d,[])
        canary = d.submit(fixed,1)
        assert drain(d,[canary])[canary]==b" False" and d.stats()["version"]==good.digest
        base,adapted = reference(fixed,6),reference(fixed,6,good)
        assert base != adapted
        for inject in (False,True):
            keys = [d.submit(fixed,6) for _ in range(12)]
            s = d.stats()
            assert s["quality_pending"] and s["quality_budget_used"]==4
            assert s["quality_diverted"]==s["worker_quality_diverted"]==(16 if inject else 8)
            assert s["quality_eligible"]==s["worker_quality_eligible"]==(24 if inject else 12)
            tick = engine.tick
            observed = set()
            def fault():
                events = tick()
                if d._checks:
                    running = next(iter(d._checks.values())).running
                    if not observed:
                        assert [r.index for r in running.values()]==[0]
                    observed.update(r.index for r in running.values())
                    if inject:
                        return [replace(ev,piece=b" -") if ev.id in running and running[ev.id].index==1
                                else ev for ev in events]
                return events
            with patch.object(engine,"tick",fault):
                answers = drain(d,keys)
            assert observed=={0,1}
            assert [answers[k] for k in keys]==[adapted]*4+[base]*8
            s = d.stats()
            assert s["quality_budget_used"]==s["reserved"]==s["resident"]==0
            assert s["quality_passed"]==2 and s["quality_failed"]==s["rollbacks"]==int(inject)
            assert s["version"]==(BASE if inject else good.digest)
        key = d.submit(fixed,6)
        assert drain(d,[key])[key]==base and d.stats()["quality_diverted"]==16
        assert d.stats()["quality_eligible"]==24
        print(backend,"8 adapter and 16 diverted replies matched across renewal and rollback")


async def live(root):
    with Engine(model, backend=backend, concurrency=24, kv_bytes=48<<20) as engine:
        # The fixture emits the shorter alternative, including a newline,
        # before the generation limit. A private cancellation must free its pin.
        line = QualityProbe(add,8,b" + (b)\n",allow_extra_lf=True,
                            alternatives=(b" + b\n",),first_line=True)
        d = Deployment(engine, scope, mode="auto", quality_probes=[line, QualityProbe(fixed,1,b" False")],
                       quality_every=2, min_canaries=1, max_p95_ms=30000)
        good = fixture(d,root/"good.slie",fixed," False")
        assert reference(add,2,good)==probe.expected and reference(fixed,1,good)==b" False"
        # Idle preflight can otherwise win the race against the first HTTP
        # request. Simulate a full private queue until base admission.
        submit = engine._submit
        admitted = False
        def defer(version,*args,**kwargs):
            nonlocal admitted
            if version and not admitted:
                raise BusyError("private capacity unavailable")
            key = submit(version,*args,**kwargs)
            admitted = True
            return key
        with patch.object(engine,"_submit",defer):
            await http_gate(d)
        assert d.stats()["version"]==good.digest and d.stats()["quality_passed"]==1
        short = [d.submit(fixed,1) for _ in range(2)]
        assert all(out==b" False" for out in drain(d,short).values())
        assert d.stats()["quality_passed"]==2
        assert d.stats()["cancelled_decode"]>=2
        # Repeated public bursts include two independent prompt lengths.
        for _ in range(4):
            before = d.stats()["quality_passed"]
            requests = {d.submit(fixed,1): b" False" for _ in range(12)}
            requests.update({d.submit(add,2): probe.expected for _ in range(12)})
            assert drain(d,requests)==requests
            s = d.stats()
            assert s["quality_passed"]>before and s["version"]==good.digest
            assert s["resident"]==s["reserved"]==s["quality_failed"]==0
            assert s["peak_active"]==24
        passes = d.stats()["quality_passed"]
        # Leave 22 long requests pinned when the monitor trips.
        short = [d.submit(fixed,1) for _ in range(2)]
        long = [d.submit(fixed,6) for _ in range(22)]
        outputs = {key:bytearray() for key in short+long}
        for _ in range(16):
            for ev in d.tick():
                outputs[ev.id].extend(ev.piece)
            if d.stats()["quality_pending"]:
                break
        assert d.stats()["quality_pending"] and d.stats()["version"]==good.digest
        internal = next(iter(d._checks.values())).key
        assert internal and not d.cancel(internal)
        tick = engine.tick
        def fault():
            return [replace(ev,piece=b" -") if ev.id==internal else ev for ev in tick()]
        with patch.object(engine,"tick",fault):
            for _ in range(16):
                for ev in d.tick():
                    outputs[ev.id].extend(ev.piece)
                if d.stats()["rollbacks"]:
                    break
        s = d.stats()
        assert s["version"]==BASE and s["quality_failed"]==s["rollbacks"]==1 and s["active"]==22, s
        after = d.submit(fixed,1)
        rest = drain(d,long+[after])
        assert rest[after]==reference(fixed,1)!=b" False"
        expected = reference(fixed,6,good)
        assert all(outputs[k]+rest[k]==expected for k in long)
        assert all(outputs[k]==b" False" for k in short)
        assert d.stats()["resident"]==d.stats()["reserved"]==0
        print(backend,"rejected negative control,",passes,"suites passed, 96 burst replies matched, 22 pinned replies preserved on fault")


with tempfile.TemporaryDirectory() as tmp:
    rejection(Path(tmp))
    asyncio.run(asyncio.wait_for(live(Path(tmp)),90))
    asyncio.run(idle_monitor(Path(tmp)))
    admission_window(Path(tmp))


def scoped_rollout(root):
    from slie_cpp.locality import ContractScope
    from slie_cpp.deployment import ScopedEvidence, EvidenceRejected

    # Simulated consent and evidence for a deliberately visible routing marker.
    inside = 'def marker(a, b):\n    """Return the sum of the two integers."""\n    return'
    outside = inside.replace("sum", "product")
    def encode(text):
        return tuple(map(int,subprocess.check_output([cli,"tokenize",model,text]).split()))
    with Engine(model,backend=backend,concurrency=4,kv_bytes=16<<20) as engine:
        d=Deployment(engine,scope,mode="manual",min_canaries=1,canary_every=2)
        expiry=time.time()+300
        ids=encode(inside+" False")
        assert ids[:-1]==encode(inside)
        key=d.collect(Repair(scope,expiry,len(ids)-1,ids,True,True,True,True))
        c=d.fit(fit,model,root/"scoped.slie",[key],requested=True)
        with c.path.open("rb") as f:
            checkpoint=f.read(56)[24:].hex()
        table=ContractScope.from_prompts(checkpoint,c.digest,scope,[inside])
        e=ScopedEvidence(c.digest,BASE,scope,expiry,6,2,.1,10,0,.0,100.,1<<30,True,True,8,2,0,0,table)
        for invalid in (replace(table,model="0"*64), replace(table,adapter="1"*64),
                        replace(table,keys=frozenset()), replace(table,scope="wrong")):
            try:
                d.stage(c,replace(e,contracts=invalid),approved=True)
                raise AssertionError("accepted mismatched scope")
            except EvidenceRejected:
                assert not d.stats()["canary"] and not d._contracts
        frozen=reference(inside,1)
        changed=reference(inside,1,c)
        other=reference(outside,1)
        assert frozen!=changed==b" False"
        d.stage(c,e,approved=True)
        for prompt,special,expected in ((outside,False,other),(inside,True,frozen)):
            job=d.submit(prompt,1,special=special)
            assert drain(d,[job])[job]==expected
            assert d.stats()["canary"] and d.workers[0].counter==0
        first=d.submit(inside,1)
        control=d.submit(inside,1)
        results=drain(d,[first,control])
        assert results[first]==changed and results[control]==frozen
        assert d.stats()["version"]==c.digest
        pinned=d.submit(inside,1)
        bypass=d.submit(outside,1)
        assert d.workers[0].requests[bypass][0]==0
        d.incident(c.digest)
        after=d.submit(inside,1)
        assert not d._contracts and d.stats()["version"]==BASE
        replies=drain(d,[pinned,bypass,after])
        assert replies[pinned]==changed and replies[bypass]==other and replies[after]==frozen
        print(backend,"contract routing, approval binding, mixed pins and rollback passed")


with tempfile.TemporaryDirectory() as tmp:
    scoped_rollout(Path(tmp))
