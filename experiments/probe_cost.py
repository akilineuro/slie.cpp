"""CPU-only synthetic release. Compare identical live bursts with and without pending probes."""
import argparse
import hashlib
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.scoped_release import (ROOT, BASE, FRESH, SCOPE, POLICY, banks, Engine, Deployment,
    QualityProbe, fit, evaluate, encode, probe_tasks, continuation, check, save)


def choices(t):
    forms = []
    for x,y in ((t.left,t.right),(t.right,t.left)):
        forms.append(f" {x} {t.target} {y}\n")
        if t.target=="|":
            forms.append(f" ({x} & {y}) | ({x} ^ {y})\n")
    if (forms[0]!=continuation(t) or any(not check(t,s[:-1]) for s in forms)):
        raise ValueError("unverified alternative")
    return tuple(s.encode() for s in forms)


def line_probe(t):
    primary,*other = choices(t)
    return QualityProbe(t.prompt,24,primary,allow_extra_lf=True,
                        alternatives=tuple(other),first_line=True)


def drain_checks(d):
    for _ in range(256):
        if not d.stats()["quality_pending"]:
            return
        if d.tick():
            raise ValueError("private event surfaced")
    raise RuntimeError("checks stalled")


def burst(d,tasks,expected):
    start = time.perf_counter()
    pending = {d.submit(t.prompt,6):t for t in tasks}
    responses = {k:[] for k in pending}
    first,finish = {},{}
    for _ in range(128):
        for event in d.tick():
            key = event.id
            t = pending[key]
            now = (time.perf_counter()-start)*1000
            first.setdefault(t.name,now)
            responses[key].append([event.token,event.piece.hex(),event.finish])
            if event.finish:
                trace = responses[key]
                if len(trace)!=6 or trace!=expected[t.name]:
                    raise ValueError("changed public output")
                finish[t.name] = now
                del pending[key]
        if not pending:
            return dict(first_ms=first,finish_ms=finish,burst_ms=max(finish.values()))
    raise RuntimeError("burst stalled")


def promote(d,c,e,groups,traces):
    start = time.perf_counter()
    d.stage(c,e)
    drain_checks(d)
    cold = (time.perf_counter()-start)*1000
    if not d.stats()["canary"] or d.stats()["quality_passed"]!=1:
        raise RuntimeError("private check did not pass")
    # Six equal-length jobs reach three successful canaries together.
    tasks = groups["fit"][:8]
    expected = {}
    for t in tasks:
        ref = [list(x) for x in traces["fit"]["scoped"]["traces"][t.name]]
        if len(ref)!=6 or ref[-1][2]:
            raise ValueError("unexpected training answer length")
        ref[-1][2] = "length"
        expected[t.name] = ref
    jobs = [d.submit(tasks[0].prompt,1) for _ in range(6)]
    events = []
    for _ in range(32):
        events.extend(d.tick())
        if len(events)==6:
            break
    if (sorted(x.id for x in events)!=sorted(jobs) or not all(x.finish for x in events)
            or d.stats()["version"]!=c.digest):
        raise RuntimeError("no promotion")
    return cold,tasks,expected


def benchmark(d,c,e,groups,traces,out):
    cold,tasks,expected = promote(d,c,e,groups,traces)
    results = []
    # Every second burst starts with a pending suite. Count its full drain
    # separately from elapsed public traffic. No other load in this process.
    for i in range(9):
        stats = d.stats()
        if stats["quality_pending"]!=(i%2==0 and i>0):
            raise RuntimeError("unexpected probe schedule")
        prior = stats["processed"]
        result = burst(d,tasks,expected)
        end = time.perf_counter()
        if stats["quality_pending"]:
            drain_checks(d)
        done = d.stats()
        # The controller submits the first private job on the same tick
        # that reaches the periodic threshold. It runs on the next tick.
        queued = i%2==1
        if (done["quality_pending"]!=queued or done["queued"]!=int(queued)
                or done["version"]!=c.digest or done["quality_failed"] or done["rollbacks"]
                or done["quality_passed"]!=1+i//2 or any(done[k] for k in
                   ("active","resident","reserved"))):
            raise RuntimeError("unexpected release state")
        result.update(queued_after=done["queued"],pending=stats["quality_pending"],processed=done["processed"]-prior,
                      drain_ms=(time.perf_counter()-end)*1000)
        results.append(result)
        print(i,result["pending"],result["burst_ms"],result["drain_ms"],flush=True)
    d.select_base()
    if d.stats()["version"]!=BASE:
        raise RuntimeError("failed to restore base")
    save(out/"timing.json",dict(stage_and_preflight_ms=cold,bursts=results,audit=d.audit()))


def run(out, *, experiment=benchmark, interval=16, spacing=0, timeout_ms=None, mixed_ms=None):
    model,build = ROOT/"models/qwen.gguf",ROOT/"build"
    out.mkdir()
    groups = banks(FRESH)
    probes = [line_probe(t) for t in probe_tasks()]
    with model.open("rb") as stream:
        digest = hashlib.file_digest(stream,"sha256").hexdigest()
    public = groups["fit"][:8]
    extra = {}
    if mixed_ms is not None:
        public = [t for pair in zip(public,groups["fit_controls"][:8],strict=True) for t in pair]
        extra = dict(quality_interval_ms=mixed_ms)
    save(out/"protocol.json",dict(**extra,policy=POLICY,model=digest,repair_gap=1,interval=interval,
         spacing=spacing,timeout_ms=timeout_ms,
         prompts=[p.prompt for p in probes],answers=[[s.decode() for s in choices(t)] for t in probe_tasks()],
         public=[t.prompt for t in public]))
    rows = encode(sum(groups.values(),[]),model,build)
    with Engine(model,slots=2048,concurrency=24) as worker:
        d = Deployment(worker,SCOPE,mode="auto",quality_probes=probes,quality_every=interval,
                       quality_spacing_ticks=spacing,quality_timeout_ms=timeout_ms,**extra,
                       min_canaries=3,canary_every=2)
        c = fit(d,worker,model,build,out,groups,rows,unit_gap=True)
        print(c.digest,flush=True)
        evidence,traces = evaluate(c,digest,groups,rows,out,model,build)
        experiment(d,c,evidence,groups,traces,out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
