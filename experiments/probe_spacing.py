"""Sustained synthetic traffic through a real promotion and a private fault injection."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.probe_cost import BASE, promote, run, save

WIDTH = 6
TOTAL = 120
INTERVAL = 32
TIMEOUT_MS = 30000
MIXED_MS = 1500


def sustained(d,c,e,groups,traces,out):
    cold,tasks,adapted = promote(d,c,e,groups,traces)
    mixed = d._quality_interval_ns is not None
    if mixed:
        tasks = [t for pair in zip(tasks,groups["fit_controls"][:8],strict=True) for t in pair]
    worker, = d.workers
    slots = worker.engine
    native = slots.tick
    pending,results,starts = {},[],[]
    fault = None
    rollback = None
    suite = None
    admitted = 0
    start = time.monotonic()

    def ms():
        return (time.monotonic()-start)*1000

    # Arm the private substitution before admitting the first public client.
    # The first eight probes still succeed. Track actual suite scheduling
    # separately from first native execution and first wrong output.
    schedule = d._start_checks
    scheduled = []
    def begin(*args,**kwargs):
        scheduled.append(ms())
        return schedule(*args,**kwargs)

    def inject():
        nonlocal fault
        if mixed:
            check = next(iter(d._checks.values()),None)
            if check and check.key is not None and check.index==len(starts):
                starts.append(dict(index=check.index,ms=ms(),tick=worker.ticks))
        response = native()
        check = next(iter(d._checks.values()),None)
        if check and check.index==8:
            for i,event in enumerate(response):
                if event.id==check.key and event.generated==3:
                    if fault is not None or event.piece!=b" |":
                        raise RuntimeError("unexpected private operator")
                    response[i] = replace(event,piece=b" &")
                    fault = ms()
        return response

    with patch.object(slots,"tick",inject), patch.object(d,"_start_checks",begin):
        for _ in range(2048):
            while len(pending)<WIDTH and admitted<TOTAL:
                t = tasks[admitted%len(tasks)]
                began = ms()
                key = d.submit(t.prompt,6)
                version = bool(worker.requests[key][0])
                if version!=(rollback is None and t.name in adapted):
                    raise RuntimeError("incorrect admission")
                pending[key] = dict(i=admitted,name=t.name,version=version,began=began,times=[],trace=[])
                admitted += 1
            if not pending:
                break
            events = d.tick()
            now = ms()
            for event in events:
                record = pending[event.id]
                record["times"].append(now)
                record["trace"].append([event.token,event.piece.hex(),event.finish])
                if event.finish:
                    name = record["name"]
                    bank = "fit" if name in adapted else "fit_controls"
                    ref = [list(x) for x in traces[bank]["base"]["traces"][name]]
                    ref[-1][2] = "length"
                    expected = adapted[name] if record["version"] else ref
                    if len(record["times"])!=6 or record.pop("trace")!=expected:
                        raise RuntimeError("changed client trace")
                    results.append(pending.pop(event.id))
            if d._checks and not mixed:
                check, = d._checks.values()
                if suite is None:
                    suite = now
                if check.key is not None and check.index==len(starts):
                    starts.append(dict(index=check.index,ms=now,tick=worker.ticks))
            if fault is not None and rollback is None:
                stats = d.stats()
                if (stats["version"]!=BASE or stats["rollbacks"]!=1 or not pending
                        or d.audit()[-1][3]!="quality-mismatch"):
                    raise RuntimeError("no immediate rollback under load")
                rollback = dict(ms=ms(),pinned=len(pending),admitted=admitted)
    stats = d.stats()
    if (len(results)!=TOTAL or not rollback or len(starts)!=9 or admitted<=rollback["admitted"]
            or stats["quality_failed"]!=1 or stats["quality_passed"]!=1 or stats["rollbacks"]!=1
            or stats["version"]!=BASE or any(stats[k] for k in
              ("active","queued","resident","reserved","quality_pending"))):
        raise RuntimeError(f"incomplete trial: {stats}, {starts}, {rollback}")
    if mixed:
        suite, = scheduled
    record = dict(stage_ms=cold,suite_ms=suite,starts=starts,fault_ms=fault,rollback=rollback,
                  clients=results,stats=stats,audit=d.audit())
    save(out/"traffic.json",record)
    print("rollback",rollback,"suite started",suite,"fault",fault,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--spacing",type=int,choices=(0,2),required=True)
    parser.add_argument("--mixed",action="store_true")
    args = parser.parse_args()
    run(args.out,experiment=sustained,interval=INTERVAL,spacing=args.spacing,timeout_ms=TIMEOUT_MS,
        mixed_ms=MIXED_MS if args.mixed else None)
