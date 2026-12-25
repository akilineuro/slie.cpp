"""Two native workers advance in parallel, with a common admission barrier."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
import time
from experiments.run_alignment import save


def reference(traces,bank,name,version):
    trace = [list(x) for x in traces[bank]["scoped" if version else "base"]["traces"][name]]
    if trace[-1][-1] or b"\n" not in bytes.fromhex(trace[-1][1]):
        raise ValueError("expected a newline-terminated answer")
    trace[-1][-1] = "length"
    return trace


def sweep(d,c,e,groups,traces,orders,width,out,budgets):
    """One real promotion. Change the native budget only on drained engines."""
    try:
        for i,budget in enumerate(budgets):
            folder = out/f"run-{i}"
            folder.mkdir()
            for worker in d.workers:
                worker.engine.set_decode_prefill_budget(budget)
            serve(d,c,e,groups,traces,orders,width,folder,budget=budget,repeat=i>0)
    finally:
        d.select_base()


def serve(d,c,e,groups,traces,orders,width,out,*,budget=None,repeat=False):
    workers = d.workers
    tasks = {t.name:t for group in groups.values() for t in group}
    pending = [{},{}]
    clients,rounds = [],[]
    indices = [0,0]
    samples = [[],[]]
    def observe(worker):
        native = worker.engine.tick
        def tick():
            # Capture private work at dispatch, after submissions but before
            # the first output can remove a probe from the prefill count.
            with d._lock:
                suites = [s for (_,j),s in d._checks.items() if j==worker.index]
                running = {k:q for s in suites for k,q in s.running.items()}
                samples[worker.index].append(dict(
                    waiting=sum(t is not None for _,t in worker.requests.values()),
                    probes=[[k,q.index,q.remaining is None] for k,q in running.items()]))
            return native()
        return tick
    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        def advance():
            futures = [pool.submit(w.tick) for w in workers]
            return [f.result() for f in futures]

        if repeat:
            # Start a genuine fresh suite between measurements. Follow the
            # completion trigger path without synthesizing public requests.
            before = d.stats()
            if before["version"]!=c.digest or before["quality_pending"]:
                raise RuntimeError("release not ready for revalidation")
            with d._lock:
                d._start_checks(d._active[0],periodic=True)
                d._live_completed = 0
        else:
            d.stage(c,e)
        for _ in range(256):
            if not d.stats()["quality_pending"]:
                break
            if any(advance()):
                raise ValueError("private event leaked")
        if repeat:
            if d.stats()["quality_passed"]!=before["quality_passed"]+len(workers):
                raise RuntimeError("revalidation failed")
        else:
            if not d.stats()["canary"] or d.stats()["quality_passed"]!=2:
                raise RuntimeError("preflight failed")
            task = groups["fit"][0]
            keys = [w.submit(task.prompt,1) for w in workers]
            received = [[],[]]
            for _ in range(32):
                for j,events in enumerate(advance()):
                    received[j].extend(events)
                if all(received):
                    break
            token,piece,_ = traces["fit"]["scoped"]["traces"][task.name][0]
            for key,events in zip(keys,received,strict=True):
                event, = events
                if (event.id,event.token,event.piece.hex(),event.finish)!=(key,token,piece,"length"):
                    raise ValueError("canary mismatch")
        if d.stats()["version"]!=c.digest:
            raise RuntimeError("promotion failed")
        if d._quality_prefill_limit is not None or d._quality_decode_interval:
            for worker in workers:
                stack.enter_context(patch.object(worker.engine,"tick",observe(worker)))
        baseline = d.stats()
        if baseline["quality_pending"] or baseline["quality_budget_used"]:
            raise RuntimeError("verification window did not renew")
        start = time.monotonic_ns()
        def now():
            return (time.monotonic_ns()-start)/1e6
        for step in range(1024):
            for j in (step%2,1-step%2):
                w = workers[j]
                while len(pending[j])<width and indices[j]<len(orders[j]):
                    i = indices[j]
                    bank,name = orders[j][i]
                    # Same generation budget in both arms, independent of routing.
                    count = len(traces[bank]["base"]["traces"][name])
                    if count!=len(traces[bank]["scoped"]["traces"][name]):
                        raise ValueError("unmatched generation lengths")
                    began = now()
                    key = w.submit(tasks[name].prompt,count)
                    version = bool(w.requests[key][0])
                    if version and bank.endswith("_controls"):
                        raise ValueError("scope violation")
                    row = dict(worker=j,i=i,bank=bank,name=name,version=version,step=step,
                               began=began,times=[],trace=[])
                    clients.append(row)
                    pending[j][key] = row
                    indices[j] += 1
            batch = advance()
            stamp = now()
            s = d.stats()
            if s["version"]!=c.digest or s["quality_failed"] or s["rollbacks"]:
                save(out/"failure.json",dict(step=step,ms=stamp,stats=s,audit=d.audit(),
                                            admitted=len(clients),rounds=rounds,samples=samples))
                raise RuntimeError(f"unexpected rollback at step {step}: {d.audit()[-1][3]}")
            for j,events in enumerate(batch):
                for ev in events:
                    row = pending[j][ev.id]
                    row["times"].append(stamp)
                    row["trace"].append([ev.token,ev.piece.hex(),ev.finish])
                    if ev.finish:
                        if row["trace"]!=reference(traces,row["bank"],row["name"],row["version"]):
                            raise ValueError("live answer changed")
                        del pending[j][ev.id]
            rounds.append(dict(ms=stamp,passes=s["quality_passed"],used=s["quality_budget_used"],
                               diverted=s["quality_diverted"],pending=s["quality_pending"]))
            if budget is not None:
                rounds[-1]["processed"] = [w["processed"] for w in s["workers"]]
            if not any(pending) and indices==list(map(len,orders)) and not s["quality_pending"]:
                break
        if (any(pending) or indices!=list(map(len,orders)) or s["quality_pending"] or
                any(w[k] for w in s["workers"] for k in ("active","queued","reserved","resident"))):
            raise RuntimeError("failed to drain")
        data = dict(clients=clients,rounds=rounds,stats=s,audit=d.audit(),samples=samples)
        if budget is not None:
            data.update(baseline=baseline,budget=budget)
        save(out/"traffic.json",data)
        print(out,len(clients),"replies",s["quality_diverted"]-baseline["quality_diverted"],"diverted",
              s["quality_passed"]-baseline["quality_passed"],"replica passes",rounds[-1]["ms"],"ms",flush=True)
        if budget is None:
            d.select_base()
