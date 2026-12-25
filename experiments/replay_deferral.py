"""Paired CPU replay during a high-to-low Metal serving load transition."""
import asyncio
from contextlib import contextmanager
from pathlib import Path
import sys
from time import perf_counter_ns, sleep
from unittest.mock import patch

import replay_contention as trial
from replay_contention import SECOND, check
from slie_cpp import pressure

ORDER = ["parallel", "deferred", "deferred", "parallel"]
SETTINGS = dict(max_pending=2, max_gap_ms=60, quiet_ms=1000)
original_spec, original_measure, train = trial.spec, trial.measure, trial.train


def due(i, rate):
    check(rate == 16, "unexpected rate")
    offset = max(0, i-3)
    return min(offset, 128)*SECOND//rate + max(0, offset-128)*SECOND//5


def spec():
    plan = original_spec()
    plan.update(pressure=SETTINGS, tail_rate=5, transition=8*SECOND, window=[SECOND, 8*SECOND])
    for path in (__file__, pressure.__file__):
        plan["hashes"][str(path)] = trial.t.digest(path)
    return plan


async def measure(engine, public, tasks, ids, mode, payload):
    tick = engine.tick
    previous = {}
    samples = []
    polls = []

    def clock():
        return perf_counter_ns()

    gate = pressure.FitPressure(**SETTINGS, clock=clock)

    def observed():
        batch = tick()
        at = clock()
        gap = 0
        for e in batch:
            if e.id in previous:
                gap = max(gap, at - previous[e.id])
            if e.finish:
                previous.pop(e.id, None)
            else:
                previous[e.id] = at
        state = engine.stats()
        pending = state["active"] + state["queued"]
        gate.observe(pending, gap)
        samples.append([at, pending, gap])
        return batch

    def fit(_, payload, now):
        start = now()
        origin = clock() - now()
        while True:
            at = clock()
            ready = gate.ready()
            polls.append([at, ready])
            if mode == "parallel" or ready:
                break
            check(now() - start < 30*SECOND, "deferred beyond experiment")
            sleep(.025)
        return dict(train("parallel", payload, now), requested=start, origin=origin)

    with patch.object(engine, "tick", observed), patch.object(trial, "train", fit):
        data = await original_measure(engine, public, tasks, ids, mode, payload)
    check(not previous, "stream leak")
    return dict(data, samples=samples, polls=polls)


@contextmanager
def settings():
    with patch.object(trial, "spec", spec), patch.multiple(
            trial, ORDER=ORDER, measure=measure, due=due, RATE=16, TOTAL=211):
        yield


if __name__ == "__main__":
    with settings():
        asyncio.run(trial.run(Path(sys.argv[1])))
