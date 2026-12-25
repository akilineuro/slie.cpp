"""Collect shared-cache wave intervals in the POSIX clock used by --phase-times."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from experiments.live_down import CLIENTS, PREFIX, q, wave
from paired_start import ROOT, PARENT, build, validate, r, fit, check

TOOL = Path("build-phase/slie-fit-down")
DEST = Path("runs/phase-01")


def now():
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


def run(body, threads):
    with tempfile.TemporaryDirectory() as tmp, q.Engine(
            r.MODEL, backend="metal", kv_format="int4", slots=64*(1+CLIENTS),
            concurrency=CLIENTS, public_prefix=PREFIX) as engine:
        check(Path(engine._lib._name).samefile(os.environ["SLIE_LIBRARY"]), "engine")
        service = q.Deployment(engine, q.SCOPE)
        reference,_ = wave(service)
        waves = []

        def measured(start=None):
            begin = now()
            data,timing = wave(service, start)
            end = now()
            waves.append(dict(begin=begin,end=end,**timing))
            check(data == reference and service.stats()["hits"] == (len(waves)+1)*CLIENTS*64,
                  "response or hit")

        for _ in range(16):
            measured()
        output = Path(tmp) / "repeat.slie"
        command = [TOOL, r.MODEL, output, "--phase-times", "--seed", "101", *fit.FLAGS, "--parent", PARENT]
        child = start = None
        with tempfile.TemporaryFile() as source, tempfile.TemporaryFile() as log:
            source.write(body)
            source.seek(0)
            def launch():
                nonlocal child,start
                start = now()
                child = subprocess.Popen(command, stdin=source, stdout=log,
                                         env=dict(os.environ, SLIE_THREADS=str(threads)))
            try:
                measured(launch)
                while child.poll() is None:
                    measured()
                    check(now()-start < 600_000_000_000, "trainer exceeded time limit")
                stop = now()
                check(child.returncode == 0, "trainer failed")
            finally:
                if child is not None and child.poll() is None:
                    child.kill()
                    child.wait()
            log.seek(0)
            info = dict(row.split("\t") for row in log.read().decode().splitlines())
        for _ in range(8):
            measured()
        stats = service.stats()
        return dict(waves=waves, threads=threads, start=start, stop=stop, info=info,
                    identical=output.read_bytes() == (ROOT / "2.slie").read_bytes(),
                    peak=stats["peak_active"], hits=stats["hits"], remaining=stats["resident"],
                    version=stats["version"])


def inputs():
    return {str(p):r.t.digest(p) for p in (__file__,TOOL,ROOT/"plan.json", ROOT/"2.slie", ROOT/"2.json",
                                           os.environ["SLIE_LIBRARY"],"experiments/live_down.py")}


if __name__ == "__main__":
    check(len(sys.argv)>1 and all(x in ("1","4") for x in sys.argv[1:]), "thread budgets")
    plan,bodies = build()
    check(plan == r.read(ROOT / "plan.json"), "source")
    validate(plan,2)
    manifest = inputs()
    for x in sys.argv[1:]:
        path = DEST / f"traffic-{x}.json"
        check(not path.exists(), "exists")
        data = run(bodies[2],int(x))
        with path.open("x") as f:
            json.dump(dict(inputs=manifest,data=data), f, allow_nan=False)
        print(x,len(data["waves"]),data["identical"],data["info"],flush=True)
        check(data["identical"], "nonidentical fit")
