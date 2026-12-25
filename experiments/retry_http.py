"""Compare one delayed HTTP retry with no retries under mixed generation lengths."""
import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch

import admission_http as trial
from admission_http import chat, p, check, LENGTH

CAP = 16
RATE = 14
TOTAL = 280
LONG = 24
ORDER = (False, True, True, False)


def quota(i):
    # Move the long request through the four offsets in successive groups.
    return LONG if i % 4 == (i // 4) % 4 else 6


def delay_ns(i):
    return (90 + (i * 37) % 61) * 1_000_000


def usable(base, adapted):
    check(len(base) == len(adapted) == chat.N, "missing reference")
    ids = [i for i, (x, y) in enumerate(zip(base, adapted))
           if len(x) == len(y) == LONG and x[0] != y[0]]
    check(len(ids) >= p.WIDTH, "insufficient long prompts")
    return ids


def retry_client(factory, attempts):
    def create(limit, records):
        @asynccontextmanager
        async def open_session(**kwargs):
            async with factory(limit, records)(**kwargs) as session:
                @asynccontextmanager
                async def post(url, *, json):
                    key = str(json["seed"] - 1)
                    began = perf_counter_ns()
                    async with session.post(url, json=json) as response:
                        if response.status != 429:
                            yield response
                            return
                        error = await response.json()
                        elapsed = perf_counter_ns() - began
                        upload = records.pop(key)
                    await asyncio.sleep(delay_ns(int(key))/1e9)
                    attempts[key] = dict(error=error, status=429, upload=upload,
                                         elapsed=elapsed, retry=perf_counter_ns()-began)
                    async with session.post(url, json=json) as response:
                        yield response

                class Session:
                    get = staticmethod(session.get)
                wrapped = Session()
                wrapped.post = post
                yield wrapped
        return open_session
    return create


async def run(out, lib):
    public, tasks = chat.prompts(LENGTH)
    slots = LENGTH + chat.N * 64
    with p.Engine(p.MODEL, backend="metal", public_prefix=public, public_prefix_special=True,
                  slots=slots, kv_bytes=slots*p.FORMATS["fp32"], kv_format="fp32",
                  concurrency=chat.N) as engine:
        check(Path(engine._lib._name).samefile(lib), "wrong engine")
        ref = trial.reference(engine, tasks, LENGTH)
        (out/"reference.json").write_text(json.dumps(ref))
        usable(ref["base"], ref["adapted"])
        for i, retry in enumerate(ORDER):
            attempts = {}
            factory = retry_client(trial.client, attempts) if retry else trial.client
            with TemporaryDirectory() as tmp, patch.object(trial, "client", factory):
                data = await trial.measure(engine, ref, public, tasks, CAP, Path(tmp))
            data.update(retry=retry, attempts=attempts)
            (out/f"{i}.json").write_text(json.dumps(data, allow_nan=False))
            print(i, retry, len(data["requests"]), len(attempts), data["metrics"]["rejected"], flush=True)


def main(mode, out):
    lib = Path("build/libslie_engine.dylib")
    inputs = [p.MODEL, lib, "build/slie", "build/slie-fit", __file__, trial.__file__, p.__file__, chat.__file__]
    inputs.extend(Path(__file__).with_name(name+".py") for name in
                  ("rollout_http", "rollout_connections", "rollout_paced", "audit_rollout_http", "audit_admission_http"))
    inputs.extend(Path("python/slie_cpp")/name for name in ("server.py","deployment.py","__init__.py"))
    plan = dict(order=list(ORDER), rate=RATE, total=TOTAL, cap=CAP, connections=trial.CONNECTIONS,
                first_ms=500, completion_ms=2000, long_ms=5000, hashes={str(v):p.digest(v) for v in inputs})
    with (patch.object(chat, "COUNT", LONG), patch.object(trial, "quota", quota),
          patch.object(p, "usable", usable), patch.object(trial, "RATE", RATE),
          patch.object(trial, "TOTAL", TOTAL)):
        if mode == "run":
            out.mkdir(mode=0o700, exist_ok=False)
            (out/"plan.json").write_text(json.dumps(plan))
            asyncio.run(run(out, lib))
        elif mode == "audit":
            from audit_retry_http import audit
            check(json.loads((out/"plan.json").read_text()) == plan, "inputs changed")
            ref = json.loads((out/"reference.json").read_text())
            for i, retry in enumerate(ORDER):
                data = json.loads((out/f"{i}.json").read_text())
                check(data["retry"] is retry and data["cap"] == CAP and data["arm"] == "update", "arm")
                print(i, retry, audit(ref, data, plan), flush=True)
        else:
            raise ValueError("mode")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
