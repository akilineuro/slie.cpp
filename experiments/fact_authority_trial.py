"""Fresh synthetic integer facts. Verify withdrawal and a matched no-fit control."""

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.calibration import Calibration
from slie_cpp.checkpoint_worker import CheckpointWorker
from slie_cpp.deployment import Deployment, EvidenceRejected
from slie_cpp.evaluation.engine import sha
from slie_cpp.fact_learning import approve, prepare_facts, withdraw
from slie_cpp.knowledge import Observation
from slie_cpp.releases import open_release
from slie_cpp.server import create_app

from experiments.ancestor_trial import HEADER, tokenize
from experiments.domain_trial import ORIGINAL
from experiments.profile_trial import BUILD, MODEL

REGISTRY = {"LUVEN_CODE": 7, "EMRIN_CODE": 4, "ZERO_CODE": 0}
MARKS = {"LUVEN_CODE": "|||||||", "EMRIN_CODE": "||||", "ZERO_CODE": ""}
PREFIX = "# Fixed numeric codes, one digit each\nALPHA_CODE = 0\nBETA_CODE = 1\n"


def independent(prompt, key):
    (token,) = tokenize([str(key)])
    (first,) = token
    return prompt, first, str(key).encode(), str(key).encode()


def prepare_bank(pair, engine):
    d = Deployment(
        pair,
        "synthetic",
        mode="auto",
        constant_schema={n: ("registry", "tally") for n in REGISTRY},
    )
    grants = []
    for name, value in REGISTRY.items():
        now = time.time()
        revision = d.update_constant(
            name,
            0,
            (
                Observation("registry", value, now - 1, now + 900),
                Observation("tally", len(MARKS[name]), now - 1, now + 900),
            ),
            scope="synthetic",
            approved=True,
        )
        prefix = PREFIX if name != "ZERO_CODE" else "# Fixed numeric code, one digit\n"
        grants.append(
            approve(
                d,
                MODEL,
                BUILD,
                revision,
                prefix + name + " = ",
                scope="synthetic",
                parent=ORIGINAL,
                max_tokens=2,
                public=True,
                redacted=True,
                immutable=True,
                weight_consent=True,
            )
        )
    calls = []

    def reproduce(prompt, budget, parent):
        assert parent == ORIGINAL
        engine.submit(prompt, budget)
        chunks = []
        for _ in range(128):
            events = engine.tick()
            chunks.extend(e.piece for e in events)
            if events and events[-1].finish:
                calls.append(b"".join(chunks))
                return calls[-1]
        raise RuntimeError("incomplete generation")

    batch, verify = prepare_facts(
        d, MODEL, BUILD, tuple(grants), parent=ORIGINAL, reproduce=reproduce
    )
    print("roles", batch.outcomes, flush=True)
    assert batch.outcomes == ("repair", "repair", "replay")
    return d, grants, calls, batch, verify


async def run(root, engine, revoke):
    assert sha(MODEL) == ORIGINAL
    with open_release(
        root / "journal",
        scope="synthetic",
        initial=ORIGINAL,
        artifacts={ORIGINAL: MODEL},
        q8=True,
        slots=4096,
        concurrency=1,
    ) as pair:
        d, grants, calls, batch, verify = prepare_bank(pair, engine)
        panel = batch.freeze(
            MODEL,
            BUILD,
            HEADER,
            retention=[independent("ZERO = ", 0), independent("# integers\nONE = ", 1)],
            held_out=[
                independent(
                    f"# Public identifier for {name}\n{name}_CODE = ",
                    REGISTRY[name + "_CODE"],
                )
                for name in ("LUVEN", "EMRIN")
            ],
        )

        def deny(*_):
            raise AssertionError("no deployment")

        worker = CheckpointWorker(
            d,
            MODEL,
            root,
            python="unused",
            build=BUILD,
            profile="runs/input-binding-05/a32.npz",
            budget=1,
            batch_size=batch.batch_size,
            evaluate=deny,
            assessment=panel,
            calibration=Calibration(MODEL, ("Public calibration only.",), HEADER),
        )
        worker.poll = Mock(wraps=worker.poll)
        worker._train = Mock(side_effect=EvidenceRejected("test stop before fit"))
        runtime = batch.runtime(worker, verify)
        async with TestClient(TestServer(create_app(pair, learning=runtime))) as client:
            for i, g in enumerate(grants):
                async with client.post(
                    "/v1/completions",
                    json={"model": "qwen", "prompt": g.task.prompt, "max_tokens": 2},
                ) as response:
                    assert response.status == 200
                    assert (await response.json())["choices"][0][
                        "text"
                    ].encode() == calls[i]
                async with asyncio.timeout(150):
                    while runtime._busy or not runtime.queue.empty():
                        await asyncio.sleep(0.01)
                if revoke and i == 0:
                    assert len(d._pending) == len(d._records) == 1
                    assert withdraw(d, g) and not d._records and not d._pending
                    assert d._constants.live[g.revision.name] is g.revision
            status = runtime.snapshot()
            print(status, worker.last_readiness, flush=True)
            assert calls[:3] == calls[3:] and len(calls) == 6 and not runtime._retry
            assert worker.poll.call_count == int(not revoke)
            if revoke:
                assert worker.last_readiness is None and not worker._train.called
                assert all(r.fact_grant is not grants[0] for r in d._records.values())
            else:
                assert worker.last_readiness["passed"] is True
                assert worker._train.call_count == int(worker.last_readiness["passed"])
            assert (
                status["counts"].get("collected") == 2
                and status["counts"].get("protected") == 1
            )
            for grant in grants:
                withdraw(d, grant)
            assert (
                not d._records
                and not d._pending
                and pair.active_digest == sha(MODEL) == ORIGINAL
                and pair.release_generation == 1
            )
            return {
                "roles": batch.outcomes,
                "status": status,
                "readiness": worker.last_readiness,
                "polls": worker.poll.call_count,
                "trainer_stub": worker._train.call_count,
                "fits": 0,
                "fresh_generations": 3,
            }


async def main():
    results = {}
    with Engine(MODEL, q8=True) as engine:
        for revoke in (True, False):
            with tempfile.TemporaryDirectory() as tmp:
                results["withdrawn" if revoke else "control"] = await run(
                    Path(tmp), engine, revoke
                )
    return results


if __name__ == "__main__":
    results = asyncio.run(main())
    with Path(sys.argv[1]).open("x") as out:
        json.dump(results, out, indent=2)
