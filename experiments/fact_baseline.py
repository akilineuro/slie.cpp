"""One local automatic fit. Separate frozen worker and long-answer diagnostic panels."""

import asyncio
import json
import sys
from pathlib import Path

from aiohttp.test_utils import TestClient, TestServer
from slie_cpp import Engine
from slie_cpp.calibration import Calibration
from slie_cpp.evaluation.checkpoint import Assessment, Completion, canonical
from slie_cpp.evaluation.engine import sha
from slie_cpp.fact_learning import withdraw
from slie_cpp.releases import open_release
from slie_cpp.sequence_targets import pieces
from slie_cpp.server import create_app

from experiments.ancestor_trial import HEADER, tokenize
from experiments.domain_trial import ORIGINAL, written
from experiments.fact_authority_trial import MARKS, PREFIX, REGISTRY, prepare_bank
from experiments.profile_trial import BANK, BUILD, MODEL
from experiments.routing_compare import BUDGET, OfflineWorker, deny

PROFILE = Path("runs/input-binding-05/a32.npz")


def cases():
    training = [
        (
            (PREFIX if n != "ZERO_CODE" else "# Fixed numeric code, one digit\n")
            + n
            + " = ",
            str(v),
        )
        for n, v in REGISTRY.items()
    ]
    a, b = (len(MARKS[n + "_CODE"]) for n in ("LUVEN", "EMRIN"))
    assert [a, b] == [REGISTRY["LUVEN_CODE"], REGISTRY["EMRIN_CODE"]]
    forms = (
        "# Numeric lookup\n{}_CODE = ",
        "What is the fixed code for {}?\nAnswer: ",
        "# One digit per identifier\nID_{} = ",
    )
    unseen = [
        (form.format(n), str(v))
        for form in forms
        for n, v in (("LUVEN", a), ("EMRIN", b))
    ]
    combined = [
        ("LUVEN_CODE - EMRIN_CODE = ", str(a - b)),
        ("max(EMRIN_CODE, LUVEN_CODE) = ", str(max(a, b))),
        ("min(LUVEN_CODE, EMRIN_CODE) = ", str(min(a, b))),
        ("Absolute difference between EMRIN_CODE and LUVEN_CODE: ", str(abs(b - a))),
    ]
    controls = [("ZERO = ", "0"), ("# integers\nONE = ", "1")]
    for x, y in ((2, 3), (4, 2), (5, 1), (3, 4)):
        controls.extend(
            [
                (f"1 + 2 = 3\n{x} + {y} = ", str(x + y)),
                (f">>> len('{'z' * x}')\n", str(x)),
                (f"Binary AND of {x} and {y}: ", str(x & y)),
            ]
        )
    return training, controls, unseen, combined


def encode(rows):
    seq = tokenize([s for p, k in rows for s in (p, p + k)])
    ids = []
    for x, y in zip(seq[::2], seq[1::2], strict=True):
        if y[: len(x)] != x or len(y) <= len(x):
            raise ValueError("unstable answer boundary")
        ids.append(y[len(x)])
    table = pieces(MODEL, BUILD, set(ids))
    return [
        (p, t, table[t][1], k.encode()) for (p, k), t in zip(rows, ids, strict=True)
    ]


def freeze_panel(train, retain, transfer, budget, domains=None):
    groups = {}
    answers = []
    for label, rows in (
        ("repair", train),
        ("retention", retain),
        ("held_out", transfer),
    ):
        groups[label] = [(p, t, b) for p, t, b, _ in rows]
        answers.extend(k for *_, k in rows)
    return Assessment.freeze(
        MODEL,
        BUILD,
        HEADER,
        groups,
        completion=Completion(tuple(answers), budget, "line"),
        retention_domains=domains,
    )


def design():
    if sha(MODEL) != ORIGINAL:
        raise ValueError("unexpected parent")
    train, controls, unseen, combined = cases()
    broad = written()
    rows = train + controls + unseen + combined + [(p, k) for _, p, k in broad]
    cal = Calibration(
        MODEL,
        tuple(
            pattern.format(word=w)
            for _, pattern, words in BANK
            for w in words.split()[1::3]
        ),
        HEADER,
    )
    encoded = cal.encode(MODEL, BUILD)
    if len({p for p, k in rows}) != len(rows) or set(cal.prompts).intersection(
        p for p, k in rows
    ):
        raise ValueError("overlap")
    t, r, h = map(encode, (train, controls, unseen + combined))
    panel = freeze_panel(t, r, h, 2)
    extra = freeze_panel(
        t, encode([(p, k) for _, p, k in broad]), h, 8, tuple(d for d, _, _ in broad)
    )
    frozen = {
        "model": ORIGINAL,
        "training": train,
        "retention": controls,
        "wording": unseen,
        "combinations": combined,
        "broad": broad,
        "profile": sha(PROFILE),
        "budget": BUDGET,
        "calibration": cal.input_id(encoded),
        "worker": panel.manifest.hex(),
        "diagnostic": extra.manifest.hex(),
        "rule": "One unmodified worker fit. Deny promotion. Require all native gates, both facts on every wording and all combinations in both contexts, no lost answers on either panel. Report baseline denominators and every regression. Previous development wordings excluded.",
    }
    return frozen, panel, extra, cal, r, h


class Trial(OfflineWorker):
    attempts = 0
    outcome = "not_started"

    def _train(self, root, rows):
        self.attempts += 1
        if self.attempts != 1:
            raise RuntimeError("repeat fit denied")
        print("trainer entered", len(rows), flush=True)
        return super()._train(root, rows)

    def poll(self):
        try:
            return super().poll()
        except Exception as exc:
            self.outcome = type(exc).__name__
            print("worker", self.outcome, str(exc), flush=True)
            raise


async def run(root, python):
    root.mkdir()
    spec, panel, _, cal, retention, held = design()
    path = root / "design.json"
    path.write_bytes(canonical(spec))
    print("frozen", sha(path), flush=True)
    with (
        open_release(
            root / "journal",
            scope="synthetic",
            initial=ORIGINAL,
            artifacts={ORIGINAL: MODEL},
            q8=True,
            slots=4096,
            concurrency=1,
        ) as pair,
        Engine(MODEL, q8=True) as engine,
    ):
        d, grants, calls, batch, verify = prepare_bank(pair, engine)
        actual = batch.freeze(MODEL, BUILD, HEADER, retention=retention, held_out=held)
        assert actual.manifest == panel.manifest and path.read_bytes() == canonical(
            spec
        )
        worker = Trial(
            d,
            MODEL,
            root,
            python=python,
            build=BUILD,
            profile=PROFILE,
            budget=BUDGET,
            batch_size=batch.batch_size,
            evaluate=deny,
            assessment=actual,
            calibration=cal,
        )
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
                async with asyncio.timeout(800):
                    while runtime._busy or not runtime.queue.empty():
                        await asyncio.sleep(0.05)
            assert calls[:3] == calls[3:] and len(calls) == 6 and not runtime._retry
            assert (
                pair.active_digest == sha(MODEL) == ORIGINAL
                and pair.release_generation == 1
            )
            result = {
                "protocol": sha(path),
                "status": runtime.snapshot(),
                "attempts": worker.attempts,
                "outcome": worker.outcome,
                "readiness": worker.last_readiness,
                "calibration": worker.last_calibration,
                "assessment": worker.last_assessment,
            }
            (root / "worker.json").write_text(json.dumps(result, indent=2))
            for g in grants:
                withdraw(d, g)
            assert not d._records and not d._pending
            print(result["status"], flush=True)


if __name__ == "__main__":
    asyncio.run(run(Path(sys.argv[1]), sys.argv[2]))
