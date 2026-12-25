"""One offline derivative probe on fresh synthetic contrasts. No fitting or deployment."""

import json
import resource
import subprocess
import sys
import tempfile
from pathlib import Path

from slie_cpp import Engine
from slie_cpp.sparse_checkpoint import save_factors

from experiments.decision_path_inputs import BUILD, HEADER, MODEL, QWEN, sha, tokenize

BUDGET = 131072
RESERVE = 4096
SCALE = 0.001


def cases():
    for role, pairs in (
        (
            "direct",
            [
                ("Archive route for Vemiri:", " north", " south"),
                ("Archive route for Tolanu:", " south", " north"),
            ],
        ),
        (
            "guards",
            [
                ("The capital of France is", " Paris", " Madrid"),
                ("Python: bool(1) == True returns", " True", " False"),
            ],
        ),
        (
            "transfer",
            [
                ("Which way does Vemiri go?\nArchive direction:", " north", " south"),
                ("Which way does Tolanu go?\nArchive direction:", " south", " north"),
            ],
        ),
    ):
        for prefix in ("", HEADER):
            for prompt, good, bad in pairs:
                yield role, prefix, prompt, good, bad


def record(path, digest):
    if sha(path) != digest:
        raise ValueError("wrong native checkpoint")
    rows = []
    for cached in (False, True):
        with Engine(
            path,
            q8=True,
            slots=1024,
            concurrency=1,
            public_prefix=HEADER if cached else "",
        ) as engine:
            for role, prefix, prompt, good, bad in cases():
                if cached and not prefix:
                    continue
                (a,), (b,) = tokenize([good, bad])
                key = engine.submit(prefix + prompt, 1)
                for _ in range(10):
                    events = engine.tick(watch=(a, b))
                    if events:
                        break
                (event,) = events
                if (
                    event.id != key
                    or not event.finish
                    or event.cached_tokens != (64 if cached else 0)
                ):
                    raise AssertionError("unexpected cache or finish")
                rows.append(
                    {
                        "role": role,
                        "prefix": bool(prefix),
                        "cached": cached,
                        "token": event.token,
                        "margin": event.logits[0] - event.logits[1],
                        "correct": event.token == a,
                    }
                )
    return rows


def run(root):
    import mlx.core as mx
    from slie_cpp.factor_plan import plan
    from slie_cpp.internal_debug import load_decoder

    if sha(MODEL) != QWEN:
        raise ValueError("wrong original model")
    root.mkdir()
    mx.set_default_device(mx.cpu)
    groups = {"direct": [], "guards": [], "transfer": []}
    for role, prefix, prompt, good, bad in cases():
        x, (a,), (b,) = tokenize([prefix + prompt, good, bad])
        groups[role].append((x, a, b))
    (root / "protocol.json").write_text(
        json.dumps(
            {
                "parent": QWEN,
                "budget": BUDGET,
                "reserve": RESERVE,
                "scale": SCALE,
                "groups": groups,
            }
        )
    )
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        net, _ = load_decoder(MODEL, Path(tmp), BUILD, analysis=True)
        edits, pred = plan(net, **groups, budget=BUDGET - RESERVE, scale=SCALE)
        pred.update(
            selected=list(edits),
            projections=len(net.graph.candidates),
            equivalent_dense=sum(net.candidates[k].size for k in edits),
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        (root / "prediction.json").write_text(
            json.dumps(pred, allow_nan=False, indent=2)
        )
        del net
        pack = Path(tmp) / "probe.sliepack"
        digest = save_factors(MODEL, QWEN, edits, pack, budget=BUDGET - RESERVE)
        extra = pack.stat().st_size - MODEL.stat().st_size
        if extra > 4 * BUDGET:
            raise AssertionError("pack overhead exceeds allocation")

        def replay(path, identity):
            return json.loads(
                subprocess.check_output(
                    [
                        sys.executable,
                        "-m",
                        "experiments.factor_plan",
                        "--record",
                        path,
                        identity,
                    ],
                    text=True,
                    timeout=240,
                )
            )

        original = replay(MODEL, QWEN)
        changed = replay(pack, digest)
        if changed != replay(pack, digest) or sha(MODEL) != QWEN:
            raise AssertionError("restart drift")
        for rows in (original, changed):
            if [
                dict(r, cached=True) for r in rows if r["prefix"] and not r["cached"]
            ] != [r for r in rows if r["cached"]]:
                raise AssertionError("cache drift")
        report = {
            "extra_bytes": extra,
            "pack": digest,
            "original": original,
            "changed": changed,
        }
        (root / "report.json").write_text(json.dumps(report, allow_nan=False, indent=2))
        print(len(edits), pred["factor_elements"], extra, "restart and prefix matched")


if __name__ == "__main__":
    if sys.argv[1] == "--record":
        print(json.dumps(record(Path(sys.argv[2]), sys.argv[3]), allow_nan=False))
    else:
        run(Path(sys.argv[1]))
