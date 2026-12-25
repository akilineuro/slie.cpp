"""Plan one matched-budget fit using only the original model and rehearsal training rows."""

import json
import subprocess
from pathlib import Path

import bake_heads_train as bridge
import numpy as np
from bake_heads_train import layer, load, mx, norm
from slie_cpp import Engine
from slie_cpp.evaluation.engine import sha
from slie_cpp.matrix_selection import alignment, choose

from scripts.check_backend import QWEN

ROOT = Path("runs/phase-c-select")
BASE = Path("models/qwen.gguf")
SOURCE = Path("runs/head-bake-01")
TOOL = Path("build-context/slie-attention-weights")
STAGES = ("rehearsal", "protect", "repair")
BUDGET = 6881280


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)


def batches(rows):
    # Historic rehearsal marks the base successes and unrelated responses .8 and .35.
    rng = np.random.default_rng(612)
    seen = set()
    teach, guard = [], []
    for i in rng.permutation(len(rows)).tolist():
        r = rows[i]
        key = tuple(r["x"])
        if key in seen:
            continue
        seen.add(key)
        (guard if r["w"] in (0.8, 0.35) else teach).append(i)
    if len(teach) < 64 or len(guard) < 32:
        raise ValueError("insufficient disjoint probes")
    return [teach[:32], teach[32:64], guard[:32]]


def run():
    if sha(BASE) != QWEN:
        raise ValueError("original checkpoint required")
    bridge.packed = True
    with Engine(BASE, slots=256) as engine:
        layout = engine.model_layout()
        graph = layout.computation_graph()
    if layout.architecture != "qwen2":
        raise ValueError("requires Qwen R2 training bridge")
    keys = graph.candidates
    costs = {key: int(np.prod(layout.tensors[key].shape)) for key in keys}
    files = {}
    for stage in STAGES:
        folder = ROOT / stage
        folder.mkdir()
        path = SOURCE / stage / "data.json"
        files[stage] = sha(path)
        (folder / "data.json").symlink_to(path.resolve())
        for name in ("weights", "shapes"):
            (folder / name).symlink_to("../" + name)
    data = json.loads((ROOT / "rehearsal/data.json").read_text())
    rows = data["rows"]
    groups = batches(rows)
    spec = {
        "parent": QWEN,
        "stage_hashes": files,
        "budget": BUDGET,
        "costs": costs,
        "groups": groups,
        "depth": layout.layers,
        "rule": "For each matrix take the worst sign-step predicted held-split loss reduction minus absolute guard movement, swapping the two teaching groups under both plain and catalog. Maximize summed positive utility under budget. One selection and one fit.",
    }
    write(ROOT / "protocol.json", spec)
    with (ROOT / "shapes").open("x") as f:
        subprocess.run([TOOL, BASE, ROOT / "weights"], stdout=f, check=True)
    w = load(ROOT)
    if any(w[k].size != v for k, v in costs.items()):
        raise ValueError("shape mismatch")
    rng = np.random.default_rng(152)
    vocab = np.unique(
        [v for r in rows for v in r["x"] + r["y"]]
        + list(range(1000))
        + list(rng.integers(1000, layout.vocab, 3000))
    )
    head = w["output.weight"][mx.array(vocab)]
    past = []
    x = w["token_embd.weight"][mx.array([data["prefix"]])]
    for i in range(layout.layers):
        x = layer(w, {}, i, x, store=past)
        mx.eval(x, past[-1])

    def gradients(indices, ctx):
        sample = [rows[j] for j in indices]
        length = max(len(r["x"] + r["y"]) for r in sample)
        inputs = mx.array([(r["x"] + r["y"] + [0] * length)[:length] for r in sample])
        batch, pos, targets, scale = zip(
            *[
                (
                    i,
                    len(r["x"]) - 1 + j,
                    int(np.searchsorted(vocab, t)),
                    r["w"] * (1.5 if j == 0 or 15 <= t <= 24 else 1.0),
                )
                for i, r in enumerate(sample)
                for j, t in enumerate(r["y"])
            ],
            strict=True,
        )

        def loss(params):
            weights = {**w, **params}
            h = w["token_embd.weight"][inputs]
            for i in range(layout.layers):
                h = layer(weights, {}, i, h, ctx[i])
            z = h[mx.array(batch), mx.array(pos)]
            logits = (norm(z, w["output_norm.weight"]) @ head.T).astype(mx.float32)
            ce = (
                mx.logsumexp(logits, axis=-1)
                - logits[mx.arange(len(targets)), mx.array(targets)]
            )
            return (ce * mx.array(scale)).sum() / sum(scale)

        loss_value, g = mx.value_and_grad(loss)({k: w[k] for k in keys})
        mx.eval(loss_value, g)
        print("probe", loss_value.item(), flush=True)
        return g

    evidence = {k: [] for k in keys}
    for ctx in ([None] * layout.layers, past):
        a, b, c = [gradients(group, ctx) for group in groups]
        for key in keys:
            arrays = [np.asarray(g[key].astype(mx.float32)) for g in (a, b, c)]
            evidence[key].extend(
                [alignment(*arrays), alignment(arrays[1], arrays[0], arrays[2])]
            )
        del a, b, c
    plan = choose(costs, evidence, BUDGET)
    if sha(BASE) != QWEN:
        raise ValueError("checkpoint changed")
    write(
        ROOT / "selection.json",
        dict(**plan, evidence=evidence, protocol=sha(ROOT / "protocol.json")),
    )
    print(plan["keys"], plan["parameters"], flush=True)


if __name__ == "__main__":
    run()
