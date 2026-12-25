"""Estimate coordinate dependencies from the successful earlier C answers only."""

import json
import subprocess
from pathlib import Path

import bake_heads_train as bridge
from bake_heads_train import layer, load, mx, norm, np

from experiments.phase_b_probe import (
    BANKS,
    BASE,
    HEADERS,
    SRC,
    TOOL,
    discover,
    grade,
    save,
    sha,
)
from experiments.phase_b_repair import tokens
from experiments.phase_c_fit import ROOT, validated

OUT = Path("runs/phase-e-dependencies")
DELTAS = ROOT / "repair/e2"


def read(path):
    return json.loads(path.read_text())


def successes():
    for bank in BANKS:
        for path in sorted((SRC / bank).glob("*.base.json")):
            tag = path.name.split(".")[0]
            answers = read(ROOT / "evaluation" / bank / (tag + ".json"))
            for j, (a, b) in enumerate(zip(read(path), answers, strict=True)):
                if grade(bank, dict(task=a["task"], **b)):
                    yield {
                        "bank": bank,
                        "tag": tag,
                        "index": j,
                        "old": bool(grade(bank, a)),
                        "mode": a["task"][0],
                        "prompt": a["task"][-1],
                        "ids": b["ids"],
                    }


def run():
    bridge.packed = True
    keys = list(validated())
    candidate = read(ROOT / "candidate.json")
    if candidate != {
        "keys": keys,
        "model": sha(ROOT / "selected.gguf"),
        "selection": sha(ROOT / "selection.json"),
    }:
        raise ValueError("source drift")
    guards = list(successes())
    losses = discover(ROOT / "evaluation")
    print("guards", len(guards), "targets", len(losses), flush=True)
    inputs = subprocess.check_output(
        [TOOL.parent / "slie", "tokenize-batch", BASE],
        text=True,
        input="".join(r["prompt"].encode().hex() + "\n" for r in guards),
    )
    w = load(ROOT)
    d = {
        k: mx.array(np.fromfile(DELTAS / (k + ".bin"), "<f4").reshape(w[k].shape))
        for k in keys
    }
    depth = sum(k.endswith(".attn_norm.weight") for k in w)
    pasts = {}
    risk = mx.zeros((sum(v.size for v in d.values()),))
    owner = mx.full(risk.shape, -1, dtype=mx.int32)

    def weakest(params, x, ctx, ids):
        h = w["token_embd.weight"][x]
        for i in range(depth):
            h = layer(w, params, i, h, ctx[i])
        logits = (
            norm(h[0, -ids.size :], w["output_norm.weight"]) @ w["output.weight"].T
        ).astype(mx.float32)
        correct = logits[mx.arange(ids.size), ids]
        rival = mx.max(
            mx.where(
                mx.arange(logits.shape[1])[None, :] == ids[:, None], -mx.inf, logits
            ),
            axis=1,
        )
        gaps = correct - rival
        pos = mx.stop_gradient(mx.argmin(gaps))
        return gaps[pos], pos

    derive = mx.value_and_grad(weakest)
    for j, (r, line) in enumerate(zip(guards, inputs.splitlines(), strict=True)):
        tag = r["tag"]
        if tag not in pasts:
            ctx = []
            if HEADERS[tag]:
                h = w["token_embd.weight"][mx.array([tokens(HEADERS[tag])])]
                for i in range(depth):
                    h = layer(w, d, i, h, store=ctx)
                    mx.eval(h, ctx[-1])
            pasts[tag] = ctx or [None] * depth
        x = mx.array([list(map(int, line.split())) + r["ids"][:-1]])
        (gap, pos), g = derive(d, x, pasts[tag], mx.array(r["ids"]))
        # Reverting delta moves the guarded margin by -delta * gradient.
        harm = mx.concatenate([(d[k] * g[k]).reshape(-1) for k in keys]) / (
            1 + mx.maximum(gap, 0)
        )
        owner = mx.where(harm > risk, j, owner)
        risk = mx.maximum(risk, harm)
        mx.eval(risk, owner, gap, pos)
        r.update(position=pos.item(), gap=gap.item())
        if j % 100 == 0:
            print("mapped", j, flush=True)
    if not mx.all(mx.isfinite(risk)).item():
        raise ValueError("invalid map")
    save(OUT / "source.json", candidate)
    save(OUT / "losses.json", losses)
    save(OUT / "guards.json", guards)
    np.savez(OUT / "map.npz", risk=np.array(risk), owner=np.array(owner))
    save(
        OUT / "map.json",
        {
            p: sha(OUT / p)
            for p in ("source.json", "guards.json", "losses.json", "map.npz")
        },
    )
    print("mapped", len(guards), flush=True)


if __name__ == "__main__":
    run()
