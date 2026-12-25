"""Sensitivity validation on held-out prefixes. All probes are temporary MLX arrays."""

import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
from slie_cpp.internal_debug import digest, load_decoder
from slie_cpp.profile import SensitivityProfile

from experiments.profile_trial import BUILD, MODEL, splits


def rank_corr(a, b):
    def ranks(v):
        _, idx, counts = np.unique(v, return_inverse=True, return_counts=True)
        return (np.cumsum(counts) - (counts + 1) / 2)[idx]

    x, y = [ranks(v) for v in (a, b)]
    return float(np.corrcoef(x, y)[0, 1])


def indices(profile, key, mode, n, rng):
    r, c = profile.factors(key)
    if mode == "random":
        return rng.choice(len(r) * len(c), n, replace=False)
    order = 1 if mode == "low" else -1
    i = np.argsort(order * r)[:n]
    j = np.argsort(order * c)[:n]
    s = profile.importance(key, i[:, None], j[None, :])
    a, b = np.unravel_index(np.argsort(order * s.ravel())[:n], s.shape)
    return i[a] * len(c) + j[b]


def perturb(net, profile, mode, seed):
    result = {}
    for i, (key, w) in enumerate(net.candidates.items()):
        selected = indices(profile, key, mode, 64, np.random.default_rng([i, seed, 1]))
        d = 0.002 * np.random.default_rng([i, seed, 2]).choice([-1.0, 1.0], 64)
        result[key] = (
            w.flatten()
            .at[mx.array(selected.astype("i"))]
            .add(mx.array(d.astype("f")))
            .reshape(w.shape)
        )
    mx.eval(result)
    return result


def run(root, shift=False):
    sha = digest(MODEL)
    net, _cfg = load_decoder(MODEL, root, BUILD)
    shapes = {k: v.shape for k, v in net.candidates.items()}

    def read(name):
        return SensitivityProfile.load(root / (name + ".npz"), sha, shapes)

    a, b, h = map(read, ["a32", "b32", "holdout32"])
    summary = {}
    for name, x, y in [
        ("repeat_splits", a, b),
        ("test_split", a, h),
        ("small_sample", read("a1"), h),
    ]:
        detail = {
            key: [
                rank_corr(*args)
                for args in zip(x.factors(key), y.factors(key), strict=True)
            ]
            for key in shapes
        }
        summary[name] = {
            "median_row_col": np.median(list(detail.values()), axis=0).tolist(),
            "matrix_rank": rank_corr(
                *[[p.factors(k)[0].sum() for k in shapes] for p in (x, y)]
            ),
        }
    print(summary, flush=True)
    prompts = splits()[2]
    if shift:
        import subprocess

        # Use the host tokenizer environment without adding server dependencies to MLX.
        new = json.loads(
            subprocess.check_output(
                [
                    ".venv/bin/python",
                    "-c",
                    """import json
from experiments.joint_panel import panel
from experiments.behavior_trial import tokens
rows=panel()
print(json.dumps([x for special in (False,True) for x in tokens([r["prompt"] for r in rows if r["special"]==special],special)]))""",
                ]
            )
        )
        known = {tuple(x) for group in splits() for x in group}
        if len(set(map(tuple, new)) - known) != 48:
            raise ValueError("confirmation overlap")
        prompts = new

    def predict(changes):
        return np.stack(
            [np.asarray(net.logits(changes, x), dtype=np.float64) for x in prompts]
        )

    def logsoftmax(z):
        z = z - z.max(axis=1, keepdims=True)
        return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

    ref = logsoftmax(predict({}))
    for mode in ("high", "random", "low"):
        scores = []
        for seed in (31, 47, 53):
            edited = logsoftmax(predict(perturb(net, a, mode, seed)))
            kl = np.sum(np.exp(ref) * (ref - edited), axis=1)
            scores.append(
                {
                    "seed": seed,
                    "mean_kl": float(np.mean(kl)),
                    "kl": kl.tolist(),
                    "flips": int((ref.argmax(axis=1) != edited.argmax(axis=1)).sum()),
                }
            )
        summary[mode] = scores
        print(mode, [s["mean_kl"] for s in scores], flush=True)
    assert digest(MODEL) == sha
    (root / ("shift.json" if shift else "check.json")).write_text(
        json.dumps({"model": sha, "summary": summary}, indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), "--shift" in sys.argv)
