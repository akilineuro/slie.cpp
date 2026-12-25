"""Read-only Qwen coordinate selection under unrelated planning load."""
import json
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

from experiments.ancestor_trial import BUILD, MODEL, scores, tokenize
from scripts.check_backend import QWEN
from slie_cpp.evaluation.engine import sha
from slie_cpp.internal_debug import load_decoder, validate
from slie_cpp.gradient_geometry import gather, margin_factors


def decisions():
    prompts = [">>> 'P'." + op + "()\n'" for op in ("lower", "upper")]
    extras = ["def rotate_left(items):\n    return", "The capital of Denmark is",
              "Translate mountain into Italian:", "A triangle has"]
    x, y, a, b, *prefixes = tokenize([prompts[0], prompts[1],
                                     prompts[0]+"p", prompts[1]+"P", *extras])
    if x != a[:-1] or y != b[:-1]:
        raise ValueError("unstable target boundary")
    probes = [(x, a[-1:]), (y, b[-1:])] + [(p, [0]) for p in prefixes]
    traces = scores(MODEL, probes, BUILD)
    if traces[0][0][1] == a[-1] or traces[1][0][1] != b[-1]:
        raise ValueError("expected one missed and one retained decision")
    rows = [dict(x=x, target=a[-1], repair=True),
            dict(x=y, target=b[-1], repair=False, guard="confidence")]
    for p, trace in zip(prefixes, traces[2:], strict=True):
        rows.append(dict(x=p, target=trace[0][1], repair=False, guard="profile"))
    return rows


def select(parts, families, budget):
    """One repair. Compare mean sensitivity to the strongest individual guard."""
    best = {k: {} for k in ("control_only", "mean", "peak")}
    for key, family in families.items():
        def gradient(part):
            x, dy = part[key]
            return dy.T @ x

        a = gradient(parts[0]) ** 2
        control = gradient(parts[1]) ** 2
        mean = control / (len(parts)-1)
        peak = control
        mx.eval(a, mean, peak)
        for part in parts[2:]:
            v = gradient(part) ** 2
            mean = mean + v / (len(parts)-1)
            peak = mx.maximum(peak, v)
            mx.eval(mean, peak)
        for label, risk in (("control_only", control), ("mean", mean), ("peak", peak)):
            score = (a * mx.sqrt(a / (a + risk + 1e-30))).flatten()
            ids = mx.argpartition(-score, budget)[:budget]
            strength = float(mx.sum(score[ids]).item())
            if not np.isfinite(strength):
                raise ArithmeticError("nonfinite selection")
            if family not in best[label] or strength > best[label][family][0]:
                best[label][family] = (strength, key, np.sort(np.asarray(ids)))
    if any(s <= 0 for groups in best.values() for s, _, _ in groups.values()):
        raise ArithmeticError("no signal")
    return {k: {name: ids for _, name, ids in groups.values()} for k, groups in best.items()}


def main(root):
    mx.set_default_device(mx.cpu)
    if sha(MODEL) != QWEN:
        raise ValueError("expected original checkpoint")
    rows = decisions()
    net, cfg = load_decoder(MODEL, root, BUILD, analysis=True)
    validate(rows, net.w["token_embd.weight"].shape[0], int(cfg["context_length"]))
    for r in rows:
        win = int(mx.argmax(net.logits({}, r["x"])).item())
        if (win != r["target"]) != r["repair"]:
            raise ValueError("native and debugger roles differ")
    parts = [margin_factors(net, row) for row in rows]
    masks = select(parts, net.families, 1024)
    report = {label: {"matrices": list(mask)} for label, mask in masks.items()}
    for label, mask in masks.items():
        repair, control = [gather(p, mask) for p in parts[:2]]
        report[label].update(repair=float(np.linalg.norm(repair)),
                             control=float(np.linalg.norm(control)),
                             control_slope=float(control @ repair / (repair @ repair)))
    for v in report.values():
        v["ratio"] = v["control"] / v["repair"]
    if sha(MODEL) != QWEN:
        raise ValueError("checkpoint changed")
    (root / "pressure.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
