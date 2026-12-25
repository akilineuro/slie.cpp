"""Compare two first-order interventions without assigning any learned weights."""

import json
import math
import time

import mlx.core as mx
import numpy as np
from slie_cpp.causal_state import initialize, plan, scan
from slie_cpp.internal_debug import load_decoder

from experiments.state_transfer import (
    ARMS,
    BUILD,
    GUARDS,
    MODEL,
    NORM,
    OUT,
    QWEN,
    SCOPE,
    SKILLS,
    protocol,
    save,
    sha,
)

FROZEN = "5e404d26cf85a7b1f5ee1cfcb3aa17949eb295686c3395c5d537a708044a59c8"


def margin(z, target):
    if z.ndim != 1 or not np.isfinite(z).all() or not 0 <= target < len(z):
        raise ValueError("invalid prediction")
    rival = int(np.where(np.arange(len(z)) == target, -np.inf, z).argmax())
    return {
        "winner": int(z.argmax()),
        "rival": rival,
        "margin": float(z[target] - z[rival]),
    }


def forecast(net, site, params, ids, reset):
    captured = {}

    def observe(node, value):
        if node.name == site.source:
            captured["x"] = value[0]

    original = net.logits({}, ids, observe)

    def forward(output):
        offset, _ = scan(
            site, {**params, "output": output}, captured["x"], reset_each=reset
        )
        return net.logits(
            {}, ids, _projection_offsets={site.projection: offset[None, :, :]}
        )

    return original, forward


def direction(net, site, params, panel, reset):
    total = mx.zeros_like(params["output"])
    for i, ids in enumerate(panel["prompts"][:4]):
        _, forward = forecast(net, site, params, ids, reset)
        target = panel["answers"][i % 2]

        def objective(w, forward=forward, target=target):
            scores = forward(w)
            return scores[target] - mx.logsumexp(scores)

        total = total + mx.grad(objective)(params["output"])
        mx.eval(total)
    length = mx.linalg.norm(total).item()
    if not 0 < length < math.inf:
        raise ValueError("invalid acquisition gradient")
    delta = total * (NORM / length)
    if not math.isclose(mx.linalg.norm(delta).item(), NORM, rel_tol=1e-5):
        raise ValueError("unmatched norm")
    return delta


def measure(net, site, params, delta, reset, ids, target):
    original, forward = forecast(net, site, params, ids, reset)
    (z,), (slope,) = mx.jvp(forward, [params["output"]], [delta])
    mx.eval(original, z, slope)
    np.testing.assert_array_equal(np.array(original), np.array(z))
    parent = np.asarray(z).astype(float)
    if target is None:
        target = int(parent.argmax())
    before = margin(parent, target)
    after = margin(parent + np.asarray(slope), target)
    return {
        "before": before,
        "after": after,
        "target": target,
        "delta": after["margin"] - before["margin"],
        "changed": before["winner"] != after["winner"],
    }


def cases(spec, index):
    panel = spec["panels"][index]
    for i, ids in enumerate(panel["prompts"][4:]):
        yield "transfer", i // 2, ids, panel["answers"][i % 2]
    for i, ids in enumerate(spec["guard_ids"]):
        yield "guard", i // len(GUARDS), ids, None
    if index:
        for i, ids in enumerate(spec["panels"][0]["prompts"]):
            yield "prior", i // 2 % 2, ids, None


def decide(rows):
    cells = []
    for i, skill in enumerate(SKILLS):
        for mode in (0, 1):
            stats = {}
            for arm in ARMS:
                group = [
                    r
                    for r in rows
                    if (r["skill"], r["mode"], r["arm"]) == (skill, mode, arm)
                ]
                for kind, count in (
                    ("transfer", 2),
                    ("guard", len(GUARDS)),
                    ("prior", 4 * i),
                ):
                    sub = [r for r in group if r["kind"] == kind]
                    if len(sub) != count or len({r["case"] for r in sub}) != count:
                        raise ValueError("missing or duplicate evidence")
                transfer = [r["delta"] for r in group if r["kind"] == "transfer"]
                if not all(map(math.isfinite, transfer)):
                    raise ValueError("invalid delta")
                stats[arm] = {
                    "worst": min(transfer),
                    "positive": sum(v > 0 for v in transfer),
                    "flips": sum(
                        r["changed"] for r in group if r["kind"] != "transfer"
                    ),
                }
            ok = (
                stats["carry"]["worst"] > max(0, stats["reset"]["worst"])
                and not stats["carry"]["flips"]
            )
            cells.append({"skill": skill, "mode": mode, **stats, "passed": ok})
    return {"cells": cells, "passed": all(c["passed"] for c in cells)}


def run():
    bank, spec = protocol()
    path = OUT / "protocol.json"
    if sha(path) != FROZEN or json.loads(path.read_text()) != json.loads(
        json.dumps(spec)
    ):
        raise ValueError("changed protocol")
    net, _ = load_decoder(MODEL, OUT, BUILD, analysis=True)
    site = plan(net.graph, spec["width"], spec["budget"])
    params = initialize(site, spec["seed"])
    rows = []
    with (OUT / "forecast.jsonl").open("x") as f:
        for index, skill in enumerate(SKILLS):
            for arm in ARMS:
                bank.authorize(SCOPE, QWEN, 1)
                reset = arm == "reset"
                delta = direction(net, site, params, spec["panels"][index], reset)
                print(skill, arm, "direction ready", time.time(), flush=True)
                for j, (kind, mode, ids, target) in enumerate(cases(spec, index)):
                    bank.authorize(SCOPE, QWEN, 1)
                    result = measure(net, site, params, delta, reset, ids, target)
                    row = {
                        "skill": skill,
                        "arm": arm,
                        "kind": kind,
                        "mode": mode,
                        "case": j,
                        **result,
                    }
                    rows.append(row)
                    print(json.dumps(row, allow_nan=False), file=f, flush=True)
    if sha(MODEL) != QWEN or sha(path) != FROZEN:
        raise ValueError("changed input")
    bank.authorize(SCOPE, QWEN, 1)
    report = {
        "protocol": FROZEN,
        "forecast": sha(OUT / "forecast.jsonl"),
        **decide(rows),
    }
    save("decision.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with mx.stream(mx.cpu):
        run()
