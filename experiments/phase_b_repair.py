"""Bounded automatic R2 rollback. Use native feedback before freezing any candidate."""

import json
import subprocess
import tempfile
from pathlib import Path

import bake_heads_train as debugger
from bake_heads_train import layer, load, mx, norm, np
from slie_cpp.regression_repair import attribution, repair_step

from experiments.phase_b_probe import (
    BASE,
    HEADERS,
    OUT,
    R2,
    SRC,
    TOOL,
    block,
    discover,
    export,
    save,
    sha,
    test,
)


def tokens(text):
    if not text:
        return []
    data = subprocess.check_output(
        [TOOL.parent / "slie", "tokenize-batch", BASE],
        text=True,
        input=text.encode().hex() + "\n",
    )
    return list(map(int, data.split()))


def prepare(rows, deltas=SRC / R2, weights=Path("runs/head-bake-01")):
    debugger.packed = True
    # Original Qwen debugger architecture and precision from the R2 training bridge.
    w = load(weights)
    original = {
        f.stem: np.fromfile(f, "<f4").reshape(w[f.stem].shape)
        for f in sorted(deltas.glob("*.bin"))
    }
    first = min(map(block, original))
    depth = sum(k.endswith(".attn_norm.weight") for k in w)
    edits = {k: mx.array(v) for k, v in original.items()}
    caches = {}
    probes = []
    for r in rows:
        tag = r["tag"]
        if tag not in caches:
            past = []
            if HEADERS[tag]:
                h = w["token_embd.weight"][mx.array([tokens(HEADERS[tag])])]
                for i in range(depth):
                    h = layer(w, edits, i, h, store=past)
                    mx.eval(h, past[-1])
            caches[tag] = past or [None] * depth
        past = caches[tag]
        h = w["token_embd.weight"][mx.array([tokens(r["task"][-1]) + r["prefix"]])]
        for i in range(first):
            h = layer(w, {}, i, h, past[i])
        mx.eval(h)
        probes.append((h, past, r["target"]))

    def margin(d, h, past, target):
        for i in range(first, depth):
            h = layer(w, d, i, h, past[i])
        logits = (
            norm(h[0, -1], w["output_norm.weight"]) @ w["output.weight"].T
        ).astype(mx.float32)
        others = mx.where(mx.arange(logits.size) == target, -mx.inf, logits)
        return logits[target] - mx.logsumexp(others)

    derivative = mx.grad(margin)

    def evaluate(values):
        d = {k: mx.array(v) for k, v in values.items()}
        scores = [float(margin(d, *p).item()) for p in probes]

        def gradient(i):
            g = derivative(d, *probes[i])
            mx.eval(g)
            return {k: np.asarray(v) for k, v in g.items()}

        return scores, gradient

    return original, evaluate


def run():
    read = lambda p: json.loads((OUT / p).read_text())
    rows = discover()
    if rows != read("losses.json"):
        raise ValueError("discovery mismatch")
    repair(OUT, rows, SRC / R2, Path("runs/head-bake-01"), SRC / (R2 + ".gguf"), export)


def repair(out, rows, deltas, weights, source, export_model, *, protection=None):
    def read(p):
        return json.loads((out / p).read_text())

    original, evaluate = prepare(rows, deltas, weights)
    groups = {k: block(k) for k in original}
    evidence = {n: read(f"omit-{n}.json") for n in sorted(set(groups.values()))}
    chosen = attribution(read("before.json"), evidence)
    budget = sum(x.size for x in original.values()) // 100
    save(
        out / "plan.json",
        {
            "groups": groups,
            "attribution": chosen,
            "max_rollbacks": budget,
            "initial_goal": 2.5,
            "max_steps": 12,
            "native_feedback_interval": 2,
            "refine_floor": 9,
        },
    )
    risks = protection.prepare(original, evaluate) if protection else None
    current = original
    goals = [2.5] * len(rows)
    restrict = [None] * len(rows)
    best = None
    for step in range(1, 13):
        scores, gradient = evaluate(current)
        current = repair_step(
            current, scores, goals, gradient, groups, restrict, risks=risks
        )
        count = sum(int(np.count_nonzero(v != original[k])) for k, v in current.items())
        if count > budget:
            break
        scores, _ = evaluate(current)
        record = {
            "step": step,
            "count": count,
            "scores": scores,
            "goals": list(goals),
            "groups": list(restrict),
        }
        print(step, count, flush=True)
        if (step < 5 and any(s < t for s, t in zip(scores, goals))) or (
            step > 5 and step % 2 == 0 and step != 12
        ):
            save(out / f"step-{step}.json", record)
            continue
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            folder = Path(tmp)
            for k, v in current.items():
                v.tofile(folder / (k + ".bin"))
            model = folder / "candidate.gguf"
            digest = export_model(folder, model)
            results = test(model, rows)
            passed = sum(r["pass"] for r in results)
            broken = protection.check(model) if protection else []
            if protection:
                record["lost_guards"] = broken
                print("guard losses", len(broken), flush=True)
            record.update(native=results, sha256=digest)
            save(out / f"step-{step}.json", record)
            print("native", passed, len(rows), flush=True)
            if broken:
                # Never advance a checkpoint that failed the fixed native guard set.
                break
            if best is None or (passed, -count) > best[0]:
                best = ((passed, -count), step, current, digest)
            if passed == len(rows):
                break
            for i, r in enumerate(results):
                if not r["pass"] or (r["margin"] is not None and r["margin"] < 1):
                    goals[i] = max(9.0, scores[i] + 3.0)
                    restrict[i] = chosen[i]
                elif restrict[i] is not None:
                    goals[i] = min(scores[i], goals[i])
    if best is None and protection:
        return protection.keep_source(source, deltas, export_model)
    if best is None:
        raise ValueError("no candidate within budget")
    (passed, negative), step, values, digest = best
    folder = out / "auto"
    folder.mkdir()
    indices = {}
    for k, v in values.items():
        changed = np.flatnonzero(v != original[k])
        if np.any(v.ravel()[changed] != 0):
            raise ValueError("not a pure rollback")
        indices[k] = changed.tolist()
        v.tofile(folder / (k + ".bin"))
    model = out / "auto.gguf"
    if export_model(folder, model) != digest or sha(model) != digest:
        raise ValueError("export drift")
    save(out / "derived.json", indices)
    save(
        out / "frozen.json",
        {
            "step": step,
            "repaired": passed,
            "total": len(rows),
            "reverted": -negative,
            "sha256": digest,
            "source": sha(source),
            "derived": sha(out / "derived.json"),
        },
    )
    print("frozen", step, passed, -negative, flush=True)


if __name__ == "__main__":
    run()
