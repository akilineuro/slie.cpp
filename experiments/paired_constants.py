"""Synthetic stale-adapter comparison on pairs of scoped facts. No promotions."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import constant_trial as c
from slie_cpp import deployment, knowledge, bit_witness

BUILD = Path("build")
MODEL = Path("models/qwen.gguf")
NAMES = ("BATCH_LIMIT", "PAGE_SIZE")
PAIRS = ((137, 284), (659, 472), (284, 137), (137, 284))
OTHER = (("WINDOW_SIZE", 315), ("MAX_ROWS", 728), ("ITEM_COUNT", 608), ("CHUNK_CAP", 956))
ARMS = ("base", "initial", "reader")
SCOPE = "simulation"
CODE = [(op, name, a, b) for op, name in (("&", "bitwise_and"), ("|", "bitwise_or"),
        ("^", "bitwise_xor")) for a, b in (("a","b"), ("left","right"), ("x","y"))]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def lessons():
    initial = [(q.replace(c.NAME, name), n) for name, n in zip(NAMES, PAIRS[0]) for q in c.TRAIN]
    reader = []
    for i, (key, n) in enumerate(OTHER):
        other, m = OTHER[i ^ 1]
        lines = [f"{key} = {n}", f"{other} = {m}"]
        for j, q in enumerate(c.TRAIN):
            reader.append(("\n".join(lines[::1 if j == 0 else -1]+[q.replace(c.NAME, key)]), n))
    return initial, reader


def prompts():
    for order in (NAMES, NAMES[::-1]):
        for name in NAMES:
            for q in c.HELD:
                yield order, name, q.replace(c.NAME, name)


def controls():
    return [f"def {fn}({a}, {b}):\n    return" for _, fn, a, b in CODE] + list(c.CONTROLS)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def plan():
    inputs = [MODEL, BUILD/"slie", BUILD/"slie-fit", BUILD/"libslie_engine.dylib", __file__,
              c.__file__, deployment.__file__, knowledge.__file__, bit_witness.__file__, "python/slie_cpp/__init__.py"]
    return dict(hashes={str(path): digest(path) for path in inputs}, pairs=PAIRS,
                lessons=lessons(), prompts=list(prompts()), controls=controls(), arms=ARMS)


def base_context(controller, pinned):
    waiting = {}
    for i, (order, name, prompt) in enumerate(prompts()):
        key, revisions = controller.submit_with_constants(order, prompt, 8, scope=SCOPE, base_only=True)
        check(revisions == tuple(pinned[n] for n in order), "mixed revision")
        waiting[key] = i
    answers = [b""] * len(waiting)
    for _ in range(128):
        if not waiting:
            break
        for event in controller.tick():
            answers[waiting[event.id]] += event.piece
            if event.finish:
                waiting.pop(event.id)
    check(not waiting, "incomplete controller drain")
    return [a.decode(errors="replace") for a in answers]


def run(out):
    out.mkdir(mode=0o700, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(plan()))
    with TemporaryDirectory() as tmp, c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "wrong native build")
        controller = c.Deployment(engine, SCOPE, mode="manual", constant_schema=dict.fromkeys(NAMES, c.SOURCES))
        slots = {"base": 0}
        fits = []
        path, parent = None, c.BASE
        for i, (arm, examples) in enumerate(zip(ARMS[1:], lessons(), strict=True)):
            path, report = c.fit(BUILD, MODEL, Path(tmp), i, None, path, parent, examples=examples)
            slots[arm] = engine._stage(path, report["adapter_id"], parent)
            parent = report["adapter_id"]
            fits.append(report)
            print(arm, report["initial_nll"], report["training_nll"], flush=True)
        (out/"fits.json").write_text(json.dumps(fits, allow_nan=False))
        bare = [q for _, _, q in prompts()][:12]
        for i, pair in enumerate(PAIRS):
            now = time.time()
            changes = tuple((name, i, tuple(c.Observation(s, value, now, now+600) for s in c.SOURCES))
                            for name, value in zip(NAMES, pair))
            revisions = controller.update_constants(changes, scope=SCOPE, approved=True)
            facts = {r.name: r for r in revisions}
            context = ["".join(f"{name} = {facts[name].value}\n" for name in order)+q
                       for order, _, q in prompts()]
            route = base_context(controller, facts)
            results = {}
            for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
                slot = slots[arm]
                results[arm] = dict(context=c.measure(engine, slot, context),
                                    bare=c.measure(engine, slot, bare),
                                    controls=c.measure(engine, slot, controls()))
            check(route == results["base"]["context"], "frozen route drift")
            stats = engine.stats()
            check(not controller._records and not controller._pending, "unintended collection")
            record = dict(facts=[[r.name, r.number, r.value] for r in revisions], route=route,
                          results=results, active=controller.stats()["version"],
                          drain={k: stats[k] for k in ("active", "queued", "reserved", "resident")})
            (out/f"{i}.json").write_text(json.dumps(record, allow_nan=False))
            print(i, pair, record["drain"], flush=True)
        for slot in reversed(list(slots.values())[1:]):
            check(engine._retire(slot), "version not released")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
