"""Repeat the code cases with 32 generated tokens and verify the original prefixes."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import constant_returns as r
from constant_returns import check, t, c, BUILD, MODEL, PAIRS, ARMS


def plan(prior, short):
    check(json.loads((short/"plan.json").read_text()) == json.loads(json.dumps(r.plan(prior))),
          "short plan mismatch")
    return dict(driver=t.digest(__file__), length=32, inputs=r.plan(prior),
                traces=[t.digest(short/f"{i}.json") for i in range(len(PAIRS))])


def collect(engine, slot, prompts):
    pending = {engine._submit(slot, q, 32): i for i,q in enumerate(prompts)}
    pieces = [[] for _ in prompts]
    for _ in range(256):
        if not pending:
            break
        for event in engine.tick():
            pieces[pending[event.id]].append(event.piece.hex())
            if event.finish:
                del pending[event.id]
    check(not pending and not any(engine.stats()[k] for k in ("queued","active","reserved","resident")),
          "did not drain")
    return pieces


def run(prior, short, out):
    spec = plan(prior, short)
    out.mkdir(mode=0o700, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with TemporaryDirectory() as tmp, c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "wrong library")
        path, parent = None, c.BASE
        slots = [0]
        for i, examples in enumerate(t.lessons()):
            path, report = c.fit(BUILD, MODEL, Path(tmp), i, None, path, parent, examples=examples)
            check(report["adapter_id"] == spec["inputs"]["adapters"][i], "changed fit")
            slots.append(engine._stage(path, report["adapter_id"], parent))
            parent = report["adapter_id"]
        for i,pair in enumerate(PAIRS):
            prompts = [text for _,j,text in r.cases(pair) if j>=2]
            results = {arm:collect(engine, slot, prompts) for arm,slot in zip(ARMS,slots,strict=True)}
            (out/f"{i}.json").write_text(json.dumps(results))
            print(i, flush=True)
        for slot in slots[:0:-1]:
            check(engine._retire(slot), "retire failed")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
