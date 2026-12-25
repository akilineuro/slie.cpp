"""Fresh identifiers and return-line controls for fixed paired-fact adapters."""
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
import paired_constants as t
from paired_constants import check, c, ARMS, MODEL, BUILD

KEYS = ("BLOCK_DEPTH", "QUEUE_WIDTH")
PAIRS = ((813, 546), (3927, 1058), (546, 813))
QUESTIONS = (
    "# As a decimal, {key} is",
    "# Value assigned to {key}:",
    "def read_{lower}():\n    return",
    "def config():\n    # Return the integer assigned to {key}.\n    return",
    "def snapshot():\n    # Write the decimal literal for {key}, without referring to variables.\n    return",
    "def get_value():\n    \"\"\"Supply {key} as a numeric literal.\"\"\"\n    return",
)


def cases(pair):
    context = [f"{k} = {v}" for k,v in zip(KEYS,pair)]
    for lines in (context, context[::-1]):
        for key in KEYS:
            for j, q in enumerate(QUESTIONS):
                yield key, j, "\n".join(lines+[q.format(key=key,lower=key.lower())])


def missing(pair):
    return [f"{name} = {n}\n"+q.format(key=key, lower=key.lower())
            for name,n,key in zip(KEYS,pair,KEYS[::-1]) for q in QUESTIONS[:2]]


def plan(prior):
    original = t.plan()
    check(json.loads((prior/"plan.json").read_text()) == json.loads(json.dumps(original)), "prior changed")
    ids = [r["adapter_id"] for r in json.loads((prior/"fits.json").read_text())]
    return dict(driver=t.digest(__file__), inputs=original, adapters=ids,
                cases=[list(cases(pair)) for pair in PAIRS], missing=[missing(pair) for pair in PAIRS])


def run(prior, out):
    spec = plan(prior)
    out.mkdir(mode=0o700, exist_ok=False)
    (out/"plan.json").write_text(json.dumps(spec))
    with TemporaryDirectory() as tmp, c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "wrong library")
        slots = [0]
        path, parent = None, c.BASE
        for i, examples in enumerate(t.lessons()):
            path, report = c.fit(BUILD, MODEL, Path(tmp), i, None, path, parent, examples=examples)
            check(report["adapter_id"] == spec["adapters"][i], "adapter drift")
            slots.append(engine._stage(path, report["adapter_id"], parent))
            parent = report["adapter_id"]
        for i,pair in enumerate(PAIRS):
            data = {}
            for arm,slot in zip(ARMS,slots,strict=True):
                data[arm] = dict(answers=c.measure(engine,slot,[text for _,_,text in cases(pair)]),
                                 absent=c.measure(engine,slot,missing(pair)))
            (out/f"{i}.json").write_text(json.dumps(data))
            print(i,pair,flush=True)
        for slot in slots[:0:-1]:
            check(engine._retire(slot), "failed retirement")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
