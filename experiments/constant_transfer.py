"""Train once on unrelated constants, then test copying with no per-revision fitting."""
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.constant_trial import (BASE, CONTROLS, Engine, HELD, NAME, TRAIN, VALUES,
                                        evaluate, fit, measure)

LESSONS = (("CACHE_WIDTH", 315), ("PAGE_COUNT", 472), ("SHARD_SIZE", 608), ("ROW_LIMIT", 956))
CONFIRM = (("ITEM_CAP", 318), ("ITEM_CAP", 527), ("ITEM_CAP", 846))


def examples():
    return [(f"{key} = {value}\n" + prompt.replace(NAME, key), value)
            for key, value in LESSONS for prompt in TRAIN]


def run(build, model):
    with tempfile.TemporaryDirectory() as tmp, Engine(model, slots=1024, q8=False, concurrency=12) as engine:
        path, report = fit(build, model, Path(tmp), 0, None, None, BASE, examples=examples())
        version = engine._stage(path, report["adapter_id"], BASE)
        print(json.dumps(dict(fit=report)), flush=True)
        for bank, cases in (("development", tuple((NAME, v) for v in VALUES)), ("confirmation", CONFIRM)):
            previous = []
            for key, value in cases:
                context = tuple(f"{key} = {value}\n" + p.replace(NAME, key)
                                for p in TRAIN + HELD) + CONTROLS
                for condition, slot in (("retrieval", 0), ("transfer", version)):
                    answers = measure(engine, slot, context)
                    print(json.dumps(dict(bank=bank, condition=condition, name=key, value=value,
                                          answers=answers, **evaluate(answers, value, previous))), flush=True)
                previous.append(value)
        if not engine._retire(version):
            raise RuntimeError("could not retire transfer adapter")


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
