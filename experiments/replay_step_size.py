"""Select the first smaller step meeting repair and replay checks without evaluation data."""
import json
import math
from pathlib import Path
import subprocess
import sys

from audit_replay_swaps import read, evaluate
from replay_swaps import SEEDS, MODEL, BUILD, SOURCE, OLD, b, t, c, trial, check, plan
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tests"))
from scale_step import verify

ROOT = Path("runs/replay-swaps-01")
SCALE = Path("build-replay/slie-scale-step")
AMOUNTS = (125, 250, 375, 500, 625, 750, 1000)


def settings(seed):
    spec = plan(seed)
    check(read(ROOT/"plans.json")[str(seed)] == json.loads(json.dumps(spec)), "prior plan drift")
    one = ROOT/str(seed)/"original-1"
    paths = [__file__, SCALE, one/"child.slie", one/"result.json", ROOT/str(seed)/"before.json",
             "src/scale_step.cpp", "tests/scale_step.py"]
    return dict(inputs={str(p): t.digest(p) for p in paths}, seed=seed, amounts=AMOUNTS, prior=spec)


def score(raw, rows, n, ids):
    check(0 < n < len(rows) and len(set(ids)) == len(ids) == len(AMOUNTS)+1, "bad split or adapters")
    it = iter(raw.splitlines())
    check(next(it).split() == "row position adapter target predicted nll piece_hex".split(), "header")
    correct = [0]*len(ids)
    losses = [0.]*len(ids)
    drift = [0]*len(ids)
    for i, (start, *tokens) in enumerate(rows):
        for pos in range(start, len(tokens)):
            for j, key in enumerate(["base", *ids]):
                fields = next(it).split("\t")
                check(len(fields) == 7 and fields[:4] == [str(i), str(pos), key, str(tokens[pos])],
                      "score alignment")
                predicted, nll = int(fields[4]), float(fields[5])
                check(0 <= nll < math.inf and predicted >= 0, "invalid score")
                if not j:
                    continue
                if j == 1:
                    parent = predicted
                if i < n:
                    correct[j-1] += predicted == tokens[pos]
                    losses[j-1] += nll
                else:
                    drift[j-1] += predicted != parent
    check(next(it, None) is None, "extra scores")
    count = sum(len(row)-1-row[0] for row in rows[:n])
    chosen = next((amount for i,amount in enumerate(AMOUNTS,1)
                   if correct[i] == count and not drift[i] and losses[i] < losses[0]), None)
    return dict(chosen=chosen, count=count, hits=correct, drift=drift, nll=[v/count for v in losses])


def sources(seed):
    prior = SOURCE/str(seed)
    one = ROOT/str(seed)/"original-1"
    parent, child = prior/"redirect.slie", one/"child.slie"
    reports = [read(folder/"result.json") for folder in (prior, one)]
    for path, row in zip((parent, child), reports):
        check(t.digest(path) == row["digest"] and path.read_bytes()[-32:].hex() == row["fit"]["adapter_id"],
              "source mismatch")
    check(reports[1]["fit"]["parent_id"] == reports[0]["fit"]["adapter_id"]
          and reports[1]["fit"]["steps"] == "1", "wrong source")
    return parent, child, reports[1]["fit"]


def select(folder, spec, create):
    parent, child, full = sources(spec["seed"])
    paths = [parent]
    reports = {}
    for amount in AMOUNTS[:-1]:
        out = folder/f"{amount}.slie"
        info = folder/f"{amount}.json"
        if create:
            data = subprocess.check_output([SCALE, MODEL, parent, child, out, str(amount)], text=True, timeout=60)
            info.write_text(json.dumps(dict(row.split("\t") for row in data.splitlines())))
        reports[amount] = read(info)
        verify(parent, child, out, amount, reports[amount])
        paths.append(out)
    paths.append(child)
    reports[1000] = full
    rows = b.encode(spec["prior"]["source"])
    if create:
        payload = "".join(" ".join(map(str,r))+"\n" for r in rows)
        raw = subprocess.check_output([BUILD/"slie", "compare-sequences", MODEL, *paths],
                                      text=True, input=payload, timeout=240)
        (folder/"scores.tsv").write_text(raw)
    metrics = score((folder/"scores.tsv").read_text(), rows, len(spec["prior"]["source"]["repairs"]),
                    [p.read_bytes()[-32:].hex() for p in paths])
    return metrics, reports.get(metrics["chosen"])


def run(out, seed):
    folder = out/str(seed)
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    spec = settings(seed)
    (folder/"plan.json").write_text(json.dumps(spec))
    metrics, report = select(folder, spec, True)
    print(seed, metrics, flush=True)
    (folder/"decision.json").write_text(json.dumps(metrics))
    if not report or metrics["chosen"] == 1000:
        return
    path = folder/f'{metrics["chosen"]}.slie'
    old = spec["prior"]
    src = old["source"]
    with c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "library mismatch")
        record = dict(digest=t.digest(path), answers=trial.evaluate(engine, path, report),
                      blind=b.generate(engine, path, report, src["prior"]["tasks"]),
                      after=b.generate(engine, path, report, src["tasks"]),
                      probe=b.generate(engine, path, report, old["swaps"]+old["fresh"]))
        check(not engine.stats()["resident"], "incomplete drain")
        (folder/"result.json").write_text(json.dumps(record))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
