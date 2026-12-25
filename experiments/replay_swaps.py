"""Factorial trial of one-step fitting and counterfactual replay on second repairs."""
from pathlib import Path
import json
import os
import subprocess
import sys
from time import monotonic

import bounded_replay as b
from bounded_replay import check, t, c, rr, trial, SOURCE, BUILD, MODEL, SEEDS
from audit_bounded_replay import extra

OLD = Path("runs/bounded-replay-01")
TRAINER = Path("build-replay/slie-fit")
ARMS = ("original-20", "original-1", "swap-1", "swap-20")


def banks():
    swaps = list(rr.transfer(("COLUMN_DEPTH", "ENTRY_WIDTH"), ((574, 926),), rr.FORMS[:2]))
    fresh = list(rr.transfer(("CACHE_LIMIT", "CACHE_WIDTH"), ((837, 492), (7583, 2419), (492, 837)),
                             (*rr.FORMS[:2],
                              "def setting():\n    # Supply a decimal literal equal to {key}.\n    return",
                              'def get_limit():\n    """Write the number given for {key} as a literal."""\n    return')))
    return swaps, fresh


def plan(seed):
    source = b.plan(seed, "bounded")
    folder = OLD / str(seed) / "bounded"
    check(json.loads((folder/"plan.json").read_text()) == json.loads(json.dumps(source)), "baseline changed")
    swaps, fresh = banks()
    seen = {q for rows in source["source"]["banks"].values() for q, _ in rows}
    seen.update(dict(source["tasks"]))
    seen.update(dict(source["prior"]["tasks"]))
    check(len(set(dict(swaps + fresh)) - seen) == 56, "task overlap")
    files = [__file__, b.__file__, TRAINER, folder/"child.slie", folder/"result.json",
             BUILD/"libslie_engine.dylib", BUILD/"slie", MODEL]
    return dict(seed=seed, arms=ARMS, source=source, swaps=swaps, fresh=fresh,
                hashes={str(p): t.digest(p) for p in files})


def select(source, swaps, answers):
    kept = [row for row in source["replay"] if row[0] != "replay"]
    spare = [row for row in source["replay"] if row[0] == "replay"]
    valid = [(q, n, i) for i, ((q, n), ok) in enumerate(zip(swaps, extra(swaps, answers), strict=True)) if ok]
    # Alternate requested keys, preserving source order within each key.
    groups = [[item for item in valid if item[1] == n] for n in (574, 926)]
    check(sum(map(len, groups)) == len(valid), "unexpected value")
    order = [g[i] for i in range(len(valid)) for g in groups if i < len(g)]
    chosen = [("swap", i, q, f" {n}\n") for q, n, i in order[:len(spare)]]
    return kept + chosen + spare[len(chosen):]


def fit(folder, spec, parent, epochs):
    raw = "".join(" ".join(map(str, row))+"\n" for row in b.encode(spec))
    cmd = ["/usr/bin/time", "-l", TRAINER, MODEL, folder/"child.slie", "--parent", parent,
           "--epochs", str(epochs), "--distill-last", "16", "--redirect", "--parallel-replay"]
    run = subprocess.run(cmd, input=raw, text=True, capture_output=True, timeout=300)
    (folder/"memory.log").write_text(run.stderr)
    check(run.returncode == 0, run.stderr)
    return dict(line.split("\t", 1) for line in run.stdout.splitlines())


def run(out):
    check(os.environ.get("SLIE_THREADS") == "4", "expected four threads")
    out.mkdir(mode=0o700, exist_ok=False)
    plans = {seed: plan(seed) for seed in SEEDS}
    (out/"plans.json").write_text(json.dumps(plans))
    with c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "wrong library")
        for seed, spec in plans.items():
            root = out/str(seed)
            root.mkdir()
            source = spec["source"]
            parent = SOURCE/str(seed)/"redirect.slie"
            prior = json.loads((parent.parent/"result.json").read_text())
            check(prior["digest"] == t.digest(parent), "parent drift")
            def probe(path, report):
                return b.generate(engine, path, report, spec["swaps"] + spec["fresh"])
            before = probe(parent, prior["fit"])
            replay = select(source, spec["swaps"], before[:8])
            check(len(replay) == 16 and any(r[0] == "swap" for r in replay), "missing intervention")
            (root/"before.json").write_text(json.dumps(dict(answers=before, replay=replay)))
            for arm in ARMS:
                start = monotonic()
                folder = root/arm
                folder.mkdir()
                selected = replay if arm.startswith("swap") else source["replay"]
                if arm == "original-20":
                    base = OLD/str(seed)/"bounded"
                    path = base/"child.slie"
                    record = json.loads((base/"result.json").read_text())
                    check(t.digest(path) == record["digest"], "baseline artifact drift")
                    report = record["fit"]
                else:
                    path = folder/"child.slie"
                    report = fit(folder, dict(source, replay=selected), parent, int(arm.split("-")[1]))
                    b.validate_fit(report, prior["fit"]["adapter_id"], len(source["repairs"]), 16)
                    record = dict(fit=report, digest=t.digest(path),
                                  answers=trial.evaluate(engine, path, report),
                                  blind=b.generate(engine, path, report, source["prior"]["tasks"]),
                                  after=b.generate(engine, path, report, source["tasks"]))
                record["probe"] = probe(path, report)
                check(not engine.stats()["resident"], "remaining cache")
                (folder/"result.json").write_text(json.dumps(record, allow_nan=False))
                print(seed, arm, report["steps"], round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
