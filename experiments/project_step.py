"""Project a second rank-four update against the original capped replay positions."""
import json
import os
from pathlib import Path
import subprocess
import sys

from audit_replay_swaps import read
from replay_swaps import SEEDS, SOURCE, MODEL, BUILD, OLD, b, c, check, plan, rr, t, trial

TRAINER = Path("build-step/slie-fit")
PREVIOUS = Path("runs/replay-swaps-01")


def settings(seed):
    prior = plan(seed)
    check(read(PREVIOUS/"plans.json")[str(seed)] == json.loads(json.dumps(prior)), "old inputs changed")
    held = list(rr.transfer(("PAGE_COUNT", "PAGE_LIMIT"), ((852, 391), (7294, 3186), (391, 852)),
                            (*rr.FORMS[:2],
                             "def copy_setting():\n    # Write the literal integer value set for {key}.\n    return",
                             'def load_page():\n    """Provide the number assigned to {key} as a literal."""\n    return')))
    src = prior["source"]
    seen = {q for bank in src["source"]["banks"].values() for q, _ in bank}
    for rows in (src["tasks"], src["prior"]["tasks"], prior["fresh"], prior["swaps"]):
        seen.update(dict(rows))
    check(len(set(dict(held))-seen) == 48, "new group overlaps")
    files = [__file__, TRAINER, "src/fit.cpp", "src/projection.hpp", PREVIOUS/str(seed)/"before.json"]
    return dict(prior=prior, held=held, hashes={str(p): t.digest(p) for p in files}, epochs=20)


def payload(spec):
    rows = b.encode(spec["prior"]["source"])
    return "".join(" ".join(map(str,row))+"\n" for row in rows)


def run(out, seed):
    check(seed in SEEDS and os.environ.get("SLIE_THREADS") == "4", "settings")
    folder = out/str(seed)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    spec = settings(seed)
    (folder/"plan.json").write_text(json.dumps(spec))
    parent = SOURCE/str(seed)/"redirect.slie"
    before = read(parent.parent/"result.json")
    check(t.digest(parent)==before["digest"], "parent changed")
    old = spec["prior"]
    src = old["source"]
    data = payload(spec)
    path = folder/"child.slie"
    cmd = ["/usr/bin/time", "-l", TRAINER, MODEL, path, "--parent", parent, "--protect-last", "16",
           "--epochs", "20", "--project-step"]
    run = subprocess.run(cmd, input=data, text=True, capture_output=True, timeout=600)
    (folder/"memory.log").write_text(run.stderr)
    check(run.returncode == 0, run.stderr)
    fit = dict(line.split("\t", 1) for line in run.stdout.splitlines())
    print(seed, fit, flush=True)
    (folder/"fit.json").write_text(json.dumps(fit))
    scores = subprocess.check_output([BUILD/"slie", "compare-sequences", MODEL, parent, path],
                                     text=True, input=data, timeout=300)
    (folder/"scores.tsv").write_text(scores)
    with c.Engine(MODEL, backend="cpu", q8=True, slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "CPU library")
        cpu = b.generate(engine, path, fit, src["source"]["banks"]["second"])
    with c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "Metal library")
        record = dict(digest=t.digest(path), cpu=cpu, answers=trial.evaluate(engine, path, fit),
                      blind=b.generate(engine, path, fit, src["prior"]["tasks"]),
                      after=b.generate(engine, path, fit, src["tasks"]),
                      probe=b.generate(engine, path, fit, old["swaps"]+old["fresh"]),
                      previous=b.generate(engine, parent, before["fit"], spec["held"]),
                      held=b.generate(engine, path, fit, spec["held"]))
        check(not engine.stats()["resident"], "incomplete drain")
        (folder/"result.json").write_text(json.dumps(record, allow_nan=False))
    print(seed, "done", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
