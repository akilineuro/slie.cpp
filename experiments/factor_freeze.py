"""Paired single-factor and two-factor redirected distillation on fixed second repairs."""
import json
import os
from pathlib import Path
import subprocess
import sys

from project_step import settings, payload, PREVIOUS, OLD, SOURCE, SEEDS, BUILD, MODEL, b, c, rr, check, t, read, trial

TRAINER = Path("build-factor/slie-fit")
STEPS = Path("runs/project-step-01")
CONTROL = Path("runs/project-controls-01")
ARMS = ("both", "freeze-b", "freeze-a")


def plan(seed):
    prior = settings(seed)
    historic = read(STEPS/str(seed)/"plan.json")
    original = json.loads(json.dumps(prior))
    original["hashes"]["src/fit.cpp"] = t.digest(STEPS/"fit.cpp")
    check(original == historic, "prior input mismatch")
    fresh = list(rr.transfer(("TASK_SIZE", "TASK_COUNT"), ((619, 853), (5961, 8723), (853, 619)),
                             (*rr.FORMS[:2],
                              "def read_option():\n    # Give the decimal integer literal matching {key}.\n    return",
                              'def option():\n    """Return a decimal literal for the assigned {key}."""\n    return')))
    source = prior["prior"]["source"]
    seen = {q for bank in source["source"]["banks"].values() for q,n in bank}
    for rows in (source["tasks"],source["prior"]["tasks"],prior["prior"]["swaps"],
                 prior["prior"]["fresh"],prior["held"]):
        seen.update(dict(rows))
    check(len(set(dict(fresh))-seen)==48, "overlapping prompts")
    paths = [__file__, TRAINER, STEPS/str(seed)/"plan.json", CONTROL/f"{seed}.json",
             PREVIOUS/str(seed)/"original-20/result.json"]
    return dict(inputs={str(p):t.digest(p) for p in paths}, seed=seed, prior=prior, arms=ARMS, fresh=fresh)


def fit(folder, parent, arm, data):
    folder.mkdir()
    path = folder/"child.slie"
    args = [TRAINER, MODEL, path, "--parent", parent, "--epochs", "20", "--distill-last", "16",
            "--redirect", "--parallel-replay"]
    if arm != "both":
        args.append("--"+arm)
    result = subprocess.run(args, text=True, input=data, capture_output=True, timeout=600)
    (folder/"stderr.log").write_text(result.stderr)
    if result.returncode:
        check(result.returncode==1 and "no training improvement" in result.stderr and not path.exists(), result.stderr)
        return None
    report = dict(row.split("\t",1) for row in result.stdout.splitlines())
    (folder/"fit.json").write_text(json.dumps(report))
    return report


def run(out, seed):
    check(os.environ.get("SLIE_THREADS")=="4" and seed in SEEDS, "wrong conditions")
    root = out/str(seed)
    root.mkdir(mode=0o700,parents=True,exist_ok=False)
    spec = plan(seed)
    (root/"plan.json").write_text(json.dumps(spec))
    parent = SOURCE/str(seed)/"redirect.slie"
    first = read(parent.parent/"result.json")
    check(t.digest(parent)==first["digest"], "parent mismatch")
    prior = spec["prior"]
    old = prior["prior"]
    src = old["source"]
    data = payload(prior)
    paths = {"parent":parent}
    reports = {"parent":first["fit"]}
    for arm in ARMS:
        folder = root/arm
        report = fit(folder,parent,arm,data)
        print(seed, arm, report and report["steps"], flush=True)
        if report:
            paths[arm] = folder/"child.slie"
            reports[arm] = report
            if arm=="both":
                check(paths[arm].read_bytes()==(OLD/str(seed)/"bounded/child.slie").read_bytes(),
                      "baseline drift")
    check("both" in paths, "baseline rejected")
    scores = subprocess.check_output([BUILD/"slie","compare-sequences",MODEL,*paths.values()],
                                     text=True,input=data,timeout=360)
    (root/"scores.tsv").write_text(scores)
    with c.Engine(MODEL, backend="cpu", q8=True, slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "CPU library")
        cpu = {arm:b.generate(engine,path,reports[arm],src["source"]["banks"]["second"])
               for arm,path in paths.items()}
    with c.Engine(MODEL, backend="metal", slots=2048, concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "Metal library")
        for arm,path in paths.items():
            report = reports[arm]
            row = dict(digest=t.digest(path), cpu=cpu[arm],
                       fresh=b.generate(engine,path,report,spec["fresh"]),
                       held=b.generate(engine,path,report,prior["held"]))
            if arm not in ("both", "parent"):
                row.update(answers=trial.evaluate(engine,path,report),
                           blind=b.generate(engine,path,report,src["prior"]["tasks"]),
                           after=b.generate(engine,path,report,src["tasks"]),
                           probe=b.generate(engine,path,report,old["swaps"]+old["fresh"]))
            check(not engine.stats()["resident"], "cache residue")
            (root/f"{arm}.json").write_text(json.dumps(row,allow_nan=False))
            print(seed,arm,"decoded",flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
