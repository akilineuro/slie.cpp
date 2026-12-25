"""Compare repair-only output masks against the same unmasked B update."""
import json
import os
from pathlib import Path
import subprocess
import sys

import factor_freeze as base
from factor_freeze import BUILD, MODEL, SOURCE, SEEDS, b, c, check, payload, read, rr, t, trial

PRIOR = Path("runs/factor-freeze-01")
TRAINER = Path("build-rows/slie-fit")
ARMS = ("target", "missed")


def plan(seed):
    previous = base.plan(seed)
    previous["prior"]["hashes"]["src/fit.cpp"] = t.digest(PRIOR/"fit.cpp")
    check(read(PRIOR/str(seed)/"plan.json")==json.loads(json.dumps(previous)), "prior drift")
    reserve = list(rr.transfer(("NODE_COUNT","NODE_SIZE"), ((257,639),(9248,7163),(639,257)),
                              (*rr.FORMS[:2],
                               "def node_option():\n    # Write the decimal number assigned to {key} as a literal.\n    return",
                               'def node_value():\n    """Give the literal integer specified for {key}."""\n    return')))
    prior = previous["prior"]
    old = prior["prior"]
    src = old["source"]
    seen = {q for rows in src["source"]["banks"].values() for q,n in rows}
    for rows in (src["tasks"],src["prior"]["tasks"],old["fresh"],old["swaps"],prior["held"],previous["fresh"]):
        seen.update(dict(rows))
    check(len(set(dict(reserve))-seen)==48, "overlap")
    files = [__file__, TRAINER, "src/fit.cpp", PRIOR/"audit.jsonl", base.__file__]
    for name in ("both","freeze-a"):
        files.extend(PRIOR/str(seed)/name/file for file in ("fit.json","child.slie"))
    return dict(previous=previous, reserve=reserve, arms=ARMS, inputs={str(p):t.digest(p) for p in files})


def run(root, seed):
    check(os.environ.get("SLIE_THREADS")=="4" and seed in SEEDS, "conditions")
    out = root/str(seed)
    out.mkdir(exist_ok=False, parents=True, mode=0o700)
    spec = plan(seed)
    (out/"plan.json").write_text(json.dumps(spec))
    previous = spec["previous"]
    prior = previous["prior"]
    old = prior["prior"]
    src = old["source"]
    raw = payload(prior)
    parent = SOURCE/str(seed)/"redirect.slie"
    info = read(parent.parent/"result.json")
    check(t.digest(parent)==info["digest"], "parent mismatch")
    paths = {"parent":parent}
    reports = {"parent":info["fit"]}
    for arm in ("both","freeze-a"):
        folder = PRIOR/str(seed)/arm
        paths[arm] = folder/"child.slie"
        reports[arm] = read(folder/"fit.json")
    for arm in ARMS:
        path = out/f"{arm}.slie"
        cmd = [TRAINER, MODEL, path, "--parent", parent, "--epochs","20","--distill-last","16",
               "--parallel-replay","--redirect","--freeze-a",f"--{arm}-rows"]
        result = subprocess.run(cmd, input=raw, text=True, capture_output=True, timeout=600)
        (out/f"{arm}.log").write_text(result.stderr)
        if result.returncode:
            check(result.returncode==1 and "no training improvement" in result.stderr and not path.exists(),
                  result.stderr)
            print(seed,arm,"rejected",flush=True)
            continue
        fit = dict(row.split("\t",1) for row in result.stdout.splitlines())
        (out/f"{arm}-fit.json").write_text(json.dumps(fit))
        paths[arm] = path
        reports[arm] = fit
        print(seed,arm,fit["selected_rows"],fit["steps"],flush=True)
    scores = subprocess.check_output([BUILD/"slie","compare-sequences",MODEL,*paths.values()],
                                     input=raw,text=True,timeout=300)
    (out/"scores.tsv").write_text(scores)
    with c.Engine(MODEL,backend="cpu",q8=True,slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "CPU library")
        cpu = {arm:b.generate(engine,path,reports[arm],src["source"]["banks"]["second"])
               for arm,path in paths.items() if arm in ARMS}
    with c.Engine(MODEL,backend="metal",slots=2048,concurrency=24) as engine:
        check(Path(engine._lib._name).samefile(BUILD/"libslie_engine.dylib"), "Metal library")
        for arm,path in paths.items():
            report = reports[arm]
            row = dict(digest=t.digest(path), reserve=b.generate(engine,path,report,spec["reserve"]))
            if arm in ARMS:
                row.update(cpu=cpu[arm], answers=trial.evaluate(engine,path,report),
                           blind=b.generate(engine,path,report,src["prior"]["tasks"]),
                           after=b.generate(engine,path,report,src["tasks"]),
                           probe=b.generate(engine,path,report,old["swaps"]+old["fresh"]),
                           held=b.generate(engine,path,report,prior["held"]),
                           fresh=b.generate(engine,path,report,previous["fresh"]))
            check(not engine.stats()["resident"], "cache residue")
            (out/f"{arm}.json").write_text(json.dumps(row,allow_nan=False))
            print(seed,arm,"decoded",flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
