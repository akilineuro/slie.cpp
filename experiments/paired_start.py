"""Train equal INT4 windows from the first different token of each verified answer pair."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic

import zero_fit as fit
from zero_fit import PARENT, check, r, transfer
from zero_boundary import TOOL

ROOT = Path("runs/paired-start-01")
WIDTHS = (2, 4)


def build():
    plan, bodies = fit.build()
    check(plan == r.read(fit.OUT / "plan.json"), "source")
    tasks = r.read(fit.BASE / "plan.json")["tasks"]
    rows = bodies["span"].splitlines(keepends=True)
    check(len(rows) == 35, "row count")
    removes = [tasks[j] for _, j in plan["pairs"]]
    answers = fit.encode([transfer.specification(t)[0].decode() for t in removes])
    guards = list(rows[:19])
    targets = []
    for i, row in enumerate(rows[19:]):
        tag, *fields = row.split()
        prompt, first, *ids = map(int, fields)
        prefix, answer = ids[:prompt], ids[prompt:]
        check(tag == b"span-at" and first == prompt + 2 + i % 2, "source span")
        if i % 2:
            full = answers[i // 2]
            check(answer == full[:4] and answer[:2] == previous[:2] and
                  answer[2] != previous[2] and full[4:] == previous[6:], "pair divergence")
            answer = full
        else:
            previous = answer
        check(len(answer) == (6 if i % 2 else 8), "verified answer")
        guards.append(serialize(["keep-at-int4", prompt, prompt, *prefix, answer[0]]))
        targets.append(["span-at", prompt, prompt + 2, *prefix, *answer])
    payloads = {w: b"".join(guards + [serialize(row[:3 + row[2] + w]) for row in targets])
                for w in WIDTHS}
    paths = [__file__, TOOL, fit.OUT / "plan.json", PARENT, r.MODEL]
    return dict(inputs={str(p):r.t.digest(p) for p in paths},
                recipes={str(w):sha256(fit.HEADER + b).hexdigest() for w,b in payloads.items()},
                criterion="All eight direct INT4 training pairs and zero lost passes on seen probes before transfer"), payloads


def serialize(row):
    return (" ".join(map(str, row)) + "\n").encode()


def validate(plan, width):
    info = r.read(ROOT / f"{width}.json")["info"]
    data = (ROOT / f"{width}.slie").read_bytes()
    check(data[:8] == b"SLIEFFN1" and data[24:56].hex() == plan["inputs"][str(r.MODEL)]
          and data[56:88].hex() == info["recipe_id"] == plan["recipes"][str(width)]
          and data[88:120] == PARENT.read_bytes()[-32:] and data[88:120].hex() == info["parent_id"]
          and data[-32:] == sha256(data[:-32]).digest() and data[-32:].hex() == info["adapter_id"], "lineage")
    check(info["rank"] == "20" and info["target_kv"] == "int4" and
          int(info["targets"]) == 16 * width and int(info["protected_rows"]) == 292
          and int(info["metal_int4_rows"]) == 32 and 0 <= float(info["max_drift"]) < 1e-4
          and 0 < float(info["training_nll"]) < float(info["initial_nll"]) < float("inf"), "fit")


if __name__ == "__main__":
    check(sys.argv[1:] in (["run"], ["audit"]), "mode")
    plan, bodies = build()
    if sys.argv[1] == "run":
        ROOT.mkdir(mode=0o700)
        (ROOT / "plan.json").write_text(json.dumps(plan))
    check(plan == r.read(ROOT / "plan.json"), "manifest")
    for width in WIDTHS:
        if sys.argv[1] == "run":
            start = monotonic()
            raw = subprocess.check_output([TOOL, r.MODEL, ROOT / f"{width}.slie", "--seed", "101",
                                           *fit.FLAGS, "--parent", PARENT], input=bodies[width], timeout=600)
            info = dict(line.split("\t") for line in raw.decode().splitlines())
            print(width, info, flush=True)
            (ROOT / f"{width}.json").write_text(json.dumps(dict(seconds=monotonic()-start, info=info)))
        validate(plan, width)
