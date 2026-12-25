"""Read training evidence only. Every candidate is an offline, exclusive copy."""
from pathlib import Path
import json
import sys

from experiments.profile_trial import BUILD, MODEL
from scripts.check_backend import QWEN
from slie_cpp.evaluation.engine import sha
from slie_cpp.row_learning import fit
from slie_cpp.sequence_targets import pieces

ROOT = Path("runs/continuation-skills-04")


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def expand(sequences):
    return [(x+y[:j],token) for x,y in sequences for j,token in enumerate(y)]


def run(stage):
    if stage not in ("baseA","safeA","baseB","safeB"):
        raise ValueError("unknown arm")
    spec = read("policy")
    training = read("train")
    if (sha(ROOT/"train.json")!=spec["train"] or training["parent"]!=QWEN
            or sha(MODEL)!=QWEN):
        raise ValueError("changed inputs")
    key = stage[-1]
    parent = MODEL if key=="A" else ROOT/(stage[:-1]+"A.gguf")
    digest = QWEN if key=="A" else read(stage[:-1]+"A-fit")["model"]
    if sha(parent)!=digest:
        raise ValueError("changed parent")
    guards = list(training["anchors"])
    if key=="B":
        guards.extend(x for x,_ in expand(training["A"]))
    proposal = expand(training[key])
    options = {}
    if stage.startswith("safe"):
        table = pieces(parent,BUILD,{t for _,t in proposal})
        stop = tuple(t for t,(eos,raw) in table.items() if eos or b"\n" in raw)
        if not stop:
            raise ValueError("no terminal output row")
        options.update(terminal=stop,planning=training["planning"])
    dest = ROOT/(stage+".gguf")
    result = fit(parent,BUILD,proposal,guards,dest,**options)
    if sha(parent)!=digest or sha(MODEL)!=QWEN:
        raise ValueError("source changed")
    result.update(model=sha(dest),parent=digest,training=spec["train"],
                  solver=sha(Path("python/slie_cpp/row_learning.py")),script=sha(Path(__file__)))
    with (ROOT/(stage+"-fit.json")).open("x") as out:
        json.dump(result,out,indent=2,allow_nan=False)
    print(result,flush=True)


if __name__=="__main__":
    run(sys.argv[1])
