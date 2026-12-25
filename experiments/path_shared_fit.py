"""Fit from a single pinned synthetic teaching file without access to evaluation labels."""
import json
import subprocess
from pathlib import Path
import mlx.core as mx
from experiments.profile_trial import MODEL, BUILD
from scripts.check_backend import QWEN
from slie_cpp.evaluation.engine import sha
from slie_cpp.internal_debug import load_decoder
from slie_cpp.shared_projection import proposals

ROOT = Path("runs/path-shared-04")


def run():
    policy = json.loads((ROOT/"policy.json").read_bytes())
    source = ROOT/"train.json"
    if (not (ROOT/"original.json").exists() or not (ROOT/"control.json").exists()
            or sha(source)!=policy["train"] or sha(MODEL)!=QWEN):
        raise ValueError("missing baselines or changed source")
    data = json.loads(source.read_bytes())
    if data["parent"]!=QWEN:
        raise ValueError("wrong parent")
    key = data["projection"]
    sequences = []
    for i,(x,y) in enumerate(data["teaching"]):
        alt = data["teaching"][i^1][1][0]
        sequences.extend(((x,y[0],(alt,)),(x+y[:1],y[1],())))
    mx.set_default_device(mx.cpu)
    net,_ = load_decoder(MODEL,ROOT,BUILD,analysis=True)
    delta,report = proposals(net,key,sequences,data["guard"])
    edits = ROOT/"edits"
    edits.mkdir()
    path = edits/(key+".bin")
    with path.open("xb") as f:
        delta.tofile(f)
    candidate = ROOT/"candidate.gguf"
    digest = subprocess.check_output([BUILD/"slie-attention-weights",MODEL,edits,candidate,"--internal"],
                                     text=True).strip()
    if digest!=sha(candidate) or sha(MODEL)!=QWEN or sha(source)!=policy["train"]:
        raise ValueError("changed source or export")
    report.update(model=digest,parent=QWEN,projection=key,update=sha(path),training=policy["train"],
                  solver=sha(Path("python/slie_cpp/shared_projection.py")),script=sha(Path(__file__)))
    with (ROOT/"fit.json").open("x") as f:
        json.dump(report,f,allow_nan=False)
    print(report,flush=True)


if __name__=="__main__":
    run()
