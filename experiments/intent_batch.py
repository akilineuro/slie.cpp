"""Pair isolated final FFN fits on identical operator-selection data."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_refit import reconstruct,ALL,TRAIN,encode,load_candidate,scores,compare_scores


def layout(payload,common):
    batches = []
    for line in payload.splitlines():
        kind,_,*ids = line.split()
        size = len(ids)-common-(kind==b"span")
        if not 1<=size<=64:
            raise ValueError("expected short suffixes")
        if not batches or len(batches[-1])==8 or sum(batches[-1])+size>64:
            batches.append([])
        batches[-1].append(size)
    return dict(suffix_batches=len(batches),peak_forks=max(map(len,batches)),
                processed_tokens=common+sum(map(sum,batches)),shared_prefix=common)


def run(build,model,out):
    cli = build/"slie"
    c = load_candidate(out)
    ids,ops = encode(cli,model,ALL)
    inputs = ids[:len(TRAIN)]
    fit = json.loads((out/"fit.json").read_text())
    reference = json.loads((out/"refit.json").read_text())["shared"]
    payload = reconstruct(fit,inputs,ops)
    plan = layout(payload,len(os.path.commonprefix(inputs)))
    elapsed = {"shared":[],"packed":[]}
    artifacts = {}
    with tempfile.TemporaryDirectory() as tmp:
        for i,mode in enumerate(("shared","packed","packed","shared")):
            path = Path(tmp)/str(i)
            args = [build/"slie-fit-down",model,path,"--seed","42","--share-prefix"]
            if mode=="packed":
                args.append("--batch-suffixes")
            start = time.monotonic()
            raw = subprocess.check_output(args,input=payload,timeout=360)
            elapsed[mode].append(time.monotonic()-start)
            info = dict(row.split("\t") for row in raw.decode().splitlines())
            data = path.read_bytes()
            if (hashlib.sha256(data[:-32]).digest()!=data[-32:] or data[-32:].hex()!=info["adapter_id"]
                or any(info[k]!=reference[k] for k in ("targets","protected_rows","rank","parent_id"))
                or not 0<=float(info["max_drift"])<1e-4
                or not 0<=float(info["training_nll"])<float(info["initial_nll"])
                or not all(abs(float(info[k])-float(reference[k]))<.005 for k in ("initial_nll","training_nll"))):
                raise ValueError("invalid fit")
            if mode=="shared" and info["adapter_id"]!=reference["adapter_id"]:
                raise ValueError("shared reference changed")
            if mode=="packed" and (info["recipe_id"]==reference["recipe_id"] or
                                    any(int(info[k])!=v for k,v in plan.items())):
                raise ValueError("incorrect packed capture")
            if artifacts.setdefault(mode,info)!=info:
                raise ValueError("unreproducible fit")
            if mode=="packed":
                candidate = SimpleNamespace(path=path,digest=info["adapter_id"])
            print(mode,elapsed[mode][-1],info["adapter_id"],file=sys.stderr,flush=True)
        replay = scores(cli,model,ids,ops,candidate,log=sys.stderr)
        original = json.loads((out/"metal.json").read_text())["rows"]
        delta = compare_scores(original[c.digest],replay[candidate.digest],ops)
        if original["base"]!=replay["base"] or delta["choices"] or delta["winners"] or delta["max_error"]>.005:
            raise ValueError(f"packing changed results {delta}")
        return dict(elapsed=elapsed,artifacts=artifacts,comparison=delta,
                    ratio=statistics.mean(elapsed["shared"])/statistics.mean(elapsed["packed"]))


if __name__=="__main__":
    os.environ["SLIE_THREADS"]="4"
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
