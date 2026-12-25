"""Recreate the verified selector fit independently and measure prompt reuse."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.intent_eval import TRAIN,ALL,OPS,q,encode,load_candidate,scores,check
from experiments.analyze_intent import compare_scores


def reconstruct(fit,ids,ops):
    keep,train = [],[]
    for task,prefix,row,other in zip(TRAIN,ids,fit["first"],fit["repeat"],strict=True):
        ordered = sorted(OPS,key=lambda k:row[k])
        if row!=other or not row[ordered[0]]<row[ordered[1]] or not all(math.isfinite(row[k]) for k in OPS):
            raise ValueError("non-reproducible training selection")
        for op in OPS:
            raw = f" {task[2]} {op} {task[3]}\n".encode()
            if check(task,raw).status!=("equivalent" if task[0]==op else "wrong"):
                raise ValueError("invalid expression")
        tokens = " ".join(map(str,prefix))
        if ordered[0]==task[0]:
            keep.append(f"keep {len(prefix)} {tokens}\n")
        else:
            train.append(f"fit {ops[task[0]]} {tokens}\n")
    if (len(keep),len(train))!=(fit["guards"],fit["targets"]):
        raise ValueError("wrong replay partition")
    return "".join(keep+train).encode()


def run(build,model,out):
    fit = json.loads((out/"fit.json").read_text())
    original = load_candidate(out)
    cli = build/"slie"
    ids,ops = encode(cli,model,ALL)
    inputs = ids[:len(TRAIN)]
    payload = reconstruct(fit,inputs,ops)
    common = len(os.path.commonprefix(inputs))
    total = sum(map(len,inputs))
    expected = total-(len(inputs)-1)*common
    report = dict(total=total,common=common,processed=expected)
    with tempfile.TemporaryDirectory() as tmp:
        for mode,args in (("separate",[]),("shared",["--share-prefix"])):
            path = Path(tmp)/mode
            start = time.monotonic()
            output = subprocess.check_output([build/"slie-fit-down",model,path,"--seed","42",*args],
                                             input=payload,timeout=600)
            elapsed = time.monotonic()-start
            info = dict(line.split("\t") for line in output.decode().splitlines())
            data = path.read_bytes()
            if (hashlib.sha256(data[:-32]).digest()!=data[-32:] or info["adapter_id"]!=data[-32:].hex()
                    or info["parent_id"]!=q.BASE or int(info["protected_rows"])!=fit["guards"]
                    or int(info["targets"])!=fit["targets"] or not 0<=float(info["max_drift"])<1e-4
                    or not 0<=float(info["training_nll"])<float(info["initial_nll"])<math.inf):
                raise ValueError("invalid trainer evidence")
            if mode=="separate" and data!=original.path.read_bytes():
                raise ValueError("ordinary refit failed to reproduce original")
            if mode=="shared" and (int(info["processed_tokens"])!=expected or int(info["shared_prefix"])!=common
                                   or info["recipe_id"]==report["separate"]["recipe_id"]):
                raise ValueError("invalid sharing report")
            report[mode] = dict(info,elapsed=elapsed)
            print(mode,report[mode],file=sys.stderr,flush=True)
        shared = SimpleNamespace(path=path,digest=info["adapter_id"])
        saved = json.loads((out/"metal.json").read_text())["rows"]
        replay = scores(cli,model,ids,ops,shared,log=sys.stderr)
        delta = compare_scores(saved[original.digest],replay[shared.digest],ops)
        if saved["base"]!=replay["base"] or delta["choices"] or delta["winners"] or delta["max_error"]>.005:
            raise ValueError(f"sharing changed decisions or exceeded tolerance {delta}")
        report["comparison"] = delta
        return report


if __name__=="__main__":
    os.environ.setdefault("SLIE_THREADS","4")
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
