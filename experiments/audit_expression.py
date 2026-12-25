"""Refit and replay complete-expression trials without releasing an adapter."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.expression_repair import (ALL, EXPRESSIONS, GROUPS, JOBS, decide, evaluate, fit,
                                           protocol, score, selection)


def check_recipe(raw,stats,checkpoint,data,protected,guard):
    recipe=f"project-v1/{protected}/dual-q8-float-v1/positive-v1/margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"
    if guard:
        recipe="guard-replay-v1/gap1/"+recipe
    identity=hashlib.sha256(recipe.encode()+data).hexdigest()
    if stats.get("active_qr")=="1":
        identity=hashlib.sha256(("active-qr-v1/"+identity).encode()).hexdigest()
    if (raw[:8]!=b"SLIEPOS1" or raw[24:56].hex()!=checkpoint or raw[56:88].hex()!=identity
            or stats["recipe_id"]!=identity or raw[88:120]!=bytes(32)
            or hashlib.sha256(raw[:-32]).digest()!=raw[-32:] or raw[-32:].hex()!=stats["adapter_id"]):
        raise ValueError("artifact identity mismatch")


def audit(out,model,build):
    def read(name):
        return json.loads((out/(name+".json")).read_text())
    config=protocol(model)
    if config!=read("protocol"):
        raise ValueError("wrong fixture protocol")
    failed,anchors=selection(read("training-lines"))
    if failed!=read("witnesses"):
        raise ValueError("wrong failure witnesses")
    data=(out/"input.txt").read_bytes()
    for key,flags in JOBS.items():
        check_recipe((out/(key+".slie")).read_bytes(),read(key+"-fit"),config["model"],data,len(anchors),bool(flags))
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        heads,initial,witnesses=fit(work,build,model)
        if initial!=read("training-lines") or witnesses!=failed or (work/"input.txt").read_bytes()!=data:
            raise ValueError("training reproduction mismatch")
        for label in heads:
            if (work/(label+".slie")).read_bytes()!=(out/(label+".slie")).read_bytes():
                raise ValueError("adapter bytes differ")
            used=json.loads((work/(label+"-fit.json")).read_text())
            original=read(label+"-fit")
            for stats in (used,original):
                if not stats.pop("seconds")>0:
                    raise ValueError("invalid duration")
            if used!=original:
                raise ValueError("solver trace differs")
        print("Both fits and training witnesses reproduced",flush=True)
        output={}
        for backend in ("cpu","metal"):
            if not (out/(backend+".json")).exists():
                continue
            rows=evaluate(model,backend,heads,reverse=True)
            if rows!=read(backend):
                raise ValueError("line replay differs on "+backend)
            output[backend]=rows
            print(backend,len(ALL)*len(rows),"line records matched",flush=True)
        if "cpu" not in output:
            raise ValueError("missing CPU generation")
        scores=score(model,build,heads)
        if scores!=read("scores"):
            raise ValueError("sequence score mismatch")
        result=decide(output,scores,witnesses)
        if result!=read("results"):
            raise ValueError("decision mismatch")
        print(len(EXPRESSIONS)*len(scores),"sequence scores matched",result["passed"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args=parser.parse_args()
    audit(args.directory,args.model,args.build)
