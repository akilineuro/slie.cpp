"""Fit a private final-block adapter on exact synthetic repairs only."""
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_search import analyze,repair,tasks,exact,q


def examples(first):
    training,guards = {},{}
    for _,coeff,cases,base,_ in tasks():
        prompt = q.prompt(base)
        a,b = base[2:4]
        answer = first[prompt]
        raw = bytes.fromhex(answer["raw"])
        if exact(a,b,coeff,raw):
            guards[prompt] = answer["generated"][:3]
            continue
        new = repair(a,b,cases,raw)
        if new==raw:
            continue
        target = " "+ast.unparse(ast.parse(new.decode().strip(),mode="eval"))+"\n"
        if not exact(a,b,coeff,target.encode()):
            raise ValueError("unverified repair")
        training[prompt] = target
    if len(training)!=7 or len(guards)!=20:
        raise ValueError("source trial changed")
    return training,guards


def encode(cli,model,texts):
    body = "".join(t.encode().hex()+"\n" for t in texts)
    rows = subprocess.check_output([cli,"tokenize-batch",model],input=body,text=True,timeout=60)
    return {t:list(map(int,line.split())) for t,line in zip(texts,rows.splitlines(),strict=True)}


def payload(cli,model,training,guards,*,body_only=False):
    ids = encode(cli,model,[*training,*guards,*(p+t for p,t in training.items())])
    rows = []
    counts = {"span":0,"keep":0}
    for kind,group in (("keep",guards),("span",training)):
        for prompt,target in group.items():
            start = len(ids[prompt])
            # The last prefix position predicts the first guard token.
            # Keep rows include the last input, span rows include the last label.
            tokens = ids[prompt]+target[:-1] if kind=="keep" else ids[prompt+target]
            if not start or tokens[:start]!=ids[prompt] or not target or (kind=="span" and len(tokens)<=start):
                raise ValueError("unaligned target")
            if body_only and kind=="span":
                tokens = tokens[:-1]
                if len(tokens)<=start:
                    raise ValueError("empty expression body")
            counts[kind] += len(tokens)-start+int(kind=="keep")
            rows.append(" ".join(map(str,(kind,start,*tokens)))+"\n")
    if counts["span"]>64 or counts["keep"]>128:
        raise ValueError(f"training limits {counts}")
    return "".join(rows).encode(),counts


def verify(path,info,counts):
    raw = path.read_bytes()
    if (len(raw)<33 or hashlib.sha256(raw[:-32]).digest()!=raw[-32:]
            or info["adapter_id"]!=raw[-32:].hex() or info["parent_id"]!=q.BASE
            or int(info["targets"])!=counts["span"] or int(info["protected_rows"])!=counts["keep"]
            or not 0<=float(info["training_nll"])<float(info["initial_nll"])<math.inf
            or not 0<=float(info["max_drift"])<1e-4):
        raise ValueError("invalid fit")


def expressions(training):
    """Remove exactly one terminal LF before encoding, preserving all code bytes."""
    result = {}
    for prompt,line in training.items():
        if (not line.endswith("\n") or line.count("\n")!=1 or "\r" in line
                or not line[:-1].strip()):
            raise ValueError("expected one complete expression")
        result[prompt] = line[:-1]
    return result


def prepare(build,model,source,*,body_only=False,expression_only=False):
    if body_only and expression_only:
        raise ValueError("conflicting target modes")
    analyze(build,model,source)
    first,_ = json.loads((source/"answers.json").read_text())
    training,guards = examples(first)
    if expression_only:
        training = expressions(training)
    body,counts = payload(build/"slie",model,training,guards,body_only=body_only)
    return body,counts,training,guards


def run(build,model,source,out,*,body_only=False,no_loss_stop=False,expression_only=False):
    body,counts,training,guards = prepare(build,model,source,body_only=body_only,expression_only=expression_only)
    out.mkdir(mode=0o700,exist_ok=False)
    path = out/"candidate.slie"
    start = time.monotonic()
    output = subprocess.check_output([build/"slie-fit-down",model,path,"--seed","42",
        "--share-prefix","--batch-suffixes"]+(["--no-loss-stop"] if no_loss_stop else []),input=body,timeout=600)
    elapsed = time.monotonic()-start
    info = dict(row.split("\t") for row in output.decode().splitlines())
    (out/"trainer.tsv").write_bytes(output)
    verify(path,info,counts)
    report = dict(expression_only=expression_only,no_loss_stop=no_loss_stop,body_only=body_only,info=info,seconds=elapsed,training=training,guards=guards,
                  input_digest=hashlib.sha256(body).hexdigest(),release=False)
    (out/"fit.json").write_text(json.dumps(report,indent=2))
    print(info,elapsed)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("paths",nargs=4,type=Path)
    targets = parser.add_mutually_exclusive_group()
    targets.add_argument("--body-only",action="store_true",help="legacy mode, omit the last token including any code")
    targets.add_argument("--expression-only",action="store_true",help="remove the final newline before tokenizing")
    parser.add_argument("--no-loss-stop",action="store_true")
    args = parser.parse_args()
    run(*args.paths,body_only=args.body_only,no_loss_stop=args.no_loss_stop,expression_only=args.expression_only)
