"""Recompute multi-token likelihoods and check adapter lineage and decisions."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import subprocess
if __package__:
    from .run_alignment import BASE, EPOCHS, SPLITS, compare, protocol
else:
    from run_alignment import BASE, EPOCHS, SPLITS, compare, protocol


def lines(rows):
    return "".join(" ".join(map(str,row))+"\n" for row in rows)


def check_scores(text,ids,digests):
    rows = iter(csv.DictReader(io.StringIO(text),delimiter="\t"))
    result = {label:[] for label in digests}
    for i,(start,*tokens) in enumerate(ids):
        losses = {label:[] for label in digests}
        for pos in range(start,len(tokens)):
            for label,digest in digests.items():
                row = next(rows,None)
                if (row is None or int(row["row"])!=i or int(row["position"])!=pos
                        or row["adapter"]!=digest or int(row["target"])!=tokens[pos]):
                    raise ValueError("invalid score order, target or identity")
                loss = float(row["nll"])
                if not math.isfinite(loss) or loss<0:
                    raise ValueError("invalid NLL")
                losses[label].append(loss)
        for label,values in losses.items():
            result[label].append(statistics.fmean(values))
    if next(rows,None) is not None:
        raise ValueError("extra score")
    return result


def witness(task,line):
    # A failed grammar check by itself does not prove arithmetic failure.
    import ast
    if __package__:
        from .alignment import DOMAIN, arithmetic, oracle
    else:
        from alignment import DOMAIN, arithmetic, oracle
    if task.kind!="up":
        raise ValueError("expected an alignment repair")
    # The frozen model also emitted this specific out-of-grammar expression.
    # Use a known implementation for that exact string only.
    rounded = line.strip()==f"round({task.x} / {task.y}) * {task.y}"
    tree = ast.parse(line.strip(),mode="eval")
    for n,k in DOMAIN:
        actual = round(n/k)*k if rounded else arithmetic(tree.body,{task.x:n,task.y:k})
        expected = oracle(task.kind,n,k)
        if actual!=expected:
            return n,k,actual,expected
    raise ValueError("unproven training failure")


def audit(directory,model,cli):
    def read(name):
        return json.loads((directory/(name+".json")).read_text())
    with model.open("rb") as f:
        digest = hashlib.file_digest(f,"sha256").hexdigest()
    expected = json.loads(json.dumps(dict(**protocol(),model_sha256=digest)))
    newline = read("protocol").get("fit_suffix")=="\n"
    if newline:
        expected["fit_suffix"]="\n"
    if read("protocol")!=expected:
        raise ValueError("protocol mismatch")
    tasks = sum(SPLITS.values(),[])
    ids = read("ids")
    def encode(text):
        return list(map(int,subprocess.check_output([cli,"tokenize",model,text],timeout=60).split()))
    for t in tasks:
        prefix,full = encode(t.prompt),encode(t.prompt+t.answer)
        if ids[t.name]!=[len(prefix),*full] or full[:len(prefix)]!=prefix:
            raise ValueError("wrong target boundary")
    base = read("base-generation")
    failed = [t for t in SPLITS["train"] if not base[t.name]["ok"]]
    for t in failed:
        if not base[t.name]["ended"]:
            raise ValueError("incomplete original expression")
        print(t.name,witness(t,base[t.name]["line"]),flush=True)
    replay = SPLITS["replay"]
    training = ids
    if newline:
        training = read("training-ids")
        for t in SPLITS["train"]+replay:
            full = encode(t.prompt+t.answer+"\n")
            if full[:-1]!=ids[t.name][1:] or training[t.name]!=[ids[t.name][0],*full]:
                raise ValueError("wrong training line boundary")
    payload = lines(training[t.name] for t in failed+replay)
    digests = {"base":"base"}
    paths = []
    for label in expected["conditions"][1:]:
        path = directory/(label+".slie")
        paths.append(path)
        data = path.read_bytes()
        recipe = f"slie-fit-v1/q8/fp32/r4/a4/seed42/lr0.05/clip1/epochs{EPOCHS}\n"
        if label=="protected":
            recipe = f"project-v1/{len(replay)}/"+recipe
        fingerprint = hashlib.sha256((recipe+payload).encode()).hexdigest()
        meta = read(label+"-fit")
        if (data[:8]!=b"SLIEOUT1" or data[24:56].hex()!=digest or data[56:88].hex()!=fingerprint
                or meta["recipe_id"]!=fingerprint or data[88:120].hex()!=BASE or meta["parent_id"]!=BASE
                or data[-32:]!=hashlib.sha256(data[:-32]).digest() or data[-32:].hex()!=meta["adapter_id"]
                or int(meta["examples"])!=len(failed+replay) or int(meta["steps"])!=EPOCHS):
            raise ValueError("changed recipe or artifact")
        counts = [len(training[t.name])-training[t.name][0]-1 for t in failed+replay]
        anchors = sum(counts[len(failed):]) if label=="protected" else 0
        if (int(meta["targets"])!=sum(counts)-anchors
                or int(meta.get("protected_targets",0))!=anchors
                or not 0<=float(meta["training_nll"])<float(meta["initial_nll"])<math.inf
                or (anchors and not 0<=float(meta["max_protected_logit_drift"])<=1e-5)):
            raise ValueError("invalid training statistics")
        digests[label] = meta["adapter_id"]
    inputs = [ids[t.name] for t in tasks]
    raw = subprocess.check_output([cli,"compare-sequences",model,*paths],input=lines(inputs),
                                  text=True,timeout=600)
    scores = check_scores(raw,inputs,digests)
    print(sum(len(r)-1-r[0] for r in inputs),"positions per condition",flush=True)
    for label,values in scores.items():
        measured,generated = read(label),read(label+"-generation")
        if set(measured)!=set(generated) or set(measured)!={t.name for t in tasks}:
            raise ValueError("incorrect case coverage")
        for t,loss in zip(tasks,values,strict=True):
            row = measured[t.name]
            if row!=dict(**generated[t.name],nll=row["nll"]) or not math.isclose(
                    row["nll"],loss,rel_tol=1e-6,abs_tol=1e-6):
                raise ValueError("generation or likelihood mismatch "+t.name)
        if label!="base" and compare(read("base"),measured)!=read(label+"-decision"):
            raise ValueError("incorrect decision")
    print("Verified protocol, token boundaries, recipes, scores and decisions")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--cli",type=Path,default=Path("build/slie"))
    args = p.parse_args()
    audit(args.directory,args.model,args.cli)
