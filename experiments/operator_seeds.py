"""Fixed-budget paired replay trial on synthetic prompts. Never stages a model."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

if __package__:
    from .operator_projection import BANKS, Case, TRAIN, REPLAY, POLICY, probes, gate
    from .operator_trial import verify
else:
    from operator_projection import BANKS, Case, TRAIN, REPLAY, POLICY, probes, gate
    from operator_trial import verify

SEEDS = (42, 101, 211, 307)
EPOCHS = (4, 24)
SETS = {**BANKS, "new": {
    "train": TRAIN,
    "held_out": [Case(name, "prev", "curr", "^") for name in (
        "toggle_positions", "bits_that_changed", "xor_flags", "flag_transitions",
        "find_differing_bits", "bits_in_one_mask_only")],
    "retention": [Case(name, "p", "q", op) for name,op in (
        ("add_two", "+"), ("sum_pair", "+"), ("subtract_two", "-"),
        ("arithmetic_difference", "-"), ("multiply_numbers", "*"), ("product_of_two", "*"),
        ("bit_intersection", "&"), ("intersect_masks", "&"), ("flags_union", "|"), ("union_masks", "|"))]
}}
CASES = TRAIN + REPLAY + [c for bank in SETS.values() for k in ("held_out","retention") for c in bank[k]]
JOBS = {f"s{s}-e{e}":(s,e) for i,s in enumerate(SEEDS) for e in (EPOCHS if i%2==0 else EPOCHS[::-1])}


def protocol():
    if len(set(c.prefix for c in CASES))!=len(CASES) or len(set(c.name for c in CASES))!=len(CASES):
        raise ValueError("case overlap")
    return dict(policy=POLICY, backend="cpu-q8-fp32", jobs={k:list(v) for k,v in JOBS.items()},
                replay=list(map(asdict,REPLAY)),
                banks={k:{s:list(map(asdict,v)) for s,v in b.items()} for k,b in SETS.items()})


def parse_table(text, ids, labels, cases=CASES):
    table = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    if (len(ids)!=len(cases) or len(table)!=len(cases)*len(labels)
            or len(set(labels))!=len(labels) or not labels or labels[0]!="base"):
        raise ValueError("incomplete or duplicate results")
    records = {label:{} for label in labels}
    for index,row in enumerate(table):
        i,h = divmod(index,len(labels))
        if int(row["row"])!=i or row["adapter"]!=labels[h] or int(row["target"])!=ids[i][-1]:
            raise ValueError("unexpected comparison row")
        piece = bytes.fromhex(row["piece_hex"]).decode(errors="replace")
        nll = float(row["nll"])
        if not math.isfinite(nll) or nll<0:
            raise ValueError("invalid score")
        c = cases[i]
        records[labels[h]][c.name] = dict(prediction=piece,ok=verify(c,piece),nll=nll)
    return records


def decisions(records, digests):
    result = {}
    for name,digest in digests.items():
        banks = {}
        for key,bank in SETS.items():
            rows = {split:[dict(case=c.name,base=records["base"][c.name],candidate=records[digest][c.name])
                           for c in cases] for split,cases in bank.items()}
            summary, failures = gate(rows,bank)
            if not summary:
                raise ValueError(failures)
            banks[key] = dict(summary=summary,failures=failures)
        result[name] = dict(banks=banks,passed=all(not b["failures"] for b in banks.values()))
    return result


def save(path, data):
    with path.open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)


def run(directory, model, build):
    save(directory/"protocol.json",protocol())
    encode, measure = probes(model, build)
    encoded = {c:encode(c) for c in TRAIN+REPLAY}
    initial = {c:measure(c,encoded[c]) for c in TRAIN}
    failures = [c for c in TRAIN if not initial[c]["ok"]]
    if len(failures)<POLICY["min_failures"]:
        raise ValueError("insufficient reproducible failures")
    payload = "".join(" ".join(map(str,encoded[c]))+"\n" for c in failures+REPLAY).encode()
    training, digests, paths = {}, {}, []
    for name,(seed,epochs) in JOBS.items():
        path = directory/(name+".slie")
        start = time.monotonic()
        output = subprocess.check_output([build/"slie-fit",model,path,"--epochs",str(epochs),"--seed",str(seed)],
                                         input=payload,timeout=300)
        stats = dict(line.split("\t") for line in output.decode().splitlines())
        stats["seconds"] = time.monotonic()-start
        if int(stats["seed"])!=seed or int(stats["steps"])!=epochs or stats["parent_id"]!="0"*64:
            raise ValueError("incomplete fit")
        training[name] = stats
        digests[name] = stats["adapter_id"]
        paths.append(path)
        print(name,stats["adapter_id"],flush=True)
    save(directory/"training.json",training)
    ids = [(encoded[c] if c in encoded else encode(c))[1:] for c in CASES]
    inputs = "".join(" ".join(map(str,row))+"\n" for row in ids)
    start = time.monotonic()
    table = subprocess.check_output([build/"slie","compare-heads",model,*paths],text=True,input=inputs,timeout=300)
    elapsed = time.monotonic()-start
    records = parse_table(table,ids,["base",*digests.values()])
    for c in TRAIN:
        if records["base"][c.name]!=initial[c]:
            raise ValueError("inconsistent training baseline")
    for name,path in zip(JOBS,paths):
        data = path.read_bytes()
        if hashlib.sha256(data[:-32]).digest()!=data[-32:] or data[-32:].hex()!=digests[name]:
            raise ValueError("changed adapter")
    results = decisions(records,digests)
    save(directory/"results.json",dict(seconds=elapsed,records=records,results=results,
                                      repairs=[c.name for c in failures]))
    for name,item in results.items():
        print(name,item["passed"],[(k,v["summary"]["held_out"]["candidate"],v["summary"]["retention"]["losses"])
                                   for k,v in item["banks"].items()])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    Path("runs").mkdir(exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="seeds-",dir="runs"))
    print(directory,flush=True)
    run(directory,args.model,args.build)
