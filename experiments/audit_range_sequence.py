"""Validate the second candidate and gate it against the entire success history."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_sequence as trial
from experiments.audit_ranges import audit, check_answer


def results(rows, tests):
    flags = {}
    for row,case in zip(rows,tests,strict=True):
        key = row["start"],row["length"],row["hit"]
        if (key!=case or key in flags or type(key[2]) is not bool
                or row["finish"] not in ("stop","length")):
            raise ValueError("unexpected answer order, duplication or finish")
        flags[key] = row["finish"]=="stop" and check_answer(row,*key[:2])
        if flags[key] is not row["ok"]:
            raise ValueError("incorrect label")
    return {k for k,v in flags.items() if v}


def judge(base, previous, history, unseen, candidate):
    train = {(i,8,True) for i in trial.r.TRAIN}
    dropped = (base|previous)-history
    lost = unseen-candidate
    gains = candidate-unseen
    starts = {c for c in gains if c[0]>=32}
    lengths = {c for c in gains if c[1] in (6,10)}
    return dict(passed=bool(not dropped and not lost and train<=history and starts and lengths),
                history=len(history),required=len(base|previous),dropped=sorted(dropped),
                missed_training=sorted(train-history),before=len(unseen),after=len(candidate),
                gained=sorted(gains),lost=sorted(lost))


def check_fit(a):
    data = trial.encode(a)
    if data != (a.dest/"input.txt").read_bytes():
        raise ValueError("input differs from protected and training cases")
    stats = json.loads((a.dest/"fit.json").read_text())
    raw = (a.dest/"candidate.slie").read_bytes()
    recipe = b"project-v1/4/dual-q8-float-v1/positive-v1/sequence-margin-v1/gap0.25/guard1/sweeps1024\n"
    key = hashlib.sha256(recipe+data).hexdigest()
    if stats.get("active_qr")=="1":
        version = 2 if int(stats.get("max_qr_passes",32))>32 else 1
        key = hashlib.sha256(f"active-qr-v{version}/{key}".encode()).hexdigest()
    with a.model.open("rb") as stream:
        checkpoint = hashlib.file_digest(stream,"sha256").digest()
    if (raw[:8]!=b"SLIEPOS2" or raw[24:56]!=checkpoint or raw[56:88].hex()!=key
            or raw[88:120]!=bytes(32) or stats["recipe_id"]!=key or stats["parent_id"]!=trial.r.ROOT
            or raw[-32:]!=hashlib.sha256(raw[:-32]).digest() or raw[-32:].hex()!=stats["adapter_id"]
            or stats["sequence_rank"]!="2" or int.from_bytes(raw[16:20],"little")!=2
            or stats["targets"]!="180" or stats["guarded_targets"]!="242" or stats["protected_targets"]!="242"
            or float(stats["max_protected_logit_drift"])!=0 or not .99999<=float(stats["min_guard_margin"])<math.inf
            or not 0<=float(stats["training_nll"])<float(stats["initial_nll"])<math.inf):
        raise ValueError("invalid candidate or fit summary")


def verify(a):
    audit(a)
    check_fit(a)
    if json.loads((a.dest/"design.json").read_text())!=trial.design():
        raise ValueError("changed protocol")
    known = trial.r.cases()
    new = trial.fresh()
    if set(known)&set(new) or len(set(new))!=48:
        raise ValueError("fixture overlap")
    reports = {}
    for backend in ("cpu","metal"):
        def load(folder, label, cases):
            return results(json.loads((folder/f"{backend}-{label}.json").read_text()), cases)
        reports[backend] = judge(load(a.out,"base",known),load(a.out,"candidate",known),
                                 load(a.dest,"history",known),load(a.dest,"base",new),
                                 load(a.dest,"candidate",new))
    return dict(reports=reports,passed=all(r["passed"] for r in reports.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    print(json.dumps(verify(parser.parse_args()),indent=2))
