"""Check saved rectified-margin provenance, CPU scores, serving output and retention."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.operator_positive import (BANKS, NEW, OPTIONS, TESTS, TRAIN, REPLAY, assess,
                                           compare_artifacts, plan, probes, verify)


def summarize(predictions):
    if set(predictions)!={"base",*OPTIONS} or any(
            set(answers)!={c.name for c in TESTS} for answers in predictions.values()):
        raise ValueError("incomplete serving output")
    for c in TESTS:
        base,signed,positive = (predictions[k][c.name] for k in ("base","signed","positive"))
        if positive not in (base,signed) or (c.target=="^" and
                (verify(c,base) or verify(c,signed)) and not verify(c,positive)):
            raise ValueError("rectification mismatch on "+c.name)
    subsets = {"train":TRAIN}
    for key in ("held_out","retention"):
        subsets[key] = [c for bank in BANKS.values() for c in bank[key]]
        subsets["fresh_"+key] = [c for bank in NEW.values() for c in bank[key]]
    results = {}
    for group,cases in subsets.items():
        def good(label):
            return {c.name for c in cases if verify(c,predictions[label][c.name])}
        base = good("base")
        results[group] = dict(count=len(cases),base=len(base))
        for name in OPTIONS:
            ok = good(name)
            results[group][name] = dict(correct=len(ok),wins=sorted(ok-base),losses=sorted(base-ok))
    return results


def audit(directory,model,build,metal,float_replay=False):
    def load(name):
        return json.loads((directory/(name+".json")).read_text())
    if load("protocol")!=plan():
        raise ValueError("protocol mismatch")
    training = load("training")
    signed,positive = [(directory/(label+".slie")).read_bytes() for label in OPTIONS]
    compare_artifacts(signed,positive)
    with model.open("rb") as f:
        if hashlib.file_digest(f,"sha256").digest()!=signed[24:56]:
            raise ValueError("wrong model")
    rows = load("measurements")["rows"]
    base = rows["base"]
    failed = [c for c in TRAIN if not base[c.name]["ok"]]
    fixed = REPLAY+[c for c in TRAIN if c not in failed]
    encode,_ = probes(model,build)
    payload = "".join(" ".join(map(str,encode(c)))+"\n" for c in failed+fixed).encode()
    if (directory/"input.txt").read_bytes()!=payload or len(failed)<2:
        raise ValueError("training input mismatch")
    target = encode(failed[0])[-1]
    labels = {"base":"base"}
    for name,raw in zip(OPTIONS,(signed,positive)):
        header = f"project-v1/{len(fixed)}/"+("positive-v1/" if name=="positive" else "")
        recipe = (header+"margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n").encode()
        stats = training[name]
        if (hashlib.sha256(recipe+payload).digest()!=raw[56:88] or stats["recipe_id"]!=raw[56:88].hex()
                or stats["adapter_id"]!=raw[-32:].hex() or stats["parent_id"]!="0"*64
                or int(stats["margin_target"])!=target or int(stats["protected_targets"])!=len(fixed)
                or not 0<=float(stats["max_protected_logit_drift"])<=1e-5):
            raise ValueError("training provenance mismatch")
        labels[name] = stats["adapter_id"]
    h,v,r,a = struct.unpack_from("<IIIf",positive,8)
    if (h,v,r,a)!=(896,151936,1,1.) or len(positive)!=152+4*(h+v):
        raise ValueError("wrong Qwen adapter shape")
    b = struct.unpack_from("<151936f",positive,120+4*h)
    if b[target]!=1. or b.count(0.)!=v-1:
        raise ValueError("not a single-token edit")
    decisions = {k:assess(base,rows[labels[k]],BANKS) for k in OPTIONS}
    if decisions!=load("decisions"):
        raise ValueError("wrong bank decisions")
    cpu = load("cpu")
    for c in TESTS:
        for name,label in labels.items():
            record = rows[label][c.name]
            if record["prediction"]!=cpu[name][c.name] or verify(c,record["prediction"])!=record["ok"]:
                raise ValueError("wrong serving output")
        # Rectification preserves the larger target-token logit. With only
        # that row edited, the oracle NLL must equal one endpoint.
        endpoints = [rows[labels[k]][c.name]["nll"] for k in ("base","signed")]
        expected = (min if c.target=="^" else max)(endpoints)
        if abs(rows[labels["positive"]][c.name]["nll"]-expected)>1e-10:
            raise ValueError("wrong score on "+c.name)
    report = {"cpu":summarize(cpu)}
    if metal:
        gpu = load("metal")
        report["metal"] = summarize(gpu)
        report["backend_disagreements"] = {k:sum(cpu[k][c.name]!=gpu[k][c.name] for c in TESTS)
                                             for k in labels}
    if float_replay:
        floating = load("float")
        report["float"] = summarize(floating)
        if metal:
            report["float_metal_disagreements"] = {
                k:sum(floating[k][c.name]!=gpu[k][c.name] for c in TESTS) for k in labels}
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    parser.add_argument("--metal",action="store_true")
    parser.add_argument("--float-replay",action="store_true")
    args = parser.parse_args()
    print(json.dumps(audit(args.directory,args.model,args.build,args.metal,args.float_replay),indent=2))
