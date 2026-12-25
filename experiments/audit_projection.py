"""Check paired operator evidence and recompute both decisions without inference."""
import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

if __package__:
    from .operator_projection import BANKS, POLICY, REPLAY, gate
else:
    from operator_projection import BANKS, POLICY, REPLAY, gate


def audit(directory):
    config = json.loads((directory/"protocol.json").read_text())
    report = json.loads((directory/"results.json").read_text())
    conditions = ["replay", "projection"]
    banks = {name: {k:list(map(asdict, v)) for k,v in s.items()} for name,s in BANKS.items()}
    if (config != dict(policy=POLICY, epochs=24, seed=42, backend="cpu-q8-fp32",
                       replay=list(map(asdict, REPLAY)), conditions=conditions, banks=banks)
            or set(report["conditions"]) != set(conditions)):
        raise ValueError("protocol mismatch")
    base, decisions = {}, {}
    for name in conditions:
        item = report["conditions"][name]
        train = item["training"]
        data = (directory/(name+".slie")).read_bytes()
        if (len(data)!=152+16*(896+151936) or data[:8]!=b"SLIEOUT1"
                or hashlib.sha256(data[:-32]).digest()!=data[-32:]
                or train["adapter_id"]!=data[-32:].hex() or train["recipe_id"]!=data[56:88].hex()
                or train["parent_id"]!=data[88:120].hex() or data[88:120]!=bytes(32)
                or item["base_sha256"]!=data[24:56].hex()
                or item["base_sha256"]!=report["conditions"]["replay"]["base_sha256"]):
            raise ValueError("artifact mismatch")
        repairs = report["repairs"]
        if (int(train["examples"])!=len(repairs)+len(REPLAY)
                or int(train["targets"])!=len(repairs)+(len(REPLAY) if name=="replay" else 0)
                or int(train["steps"])!=config["epochs"]
                or not 0<=float(train["training_nll"])<float(train["initial_nll"])<math.inf):
            raise ValueError("training mismatch")
        if set(item["banks"])!=set(BANKS):
            raise ValueError("missing evaluation")
        passed = True
        for label, fixtures in BANKS.items():
            bank = item["banks"][label]
            rows = bank["measurements"]
            summary, failures = gate(rows, fixtures)
            if (not summary or bank["summary"]!=summary or bank["failures"]!=failures
                    or repairs!=[r["case"] for r in rows["train"] if not r["base"]["ok"]]
                    or rows["train"]!=item["banks"]["original"]["measurements"]["train"]):
                raise ValueError("invalid evaluation")
            passed &= not failures
            for split in rows.values():
                for row in split:
                    if base.setdefault(row["case"],row["base"])!=row["base"]:
                        raise ValueError("inconsistent frozen prediction")
        if [r["case"] for r in item["anchors"]]!=[c.name for c in REPLAY]:
            raise ValueError("missing replay predictions")
        for row in item["anchors"]:
            if base.setdefault(row["case"],row["base"])!=row["base"]:
                raise ValueError("inconsistent replay baseline")
            if name=="projection":
                old, new = row["base"], row["candidate"]
                if (old["prediction"]!=new["prediction"]
                        or not abs(old["nll"]-new["nll"])<=2e-5
                        or not 0<=float(train["max_protected_logit_drift"])<=1e-5
                        or int(train["protected_targets"])!=len(REPLAY)):
                    raise ValueError("protected replay drift")
        decisions[name] = "offline checks passed" if passed else "reject"
        if item["decision"]!=decisions[name]:
            raise ValueError("decision mismatch")
    return decisions


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    print(audit(parser.parse_args().directory))
