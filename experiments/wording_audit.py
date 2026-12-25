"""Recompute semantic results, losses and evidence of operators interrupting argument names."""
import argparse
import re
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.wording_eval import BANKS,HEADS,groups,read,exp,summary,validate
from experiments.wording_readout import analyze


def interrupted(t,row):
    # A space-prefixed operator after a strict identifier prefix replaces the
    # remaining suffix. Count this surface pattern separately from proofs.
    stem = t.left.partition("_")[0]
    return stem!=t.left and bool(re.search(r"\b"+re.escape(stem)+r" [|&^]",row["line"]))


def audit(out):
    data=read(out,"protocol")
    validate(data)
    if read(out,"readout")!=analyze(out):
        raise ValueError("stale readout")
    report={}
    for backend in ("cpu","metal"):
        report[backend]={}
        prior={}
        for arm in HEADS:
            digest=exp.BASE
            if arm!="base":
                blob=(out/(arm+".slie")).read_bytes()
                digest=read(out,arm+"-fit")["stats"]["adapter_id"]
                if (blob[-32:].hex()!=digest or blob[24:56].hex()!=data["model"]
                        or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
                    raise ValueError("wrong head")
            saved=read(out,backend+"-"+arm)
            if (saved["adapter"]!=digest or saved["backend"]!=backend or saved["release"] is not False
                    or set(saved["report"])!=set(BANKS)):
                raise ValueError("wrong evaluation")
            totals={}
            for k in BANKS:
                entry=saved["report"][k]
                batch=groups()[k]
                actual=summary(batch,entry)
                if actual!=entry["metrics"]:
                    raise ValueError("score mismatch")
                passed=set(actual["passed"])
                if arm=="base":
                    prior[k]=passed
                totals[k]=dict(correct=len(passed),triples=actual["triples"],unknown=len(actual["unknown"]),
                    wrong=len(actual["wrong"]),wins=sorted(passed-prior[k]),losses=sorted(prior[k]-passed),
                    interrupted=sum(interrupted(t,entry["rows"][t.name]) for t in batch))
            report[backend][arm]=totals
            print(backend,arm,{k:sum(v[k] for label,v in totals.items() if label!="control")
                  for k in ("correct","triples","wrong","unknown","interrupted")},
                  "arithmetic",totals["control"]["correct"],"losses",sum(len(v["losses"]) for v in totals.values()))
    return dict(report=report,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    result=audit(args.out)
    if args.verify:
        if read(args.out,"results")!=result:
            raise ValueError("audit mismatch")
    else:
        exp.save(args.out/"results.json",result)
