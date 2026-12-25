"""Validate traces and evaluate an on-demand FP32 KV recheck offline."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sys

from precision_bank import plan, LIMIT, PREFIX, check, r
from audit_long_retry import trace, vocabulary
from audit_stride_retry import reference
from slie_cpp import slice_checks, slice_precision


def specification(task):
    mode,step,left,right,_ = task
    end = f"len({left})-{right}"
    bounds = {"head":":"+right,"tail":end+":","clip":":"+end,"drop":right+":"}
    repair = f" {left}[{bounds[mode]}:{step}]\n".encode()

    def oracle(n,k):
        selected = []
        for i in range(n):
            if {"head":i<k,"tail":i>=n-k,"drop":i>=k,"clip":i<n-k}[mode]:
                selected.append(i)
        return tuple(i for j,i in enumerate(selected) if j%step==0)

    def independent(n,k):
        return reference(task,n,k)

    for n in range(65):
        for k in range(n+1):
            check(oracle(n,k)==independent(n,k),"oracle disagreement")
    for fn in (oracle,independent):
        check(slice_checks.verify(left,right,repair,fn,limit=64).status=="pass","repair")
    return repair,oracle,independent


def audit(out):
    spec = plan()
    check(spec==r.read(out/"plan.json"),"plan drift")
    banks = {fmt:r.read(out/f"{fmt}.json") for fmt in spec["formats"]}
    pieces = vocabulary(r.BUILD/"slie",r.MODEL,{x[0] for bank in banks.values()
                        for item in bank for x in item["rows"]})
    lines = {}
    for fmt,bank in banks.items():
        lines[fmt] = []
        for item,size in zip(bank,spec["lengths"],strict=True):
            check(type(item["ns"]) is int and item["ns"]>0,"time")
            trace(item["rows"],pieces,size-PREFIX,PREFIX,limit=LIMIT,prefix=PREFIX)
            raw = b"".join(bytes.fromhex(x[1]) for x in item["rows"])
            first,sep,_ = raw.partition(b"\n")
            lines[fmt].append(first+sep)

    for i,task in enumerate(spec["tasks"]):
        repair,oracle,independent = specification(task)
        left,right = task[2:4]
        grades = {fmt:slice_checks.verify(left,right,bank[i],oracle,limit=64).status
                  for fmt,bank in lines.items()}
        results = {}
        for fmt in ("int4","int8"):
            calls = []

            def recheck():
                calls.append(i)
                return lines["fp32"][i]

            decision = slice_precision.screen(left,right,lines[fmt][i],repair,oracle,independent,recheck)
            check(calls==([i] if grades[fmt]=="wrong" else []),"recheck policy")
            if decision.witness:
                n,k,expected,got = decision.witness
                check(expected==independent(n,k) and got!=expected and all(
                    slice_checks.parse(left,right,lines[f][i])(n,k)==got for f in (fmt,"fp32")),
                    "invalid witness")
            results[fmt] = dict(**asdict(decision),recheck_ns=banks["fp32"][i]["ns"] if calls else 0)
        yield dict(index=i,grades=grades,results=results)


if __name__=="__main__":
    rows = list(audit(Path(sys.argv[1])))
    for row in rows:
        print(json.dumps(row))
    for fmt in ("int4","int8"):
        print(fmt,Counter((x["grades"][fmt],x["grades"]["fp32"],x["results"][fmt]["status"])
                          for x in rows),sum(x["results"][fmt]["recheck_ns"] for x in rows)/1e9,
              file=sys.stderr)
