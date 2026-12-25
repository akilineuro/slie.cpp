"""Recompute range quality, replay identities and retention gates from local raw results."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import chat_mixed as chat
from experiments import range_repair as trial
from experiments.audit_expression import check_recipe


def check_answer(row, start, length):
    # Cross-check the experiment's range construction via explicit offsets.
    try:
        value = json.loads(row["text"])
    except (ValueError, RecursionError):
        return False
    return (isinstance(value,list) and len(value)==length and
            all(type(x) is int and x==start+i for i,x in enumerate(value)))


def audit_stream(lines):
    header,*runs = lines
    count = header["requests"]
    if (count<64 or count%64 or [r["tiled"] for r in runs]!=[False,True,True,False]
            or not math.isfinite(header["rate"]) or header["rate"]<=0
            or header["group"]<1 or count%header["group"]):
        raise ValueError("invalid mixed trial")
    refs = trial.verified_witnesses(header)
    if len(header["reference"])!=32 or set(refs)!={(i,h) for i in range(16) for h in (True,False)}:
        raise ValueError("incomplete reference")
    def validate(row):
        if (type(row["hit"]) is not bool or type(row["case"]) is not int
                or row["correct"] is not check_answer(row,row["case"],8)
                or row["finish"] not in ("length","stop") or not 1<=row["tokens"]<=40
                or not all(math.isfinite(row[k]) for k in ("first","done","gap","lag"))
                or not 0<=row["lag"]<=row["first"]<=row["done"]
                or not 0<=row["gap"]<=row["done"]-row["first"]+1e-9):
            raise ValueError("invalid response")
    for ref in refs.values():
        validate(ref)
    for report in runs:
        rows = report["rows"]
        if len(rows)!=count:
            raise ValueError("incomplete stream")
        for i,row in enumerate(rows):
            validate(row)
            case,hit = i%16,(i+i//16)%4!=3
            if (row["case"],row["hit"])!=(case,hit):
                raise ValueError("changed order")
            ref = refs[case,hit]
            if hit and case in trial.TRAIN+trial.REPLAY and row["text"]!=ref["text"]:
                raise ValueError("witness did not reproduce")
            if (row["changed"] is not any(row[k]!=ref[k] for k in ("text","finish","tokens","prompt"))
                    or row["gain"] is not (row["correct"] and not ref["correct"])
                    or row["loss"] is not (ref["correct"] and not row["correct"])):
                raise ValueError("incorrect quality transition")
            if row["done"] + i//header["group"]*header["group"]/header["rate"] > report["elapsed"]+1e-8:
                raise ValueError("impossible completion time")
        if (not math.isfinite(report["elapsed"]) or report["responses_s"]!=count/report["elapsed"]
                or chat.summarize(rows)!=report["stats"]
                or report["hits"]!=chat.summarize([r for r in rows if r["hit"]])
                or report["misses"]!=chat.summarize([r for r in rows if not r["hit"]])
                or report["windows"]!=[chat.summarize(rows[i:i+32]) for i in range(0,count,32)]):
            raise ValueError("inconsistent summaries")


def score(base, candidate):
    groups = {}
    for (i,n,h),a,b in zip(trial.cases(),base,candidate,strict=True):
        for r in (a,b):
            if ((r["start"],r["length"],r["hit"])!=(i,n,h) or type(r["hit"]) is not bool
                    or r["finish"] not in ("length","stop")
                    or r["ok"] is not (r["finish"]=="stop" and check_answer(r,i,n))):
                raise ValueError("bad repair record")
        group = ("length"+str(n) if n!=8 else "new_starts" if i>=16 else
                 "train" if h and i in trial.TRAIN else "known")
        data = groups.setdefault(group,dict(count=0,before=0,after=0,gained=[],lost=[]))
        data["count"]+=1
        data["before"]+=a["ok"]
        data["after"]+=b["ok"]
        if a["ok"]!=b["ok"]:
            data["gained" if b["ok"] else "lost"].append([i,n,h])
    passed = (len(groups["train"]["gained"])==len(trial.TRAIN)
              and not any(g["lost"] for g in groups.values())
              and groups["new_starts"]["after"]>groups["new_starts"]["before"]
              and sum(groups[k]["after"]-groups[k]["before"] for k in ("length7","length9"))>0)
    return dict(passed=passed,groups=groups)


def audit(a):
    audit_stream([json.loads(line) for line in a.source.read_text().splitlines()])
    def read(name):
        return json.loads((a.out/(name+".json")).read_text())
    if read("protocol")!=trial.protocol():
        raise ValueError("different split or gate")
    data = trial.training_data(a)
    if data!=(a.out/"input.txt").read_bytes():
        raise ValueError("changed training data")
    with a.model.open("rb") as f:
        checkpoint = hashlib.file_digest(f,"sha256").hexdigest()
    stats = read("fit")
    check_recipe((a.out/"candidate.slie").read_bytes(),stats,checkpoint,data,5,True)
    trial.validate_fit(stats)
    reports = {b:score(read(b+"-base"),read(b+"-candidate")) for b in ("metal","cpu")}
    return dict(reports=reports,passed=all(r["passed"] for r in reports.values()))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    print(json.dumps(audit(parser.parse_args()),indent=2))
