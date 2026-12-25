"""Matched diagnostic on the rejected adapter. Cross two wordings with integer annotations."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
from collections import Counter
import statistics

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import confirm_feedback as old
from experiments.contract_transfer import RULES
from experiments.mask_failures import diagnose

exp=old.exp
read=old.trial.read
CONDITIONS=("step","step_int","mask","mask_int")


@dataclass(frozen=True)
class Pair(exp.Expression):
    condition:str
    function:str

    @property
    def prompt(self):
        if self.condition not in CONDITIONS:
            raise ValueError("unknown condition")
        if self.condition.startswith("step"):
            doc=f"Set each output bit to one if {old.CONDITIONS[self.target]}, otherwise zero. Return the integer."
        else:
            doc=f"Return the integer mask of bits set in {RULES[self.target]}."
        if self.condition.endswith("_int"):
            header=f"def {self.function}({self.left}: int, {self.right}: int) -> int:"
        else:
            header=f"def {self.function}({self.left}, {self.right}):"
        return f'{header}\n    """{doc}"""\n    return'

    @property
    def prefix(self):
        return self.prompt+" "+self.left


def paired(t,c):
    return Pair(c+"__"+t.name,t.left,t.right,t.target,c,t.name)


ORIGINAL=[t for g,group in old.GROUPS.items() if not g.startswith("bare") for t in group]
GROUPS={c:[paired(t,c) for t in ORIGINAL] for c in CONDITIONS}
ALL=sum(GROUPS.values(),[])


def verify(t,row):
    if (type(row["ended"]) is not bool or type(row["tokens"]) is not int
            or not 1<=row["tokens"]<=exp.LIMIT or row["ok"] is not (row["ended"] and exp.check_line(t,row["line"]))):
        raise ValueError("invalid row")
    status=old.check(t,row)
    if status!=old.classify(t,row)["status"]:
        raise ValueError("inconsistent semantic checks")
    diagnostic=diagnose(t,row)
    if diagnostic and status=="correct":
        raise ValueError("conflicting verifier")
    return diagnostic["reason"] if diagnostic else status


def summarize(rows):
    if set(rows)!={"base","targeted"} or any(set(v)!={t.name for t in ALL} for v in rows.values()):
        raise ValueError("incomplete grid")
    reports={}
    for k,lines in rows.items():
        data={}
        for c,group in GROUPS.items():
            data[c]={}
            for label,op in (("xor","^"),("controls","&|")):
                status={t.function:verify(t,lines[t.name]) for t in group if t.target in op}
                data[c][label]=dict(correct=sorted(n for n,s in status.items() if s=="correct"),
                                   outcomes=dict(Counter(status.values())))
        reports[k]=data
    changes={}
    for c in CONDITIONS:
        changes[c]={}
        for label in ("xor","controls"):
            a,b=(set(reports[k][c][label]["correct"]) for k in ("base","targeted"))
            changes[c][label]=dict(gains=sorted(b-a),losses=sorted(a-b))
    return dict(conditions=reports,adapter_changes=changes)


def run(source,confirmation,model,build,out):
    old.validate()
    prior=read(confirmation,"protocol")
    digest=read(source,"fit")["adapter_id"]
    if (prior["adapter"]!=digest or prior["model"]!=exp.protocol(model)["model"]
            or len(set(t.prompt for t in ALL))!=128
            or any(t.prompt!=u.prompt for t,u in zip(GROUPS["step"],ORIGINAL,strict=True))):
        raise ValueError("wrong input")
    exp.save(out/"protocol.json",dict(adapter=digest,model=prior["model"],confirmation=confirmation.name,
        tasks=[dict(name=t.name,prompt=t.prompt,oracle=t.target) for t in ALL]))
    heads={"targeted":(source/"sequence.slie",digest)}
    results={}
    for backend in ("metal","cpu"):
        rows=exp.evaluate(model,backend,heads,False,ALL)
        previous=read(confirmation,backend)
        if any(v[t.name]!=previous[k][t.function] for t in GROUPS["step"] for k,v in rows.items()):
            raise ValueError("confirmation did not reproduce")
        exp.save(out/(backend+".json"),rows)
        results[backend]=summarize(rows)
        print(backend,"done",flush=True)
    scores=exp.score(model,build,heads,ALL)
    if any(v[t.name]!=read(confirmation,"scores")[k][t.function] for t in GROUPS["step"] for k,v in scores.items()):
        raise ValueError("scoring changed")
    exp.save(out/"scores.json",scores)
    results["xor_loss_gains"]={c:statistics.fmean(scores["base"][t.name]-scores["targeted"][t.name]
                                      for t in group if t.target=="^") for c,group in GROUPS.items()}
    exp.save(out/"results.json",results)
    print(results["xor_loss_gains"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("confirmation",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args=parser.parse_args()
    out=Path(tempfile.mkdtemp(dir="runs",prefix="paired-contracts-"))
    print(out,flush=True)
    run(args.source,args.confirmation,args.model,args.build,out)
