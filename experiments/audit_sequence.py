"""Independent bitwise grammar with exhaustive four-bit inputs for saved sequence trials."""
import argparse
import json
import operator
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import sequence_margin as trial

OPS={"&":operator.and_,"|":operator.or_,"^":operator.xor}
PREC={"|":1,"^":2,"&":3}


def compile_ops(t,text):
    if not isinstance(text,str) or len(text)>256:
        return None
    parts=re.findall(r"[a-z_]+|[^ \t]",text)
    stack=[]
    pos=0

    def read(level=1):
        nonlocal pos
        token=parts[pos]
        pos+=1
        if token in (t.left,t.right):
            stack.append(token)
        elif token=="~":
            read(4)
            stack.append("~")
        elif token=="(":
            read()
            if parts[pos]!=")":
                raise ValueError
            pos+=1
        else:
            raise ValueError
        while pos<len(parts) and PREC.get(parts[pos],0)>=level:
            symbol=parts[pos]
            pos+=1
            read(PREC[symbol]+1)
            stack.append(symbol)
    try:
        read()
    except (ValueError,IndexError):
        return None
    return stack if pos==len(parts) else None


def evaluate(t,program,x,y):
    values=[]
    for sym in program:
        if sym in OPS:
            b=values.pop()
            values[-1]=OPS[sym](values[-1],b)
        elif sym=="~":
            values[-1]=~values[-1]
        else:
            values.append(x if sym==t.left else y)
    return values[0]


def check(t,row):
    if not row["ended"]:
        return "unfinished"
    program=compile_ops(t,row["line"])
    if program is None:
        return "unsupported"
    return "correct" if all(evaluate(t,program,x,y)==OPS[t.target](x,y)
                            for x in range(16) for y in range(16)) else "wrong"


def audit(root):
    def read(k):
        return json.loads((root/(k+".json")).read_text())
    raw=read("training")
    selected=trial.select(raw)
    if selected!=read("witnesses"):
        raise ValueError("selection mismatch")
    for group in selected.values():
        for n,witnesses in group.items():
            t=trial.BY_NAME[n]
            for mode,w in witnesses.items():
                row=raw[mode][n]
                x,y=w["x"],w["y"]
                got=evaluate(t,compile_ops(t,row["line"]),x,y)
                if not (row["ended"] and got&1==w["got_bit"]!=w["expected_bit"]==OPS[t.target](x,y)):
                    raise ValueError("invalid witness "+n)
    outputs={b:read(b) for b in ("cpu","metal")}
    result=trial.judge(outputs,read("scores"),selected)
    if result!=read("results"):
        raise ValueError("summary mismatch")
    count=0
    for b,versions in outputs.items():
        correct={}
        for k,rows in versions.items():
            correct[k]=set()
            for n,row in rows.items():
                t=trial.BY_NAME[n]
                if isinstance(t,trial.exp.Expression):
                    status=check(t,row)
                    if status!=trial.classify(t,row)["status"]:
                        raise ValueError("inconsistent semantics "+n)
                    ok=status=="correct"
                    count+=1
                else:
                    ok=row["ok"]
                if ok:
                    correct[k].add(n)
        a,c=correct["base"],correct["sequence"]
        change=result["summary"][b]["change"]
        if change["wins"]!=sorted(c-a) or change["losses"]!=sorted(a-c):
            raise ValueError("retention report")
        print(b,len(a),len(c),"wins",len(c-a),"losses",sorted(a-c))
    print("verified",count,"expression classifications and 16 failure witnesses")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    audit(parser.parse_args().root)
