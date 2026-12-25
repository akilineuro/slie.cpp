"""Independent position oracle for fresh first-line retries."""
import json
from pathlib import Path
import sys

from stride_retry import plan,tasks,examples,r,check,ARMS
from stride_residual import vocabulary,decode
from slie_cpp import slice_checks


def reference(task,n,k):
    mode,step,*_ = task
    start = {"head":0,"tail":n-k,"drop":k,"clip":0}[mode]
    end = {"head":k,"tail":n,"drop":n,"clip":n-k}[mode]
    return tuple(range(start,end,step))


def assess(task,raw):
    try:
        apply = slice_checks.parse(*task[2:4],raw)
    except ValueError:
        return "unsupported"
    for n,k,want in examples(task):
        check(want==reference(task,n,k),"example mismatch")
        try:
            if apply(n,k)!=want:
                return "wrong"
        except (ValueError,ZeroDivisionError):
            return "wrong"
    return "match"


def grade(task,raw):
    return slice_checks.verify(*task[2:4],raw,lambda n,k:reference(task,n,k),limit=64).status=="pass"


def audit(root):
    check(plan()==r.read(root/"plan.json"),"plan mismatch")
    rows = list(tasks())
    base = r.read(root/"base.json")
    for seed in ARMS:
        child = r.read(root/f"{seed}-all.json")
        retries = r.read(root/f"{seed}-retry.json")
        pieces = vocabulary(r.BUILD/"slie",r.MODEL,{v for seq in base+child for v,_,_ in seq})
        old,new = [[decode(seq,pieces) for seq in bank] for bank in (base,child)]
        expected = [i for i,t in enumerate(rows) if assess(t,old[i])=="wrong"]
        check(len(base)==len(child)==96 and expected==[i for i,_,_ in retries],"retry coverage")
        mixed = old.copy()
        changes = []
        for i,seq,line in retries:
            check(type(i) is int and seq==child[i],"retry drift")
            match = assess(rows[i],new[i])=="match"
            check(line==((new[i].partition(b"\n")[0]+b"\n").hex() if match else None),"selection mismatch")
            if match:
                mixed[i] = bytes.fromhex(line)
                changes.append(i)
        before,after,selected = [{i for i,t in enumerate(rows) if grade(t,bank[i])}
                                for bank in (old,new,mixed)]
        wrong = sorted(set(changes)-selected)
        check(not before-selected,"lost base answer")
        print(json.dumps(dict(seed=seed,base=len(before),child=len(after),lost=len(before-after),
                              checked=len(selected),gained=sorted(selected-before),incorrect=wrong,
                              passed=bool(selected-before) and not wrong,base_tokens=sum(map(len,base)),
                              retry_tokens=sum(len(seq) for _,seq,_ in retries),retries=len(retries))))


if __name__=="__main__":
    audit(Path(sys.argv[1]))
