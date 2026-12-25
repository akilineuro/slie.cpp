"""Compare CPU teacher-forced NLL on held-out and retention targets for saved stages."""
from collections import defaultdict
import json
import math
from pathlib import Path
import subprocess
import sys

from audit_replay_cycles import audit, artifact, trial, check, t
from replay_cycles import BUILD, MODEL

BANKS=("fresh","retain")


def encode(tasks):
    raw="".join(s.encode().hex()+"\n" for q,n in tasks for s in (q,q+f" {n}\n"))
    lines=subprocess.check_output([BUILD/"slie","tokenize-batch",MODEL],input=raw,text=True,timeout=60)
    rows=[list(map(int,s.split())) for s in lines.splitlines()]
    check(len(rows)==2*len(tasks),"missing tokens")
    result=[]
    for q,full in zip(rows[::2],rows[1::2],strict=True):
        check(q and full[:len(q)]==q and len(q)<len(full),"invalid prompt")
        result.append([len(q),*full])
    return result


def losses(lines,rows,labels,ids):
    it=iter(lines)
    check(next(it,"").split()==["row","position","adapter","target","predicted","nll","piece_hex"],"header")
    values=defaultdict(list)
    for i,(row,label) in enumerate(zip(rows,labels,strict=True)):
        start,*tokens=row
        for pos in range(start,len(tokens)):
            for digest in ["base",*ids]:
                fields=next(it,"").rstrip("\n").split("\t")
                check(len(fields)==7 and fields[:4]==[str(i),str(pos),digest,str(tokens[pos])],"misaligned loss")
                nll=float(fields[5])
                check(0<=nll<math.inf,"nonfinite loss")
                values[label,digest].append(nll)
    check(next(it,None) is None,"extra loss")
    return {label:[sum(values[label,d])/len(values[label,d]) for d in ids] for label in set(labels)}


def main(mode,root,seed):
    reports=audit(root,seed)
    folder=root/str(seed)
    paths=[artifact(folder,row["stage"]) for row in reports]
    ids=[path.read_bytes()[-32:].hex() for path in paths]
    tasks=trial.tasks()
    rows=encode([case for name in BANKS for case in tasks[name]])
    labels=[name for name in BANKS for _ in tasks[name]]
    plan=dict(driver=t.digest(__file__),adapters=ids,labels=labels,tokens=rows)
    path=folder/"nll.tsv"
    marker=folder/"loss-plan.json"
    if mode=="run":
        with marker.open("x") as f:
            json.dump(plan,f)
        payload="".join(" ".join(map(str,row))+"\n" for row in rows)
        with path.open("x") as f:
            subprocess.run([BUILD/"slie","compare-sequences",MODEL,*paths],input=payload,
                           text=True,stdout=f,check=True,timeout=360)
    else:
        check(mode=="audit" and json.loads(marker.read_text())==plan,"loss plan changed")
    with path.open() as f:
        result=losses(f,rows,labels,ids)
    print(seed,json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
