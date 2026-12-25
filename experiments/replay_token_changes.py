"""Locate the first loss of a canonical target on the CPU scoring path."""
from collections import Counter
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys

from replay_cycle_loss import main as check_loss
from replay_cycles import SEEDS, correct, check, tasks


def classify(fields, *, equivalent=False):
    check(len(fields)>=3,"too few tokens")
    for i,(target,winner) in enumerate(fields):
        if target!=winner:
            if i==0:
                return "space"
            if i==len(fields)-1:
                if equivalent and target==198 and winner==271:
                    return "match"
                return "newline"
            return "digit"
    return "match"


def run(root,seed):
    with redirect_stdout(io.StringIO()):
        check_loss("audit",root,seed)
    directory=root/str(seed)
    spec=json.loads((directory/"loss-plan.json").read_text())
    rows={(adapter,i):[] for adapter in spec["adapters"] for i in range(len(spec["labels"]))}
    for line in (directory/"nll.tsv").read_text().splitlines()[1:]:
        i,_,adapter,target,predicted,_,_=line.split("\t")
        if adapter!="base":
            if predicted=="271":
                check(line.endswith("\t0a0a"),"unexpected double newline")
            rows[adapter,int(i)].append((int(target),int(predicted)))
    banks=tasks()
    for stage,adapter in enumerate(spec["adapters"]):
        answers=json.loads((directory/f"{stage}.json").read_text())["answers"]
        for name in ("fresh","retain"):
            selected=[rows[adapter,i] for i,label in enumerate(spec["labels"]) if label==name]
            counts=Counter()
            for j,(seq,(_,number),text) in enumerate(zip(selected,banks[name],answers[name],strict=True)):
                check(len(seq)==len(str(number))+2,"non-canonical length")
                check(seq[-1][0]==198,"not a newline target")
                kind=classify(seq,equivalent=True)
                counts["exact_tokens"]+=classify(seq)=="match"
                counts[kind]+=1
                counts["metal_difference"]+=int((kind=="match")!=correct(text,number))
                if stage:
                    previous=spec["adapters"][stage-1]
                    idx=[i for i,label in enumerate(spec["labels"]) if label==name][j]
                    if classify(rows[previous,idx],equivalent=True)=="match" and kind!="match":
                        counts["lost_"+kind]+=1
            print(seed,stage,name,dict(counts))


if __name__=="__main__":
    for seed in SEEDS:
        run(Path(sys.argv[1]),seed)
