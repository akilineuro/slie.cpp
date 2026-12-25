"""Counterbalance operand spelling in retrieved demonstrations on new synthetic queries."""
import argparse
from dataclasses import asdict, replace
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.retrieved_contracts import (Index, BACKENDS, check, continuation, exp,
                                            make, prepare, read, vocab)
from experiments.contract_probe import batch_encode
from experiments.trajectory_eval import scores, measure

PAIRS=(("left_mask","right_mask"),("front_mask","back_mask"))
ARMS=("bare","same","different")


def fixtures():
    banks={}
    for i,(x,y) in enumerate(PAIRS):
        batch=[]
        for fn,key in zip(("elm","sail","brick","palm"),("flags","regions","switch","truth")):
            text,values=vocab.TRAIN[key]
            batch.extend(make("dispatch_"+fn,x,y,key+str(i),
                              (text,values)))
        banks[x]=batch
    return banks


def prefix(demo,pair):
    x,y=pair
    fn=demo.prompt.split("(")[0]
    prompt=f"{fn}({x}, {y}):\n"+demo.prompt.split("\n",1)[1]
    item=replace(demo,left=x,right=y)
    if not check(item,continuation(item).strip()):
        raise ValueError("invalid renamed demonstration")
    return prompt+continuation(item)+"\n"


def variants(spec):
    index=Index(vocab.training())
    config=spec["config"]
    result={arm:{} for arm in ARMS}
    for i,(name,batch) in enumerate(fixtures().items()):
        for arm in ARMS:
            result[arm][name]=[]
        for t in batch:
            demo=index.retrieve(t.prompt,config["cutoff"],config["gap"])
            if demo is None:
                raise ValueError("missing demonstration")
            for arm,p in zip(ARMS,("",prefix(demo,PAIRS[i]),prefix(demo,PAIRS[1-i]))):
                result[arm][name].append(replace(t,prompt=p+t.prompt))
    return result


def freeze(spec,banks,model):
    prompts=[t.prompt for groups in banks.values() for batch in groups.values() for t in batch]
    enc=batch_encode(Path("build"),model,prompts)
    lengths=[len(enc[p]) for p in prompts]
    if lengths[24:48]!=lengths[48:]:
        raise ValueError("unequal prefix lengths")
    return dict(model=spec["model"],release=False,lengths=lengths,
                banks={a:{k:list(map(asdict,b)) for k,b in g.items()} for a,g in banks.items()})


def judge(out):
    result={}
    for backend in BACKENDS:
        entries=read(out,"names-"+backend)
        if set(entries)!=set(ARMS):
            raise ValueError("missing arm")
        metrics={a:scores(entries[a],fixtures()) for a in ARMS}
        for k,row in metrics["different"].items():
            same=set(metrics["same"][k]["passed"])
            row.update(gains=sorted(set(row["passed"])-same),losses=sorted(same-set(row["passed"])))
        result[backend]=metrics
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("freeze","judge","audit",*BACKENDS))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    spec=prepare(a.source,a.model)
    if spec!=read(a.out,"protocol"):
        raise ValueError("retrieval protocol changed")
    banks=variants(spec)
    plan=freeze(spec,banks,a.model)
    if a.action=="freeze":
        exp.save(a.out/"names-protocol.json",plan)
    elif read(a.out,"names-protocol")!=plan:
        raise ValueError("diagnostic changed")
    elif a.action in BACKENDS:
        with exp.Engine(a.model,backend=a.action,concurrency=12,kv_bytes=96<<20) as engine:
            entries={arm:{k:measure(engine,0,b) for k,b in groups.items()} for arm,groups in banks.items()}
        exp.save(a.out/f"names-{a.action}.json",entries)
    else:
        report=judge(a.out)
        if a.action=="judge":
            exp.save(a.out/"names-results.json",report)
        elif read(a.out,"names-results")!=report:
            raise ValueError("diagnostic results changed")
        for backend,metrics in report.items():
            print(backend,{a:[r["correct"] for r in m.values()] for a,m in metrics.items()})
