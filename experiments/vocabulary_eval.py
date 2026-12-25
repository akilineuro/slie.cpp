"""Free-answer comparison on six reserved instruction families. Never releases a head."""
import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.vocabulary import SPLITS,exp,read,protocol,evaluation
from experiments.wording_eval import measure,summary
from experiments.wording_audit import interrupted

ARMS=("base","guarded","wide")
BACKENDS=("metal","cpu")


def artifact(source,out,arm,model_id):
    if arm=="base":
        return None,exp.BASE
    if arm=="guarded":
        info=read(source,"guarded-fit")
        if info["arm"]!=arm or info["release"] is not False:
            raise ValueError("wrong reference")
        stats,path=info["stats"],source/"guarded.slie"
    elif arm=="wide":
        stats,path=read(out,"fit"),out/"wide.slie"
    else:
        raise ValueError("unrecognized adapter")
    blob=path.read_bytes()
    if (stats["targets"]!="96" or stats["guarded_targets"]!="88" or stats["parent_id"]!=exp.BASE
            or blob[24:56].hex()!=model_id or blob[-32:].hex()!=stats["adapter_id"]
            or hashlib.sha256(blob[:-32]).digest()!=blob[-32:]):
        raise ValueError("wrong adapter")
    return path,stats["adapter_id"]


def outcomes(split,entries):
    groups=evaluation(split)
    if set(entries)!=set(groups):
        raise ValueError("missing family")
    details={}
    passed=set()
    for k,batch in groups.items():
        entry=entries[k]
        result=summary(batch,entry)
        if k!="control":
            passed.update(result["passed"])
        details[k]=dict(correct=result["correct"],triples=result["triples"],
                        wrong=len(result["wrong"]),unknown=len(result["unknown"]),
                        interrupted=sum(interrupted(t,entry["rows"][t.name]) for t in batch))
    return dict(correct=len(passed),passed=sorted(passed),control=details["control"]["correct"],
                triples=sum(details[k]["triples"] for k in SPLITS[split]),details=details)


def run(source,out,model,backend,arm):
    spec=protocol(model)
    if spec!=read(out,"protocol"):
        raise ValueError("protocol changed")
    path,digest=artifact(source,out,arm,spec["model"])
    with exp.Engine(model,backend=backend,concurrency=24,kv_bytes=96<<20) as engine:
        slot=engine._stage(path,digest,exp.BASE) if path else 0
        for split in SPLITS:
            entries={k:measure(engine,slot,batch) for k,batch in evaluation(split).items()}
            metrics=outcomes(split,entries)
            print(backend,arm,split,metrics["correct"],metrics["triples"],metrics["control"],flush=True)
            exp.save(out/f"{backend}-{arm}-{split}.json",dict(backend=backend,adapter=digest,
                     split=split,entries=entries,metrics=metrics,release=False))


def compare(base,child):
    wins=sorted(set(child["passed"])-set(base["passed"]))
    losses=sorted(set(base["passed"])-set(child["passed"]))
    passed=(not losses and child["control"]==12 and child["correct"]>base["correct"]
            and child["triples"]>base["triples"])
    return dict(**child,wins=wins,losses=losses,passed_gate=passed)


def judge(source,out,model):
    spec=protocol(model)
    if spec!=read(out,"protocol"):
        raise ValueError("protocol changed")
    scores={}
    for backend in BACKENDS:
        scores[backend]={}
        for split in SPLITS:
            results={}
            for arm in ARMS:
                _,digest=artifact(source,out,arm,spec["model"])
                saved=read(out,f"{backend}-{arm}-{split}")
                metrics=outcomes(split,saved["entries"])
                if (saved["backend"]!=backend or saved["adapter"]!=digest or saved["split"]!=split
                        or saved["metrics"]!=metrics or saved["release"] is not False):
                    raise ValueError("report mismatch")
                results[arm]=metrics if arm=="base" else compare(results["base"],metrics)
            scores[backend][split]=results
    gates={a:all(s[split][a]["passed_gate"] for s in scores.values() for split in SPLITS) for a in ARMS[1:]}
    return dict(scores=scores,gates=gates,release=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","out"):
        parser.add_argument(key,type=Path)
    parser.add_argument("action",choices=(*BACKENDS,"judge","audit"))
    parser.add_argument("arms",nargs="*")
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    a=parser.parse_args()
    if a.action in BACKENDS:
        for arm in a.arms or ARMS:
            run(a.source,a.out,a.model,a.action,arm)
    else:
        result=judge(a.source,a.out,a.model)
        if a.action=="judge":
            exp.save(a.out/"results.json",result)
        elif read(a.out,"results")!=result:
            raise ValueError("different decision")
        print(result["gates"])
