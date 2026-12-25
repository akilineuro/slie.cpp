"""Matched follow-up to the constant example response in range_length."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_length as trial

ARMS=("seven","bare","subtract","equation","using_bare")


def question(case,arm,row=None):
    i,n=case
    if arm=="using_bare":
        return trial.question(case,"computed",row)
    system=trial.COUNT_SYSTEM.partition(" Example:")[0]
    text=f"len(range({i}, {i+n}))"
    if arm=="seven":
        system=trial.COUNT_SYSTEM.replace("2, 6","2, 9").replace("with 4.","with 7.")
    elif arm=="subtract":
        text=f"{i+n} - {i}"
    elif arm=="equation":
        return f"{i+n} - {i} = "
    elif arm!="bare":
        raise ValueError("unknown condition")
    return trial.r.chat_prompt([dict(role="system",content=system),dict(role="user",content=text)])


def run(a):
    s=trial.protocol(a)
    s["arms"]=list(ARMS)
    backend=a.action
    root=a.out/backend
    root.mkdir(parents=True)
    (root/"protocol.json").write_text(json.dumps(s))
    prefix=trial.r.chat_prompt([dict(role="system",content=trial.r.SYSTEM)],generation=False)
    with trial.r.Engine(a.model,backend=backend,kv_format="bf16" if backend=="metal" else "fp32",
                        slots=4096,concurrency=16,public_prefix=prefix,public_prefix_special=True) as e:
        child=e._stage(a.tenth/"endpoint.slie",s["adapter"],s["parent"])
        for name,version in zip(trial.MODELS,(0,child),strict=True):
            counts=None
            for arm in ARMS:
                listing=arm=="using_bare"
                rows=trial.collect(e,version,arm,counts,s["list_limit" if listing else "count_limit"],question)
                if arm=="bare":
                    counts=rows
                (root/f"{name}-{arm}.json").write_text(json.dumps(rows))
                passed=sum((row["finish"]=="stop" and trial.r.correct(i,row["text"],n))
                           if listing else trial.count_value(row)==n
                           for (i,n),row in zip(trial.CASES,rows,strict=True))
                print(backend,name,arm,passed,flush=True)
        if not e._retire(child):
            raise RuntimeError("version still busy")
        status=e.stats()
        if status["active"] or status["queued"] or status["reserved"]!=64 or status["resident"]!=64:
            raise RuntimeError("failed to drain")
    (root/"manifest.json").write_text(json.dumps({p.name:trial.fingerprint(p) for p in root.glob("*.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--tenth",type=Path,default=Path("runs/digits/full"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--action",choices=trial.BACKENDS,required=True)
    run(p.parse_args())
