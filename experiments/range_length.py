"""Isolate computing a range length from following it during greedy generation."""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.range_retention import r,read,BACKENDS
from experiments.range_endpoint_eval import fingerprint

STARTS=(288,289,295,298,300,309,390,399)
LENGTHS=(1,8,20,21)
CASES=tuple((i,n) for i in STARTS for n in LENGTHS)
ARMS=("count","plain","computed","given","offset")
COUNT_SYSTEM=("You are a Python interpreter. Return only the exact output of the given expression "
              "as a decimal integer. Do not explain. Do not use Markdown. Example: given "
              "len(range(2, 6)), respond with 4.")
MODELS=("base","tenth")


def count_value(row):
    text=row["text"].strip()
    if row["finish"]=="stop" and re.fullmatch(r"0|[1-9][0-9]{0,2}",text):
        return int(text)
    return None


def hint(arm,n,row):
    if arm=="computed":
        return count_value(row)
    if arm=="given":
        return n
    if arm=="offset":
        return n+1
    return None


def question(case,arm,row=None):
    i,n=case
    if arm not in ARMS:
        raise ValueError("unknown arm")
    count=arm=="count"
    question=f"{'len' if count else 'list'}(range({i}, {i+n}))"
    size=hint(arm,n,row)
    if size is not None:
        question+=f"\nThe list contains exactly {size} integers."
    return r.chat_prompt([dict(role="system",content=COUNT_SYSTEM if count else r.SYSTEM),
                          dict(role="user",content=question)])


def protocol(a):
    root=a.tenth
    s=read(root/"protocol.json")
    stats=read(root/"fit.json")
    previous=[tuple(c[:2]) for cases,_ in s["history"] for c in cases]
    previous.extend(tuple(c[:2]) for cases in s["fresh"].values() for c in cases)
    if len(previous)!=512 or set(CASES)&set(previous):
        raise ValueError("unexpected history or reused case")
    for b in BACKENDS:
        files=read(root/f"{b}-manifest.json")["files"]
        for name in ("endpoint.slie","protocol.json","fit.json"):
            if files[name]!=fingerprint(root/name):
                raise ValueError("changed trial inputs")
    return dict(cases=[list(c) for c in CASES],arms=list(ARMS),model=fingerprint(a.model),
                adapter=stats["adapter_id"],parent=stats["parent_id"],
                count_limit=12,list_limit=128,concurrency=16)


def collect(engine,version,arm,counts,limit,render=question,cases=CASES):
    jobs={}
    rows=[]
    for k,case in enumerate(cases):
        text=render(case,arm,counts[k] if counts else None)
        key=engine._submit(version,text,limit,special=True)
        if key in jobs:
            raise RuntimeError("duplicate job")
        jobs[key]=k
        rows.append(dict(prompt=text,tokens=[],pieces=[]))
    while jobs:
        for e in engine.tick():
            row=rows[jobs[e.id]]
            if e.generated!=len(row["tokens"])+1:
                raise RuntimeError("missing token")
            row["tokens"].append(e.token)
            row["pieces"].append(e.piece)
            if e.finish:
                row.update(finish=e.finish,cached=e.cached_tokens,
                           text=b"".join(row.pop("pieces")).decode())
                del jobs[e.id]
    return rows


def run(a):
    spec=protocol(a)
    backend=a.action
    if backend=="audit":
        from experiments.range_length_eval import audit
        if a.count is None:
            a.count=a.out.parent/"count"
        print(json.dumps(audit(a,spec),indent=2))
        return
    root=a.out/backend
    root.mkdir(parents=True)
    (root/"protocol.json").write_text(json.dumps(spec))
    prefix=r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=backend,kv_format="bf16" if backend=="metal" else "fp32",
                  slots=4096,concurrency=spec["concurrency"],public_prefix=prefix,
                  public_prefix_special=True) as engine:
        child=engine._stage(a.tenth/"endpoint.slie",spec["adapter"],spec["parent"])
        for name,version in zip(MODELS,(0,child),strict=True):
            counts=None
            for arm in ARMS:
                rows=collect(engine,version,arm,counts,spec["count_limit" if arm=="count" else "list_limit"])
                if arm=="count":
                    counts=rows
                    ok=sum(count_value(row)==n for (_,n),row in zip(CASES,rows))
                else:
                    ok=sum(row["finish"]=="stop" and r.correct(i,row["text"],n)
                           for (i,n),row in zip(CASES,rows))
                (root/f"{name}-{arm}.json").write_text(json.dumps(rows))
                print(backend,name,arm,ok,flush=True)
        if not engine._retire(child):
            raise RuntimeError("version still busy")
        status=engine.stats()
        if status["active"] or status["queued"] or status["resident"]!=64 or status["reserved"]!=64:
            raise RuntimeError("failed to drain")
    (root/"manifest.json").write_text(json.dumps({p.name:fingerprint(p) for p in root.glob("*.json")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--count",type=Path,help="follow-up count directory for audit")
    p.add_argument("--tenth",type=Path,default=Path("runs/digits/full"))
    p.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    p.add_argument("--action",choices=(*BACKENDS,"audit"),required=True)
    run(p.parse_args())
