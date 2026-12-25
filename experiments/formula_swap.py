"""Permute the same example multiset over the exact same retrieval recipients."""
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_retrieval import q,banks,compare,nearest,encode,score,audit_answers,tasks


def rotate(mapping,offset):
    keys = sorted((p for p in mapping if mapping[p]),key=lambda p:(mapping[p],p))
    rotated = dict(mapping)
    for i,p in enumerate(keys):
        rotated[p] = mapping[keys[(i+offset)%len(keys)]]
        if rotated[p]==mapping[p]:
            raise ValueError("unchanged example")
    if Counter(rotated.values())!=Counter(mapping.values()):
        raise ValueError("example drift")
    return rotated


def run(build,model,source,fit,out):
    score(build,model,source,fit,out)
    training = json.loads((fit/"fit.json").read_text())["training"]
    sources = {q.prompt(t):t[-1] for _,_,_,t,_ in tasks() if q.prompt(t) in training}
    groups = banks()
    prompts = sum(groups.values(),[])
    chosen = {q.prompt(t):nearest(t[-1],sources) for t in prompts}
    directory = out/"retrieval"
    matched = json.loads((directory/"inputs.json").read_text())
    baseline = json.loads((out/"base-4.json").read_text())
    original = json.loads((directory/"base-4.json").read_text())
    results = {}
    for offset in (0,10,12,15):
        mapping = rotate(chosen,offset) if offset else chosen
        def render(t):
            p = q.prompt(t)
            example = mapping[p]
            return example+training[example]+"\n"+p if example else p
        actual = {q.prompt(t):render(t) for t in prompts}
        size = sum(map(len,encode(build/"slie",model,list(actual.values())).values()))
        if not offset:
            if actual!=matched:
                raise ValueError("retrieval drift")
            budget = size
            continue
        if budget!=size:
            raise ValueError("prompt budget drift")
        records = []
        for width in (4,1):
            with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
                rows = q.trace(engine,0,prompts if width==4 else prompts[::-1],width,render=render)
                records.append(rows)
        for p in chosen:
            for field in ("raw","generated"):
                if (records[0][p][field]!=records[1][p][field] or
                        not mapping[p] and records[0][p][field]!=baseline[p][field]):
                    raise ValueError("replay mismatch")
        checked = audit_answers(build/"slie",model,records)
        results[offset] = dict(tokens=size,checked=checked,
            against_base={s:compare(g,baseline,records[0]) for s,g in groups.items()},
            against_matched=compare(prompts,original,records[0]))
        (directory/f"swap-{offset}.json").write_text(json.dumps(dict(inputs=actual,records=records)))
    return results


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2))
