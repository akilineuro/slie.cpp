"""Frozen diagnostic on previously evaluated descriptive function signatures."""
from collections import Counter
from importlib import import_module
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_instruction_transfer import STUDIES,classify,q,audit_answers
from experiments.bit_witness import check
from experiments.analyze_divergence import compare_rows

CUES = ("original","integer","bitwise","hint","named")


def transform(task,cue):
    op = task[0]
    name = {"^":"exclusive OR","&":"AND","|":"OR"}[op]
    desc = {"original":task[4],"integer":"Use integer operations. "+task[4],
            "bitwise":"Use bitwise operations. "+task[4],
            "hint":f"Use bitwise {name}. "+task[4],
            "named":f"Return the bitwise {name} of these two integers."}[cue]
    return (*task[:4],desc)


def groups():
    selected = []
    for name in STUDIES:
        trial = import_module("experiments.down_"+name)
        selected.extend(group for group in trial.TRIPLES if classify(group)=="descriptive")
    if len(selected)!=36 or len({g[0][1:4] for g in selected})!=36:
        raise ValueError("unexpected diagnostic population")
    return selected


def evaluate(selected,rows):
    totals = {key:Counter() for key in CUES}
    expected = [q.prompt(transform(t,k)) for g in selected for t in g for k in CUES]
    if len(set(expected))!=len(expected) or set(expected)!=set(rows):
        raise ValueError("incomplete cue probe")
    for group in selected:
        for key in CUES:
            stats = totals[key]
            answers = []
            hits = []
            for task in group:
                t = transform(task,key)
                row = rows[q.prompt(t)]
                raw = bytes.fromhex(row["raw"])
                verdict = check(t,raw)
                hit = q.semantic_hit(t,row)
                if hit and verdict.status!="equivalent":
                    raise ValueError("unverified cue score")
                was = q.semantic_hit(task,rows[q.prompt(task)])
                stats[t[0]] += hit
                stats["correct"] += hit
                stats["wins"] += hit and not was
                stats["losses"] += was and not hit
                stats["unsupported"] += verdict.status=="unsupported"
                answers.append(raw)
                hits.append(hit)
            stats["identical"] += len(set(answers))==1
            stats["all_three"] += all(hits)
    return totals


def run(build,model):
    selected = groups()
    tasks = [transform(t,key) for g in selected for key in CUES for t in g]
    rows = {}
    for width in (4,1):
        with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
            rows[width] = q.trace(engine,0,tasks,width)
        print("completed",width,len(rows[width]),file=sys.stderr,flush=True)
    verified = audit_answers(build/"slie",model,rows.values())
    return dict(verified=verified,comparison=compare_rows(tasks,rows[1],rows[4]),
                totals={w:evaluate(selected,r) for w,r in rows.items()},rows=rows)


if __name__=="__main__":
    print(json.dumps(run(*map(Path,sys.argv[1:])),indent=2,allow_nan=False))
