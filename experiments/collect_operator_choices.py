"""Refit audited adapters and measure the three operators at one fixed prefix per task."""
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.check_contrast_branches import refit
from experiments.down_alternative import q,TRIPLES,PACKET

OPS = "^&|"
TASKS = [t for group in TRIPLES for t in group]+[PACKET]


def inputs(ids,tasks=TASKS):
    operators = {}
    prefixes = []
    for t in tasks:
        p = q.prompt(t)
        prefix = ids[p+" "+t[2]]
        full = ids[p+q.canonical(t)]
        if full[:len(prefix)]!=prefix or len(prefix)>=len(full):
            raise ValueError("bad operand boundary")
        token = full[len(prefix)]
        if operators.setdefault(t[0],token)!=token:
            raise ValueError("inconsistent operator segmentation")
        prefixes.append(prefix)
    if len(set(operators.values()))!=len(OPS):
        raise ValueError("overlapping operators")
    return prefixes,operators


def collect(build,model,directory):
    cli = build/"slie"
    with refit(build,model,directory) as (names,data,ids,paths,_):
        if names!=("conditional","alternative"):
            raise ValueError("requires alternative trial")
        return score_choices(cli,model,ids,paths,TASKS)


def score_choices(cli,model,ids,paths,tasks):
    prefixes,operators = inputs(ids,tasks)
    def line(prefix,targets):
        return " ".join(map(str,(len(prefix),*prefix,*targets)))+"\n"
    payload = "".join(line(p,operators.values()) for p in prefixes)
    singles = "".join(line(p,[target]) for p in prefixes for target in operators.values())
    def run(args,body):
        start = time.monotonic()
        result = subprocess.check_output([cli,"compare-down",model,*args,*paths.values()],
                                         text=True,input=body,timeout=300)
        return result.splitlines(),time.monotonic()-start
    shared,t1 = run(["--choices"],payload)
    print("shared",t1,file=sys.stderr,flush=True)
    separate,t2 = run([],singles)
    full = ""
    for t in tasks:
        p = q.prompt(t)
        prefix,seq = ids[p],ids[p+q.canonical(t)]
        full += line(prefix,seq[len(prefix):])
    canonical,t3 = run([],full)
    return dict(names=["base",*paths],operators=operators,shared=shared,separate=separate,
                canonical=canonical,canonical_seconds=t3,
                shared_seconds=t1,separate_seconds=t2)
if __name__=="__main__":
    print(json.dumps(collect(*map(Path,sys.argv[1:])),indent=2))
