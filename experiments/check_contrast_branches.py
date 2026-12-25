"""Refit both trial adapters and compare independent and branched greedy decoding."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_down_qualification import audit_contrast
from experiments.down_contrast import BANKS, OBSERVED, GUARDS, EXTRA, TRIPLES, plan, paired, q

# Fixed before seeing the trial results. Include the earlier regression pair,
# all three instructions for two new signatures, and the nested answer.
SAMPLE = [EXTRA[0],GUARDS[0],*TRIPLES[0],*TRIPLES[4],OBSERVED[0]]


def read_output(text,names,count):
    lines = iter(text.splitlines())
    if next(lines,None)!="row\tadapter\tgenerated_ids":
        raise ValueError("missing branch header")
    result = []
    for i in range(count):
        for name in names:
            index,version,ids = next(lines,"").split("\t")
            tokens = list(map(int,ids.split()))
            if int(index)!=i or version!=name or len(tokens)>16 or any(not 0<=x<2**32 for x in tokens):
                raise ValueError("invalid greedy result")
            result.append(tokens)
    if next(lines,None) is not None:
        raise ValueError("surplus branch rows")
    return result


@contextmanager
def refit(build,model,directory):
    names,sample_tasks = ("unpaired","contrast"),SAMPLE
    banks,make_plan,audit = BANKS,plan,audit_contrast
    left,right = OBSERVED,OBSERVED+GUARDS
    if (directory/"conditional.json").exists():
        from experiments import down_alternative as trial
        from experiments.audit_down_qualification import audit_alternative
        names = ("conditional","alternative")
        sample_tasks = [trial.PACKET,*trial.TRIPLES[0],*trial.TRIPLES[4],trial.NESTED]
        banks,make_plan,audit = trial.BANKS,trial.plan,audit_alternative
        left,right = trial.OBSERVED,trial.OBSERVED+trial.GUARDS
    elif (directory/"xor_only.json").exists():
        from experiments import down_balanced as trial
        from experiments.audit_down_qualification import audit_balanced
        names = ("xor_only","balanced")
        sample_tasks = [task for triple in trial.TRIPLES for task in triple]
        banks,make_plan,audit = trial.BANKS,trial.plan,audit_balanced
        left = right = trial.OBSERVED
    data = [json.loads((directory/(name+".json")).read_text()) for name in names]
    audit(*data)
    cli = build/"slie"
    ids = q.encode(cli,model,sum(banks.values(),[]))
    deadline = time.time()+900
    def collect(t,first,end,replay):
        return q.Repair(q.SCOPE,deadline,first,ids[q.prompt(t)+q.canonical(t)][:end],
                        True,True,True,True,replay_only=replay)
    jobs = paired.attach_paths(make_plan(ids,collect),banks,ids,data[0]["before"],data[0]["repeat"],
                               deadline,left,right)
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        paths = {}
        for (name,records,guards),sample in zip(jobs,data,strict=True):
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/name,
                [d.collect(r) for r in records],replay_keys=[d.collect(r) for r in guards],
                requested=True,compact=True)
            if c.digest!=sample["evidence"]["digest"] or c.parent!=q.BASE:
                raise ValueError("candidate identity mismatch")
            paths[c.digest] = c.path
            print("refit",name,c.digest,file=sys.stderr,flush=True)
        yield names,data,ids,paths,sample_tasks


def run(build,model,directory):
    cli = build/"slie"
    with refit(build,model,directory) as (_,data,ids,paths,sample_tasks):
        payload = "".join(" ".join(map(str,ids[q.prompt(t)]))+"\n" for t in sample_tasks)
        def measure(separate):
            args = [cli,"branch-down",model,"16",*(["--separate"] if separate else []),*paths.values()]
            start = time.monotonic()
            p = subprocess.run(args,input=payload,text=True,capture_output=True,timeout=600,check=True)
            elapsed = time.monotonic()-start
            scores = read_output(p.stdout,["base",*paths],len(sample_tasks))
            stats = dict(line.split("\t") for line in p.stderr.splitlines())
            print("separate",separate,"seconds",elapsed,file=sys.stderr,flush=True)
            return scores,dict(seconds=elapsed,processed=int(stats["processed_tokens"]),peak=int(stats["peak_kv_slots"]))
        branched,shared = measure(False)
        reference,independent = measure(True)
        if branched!=reference:
            raise ValueError("branch mismatch")
        expected = [rows[q.prompt(t)]["generated"] for t in sample_tasks
                    for rows in (data[0]["before"],data[0]["after"],data[1]["after"])]
        print(json.dumps(dict(shared=shared,independent=independent,ratio=independent["seconds"]/shared["seconds"],
                              responses=len(reference),tokens=sum(map(len,reference)),
                              engine_matches=sum(a==b for a,b in zip(expected,reference,strict=True))),indent=2))
        if expected!=reference:
            raise ValueError("engine and CLI differ")


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
