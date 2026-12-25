"""Measure shared last-block scoring against independent Qwen passes on identical rows."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.audit_down_qualification import audit_union
from experiments.down_scores import parse
from experiments.down_union import BANKS, NESTED, UNIONS, paired, plan, q


from experiments.down_scores import split


def run(build,model,directory):
    samples = {name:json.loads((directory/(name+".json")).read_text()) for name in ("and_only","and_or")}
    audit_union(*samples.values())
    cli = build/"slie"
    tasks = sum(BANKS.values(),[])
    ids = q.encode(cli,model,tasks)
    starts = [len(ids[q.prompt(t)]) for t in tasks]
    sequences = [ids[q.prompt(t)+q.canonical(t)] for t in tasks]
    # Measure actual replay decisions too, including alternative expressions and exact line endings.
    base = samples["and_only"]["before"]
    for t in [NESTED]+UNIONS:
        p = q.prompt(t)
        starts.append(len(ids[p]))
        sequences.append(ids[p]+tuple(base[p]["generated"]))
    payload = "".join(" ".join(map(str,(first,*seq)))+"\n" for first,seq in zip(starts,sequences,strict=True))
    deadline = time.time()+900
    def collect(t,first,end,replay):
        return q.Repair(q.SCOPE,deadline,first,ids[q.prompt(t)+q.canonical(t)][:end],
                        True,True,True,True,replay_only=replay)
    jobs = paired.attach_paths(plan(ids,collect),BANKS,ids,base,samples["and_only"]["repeat"],
                               deadline,[NESTED],[NESTED]+UNIONS)
    with tempfile.TemporaryDirectory() as tmp, q.Engine(model,slots=512,concurrency=4,q8=False) as engine:
        paths = {}
        for name,records,guards in jobs:
            d = q.Deployment(engine,q.SCOPE,mode="manual")
            c = d.fit_final_down(build/"slie-fit-down",model,Path(tmp)/name,
                [d.collect(r) for r in records],replay_keys=[d.collect(r) for r in guards],
                requested=True,compact=True)
            if c.digest!=samples[name]["evidence"]["digest"] or c.parent!=q.BASE:
                raise ValueError("candidate identity mismatch")
            paths[c.digest] = c.path
            print("refit",name,c.digest,file=sys.stderr,flush=True)

        def timed(cmd):
            start = time.monotonic()
            output = subprocess.check_output(cmd,text=True,input=payload,timeout=300)
            return output,time.monotonic()-start

        names = ["base",*paths]
        output,shared = timed([cli,"compare-down",model,*paths.values()])
        scores = split(output,names,starts,sequences)
        print("shared seconds",shared,file=sys.stderr,flush=True)
        report = dict(sequences=len(starts),targets=sum(map(len,scores["base"])),shared_seconds=shared)
        separate = 0
        for label,version in zip(["base",*samples],names,strict=True):
            extra = [] if label=="base" else ["--final-down",paths[version]]
            output,seconds = timed([cli,"score",model,"--batch-ids","--details",*extra])
            separate += seconds
            reference = parse(output,starts,sequences)
            rows = scores[version]
            pairs = [(a,b) for x,y in zip(reference,rows,strict=True) for a,b in zip(x,y,strict=True)]
            error = max(abs(a[1]-b[1]) for a,b in pairs)
            if any(a[0]!=b[0] for a,b in pairs) or error>1e-6:
                raise ValueError("shared scoring mismatch")
            saved = base if label=="base" else samples[label]["after"]
            for task,detail in zip(tasks,rows[:len(tasks)],strict=True):
                row = saved[q.prompt(task)]
                if (len(detail)!=row["tokens"] or
                        abs(math.fsum(x[1] for x in detail)/len(detail)-row["nll"])>1e-6):
                    raise ValueError("recorded loss mismatch")
            protected = {}
            for i,t in enumerate([NESTED]+UNIONS,len(tasks)):
                if [x[0] for x in scores["base"][i]]!=base[q.prompt(t)]["generated"]:
                    raise ValueError("baseline path mismatch")
                decisions = list(zip(scores["base"][i],rows[i],strict=True))
                protected[t[1]] = dict(changed=sum(a[0]!=b[0] for a,b in decisions),
                    max_delta=max(abs(a[1]-b[1]) for a,b in decisions))
            report[label] = dict(seconds=seconds,max_error=error,paths=protected)
            print("checked",label,file=sys.stderr,flush=True)
        report.update(independent_seconds=separate,ratio=separate/shared)
        print(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))
