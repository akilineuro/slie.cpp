"""Compare the parent and candidate at replay positions and unresolved repair prefixes."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_intermediate as trial,range_joint as joint,range_joint_eval as ev
from experiments.range_decisions import TEXT,WATCH,validate
from experiments.range_retention import r,read,results


def first_error(case,row):
    i,n,_ = case
    answer = str(list(range(i,i+n)))
    for j,(expected,actual) in enumerate(zip(answer,row["text"])):
        if expected!=actual:
            if {expected,actual}!={",","]"}:
                raise ValueError("expected a punctuation mismatch")
            return answer[:j],expected,actual
    raise ValueError("no punctuation mismatch")


def verify_prefixes(a,inputs):
    texts = []
    for case,(prefix,_,_) in inputs.items():
        prompt = r.prompt(*case)
        texts.extend((prompt,prompt+prefix))
    data = "".join(t.encode().hex()+"\n" for t in texts).encode()
    raw = subprocess.check_output([a.build/"slie","tokenize-batch",a.model,"--special"],input=data)
    ids = [list(map(int,line.split())) for line in raw.splitlines()]
    tokens = {v:k for k,v in TEXT.items()}
    for (prefix,_,_),x,y in zip(inputs.values(),ids[::2],ids[1::2],strict=True):
        if y!=x+[tokens[c] for c in prefix]:
            raise ValueError("forced prefix changed tokens")


def probe(engine,version,inputs):
    jobs = {engine._submit(version,r.prompt(*c)+prefix,1,special=True):c
            for c,(prefix,_,_) in inputs.items()}
    answers = {}
    while jobs:
        for e in engine.tick(watch=WATCH):
            c = jobs.pop(e.id)
            if e.finish!="length" or e.generated!=1 or e.cached_tokens!=(64 if c[2] else 0):
                raise ValueError("wrong prefix route or completion")
            piece = e.piece.decode()
            validate(dict(text=piece,finish=e.finish,trace=[[e.token,e.logits]]),1)
            answers[c] = dict(choice=piece,close_minus_comma=e.logits[WATCH.index(60)]-e.logits[WATCH.index(11)])
    return answers


def batches(entries):
    batch = {}
    for case,k in entries:
        i,n,_ = case
        y = str(list(range(i,i+n)))
        if not 0<k<len(y) or y[k] not in (",","8"):
            raise ValueError("invalid guard prefix")
        if case in batch or len(batch)==16:
            yield batch
            batch = {}
        batch[case] = y[:k],y[k],None
    if batch:
        yield batch


def run(a,spec):
    stats = ev.check(a,spec)
    b = a.action
    if b not in joint.BACKENDS:
        raise ValueError("choose a backend")
    required = set(spec["required"][b]) | {c for c,_ in spec["train"]}
    inputs = {}
    for j,(cases,limit) in enumerate(ev.history(spec)):
        rows = read(a.dest/f"{b}-history{j}.json")
        successes = results(rows,cases)
        for c,row in zip(cases,rows,strict=True):
            validate(row,limit)
            if c in required and c not in successes:
                inputs[c] = first_error(c,row)
            required.discard(c)
    if required:
        raise ValueError("missing historical cases")
    prefix = r.chat_prompt([dict(role="system",content=r.SYSTEM)],generation=False)
    with r.Engine(a.model,backend=b,kv_format="bf16" if b=="metal" else "fp32",
                  public_prefix=prefix,public_prefix_special=True,slots=4096,concurrency=16) as engine:
        parent = engine._stage(a.previous/"copy.slie",stats["parent_id"],read(a.previous/"fit.json")["parent_id"])
        child = engine._stage(a.dest/"joint.slie",stats["adapter_id"],stats["parent_id"])
        records = []
        for batch in [inputs,*batches(spec["intermediate"])]:
            if not batch:
                continue
            verify_prefixes(a,batch)
            base,before,after = [probe(engine,v,batch) for v in (0,parent,child)]
            for c,(text,want,got) in batch.items():
                records.append(dict(case=c,offset=len(text),expected=want,observed=got,
                                    base=base[c],parent=before[c],candidate=after[c],
                                    replayed=(c,len(text)) in spec["intermediate"]))
        if not engine._retire(child) or not engine._retire(parent):
            raise RuntimeError("adapter retirement failed")
        stats = engine.stats()
        if stats["active"] or stats["queued"] or stats["reserved"]!=64 or stats["resident"]!=64:
            raise RuntimeError("prefix probe did not drain")
    return records


if __name__=="__main__":
    a = joint.arguments(intermediate=True)
    spec = trial.design(a)
    a.dest = a.destination
    if a.rectified:
        spec["rectified"] = True
    print(json.dumps(run(a,spec),indent=2))
