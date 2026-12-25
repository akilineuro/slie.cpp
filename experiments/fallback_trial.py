"""Offline retries for verified failures. No traffic, training or promotion."""
import argparse
from dataclasses import replace
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.fallback_tasks import banks, queries, protocol, exp, read, vocab, prefix
from experiments.retrieved_contracts import Index, BACKENDS
from slie_cpp.bitwise_checks import verdict, select


def assess(q,row):
    return verdict(q.left,q.right,q.cases,row["line"],row["ended"])


def request_retry(q,index,config):
    item=index.retrieve(q.prompt,config["cutoff"],config["gap"])
    if item is None:
        return None
    return replace(q,prompt=prefix(item,("left_mask","right_mask"))+q.prompt)


class CountInputs:
    def __init__(self,engine):
        self.engine=engine
        self.inputs={}

    def _submit(self,slot,prompt,limit):
        key=self.engine._submit(slot,prompt,limit)
        self.inputs[key]=0
        return key

    def tick(self):
        events=self.engine.tick()
        for e in events:
            if e.generated==1:
                self.inputs[e.id]=e.prompt_tokens
        return events

    def cancel(self,key):
        return self.engine.cancel(key)


def generate(engine,slot,batch):
    counter=CountInputs(engine)
    traces={}
    start=time.perf_counter_ns()
    rows=exp.generate(counter,slot,batch,verify=lambda *_:False,trace=traces)
    elapsed=time.perf_counter_ns()-start
    if (len(counter.inputs)!=len(batch) or not all(counter.inputs.values())
            or any(engine.stats()[k] for k in ("active","queued","resident","reserved"))):
        raise ValueError("incomplete generation")
    for row in rows.values():
        del row["ok"]
    return dict(rows=rows,traces=traces,input_tokens=sum(counter.inputs.values()),elapsed_ns=elapsed)


def failures(batch,original):
    return [q for q in batch if assess(q,original[q.name])=="fail"]


def after_retrieval(failed,original,attempts):
    return [q for q in failed if select(q.left,q.right,q.cases,original[q.name],
                                         attempts.get(q.name)) is original[q.name]]


def replay_check(old,new):
    def deterministic(data):
        return ([data[k] for k in ("backend","model","adapter","release")],
                [{arm:(entry["rows"],entry["traces"],entry["input_tokens"])
                  for arm,entry in batch.items() if arm!="route_ns"}
                 for batch in data["batches"]])
    if deterministic(old)!=deterministic(new):
        raise ValueError("model replay changed answers, token events or input work")


def run(source,out,model,backend,spec,replay=False):
    public=queries(banks())
    index=Index(vocab.training())
    batches=[]
    with exp.Engine(model,backend=backend,concurrency=12,kv_bytes=96<<20) as engine:
        slot=engine._stage(source/"answer.slie",spec["adapter"],exp.BASE)
        generate(engine,0,public[:1])
        for i in range(0,len(public),12):
            batch=public[i:i+12]
            base=generate(engine,0,batch)
            original=base["rows"]
            start=time.perf_counter_ns()
            failed=failures(batch,original)
            retry=[r for q in failed if (r:=request_retry(q,index,spec["config"])) is not None]
            route_ns=time.perf_counter_ns()-start
            retrieved=generate(engine,0,retry)
            remaining=after_retrieval(failed,original,retrieved["rows"])
            adapted=generate(engine,slot,failed)
            second=generate(engine,slot,remaining)
            batches.append(dict(base=base,retrieval=retrieved,adapter=adapted,second=second,
                                route_ns=route_ns))
            print(backend,i,len(failed),len(retry),len(remaining),flush=True)
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if sys.platform=="darwin" else 1024)
    result=dict(backend=backend,model=spec["model"],adapter=spec["adapter"],
                batches=batches,peak_bytes=rss,release=False)
    if replay:
        replay_check(read(out,backend),result)
        print(backend,"replay matched")
    else:
        exp.save(out/(backend+".json"),result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("action",choices=("freeze",*BACKENDS))
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--replay",action="store_true")
    a=parser.parse_args()
    if a.action=="freeze" and a.replay:
        parser.error("replay needs a recorded backend")
    spec=protocol(a.source,a.model)
    if a.action=="freeze":
        a.out.mkdir(exist_ok=False)
        exp.save(a.out/"protocol.json",spec)
    elif read(a.out,"protocol")!=spec:
        raise ValueError("changed experiment")
    else:
        run(a.source,a.out,a.model,a.action,spec,a.replay)
