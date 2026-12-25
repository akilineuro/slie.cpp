"""Measure full cost of warning-based ordering against direct verification."""
import csv
from dataclasses import asdict
import json
import sys
from time import perf_counter
from priority_panel import collect, ROOT, LOW, FULL, PARENT, grade, generate, check, subset, r
from stride_warning_predict import panels, serialize, identity, read_scores, run_score, CLI
from slie_cpp.margin_warning import predict
from slie_cpp.warning_review import prioritize
from stride_batch_grade import transfer


def save(path,obj):
    with path.open("x") as f:
        json.dump(obj,f)


def prepare(folder,spec,ids,prompts,parent,run):
    low_path = folder/"low.json"
    start = perf_counter()
    if run:
        save(low_path,generate(LOW,subset(spec,ids)))
    low = r.read(low_path)
    common = [i for i,row in zip(ids,low,strict=True)
              if [v[0] for v in row]==[v[0] for v in parent[i]]]
    low_s = perf_counter()-start
    names = {identity(PARENT):"parent",identity(LOW):"low"}
    margins = {i:[] for i in common}
    for j,chunk in enumerate(panels(prompts,parent,common)):
        path = folder/f"{j}.tsv"
        rows = [row for _,row in chunk]
        if run:
            data,_ = run_score(CLI,b"".join(map(serialize,rows)))
            with path.open("xb") as f:
                f.write(data)
        scores = read_scores(path,names,rows)
        with path.open() as f:
            check(all(v["rank"]=="1" for v in csv.DictReader(f,delimiter="\t")
                      if v["adapter"] in names),"greedy rank")
        for (i,_),a,b in zip(chunk,scores["parent"],scores["low"],strict=True):
            margins[i].append((a,b))
    check(all(len(margins[i])==len(parent[i]) for i in common),"missing margin")
    review = prioritize(ids,common,predict(margins,50).predicted if common else [])
    return review,low_s


def execute(folder,spec,order,start,width):
    batches = []
    with r.c.Engine(r.MODEL,backend="metal",slots=3072,concurrency=8,
                    public_prefix=spec["prefix"],kv_format="int4") as engine:
        raw = FULL.read_bytes()
        slot = engine._stage(FULL,raw[-32:].hex(),raw[88:120].hex(),final_down=True)
        try:
            for offset in range(0,len(order),width):
                ids = order[offset:offset+width]
                sample = subset(spec,ids)
                pos = engine.stats()["processed"]
                bank = transfer.collect(engine,slot,sample)
                generated = perf_counter()-start
                check(engine.stats()["processed"]-pos==sum(n-2048+len(row)-1
                    for n,row in zip(sample["lengths"],bank,strict=True)),"cost")
                marks = grade(sample,dict(full=bank))[0]["full"]
                batches.append(dict(ids=ids,bank=bank,marks=marks,generated=generated,
                                    finished=perf_counter()-start))
        finally:
            check(engine._retire(slot),"retire")
    save(folder/"batches.json",batches)


def measure():
    plan,ids,prompts,parent = collect()
    spec = plan["spec"]
    save(ROOT/"timing.json",dict(ids=ids,code=r.t.digest(__file__),parent=r.t.digest(ROOT/"parent.json"),
                                 plan=r.t.digest(ROOT/"plan.json")))
    for idx,arm in enumerate(plan["arms"]):
        folder = ROOT/str(idx)
        folder.mkdir()
        start = perf_counter()
        low_s = 0
        review = None
        order = ids
        if arm=="priority":
            review,low_s = prepare(folder,spec,ids,prompts,parent,True)
            order = list(review.priority+review.pending)
        save(folder/"order.json",dict(order=order,review=asdict(review) if review else None,low_s=low_s))
        prep = perf_counter()-start
        print(idx,arm,len(ids),prep,flush=True)
        execute(folder,spec,order,start,plan["batch"])
        save(folder/"time.json",dict(prep=prep,total=perf_counter()-start))
        print("finished",idx,perf_counter()-start,flush=True)


if __name__=="__main__":
    check(sys.argv[1:]==["run"],"mode")
    measure()
