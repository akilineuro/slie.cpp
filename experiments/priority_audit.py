"""Recheck timing order, coverage, traces and verdicts without running generation."""
import json
import math
import sys
from dataclasses import asdict
import priority_time as timing
from priority_time import collect, ROOT, check, r, subset, prepare, save
from count_replay_eval import grade


def summarize(ids,order,width,batches,prep,total):
    check(len(ids)==len(set(ids))>0 and sorted(order)==sorted(ids),"case permutation")
    check(type(width) is int and width>0 and len(batches)==(len(ids)+width-1)//width,"batch count")
    def valid(t):
        return type(t) in (float,int) and math.isfinite(t) and t>=0
    check(valid(prep) and valid(total),"elapsed")
    first,wrong,prior = None,None,prep
    lost,rows,marks = [],{},{}
    for j,b in enumerate(batches):
        check(b["ids"]==order[j*width:(j+1)*width],"order")
        a,z = b["generated"],b["finished"]
        check(valid(a) and valid(z) and prior<=a<=z<=total,"clock")
        prior = z
        for i,row,status in zip(b["ids"],b["bank"],b["marks"],strict=True):
            check(status in ("pass","wrong","unsupported"),"status")
            rows[i],marks[i] = row,status
            if status!="pass":
                lost.append(i)
                if first is None:
                    first = [j+1,z]
            if status=="wrong" and wrong is None:
                wrong = [j+1,z]
    return dict(first=first,wrong=wrong,prep=prep,total=total,lost=sorted(lost)),rows,marks


def audit(run):
    plan,ids,prompts,parent = collect()
    spec = plan["spec"]
    check(r.read(ROOT/"timing.json")==dict(ids=ids,code=r.t.digest(timing.__file__),
          parent=r.t.digest(ROOT/"parent.json"),plan=r.t.digest(ROOT/"plan.json")),"timing inputs")
    summaries = []
    canonical = None
    matching = None
    for idx,arm in enumerate(plan["arms"]):
        folder = ROOT/str(idx)
        order = r.read(folder/"order.json")
        elapsed = r.read(folder/"time.json")
        check(0<=order["low_s"]<=elapsed["prep"],"partial elapsed")
        if arm=="priority":
            review,_ = prepare(folder,spec,ids,prompts,parent,False)
            check(order["review"]==json.loads(json.dumps(asdict(review))) and
                  order["order"]==list(review.priority+review.pending),"review")
            signature = (review,r.t.digest(folder/"low.json"),
                         [r.t.digest(p) for p in sorted(folder.glob("*.tsv"))])
            if matching is None:
                matching = signature
            check(matching==signature,"repeat prediction")
        else:
            check(order==dict(order=ids,review=None,low_s=0),"fixed")
        stats,rows,marks = summarize(ids,order["order"],plan["batch"],r.read(folder/"batches.json"),**elapsed)
        if canonical is None:
            canonical = (rows,marks)
        check((rows,marks)==canonical,"generation or grade disagreement")
        summaries.append(dict(arm=arm,low_s=order["low_s"],**stats))
    independent = grade(subset(spec,ids),dict(parent=[parent[i] for i in ids],full=[rows[i] for i in ids]))[0]
    check(independent["parent"]==["pass"]*len(ids) and
          independent["full"]==[marks[i] for i in ids],"reference grade")
    report = dict(results=summaries,marks=marks,inputs={str(p):r.t.digest(p) for p in ROOT.glob("*/*")})
    if run:
        save(ROOT/"report.json",report)
    check(r.read(ROOT/"report.json")==json.loads(json.dumps(report)),"audit")
    print(summaries)


if __name__=="__main__":
    check(sys.argv[1:] in (["run"],["audit"]),"mode")
    audit(sys.argv[1]=="run")
