"""Verify paired generation and track individual gains even when totals tie."""
import json
from collections import Counter
from experiments.range_pair import ARMS,HISTORY,NEW,STARTS,LENGTHS,t,ev,prompts,ZERO


def manifest(a,b):
    names=[f"{arm}-{kind}.json" for arm in ARMS for kind in ("history","fresh","lists")]
    files={name:t.fingerprint(a.dest/b/name) for name in names}
    files.update({name:t.fingerprint(a.dest/name) for name in ("count.slie","fit.json","protocol.json","input.txt")})
    return dict(backend=b,files=files)


def collect(a,s,stats):
    b=a.action
    root=a.dest/b
    root.mkdir()
    prefix=t.r.chat_prompt([dict(role="system",content=t.r.SYSTEM)],generation=False)
    with t.r.Engine(a.model,backend=b,kv_format="bf16" if b=="metal" else "fp32",
                    slots=4096,concurrency=16,public_prefix=prefix,public_prefix_special=True) as engine:
        previous=engine._stage(a.root/"metal-learner"/"count.slie",s["previous"],ZERO)
        paired=engine._stage(a.dest/"count.slie",stats["adapter_id"],ZERO)
        for name,slot in zip(ARMS,(0,previous,paired),strict=True):
            for kind,cases in (("history",HISTORY),("fresh",NEW)):
                rows=t.collect(engine,slot,"bare",None,12,prompts.question,cases)
                (root/f"{name}-{kind}.json").write_text(json.dumps(rows))
                print(b,name,kind,sum(t.count_value(r)==n for r,(_,n) in zip(rows,cases,strict=True)),flush=True)
            lists=t.collect(engine,0,"using_bare",rows,128,prompts.question,NEW)
            (root/f"{name}-lists.json").write_text(json.dumps(lists))
            print(b,name,"lists",sum(ev.judged(r,*c)[0] for c,r in zip(NEW,lists,strict=True)),flush=True)
        if not engine._retire(paired) or not engine._retire(previous):
            raise ValueError("adapter still busy")
        st=engine.stats()
        if st["active"] or st["queued"] or st["reserved"]!=64 or st["resident"]!=64:
            raise ValueError("KV leak")
    (root/"manifest.json").write_text(json.dumps(manifest(a,b)))


def run(a,s,stats):
    if a.action in t.BACKENDS:
        collect(a,s,stats)
    else:
        reports={b:audit(a,s,b) for b in t.BACKENDS}
        print(json.dumps(dict(passed=all(v["passed"] for v in reports.values()),reports=reports),indent=2))


def compare(correct,cases,required=()):
    """Compare with the union of both controls, preserving any earlier success."""
    panel=set(cases)
    if len(cases)!=len(panel):
        raise ValueError("duplicate comparison case")
    controls=panel.intersection(correct["base"]|correct["previous"]|set(required))
    updated=panel.intersection(correct["paired"])
    return dict(total=len(panel),by_arm={k:len(panel&correct[k]) for k in ARMS},
                required=len(controls),lost=sorted(controls-updated),gains=sorted(updated-controls))


def pair_results(correct,starts):
    """A gain must complete both lengths in one arm, without a compensating loss."""
    result={}
    for arm in ARMS:
        states={label:[] for label in ("both","one","eight","neither")}
        for i in starts:
            a=(i,1) in correct[arm]
            b=(i,8) in correct[arm]
            states["both" if a and b else "one" if a else "eight" if b else "neither"].append(i)
        result[arm]=states
    completed=set(result["paired"]["both"])
    earlier=set(result["base"]["both"])|set(result["previous"]["both"])
    return dict(states=result,gained=sorted(completed-earlier),lost=sorted(earlier-completed))


def judge(s,b,history,fresh,lists):
    fitted=s["train"]+s["replay"]
    fitted_starts=[i for i,n in s["replay"]]
    if (len(set(fitted))!=len(fitted) or not set(fitted)<=set(HISTORY)
            or {i for i,n in s["train"] if n==8}!=set(fitted_starts)
            or any(n!=1 for _,n in s["replay"]) or not set(s["required"][b])<=set(HISTORY)):
        raise ValueError("invalid retention specification")
    old=compare(history,HISTORY,s["required"][b])
    count=compare(fresh,NEW)
    writer=compare(lists,NEW)
    paired=pair_results(fresh,STARTS)
    guarded=pair_results(history,fitted_starts)
    missing=sorted(set(fitted)-history["paired"])
    new_lengths=compare(fresh,[c for c in NEW if c[1] not in t.LENGTHS])
    passed=(not any(m["lost"] for m in (old,count,writer,paired)) and not missing
            and bool(paired["gained"]) and bool(new_lengths["gains"]))
    return dict(passed=passed,history=old,missing=missing,fitted_pairs=guarded,fresh=count,
                pairs=paired,novel=new_lengths,lists=writer,list_pairs=pair_results(lists,STARTS),
                by_length={n:compare(fresh,[c for c in NEW if c[1]==n]) for n in LENGTHS},
                writer_by_length={n:compare(lists,[c for c in NEW if c[1]==n]) for n in LENGTHS})


def audit(a,s,b):
    root=a.dest/b
    if t.read(root/"manifest.json")!=manifest(a,b):
        raise ValueError("changed generation records")
    data={(name,kind):t.read(root/f"{name}-{kind}.json") for name in ARMS
          for kind in ("history","fresh","lists")}
    table=ev.pieces(a.model,{i for rows in data.values() for row in rows for i in row["tokens"]})
    good={k:{} for k in ("history","fresh","lists")}
    for name in ARMS:
        for kind,cases in (("history",HISTORY),("fresh",NEW),("lists",NEW)):
            success=set()
            for k,(c,row) in enumerate(zip(cases,data[name,kind],strict=True)):
                if kind=="lists":
                    count=data[name,"fresh"][k]
                    ev.validate(row,table,prompts.question(c,"using_bare",count),128,64)
                    ok=ev.judged(row,*c)[0]
                else:
                    ev.validate(row,table,prompts.question(c,"bare"),12,0)
                    ok=t.count_value(row)==len(range(c[0],sum(c)))
                if ok:
                    success.add(c)
            good[kind][name]=success
    report=judge(s,b,**good)
    report["responses"]={}
    for name in ARMS:
        observed=data[name,"fresh"]
        report["responses"][name]={n:dict(Counter(str(t.count_value(row))
            for c,row in zip(NEW,observed,strict=True) if c[1]==n)) for n in LENGTHS}
    return report
