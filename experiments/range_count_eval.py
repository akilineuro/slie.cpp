"""Independent count validation, held-out transfer and frozen-writer comparison."""
from collections import Counter

from experiments import range_count_fit as fit,range_length as t,range_count as prompts,range_length_eval as ev


def changes(cases,before,after):
    cases=set(cases)
    old=before&cases
    new=after&cases
    return dict(total=len(cases),base=len(old),learned=len(new),gains=sorted(new-old),lost=sorted(old-new))


def passed(counts,lists,targets,replay):
    return (targets==counts["seen"]["learned"] and not counts["seen"]["lost"] and replay
            and all(not counts[g]["lost"] and counts[g]["gains"] for g in ("starts","lengths"))
            and not lists["all"]["lost"] and bool(lists["all"]["gains"]))


def score(a,s,b):
    root=a.dest/b
    names=[f"{arm}-{kind}.json" for arm in ("base","learned") for kind in ("counts","lists")]
    if t.read(root/"manifest.json")!={name:t.fingerprint(root/name) for name in names}:
        raise ValueError("modified count records")
    data={name:t.read(root/name) for name in names}
    table=ev.pieces(a.model,{i for rows in data.values() for row in rows for i in row["tokens"]})
    counts,lists,mechanism=[],[],{}
    for arm in ("base","learned"):
        rows=data[arm+"-counts.json"]
        good=set()
        response=Counter()
        for c,row in zip(t.CASES+fit.FRESH,rows,strict=True):
            ev.validate(row,table,prompts.question(c,"bare"),12,0)
            value=t.count_value(row)
            if value==sum(1 for _ in range(c[0],c[0]+c[1])):
                good.add(c)
            if c in fit.FRESH:
                response[str(value)]+=1
        counts.append(good)
        complete=set()
        joint=Counter()
        for c,row,count in zip(fit.FRESH,data[arm+"-lists.json"],rows[len(t.CASES):],strict=True):
            ev.validate(row,table,prompts.question(c,"using_bare",count),128,64)
            ok,size=ev.judged(row,*c)
            if ok:
                complete.add(c)
            joint[("count_ok" if c in good else "count_failed")+
                  ("/complete" if ok else "/wrong_values" if size==c[1] else "/wrong_size_or_format")]+=1
        lists.append(complete)
        mechanism[arm]=dict(joint=dict(joint),fresh_counts=dict(response))
    groups=dict(seen=t.CASES,starts=[c for c in fit.FRESH if c[1] in t.LENGTHS],
                lengths=[c for c in fit.FRESH if c[1] not in t.LENGTHS])
    count_results={key:changes(cases,*counts) for key,cases in groups.items()}
    def panel(sets):
        return {n:changes([c for c in fit.FRESH if c[1]==n],*sets) for n in sorted({c[1] for c in fit.FRESH})}
    list_results=dict(all=changes(fit.FRESH,*lists),by_length=panel(lists))
    replay=set(s["replay"])<=counts[1]
    return dict(passed=passed(count_results,list_results,len(t.CASES),replay),counts=count_results,
                by_length=panel(counts),lists=list_results,replay_kept=replay,
                repairs=len(set(s["train"])&counts[1]),mechanism=mechanism)


def audit(a,s):
    reports={b:score(a,s,b) for b in t.BACKENDS}
    return dict(passed=all(v["passed"] for v in reports.values()),reports=reports)
