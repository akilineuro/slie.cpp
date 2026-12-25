"""Audit paired, teacher-forced punctuation traces against actual greedy output."""
import csv
from collections import Counter
import math
from statistics import fmean

from experiments.range_growth import answer
from experiments.range_retention import BACKENDS,read


def parse(stream,versions,entries,watch=(11,60)):
    reader = csv.DictReader(stream,delimiter="\t")
    if not {11,60}<=set(watch) or len(watch)!=len(set(watch)):
        raise ValueError("expected distinct watches including punctuation")
    names=[f"score_{t}" for t in watch]
    if reader.fieldnames!="row position adapter target predicted nll top_score".split()+names:
        raise ValueError("unexpected probe schema")
    rows = {}
    for i,pos,c,k,want in entries:
        key = c,k
        if key in rows or want not in watch:
            raise ValueError("duplicate or unknown decision")
        snapshots = []
        for tag in versions:
            row = next(reader,None)
            if not row or None in row or None in row.values() or (
                    row["row"],row["position"],row["adapter"],row["target"])!=(str(i),str(pos),tag,str(want)):
                raise ValueError("mismatched prefix or version")
            pred = int(row["predicted"])
            nll,top = float(row["nll"]),float(row["top_score"])
            scores = {t:float(row[name]) for t,name in zip(watch,names,strict=True)}
            comma,close=scores[11],scores[60]
            if (not all(map(math.isfinite,(top,nll,*scores.values()))) or not 0<=pred<151936
                    or top<max(scores.values()) or scores.get(pred,top)!=top
                    or nll+1e-8<top-scores[want] or nll>top-scores[want]+math.log(151936)+1e-8):
                raise ValueError("invalid score, winner or loss")
            snapshots.append(dict(pred=pred,nll=nll,comma=comma,close=close))
        rows[key] = snapshots
    if next(reader,None) is not None:
        raise ValueError("unexpected trailing probe")
    return rows


def generated(a,spec,b,cases):
    def load(folder,label):
        return read(folder/f"{b}-{label}.json")
    old,new = [],[]
    for j in range(len(spec["history"])):
        label = f"history{j}"
        old.extend(load(a.sixth/"rectified",label if j<len(spec["history"])-1 else "child"))
        new.extend(load(a.growth,label))
    old.extend(load(a.growth,"parent"))
    new.extend(load(a.growth,"child"))
    def index(rows):
        by_case = {}
        for c,row in zip(cases,rows,strict=True):
            if (row["start"],row["length"],row["hit"])!=c:
                raise ValueError("wrong generation control")
            by_case[c] = row
        return by_case
    return index(old),index(new)


def summarize(data,controls):
    metrics = {}
    for j,tag in enumerate(("base","parent","growth")):
        errors = set()
        for (c,k),arms in data.items():
            want = 11 if answer(c)[k]=="," else 60
            if arms[j]["pred"]!=want:
                errors.add((c,k))
        stats = dict(incorrect=len(errors),affected_prompts=len({c for c,k in errors}),
                     premature=sum(answer(c)[k]=="," and data[c,k][j]["pred"]==60 for c,k in errors),
                     overshoot=sum(answer(c)[k]=="]" and data[c,k][j]["pred"]==11 for c,k in errors),
                     mean_nll=fmean(arms[j]["nll"] for arms in data.values()))
        if j:
            observed = controls[j-1]
            reached = {(c,k) for c,k in data if exposure(c,k,observed[c]) is not None}
            mismatched = {(c,k) for c,k in reached if observed[c]["trace"][k][0]!=data[c,k][j]["pred"]}
            correct = {c for c,k in data if observed[c]["ok"]}
            stats.update(reached=len(reached),different_winners=len(mismatched),
                         hidden_errors=len(errors-reached),
                         clean_but_wrong=len({c for c,k in data}-correct-{c for c,k in errors}))
        metrics[tag] = stats
    changes = Counter()
    for (c,k),(_,old,new) in data.items():
        want = 11 if answer(c)[k]=="," else 60
        changes["retained" if old["pred"]==new["pred"]==want else
                "lost" if old["pred"]==want else "fixed" if new["pred"]==want else "still_wrong"] += 1
    return dict(positions=len(data),changes=dict(changes),metrics=metrics)


def exposure(case,k,actual):
    if not actual["text"].startswith(answer(case)[:k]) or len(actual["trace"])<=k:
        return None
    return actual["trace"][k][0]


def partition(paired,actual):
    groups = dict(preserve=[],repair=[],hidden=[],disagree=[],unstable=[])
    for c,k in sorted(paired["cpu"]):
        want = 11 if answer(c)[k]=="," else 60
        preds = [paired[b][c,k][2]["pred"] for b in BACKENDS]
        observed = [exposure(c,k,actual[b][c]) for b in BACKENDS]
        if any(x is not None and p!=x for x,p in zip(observed,preds,strict=True)):
            label = "unstable"
        elif preds[0]!=preds[1]:
            label = "disagree"
        elif preds[0]==want:
            label = "preserve"
        elif None in observed:
            label = "hidden"
        else:
            label = "repair"
        groups[label].append((c,k))
    return groups


def nonpunctuation(groups,actual):
    # Only count cases whose entire punctuation path agrees on both devices.
    complete = {c for c,k in groups["preserve"]}
    for label in ("repair","hidden","disagree","unstable"):
        complete.difference_update(c for c,k in groups[label])
    failures = {}
    for c in sorted(complete):
        for b in BACKENDS:
            row = actual[b][c]
            if row["ok"]:
                continue
            text,y = row["text"],answer(c)
            offset = next((k for k,(x,z) in enumerate(zip(text,y)) if x!=z),min(len(text),len(y)))
            failures.setdefault(c,{})[b] = dict(offset=offset,expected=y[offset:offset+1],
                                                 observed=text[offset:offset+1])
    shared = []
    for c,by_backend in failures.items():
        if (set(by_backend)==set(BACKENDS) and by_backend["cpu"]==by_backend["metal"]
                and by_backend["cpu"]["expected"].isdigit()
                and by_backend["cpu"]["observed"].isdigit()
                and 1<=by_backend["cpu"]["offset"]<=len(str(c[0]))):
            shared.append((c,by_backend["cpu"]["offset"]))
    return dict(prompts=len(complete),errors=sorted(failures.items()),shared_start_errors=shared)


def evaluate(a,spec,reports,versions,cases,entries):
    answers = {}
    paired,actual = {},{}
    old_cases = set(sum([panel for panel,limit in spec["history"]],[]))
    for b in BACKENDS:
        with (a.directory/f"{b}.tsv").open() as stream:
            data = parse(stream,versions,entries)
        paired[b] = data
        controls = generated(a,spec,b,cases)
        actual[b] = controls[1]
        def panel(allowed):
            return summarize({key:arms for key,arms in data.items() if key[0] in allowed},controls)
        failures = []
        for d in reports[b]["decisions"]:
            if d["status"]=="complete":
                continue
            c,k = d["case"],d["first_error"]
            key = c,k
            want = answer(c)[k]
            predictions = [arm["pred"] for arm in data[key]] if key in data else []
            failures.append(dict(case=c,offset=k,expected=want,predictions=predictions))
        lengths = {}
        for n in sorted({c[1] for c in cases}):
            subset = {c for c in cases if c[1]==n}
            metrics = panel(subset)["metrics"]["growth"]
            lengths[n] = dict(cases=len(subset),commas=len(subset)*(n-1),
                              premature=metrics["premature"],overshoot=metrics["overshoot"])
        answers[b] = dict(history=panel(old_cases),latest=panel(set(cases)-old_cases),
                          all=panel(set(cases)),incomplete_repairs=failures,by_length=lengths)
    groups = partition(paired,actual)
    return dict(versions=versions,reports=answers,nonpunctuation=nonpunctuation(groups,actual),**groups)
