"""Measure effects of restoring one projection. All panels are development data."""
from collections import Counter
from experiments import range_joint as trial,range_joint_eval as joint
from experiments.range_decisions import WATCH,validate,fork
from experiments.range_retention import results,read


def effects(before,after):
    counts = Counter()
    max_other = 0
    for left,right in zip(before,after,strict=True):
        diff = fork(left["trace"],right["trace"])
        if diff is None:
            continue
        j = diff["position"]
        a,b = left["trace"][j][1],right["trace"][j][1]
        max_other = max(max_other,max(abs(x-y) for t,x,y in zip(WATCH,a,b,strict=True) if t!=60))
        key = "gain" if right["ok"] and not left["ok"] else "loss" if left["ok"] and not right["ok"] else "tie"
        counts[key+"/"+diff["decision"]] += 1
    return dict(changes=dict(counts),max_other_logit_change=max_other)


def compare(a,spec,backend,digest):
    report = joint.score(a,spec,backend)
    def restored(label,cases,limit):
        data = read(a.dest/"restore"/f"{backend}-{label}.json")
        if data["digest"]!=digest:
            raise ValueError("wrong intervention")
        for row in data["rows"]:
            validate(row,limit)
        return data["rows"],results(data["rows"],cases)
    def load(label):
        return read(a.dest/f"{backend}-{label}.json")
    original,intervention = [],[]
    new_history,old_history = set(),set()
    for i,cases in enumerate(trial.HISTORY):
        label = f"history{i}"
        rows = load(label)
        other,hits = restored(label,cases,48)
        original.extend(rows)
        intervention.extend(other)
        new_history |= hits
        old_history |= results(rows,cases)
    required = set(spec["required"][backend])
    starts = {c for c,pos in spec["train"] if pos!="end"}
    ends = {c for c,pos in spec["train"] if pos=="end"}
    fresh = sum(spec["fresh"].values(),[])
    rows,new = restored("child",fresh,spec["max_fresh"])
    controls = [results(load(k),fresh) for k in ("base","parent")]
    old = results(load("child"),fresh)
    original.extend(load("child"))
    intervention.extend(rows)
    groups = {k:[s&set(cases) for s in (*controls,new)] for k,cases in spec["fresh"].items()}
    alt = joint.judge(required,new_history,starts|ends,groups)
    return dict(historical_required=len(required),original_lost=len(report["lost"]),
                recovered=len((required-old_history)&new_history),still_lost=sorted(required-new_history),
                lost_since_joint=sorted(old_history-new_history),retained=len(required&new_history),
                joint_history=len(old_history),restored_history=len(new_history),
                start_repairs=[len(starts&s) for s in (old_history,new_history)],
                end_repairs=[len(ends&s) for s in (old_history,new_history)],
                fresh=[len(arm) for arm in (*controls,old,new)],
                groups=alt["groups"],meets_original_criteria=alt["passed"],
                attribution=effects(original,intervention))
