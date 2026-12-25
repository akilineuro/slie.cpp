"""Replay intermediate decisions lost in the joint repair trial."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import range_joint as trial, range_joint_eval as ev
from experiments.range_ablation import restore
from experiments.range_ablation_eval import compare
from experiments.range_retention import results,read


def panels():
    return dict(starts=[(i,8,True) for i in range(128,144)],
                lengths=[(i,n,True) for n in (2,14) for i in range(8)],
                both=[(i,2 if i%2==0 else 14,True) for i in range(144,160)])


def guard(case,text):
    i,n,_ = case
    expected = str(list(range(i,i+n)))
    for k,(want,got) in enumerate(zip(expected,text)):
        if want!=got:
            if (want,got)==(",","]") or (expected[:k].endswith("79, ") and (want,got)==("8","7")):
                return k
            break
    return None


def design(a):
    spec = trial.design(a)
    a.dest = a.joint
    ev.check(a,spec)
    raw = restore((a.previous/"copy.slie").read_bytes(),(a.dest/"joint.slie").read_bytes())
    additional = sum(spec["fresh"].values(),[])
    groups = [*trial.HISTORY,additional]
    extra = set()
    required = {}
    for b in trial.BACKENDS:
        compare(a,spec,b,raw[-32:].hex())
        keep = set(spec["required"][b])
        for arm in ("base","parent"):
            keep |= results(read(a.dest/f"{b}-{arm}.json"),additional)
        for j,cases in enumerate(groups):
            label = f"history{j}" if j<len(trial.HISTORY) else "child"
            filename = f"{b}-{label}.json"
            runs = (read(a.dest/filename),read(a.dest/"restore"/filename)["rows"])
            for rows in runs:
                keep |= results(rows,cases)
                for c,row in zip(cases,rows,strict=True):
                    k = guard(c,row["text"])
                    if k is not None:
                        extra.add((c,k))
        required[b] = sorted(keep)
    fresh = panels()
    all_cases = sum(groups,[])+sum(fresh.values(),[])
    if len(set(all_cases))!=320 or not extra:
        raise ValueError("missing replay or overlapping panels")
    return dict(spec,required=required,additional=additional,intermediate=sorted(extra),fresh=fresh)


if __name__=="__main__":
    a = trial.arguments(intermediate=True)
    spec = design(a)
    if a.rectified:
        spec["rectified"] = True
    a.dest = a.destination
    if a.action=="fit":
        trial.fit(a,spec)
    else:
        ev.run(a,spec)
