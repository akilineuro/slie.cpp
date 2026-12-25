"""Verify saved native traces and count transitions without fitting or choosing an arm."""
from pathlib import Path
import sys
from statistics import fmean

from experiments.ancestor_trial import tokenize
from experiments.window_source import MODEL, ORIGINAL, BUILD, canonical, sha, read
from slie_cpp.guard_audit import compare
from slie_cpp.sequence_targets import pieces
from slie_cpp.window_preview import compare as validate


def exact(trace):
    return all(t==w for t,w,_ in trace)


def transitions(parent,trial):
    if not parent or len(parent)!=len(trial):
        raise ValueError("missing panel")
    pairs = [(exact(a),exact(b)) for a,b in zip(parent,trial,strict=True)]
    return dict(count=len(pairs),parent=sum(a for a,b in pairs),correct=sum(b for a,b in pairs),
                lost=pairs.count((True,False)),gained=pairs.count((False,True)),
                opening=sum(row[0][0]==row[0][1] for row in trial),
                mean_opening_loss=fmean(row[0][2] for row in trial))


def first_change(trace,table):
    for j,(target,winner,_) in enumerate(trace):
        if target==winner:
            continue
        stop,raw = table[winner]
        kind = ("stop" if stop else "space" if raw.isspace() else "digit" if raw.isdigit()
                else "other")
        return dict(position=j,kind=kind,piece_hex=raw.hex())
    return None


def report(root):
    spec = read(root/"design.json")
    if sha(MODEL)!=ORIGINAL or spec["model"]!=ORIGINAL or spec["binary"]!=sha(BUILD/"slie"):
        raise ValueError("changed reference")
    rows = spec["rows"]
    raw = tokenize([s for r in rows for s in (r["prompt"],r["prompt"]+r["answer"])])
    checks = []
    for x,y in zip(raw[::2],raw[1::2],strict=True):
        if y[:len(x)]!=x or not y[len(x):]:
            raise ValueError("changed boundary")
        checks.append(dict(y=y[len(x):],selected=None))
    def load(arm,schedule):
        data = read(root/f"{arm}-{schedule}.json")
        if (data["design"]!=sha(root/"design.json") or data["schedule"]!=schedule
                or data["arm"]!=arm):
            raise ValueError("changed trace identity")
        validate(checks,data["traces"])
        return data["traces"]
    out = {}
    for arm in ("parent","control","guarded"):
        out[arm] = {}
        winners = []
        for schedule in ("batch","serial"):
            parent = load("parent",schedule)
            edited = load(arm,schedule)
            winners.append([[w for _,w,_ in seq] for seq in edited])
            table = pieces(MODEL,BUILD,{w for trace in edited for _,w,_ in trace})
            result = {}
            for mode in ("plain","header"):
                groups = {}
                for group in ("direct","transfer","planning","retention"):
                    indices = [i for i,r in enumerate(rows) if r["mode"]==mode and r["group"]==group]
                    baseline = [parent[i] for i in indices]
                    trial = [edited[i] for i in indices]
                    groups[group] = transitions(baseline,trial)
                    groups[group]["first_changes"] = [first_change(trace,table) for trace in trial]
                    if group=="planning":
                        eligible = [i for i in indices if exact(parent[i])]
                        if not eligible:
                            raise ValueError("no protected references")
                        groups["line_guard"] = compare([parent[i] for i in eligible],
                                                       [edited[i] for i in eligible])
                result[mode] = groups
            out[arm][schedule] = result
        out[arm]["same_winners"] = winners[0]==winners[1]
    (root/"report.json").write_bytes(canonical(out))
    for arm,d in out.items():
        print(arm,d["same_winners"])
        for mode,m in d["batch"].items():
            print(mode,[(k,v["correct"],v["opening"],v["lost"]) for k,v in m.items() if "correct" in v],
                  m["line_guard"]["passed"])


if __name__=="__main__":
    report(Path(sys.argv[1]))
