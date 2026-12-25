"""Verify exact duplicates once per task within a single offline reference call."""
from verified_trace import key
from count_replay_eval import grade as reference, check


def evaluate(spec,banks):
    count = len(spec["tasks"])
    check(count and len(spec["lengths"])==count and banks and
          all(len(bank)==count for bank in banks.values()),"panel dimensions")
    # Never share across task IDs even where identical token sequences occur.
    selected,rows,offsets = [],[],{k:[] for k in banks}
    for i in range(count):
        seen = {}
        for name,bank in banks.items():
            trace = key(bank[i])
            if trace not in seen:
                seen[trace] = len(rows)
                selected.append(i)
                rows.append(bank[i])
            offsets[name].append(seen[trace])
    sample = {k:[spec[k][i] for i in selected] for k in ("tasks","lengths")}
    marks,extra,lines = reference(sample,dict(unique=rows))
    labels,indices,answers = marks["unique"],extra["unique"],lines["unique"]
    check(len(labels)==len(answers)==len(rows) and all(type(i) is int and 0<=i<len(rows)
          and labels[i]=="unsupported" for i in indices) and len(set(indices))==len(indices),"grade output")
    supplemental = set(indices)
    def expand(values):
        return {name:[values[j] for j in ids] for name,ids in offsets.items()}
    extra = {name:[i for i,j in enumerate(ids) if j in supplemental] for name,ids in offsets.items()}
    return (expand(labels),extra,expand(answers)),len(rows)
