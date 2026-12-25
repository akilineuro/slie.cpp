"""Explain the first operator decision in the frozen rename panel."""
import argparse
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.repaired_eval import check_files, judge, panels, read, BACKENDS
from experiments.contract_probe import batch_encode


def pairs(groups):
    # Match all text after the function name. The panel orders differ.
    def key(task):
        return task.prompt.split("(", 1)[1], task.target
    source = {key(t): t for t in groups["source"]}
    renamed = {key(t): t for t in groups["renamed"]}
    if len(source) != 12 or source.keys() != renamed.keys() or len(groups["renamed"]) != 12 or len(groups["source"]) != 12:
        raise ValueError("unmatched rename panel")
    for k, task in source.items():
        if task.prompt == renamed[k].prompt:
            raise ValueError("function name did not change")
        yield task, renamed[k]


def decision(row, ids):
    scores = {op: float(row[f"score_{token}"]) for op, token in ids.items()}
    if not all(map(math.isfinite, scores.values())):
        raise ValueError("invalid operator scores")
    top = max(scores, key=scores.get)
    if ids[top] != int(row["predicted"]):
        raise ValueError("winner outside operator set")
    margin = scores["^"] - max(scores["&"], scores["|"])
    return dict(top=top, xor_margin=margin, scores=scores)


def diagnose(root, out, model, build):
    digest = check_files(root, out, model)
    groups = panels(root)
    if judge(out, digest, groups) != read(out, "results"):
        raise ValueError("invalid source evaluation")
    runs = [read(out, b)["trials"] for b in BACKENDS]
    records = [(group,t) for pair in pairs(groups) for group,t in zip(("source","renamed"),pair)]
    texts = [" "+op for op in "^&|"] + [t.prompt for _,t in records]
    tokens = batch_encode(build, model, texts)
    ids = {}
    for op in "^&|":
        ids[op], = tokens[" "+op]
    payload, expected = [], []
    for group, t in records:
        traces = [[arm[name]["entries"][group]["traces"][t.name] for name in ("base","trained")]
                  for arm in runs]
        if any(len(trace)<3 or bytes.fromhex(trace[0][1]+trace[1][1]).decode() != " "+t.left
               or trace[:2] != traces[0][0][:2] for pair in traces for trace in pair):
            raise ValueError("earlier divergence")
        prefix = tokens[t.prompt]+[e[0] for e in traces[0][0][:2]]
        payload.append(" ".join(map(str,[len(prefix),*prefix,ids[t.target]])))
        expected.append((len(prefix), [[trace[2][0] for trace in pair] for pair in traces]))
    flags = [arg for token in ids.values() for arg in ("--watch",str(token))]
    raw = subprocess.check_output([build/"slie","explain-sequences",model,*flags,out/"repair.slie"],
                                  input="\n".join(payload)+"\n",text=True,timeout=180)
    rows = list(csv.DictReader(io.StringIO(raw),delimiter="\t"))
    if len(rows) != 2*len(records):
        raise ValueError("missing decision rows")
    results = []
    for i,(group,t) in enumerate(records):
        pos, predictions = expected[i]
        decisions = []
        for j,adapter in enumerate(("base",digest)):
            row = rows[2*i+j]
            if ((int(row["row"]),int(row["position"]),row["adapter"],int(row["target"])) !=
                    (i,pos,adapter,ids[t.target]) or
                    int(row["predicted"]) != predictions[BACKENDS.index("cpu")][j]):
                raise ValueError(f"CPU trace mismatch at {t.name}")
            decisions.append(decision(row,ids))
        base, trained = decisions
        # The CLI scores CPU features. Preserve distinct device predictions.
        op = {v:k for k,v in ids.items()}
        observed = {b:dict(base=op[x],trained=op[y]) for b,(x,y) in zip(BACKENDS,predictions)}
        results.append(dict(group=group,name=t.name,target=t.target,position=pos,observed=observed,base=base,
                            trained=trained,shift=trained["xor_margin"]-base["xor_margin"]))
    return dict(adapter=digest,decisions=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--model",type=Path,default=Path("models/qwen.gguf"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    a = parser.parse_args()
    print(json.dumps(diagnose(a.root,a.out,a.model,a.build),indent=2,allow_nan=False))
