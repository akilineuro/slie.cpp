"""Recompute matched-engine chat statistics and verify every recorded output."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


def positive(x):
    if type(x) not in (float,int) or not isfinite(x) or x<=0:
        raise ValueError("invalid elapsed time")
    return x


def summarize(runs, repeats):
    if len(runs)!=4 or type(repeats) is not int or repeats<1:
        raise ValueError("expected four paired runs with measured samples")
    baseline = None
    totals = {"old":[],"new":[]}
    for name,run in zip(("old","new","new","old"),runs):
        samples = run["samples"]
        if len(samples)!=repeats+1:
            raise ValueError("wrong sample count")
        positive(run["setup_s"])
        for j,sample in enumerate(samples):
            ids = sample["tokens"]
            if (len(ids)!=24 or any(not 1<=len(row)<=8 or any(type(t) is not int or t<0 for t in row)
                                   for row in ids)):
                raise ValueError("invalid token records")
            if baseline is None:
                baseline = ids
            if baseline!=ids:
                raise ValueError("changed output")
            first = positive(sample["first_s"])
            decode = positive(sample["decode_s"])
            if j:
                totals[name].append(positive(sample["submit_s"])+first+decode)
    medians = {}
    for name,pair in (("old",[runs[0],runs[3]]),("new",runs[1:3])):
        medians[name] = {"setup_s":median(r["setup_s"] for r in pair)}
        for key in ("first_s","decode_s"):
            medians[name][key] = median(s[key] for r in pair for s in r["samples"][1:])
    return medians,{name:median(x) for name,x in totals.items()},sum(map(len,baseline))


def audit(root):
    def load(name):
        return json.loads((root/name).read_text())
    protocol = load("protocol.json")
    if protocol["engines"]["old"]==protocol["engines"]["new"]:
        raise ValueError("identical engine digests")
    for fmt in protocol["formats"]:
        runs = [load(f"{fmt}-{i}-{name}.json") for i,name in enumerate(("old","new","new","old"))]
        summary,elapsed,tokens = summarize(runs,protocol["repeats"])
        if summary!=load(f"{fmt}-summary.json"):
            raise ValueError("summary mismatch")
        print(fmt,tokens,"IDs per burst",elapsed,"reduction",round(100*(1-elapsed["new"]/elapsed["old"]),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    audit(parser.parse_args().directory)
