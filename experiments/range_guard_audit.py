"""Partition probed decisions by verified parent behavior on both backends."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.range_retention import read,BACKENDS


def partition(entries,reports):
    expected = {(tuple(case),k) for case,k in entries}
    if len(entries)!=len(expected) or not entries or set(reports)!=set(BACKENDS):
        raise ValueError("missing panels or duplicate decision")
    parents = {}
    summary = {}
    for b,rows in reports.items():
        counts = Counter()
        parents[b] = p = {}
        for row in rows:
            if row["observed"] is not None:
                continue
            case,k = tuple(row["case"]),row["offset"]
            i,n,_ = case
            key = case,k
            if (key not in expected or key in p or not row["replayed"]
                    or row["expected"]!=str(list(range(i,i+n)))[k]):
                raise ValueError("wrong prefix or replay label")
            for arm in ("base","parent","candidate"):
                score = row[arm]["close_minus_comma"]
                choice = row[arm]["choice"]
                if (not math.isfinite(score) or choice not in (",","]","7","8")
                        or (choice=="," and score>0) or (choice=="]" and score<0)):
                    raise ValueError("invalid prefix decision")
                counts[arm+"_correct"] += int(choice==row["expected"])
            p[key] = row["parent"]["choice"]==row["expected"]
            counts["changed"] += int(row["parent"]["choice"]!=row["candidate"]["choice"])
        if set(p)!=expected:
            raise ValueError("missing replay measurements")
        summary[b] = dict(counts)
    groups = dict(preserve=[],correct=[],disagree=[])
    for key in sorted(expected):
        votes = sum(p[key] for p in parents.values())
        groups["preserve" if votes==len(parents) else "disagree" if votes else "correct"].append(key)
    return dict(summary=summary,**groups)


if __name__=="__main__":
    directory = Path(sys.argv[1])
    entries = read(directory/"rectified"/"protocol.json")["intermediate"]
    reports = {b:read(directory/f"all-{b}.json") for b in BACKENDS}
    print(json.dumps(partition(entries,reports),indent=2))
