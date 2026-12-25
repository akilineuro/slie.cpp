"""Paired diagnostic outcomes for an offline expansion study. No release authority."""
import json
import sys
from pathlib import Path

from slie_cpp.evaluation.engine import sha


def compare(left, right, panels):
    result = {}
    for mode in ("plain", "cached"):
        a, b = left[mode], right[mode]
        controls = list(zip(a["calibration"], b["calibration"], strict=True))
        if not controls:
            raise ValueError("empty calibration")
        scores = {"calibration_changed": [i for i,(x,y) in enumerate(controls) if x != y]}
        for group, questions in panels.items():
            changes = {}
            for pos, name in enumerate(("first", "exact")):
                rows = [(x[pos], y[pos]) for x,y in zip(a[group], b[group], strict=True)]
                if not rows or len(rows) != len(questions) or any(
                    type(k) is not bool for row in rows for k in row
                ):
                    raise ValueError("invalid paired scores")
                changes[name] = {
                    "from": sum(x for x,_ in rows),
                    "to": sum(y for _,y in rows),
                    "gains": [i for i,(x,y) in enumerate(rows) if not x and y],
                    "losses": [i for i,(x,y) in enumerate(rows) if x and not y],
                }
            scores[group] = changes
        result[mode] = scores
    return result


def report(root):
    def read(name):
        return json.loads((root/(name+".json")).read_text())

    policy = read("policy")
    if any(sha(root/k) != v for k,v in policy["pins"].items()):
        raise ValueError("stale study")
    spec = read("design")
    models = {name: read(name) for name in ("original","A","B")}
    for name, data in models.items():
        expected = spec["parent"] if name == "original" else read(name+"-fit")["digest"]
        if data["design"] != sha(root/"design.json") or data["model"] != expected:
            raise ValueError("mismatched score identity")
        if name != "original" and sha(root/(name+".gguf")) != expected:
            raise ValueError("changed GGUF")
    return {
        left+"-to-"+right: compare(models[left],models[right],spec["panels"])
        for left,right in (("original","A"),("A","B"),("original","B"))
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
