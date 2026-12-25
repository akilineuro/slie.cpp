"""Review both instructions together, including conflicting answers and lost gains."""
from pathlib import Path
from experiments.paired_skills import ROOT, STAGES, read, panel
from slie_cpp.evaluation.engine import sha


def pairs(left, right):
    result = {"both": [], "same_output": [], "only_A": [], "only_B": [], "neither": []}
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if a[2] == b[2]:
            result["same_output"].append(i)
        key = ("both" if b[1] else "only_A") if a[1] else ("only_B" if b[1] else "neither")
        result[key].append(i)
    return result


def review():
    policy = read("policy")
    if any(sha(Path(p)) != h for p,h in policy["inputs"].items()):
        raise ValueError("policy inputs changed")
    data = {s: read(s) for s in STAGES}
    spec = read("design")
    groups = spec["panels"]
    seen = {v for key in ("A","B") for _,v in groups[key]}
    overlap = [i for i, (_,v) in enumerate(groups["combine"]) if v in seen]
    results = {"combination_overlap":overlap}
    for stage, record in data.items():
        if record["design"] != sha(ROOT/"design.json"):
            raise ValueError("stale panel")
        if stage != "original":
            fit = read(stage+"-fit")
            parent = data["original" if stage == "A" else "A"]["model"]
            if (fit["policy"] != sha(ROOT/"policy.json") or fit["parent"] != parent
                    or fit["digest"] != record["model"] or sha(ROOT/(stage+".gguf")) != fit["digest"]):
                raise ValueError("invalid fit lineage")
        elif sha(panel.MODEL) != record["model"] or record["model"] != panel.ORIGINAL:
            raise ValueError("changed original")
        results[stage] = {}
        for mode in ("plain", "cached"):
            rows = record[mode]
            clean = [i for i, r in enumerate(rows["combine"]) if i not in overlap and r[1]]
            scores = {"combination_without_overlap":clean}
            for suffix in ("", "_new", "_wording"):
                scores["pairs"+suffix] = pairs(rows["A"+suffix], rows["B"+suffix])
            results[stage][mode] = scores
    return results


if __name__ == "__main__":
    panel.save(ROOT/"joint.json", review())
