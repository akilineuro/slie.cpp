"""Independent per-item outcome comparison on reopened lexicon checkpoints."""
from experiments.lexicon_panel import read, save, sha, ROOT, MODEL, QWEN, MODES


def changes(left, right, pos):
    if not left or len(left)!=len(right):
        raise ValueError("incomplete review")
    pairs = [(x[pos],y[pos]) for x,y in zip(left,right,strict=True)]
    if any(type(v) is not bool for pair in pairs for v in pair):
        raise ValueError("missing grade")
    return dict(before=sum(a for a,b in pairs),after=sum(b for a,b in pairs),
                gained=[i for i,(a,b) in enumerate(pairs) if b and not a],
                lost=[i for i,(a,b) in enumerate(pairs) if a and not b])


def contrast(rows):
    if len(rows)!=4:
        raise ValueError("expected two paired inputs")
    return dict(both=[i for i in range(2) if rows[i][1] and rows[i+2][1]],
                identical=[i for i in range(2) if rows[i][2]==rows[i+2][2]])


def review():
    spec,policy = read("design"),read("policy")
    pin = sha(ROOT/"design.json")
    if (sha(MODEL)!=QWEN or policy["protocol"]!=pin or spec["parent"]!=QWEN
            or sha(ROOT/"original.json")!=policy["original"]
            or sha(ROOT/"training.json")!=spec["training"]):
        raise ValueError("unbound review")
    stages = ["original","A","ordinary"]
    if (ROOT/"protected-fit.json").exists():
        stages.append("protected")
        protected = read("protected-fit")
        if not protected["audit"][-1]["accepted"]:
            raise ValueError("rejected export")
    else:
        protected = read("protected-rejection")
    ordinary = read("ordinary-fit")
    if any(ordinary[k]!=protected[k] for k in ("key","indices","parent","roles","policy")):
        raise ValueError("unmatched B arms")
    if protected["policy"]!=sha(ROOT/"policy.json"):
        raise ValueError("different fitting rule")
    data = {}
    for stage in stages:
        report = read(stage)
        if report["design"]!=pin:
            raise ValueError("changed design")
        if stage=="original":
            if report["model"]!=QWEN:
                raise ValueError("wrong baseline")
        else:
            fit = read(stage+"-fit")
            parent = QWEN if stage=="A" else data["A"]["model"]
            if (fit["digest"]!=report["model"] or fit["parent"]!=parent
                    or sha(ROOT/(stage+".gguf"))!=fit["digest"]
                    or fit["policy"]!=sha(ROOT/"policy.json")):
                raise ValueError("unbound score")
        for mode in MODES:
            if any(len(report[mode][k])!=len(rows) for k,rows in spec["panels"].items()):
                raise ValueError("incomplete panel")
        data[stage] = report
    pairs = {}
    for stage in stages[1:]:
        for start in (["original"] if stage=="A" else ["original","A"]):
            by_mode = {}
            for mode in MODES:
                groups = {}
                for k in spec["panels"]:
                    left,right = data[start][mode][k],data[stage][mode][k]
                    groups[k] = dict(first=changes(left,right,0),exact=changes(left,right,1))
                    if k.endswith(("_teach","_novel","_wording")):
                        groups[k]["contrast"] = contrast(right)
                by_mode[mode] = groups
            pairs[start+"-to-"+stage] = by_mode
    return dict(pairs=pairs,protected_status=protected.get("reason","exported"),
                scores={stage:sha(ROOT/(stage+".json")) for stage in stages})


if __name__=="__main__":
    save("review",review())
