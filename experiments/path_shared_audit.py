"""Independent native outcome comparison for the frozen single-projection study."""
from pathlib import Path
from experiments.path_shared import ROOT, bind, panel, read, sha
from experiments.growth_score import compare


def assess(groups, original, control, edited):
    failures = []
    comparisons = {}
    credit = {}
    for name,reference in (("original",original),("control",control)):
        delta = compare(reference,edited,groups)
        comparisons[name] = delta
        for mode,rows in delta.items():
            if rows["calibration_changed"]:
                failures.append([name,mode,"calibration","changed"])
            for group in groups:
                for metric in ("first","exact"):
                    item = rows[group][metric]
                    if item["losses"]:
                        failures.append([name,mode,group,metric,"lost"])
                    if group!="retention" and not item["gains"]:
                        reason = "saturated" if item["from"]==len(groups[group]) else "no_gain"
                        failures.append([name,mode,group,metric,reason])
    for mode in ("plain","cached"):
        credit[mode] = {}
        for group in groups:
            left,right = (v[mode][group]["exact"] for v in comparisons.values())
            credit[mode][group] = sorted(set(left["gains"]) & set(right["gains"]))
            if group!="retention" and not credit[mode][group]:
                failures.append([mode,group,"no_joint_credit"])
    return dict(comparisons=comparisons,credit=credit,conversion=compare(original,control,groups),
                failures=failures,passed=not failures)


def run():
    policy,fit = read("policy"),read("fit")
    spec = bind()[-1]
    if (panel.canonical(spec)!=(ROOT/"design.json").read_bytes()
            or any(sha(ROOT/(k+".json"))!=policy[k] for k in ("design","train"))
            or fit["solver"]!=sha(Path("python/slie_cpp/shared_projection.py"))
            or fit["script"]!=sha(Path("experiments/path_shared_fit.py"))
            or fit["update"]!=sha(ROOT/"edits"/(spec["projection"]+".bin"))
            or fit["parent"]!=panel.ORIGINAL or fit["projection"]!=spec["projection"]
            or fit["training"]!=policy["train"]):
        raise ValueError("changed study")
    models = {"original":panel.ORIGINAL,"control":read("conversion")["model"],"candidate":fit["model"]}
    for key,digest in models.items():
        path = panel.MODEL if key=="original" else ROOT/(key+".gguf")
        if sha(path)!=digest or read(key)["model"]!=digest or read(key)["design"]!=policy["design"]:
            raise ValueError("changed checkpoint or scores")
    result = assess(spec["panels"],read("original"),read("control"),read("candidate"))
    result.update(models=models,policy=policy)
    panel.save(ROOT/"audit.json",result)
    print(result["credit"])
    print(result["failures"])


if __name__=="__main__":
    run()
