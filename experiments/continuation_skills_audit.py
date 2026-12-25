"""Read-only paired review of each offline GGUF. No release authority."""
from pathlib import Path
import json
from experiments.continuation_skills import ROOT, STAGES, panel, freeze, sha
from experiments.row_skills_audit import verify_bytes
from experiments.growth_score import compare


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def review(panels,original,parent,child,skill):
    """Keep original and parent comparisons distinct, including unrequested regressions."""
    references = {"original":original,"parent":parent}
    details = {}
    failures = []
    for ref,group in references.items():
        changes = compare(group,child,panels)
        details[ref] = changes
        for mode,items in changes.items():
            if items["calibration_changed"]:
                failures.append([ref,mode,"calibration","drift"])
            for name in panels:
                for metric in ("first","exact"):
                    delta = items[name][metric]
                    if delta["losses"]:
                        failures.append([ref,mode,name,metric,"lost"])
                    if name=="retention" and not delta["from"]:
                        failures.append([ref,mode,name,metric,"no prior controls"])
                    if name in (skill,skill+"_new",skill+"_wording") and not delta["gains"]:
                        failures.append([ref,mode,name,metric,"no gain"])
    return dict(changes=details,failures=failures,local_pass=not failures)


def audit():
    assessment,cal,ids,spec = freeze()
    policy = read("policy")
    train = read("train")
    if (sha(ROOT/"train.json")!=policy["train"] or sha(ROOT/"design.json")!=policy["design"]
            or panel.canonical(spec)!=(ROOT/"design.json").read_bytes()):
        raise ValueError("unbound trial")
    # Check every teacher-forced position including stops against each protected split.
    training = {tuple(x+y[:i]) for k in ("A","B") for x,y in train[k] for i in range(len(y))}
    plan = {tuple(x+y[:i]) for x,y in train["planning"] for i in range(len(y))}
    plan.update(map(tuple,train["anchors"]))
    reserved = set(ids[1:])
    for i,(tag,_,_) in enumerate(assessment.targets,1):
        if tag!="repair":
            reserved.update((assessment.encoded[i],assessment.encoded[i+len(assessment.targets)]))
    if training&plan or plan&reserved or training&reserved:
        raise ValueError("overlap")
    files = {s:ROOT/(s+".gguf") for s in STAGES}
    files["original"]=panel.MODEL
    data = {s:read(s) for s in STAGES}
    output = {}
    for stage,path in files.items():
        child = data[stage]
        if sha(path)!=child["model"] or child["design"]!=policy["design"]:
            raise ValueError("unbound evaluation")
        if stage=="original":
            if child["model"]!=panel.ORIGINAL:
                raise ValueError("original changed")
            continue
        parent = "original" if stage.endswith("A") else stage[:-1]+"A"
        fit = read(stage+"-fit")
        rows = sorted({t for _,y in train[stage[-1]] for t in y})
        if (fit["model"]!=child["model"] or fit["parent"]!=data[parent]["model"]
                or fit["rows"]!=rows or fit["training"]!=policy["train"]
                or fit["script"]!=sha(Path("experiments/continuation_skills_fit.py"))
                or fit["solver"]!=sha(Path("python/slie_cpp/row_learning.py"))
                or stage.startswith("safe")!=bool(fit.get("continuations"))):
            raise ValueError("wrong intervention or lineage")
        checked = verify_bytes(files[parent],path,rows)
        evidence = review(spec["panels"],data["original"],data[parent],child,stage[-1])
        prior_ok = parent=="original" or output[parent]["both_stages_pass"]
        output[stage] = dict(evidence,storage=checked,both_stages_pass=prior_ok and evidence["local_pass"])
        print(stage,checked,evidence["failures"],flush=True)
    return output


if __name__=="__main__":
    panel.save(ROOT/"audit.json",audit())
