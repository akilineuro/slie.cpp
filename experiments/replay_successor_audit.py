"""Paired exact and first-token scoring of saved checkpoints with independent vetoes."""
from experiments.continuation_skills_audit import review
from experiments.replay_successor import ROOT, bind, panel, read, sha
from slie_cpp.row_audit import verify_export


def assess(groups, original, parent, candidate, stage, checks):
    result = review(groups, original, parent, candidate, stage[-1])
    failures = result["failures"]
    if stage.endswith("B"):
        for ref, comparison in result["changes"].items():
            for mode, items in comparison.items():
                for metric in ("first","exact"):
                    if not items["combine"][metric]["gains"]:
                        failures.append([ref,mode,"combine",metric,"no gain"])
        for key in ("plain","cached","review"):
            if checks[key]["passed"] is not True:
                failures.append(["parent",key,"replay","failed"])
    result["local_pass"] = not failures
    return result


def run():
    policy = read("policy")
    groups = bind()[-1]
    if (panel.canonical(groups)!=(ROOT/"design.json").read_bytes()
            or any(sha(ROOT/(k+".json"))!=policy[k] for k in ("train","design"))
            or sha(panel.MODEL)!=panel.ORIGINAL):
        raise ValueError("changed study")
    train = read("train")
    guards = read("guards")
    n = len(train["A"])//2
    for mode,rows in (("plain",train["A"][:n]),("cached",train["A"][n:])):
        if guards[mode]!=[x+y[:i] for x,y in rows for i in range(len(y))]:
            raise ValueError("wrong replay")
    initial = read("original")
    if initial["model"]!=panel.ORIGINAL or initial["design"]!=policy["design"]:
        raise ValueError("different reference")
    results = {}
    for stage in ("A","plainB","pairedB"):
        score = read(stage)
        fit = read(stage+"-fit")
        checks = read(stage+"-checks")
        parent = initial if stage=="A" else read("A")
        path = panel.MODEL if stage=="A" else ROOT/"A.gguf"
        count = len(train["anchors"])
        if stage!="A":
            if guards["parent"]!=parent["model"]:
                raise ValueError("wrong replay checkpoint")
            count += len(guards["plain"])
            if stage=="pairedB":
                count += len(guards["cached"])
        targets = [t for _,y in train[stage[-1]] for t in y]
        if (fit["anchors"]!=count or fit["training"]!=policy["train"]
                or fit["rows"]!=sorted(set(targets)) or fit["parent"]!=parent["model"]
                or fit["request"]!=("-" if stage=="A" else sha(ROOT/"guards.json"))
                or score["model"]!=fit["model"] or score["design"]!=policy["design"]
                or checks["storage"]!=verify_export(path,ROOT/(stage+".gguf"),parent["model"],
                                                   score["model"],targets)):
            raise ValueError("unbound checkpoint")
        result = assess(groups["panels"],initial,parent,score,stage,checks)
        results[stage] = result
        print(stage,"local pass",result["local_pass"])
        for mode, items in result["changes"]["parent"].items():
            print(mode,"calibration changes",len(items["calibration_changed"]))
            for key in groups["panels"]:
                change = items[key]["exact"]
                print(key,change["from"],change["to"],"lost",change["losses"])
    panel.save(ROOT/"audit.json",results)


if __name__=="__main__":
    run()
