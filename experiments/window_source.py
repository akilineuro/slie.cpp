"""Freeze only consented parent-correct planning traces. No gradient update."""
from dataclasses import replace
from pathlib import Path
import sys
from experiments.response_review import PIN, read, canonical, sha, MODEL, BUILD, ORIGINAL
from experiments.routing_compare import PROFILE, prepare_panel
from experiments.response_trial import examples

EDIT = "87872ae9cad4cbc9de5e4d91810ab80fa8eddd09a4df7a3e010d9345e81c23f4"
SOURCE = Path("runs/response-04/native")


def setup():
    if sha(SOURCE/"design.json")!=PIN or sha(MODEL)!=ORIGINAL:
        raise ValueError("changed parent or trial")
    design = read(SOURCE/"design.json")
    spec,panel,_,_,bank,policy,independent = prepare_panel(*examples())
    if (spec["manifest"]!=design["manifest"] or spec["calibration"]!=design["calibration"]
            or policy.input_id()!=design["policy"]):
        raise ValueError("reserved panels changed")
    reserved = (tuple(panel.encoded[1:])+tuple(independent.encode(MODEL,BUILD)[1:])+
                tuple(tuple(r["x"]) for r in design["rows"]))
    policy = replace(policy, paired_contexts=True)
    args = dict(scope=bank.scope,generation=policy.generation,reserved=reserved)
    return policy,args


def capture(root):
    policy,args = setup()
    plan,coverage = policy.prepare(MODEL, PROFILE, BUILD, lambda:True, **args)
    if not plan or not coverage["passed"]:
        raise ValueError("planning infeasible")
    print(coverage,flush=True)
    groups = {}
    for mode,p in (("plain",plan.plan),("header",plan.paired)):
        grades = plan.grades["plain" if mode=="plain" else "cached"]
        groups[mode] = [dict(index=i,x=x,y=y,selected=dict(p.chosen).get(i))
                        for i,(x,y) in enumerate(zip(p.bank.prefixes,p.targets,strict=True))
                        if grades[i]=="kept"]
    plan.policy.bank.authorize("synthetic",ORIGINAL,sha(PROFILE))
    with (root/"source.json").open("xb") as out:
        out.write(canonical(dict(groups=groups,policy=policy.input_id(),plan=plan.input_id(),
                                 coverage=coverage,expires=policy.bank.expires)))
    print({k:len(v) for k,v in groups.items()})


if __name__=="__main__":
    capture(Path(sys.argv[1]))
