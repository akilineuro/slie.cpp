"""Run staged inference twice and independently check generated target polynomials."""
from pathlib import Path
import json
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.formula_transfer import inputs,q,exact
from experiments.token_traces import audit_answers


def locked(build,model,source,out):
    groups,plan = inputs(build,model,source,out)
    if json.loads((out/"plan.json").read_text())!=json.loads(json.dumps(plan)):
        raise ValueError("plan drift")
    return groups,plan


def generate(build,model,source,out):
    groups,plan = locked(build,model,source,out)
    prompts = sum(groups.values(),[])
    for width in (4,1):
        with q.Engine(model,slots=512,concurrency=4,backend="metal",q8=False) as engine:
            slot = engine._stage(out/"candidate.slie",plan["digest"],q.BASE,final_down=True)
            for name in (("base","fit") if width==4 else ("fit","base")):
                start = time.monotonic()
                batch = q.trace(engine,slot if name=="fit" else 0,
                                prompts if width==4 else prompts[::-1],width)
                print(width,name,len(batch),time.monotonic()-start,file=sys.stderr,flush=True)
                with (out/f"{name}-{width}.json").open("x") as f:
                    json.dump(batch,f)
            if not engine._retire(slot):
                raise ValueError("retirement failed")


def compare(group,before,after):
    def hits(bank):
        return {name for coeff,name,a,b,desc in group
                if exact(a,b,coeff,bytes.fromhex(bank[q.prompt((None,name,a,b,desc))]["raw"]))}
    old,new = hits(before),hits(after)
    changed = [t[1] for t in group if before[q.prompt(t)]["raw"]!=after[q.prompt(t)]["raw"]]
    return dict(count=len(group),base=len(old),fit=len(new),wins=sorted(new-old),
                losses=sorted(old-new),changed=changed)


def score(build,model,source,out):
    groups,plan = locked(build,model,source,out)
    keys = {q.prompt(t) for group in groups.values() for t in group}
    first,_ = json.loads((source/"answers.json").read_text())
    records = []
    for name in ("base","fit"):
        batch,replay = [json.loads((out/f"{name}-{width}.json").read_text()) for width in (4,1)]
        if (set(batch)!=keys or set(replay)!=keys or any(
                batch[p][f]!=replay[p][f] for p in keys for f in ("raw","generated"))):
            raise ValueError("replay mismatch")
        if name=="base" and any(batch[p][f]!=first[p][f] for p in keys & first.keys()
                                for f in ("raw","generated")):
            raise ValueError("baseline drift")
        records.extend([batch,replay])
    checked = audit_answers(build/"slie",model,records)
    scores = {name:compare(group,records[0],records[2]) for name,group in groups.items()}
    passed = (all(scores[s]["wins"] for s in plan["require_gains"]) and
              sum(len(r["losses"]) for r in scores.values())<=plan["max_losses"])
    return dict(checked=checked,scores=scores,passed=passed,release=False)


if __name__=="__main__":
    args = list(map(Path,sys.argv[2:]))
    if sys.argv[1]=="run":
        generate(*args)
    elif sys.argv[1]!="score":
        raise ValueError("expected run or score")
    print(json.dumps(score(*args),indent=2))
