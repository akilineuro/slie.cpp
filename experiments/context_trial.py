"""Score fixed routing rules on paired completions. Never tune on the scored groups."""
import csv
import json
import math
from pathlib import Path
import sys

from context_answers import ROOT, NEW, setup, source
from context_features import CANDIDATES, SEEDS, ROWS, VIEWS, b, paths, check, encode, read, t
from audit_paired_constants import controls, scores, compare
from audit_bounded_replay import extra
from slie_cpp import context_gate

ANSWERS=Path("runs/context-answers-01")
RULES=("always","exact","prompt-half","prompt-full","space-half","space-full")


def load():
    spec=setup()
    check(read(ANSWERS/"plan.json")==json.loads(json.dumps(spec)), "source drift")
    banks=spec["spec"]["groups"]
    names=[(k,i) for k,bank in banks.items() for i in range(len(bank))]
    ids=encode(spec["spec"])
    head=paths(42)[0].read_bytes()[-32:].hex()
    vectors={v:{} for v in VIEWS}
    with (ROOT/"features.tsv").open() as f:
        rows=csv.DictReader(f,delimiter="\t")
        for index,(name,tokens) in enumerate(zip(names,ids,strict=True)):
            for pos,view in enumerate(VIEWS):
                for adapter in ("base",head):
                    row=next(rows)
                    check(row["adapter"]==adapter and int(row["row"])==index and
                          int(row["position"])==len(tokens)+pos and int(row["target"])==(220,0)[pos],
                          "capture alignment")
                    if adapter=="base":
                        values=tuple(map(float,row["features"].split(",")))
                        check(len(values)==896 and all(map(math.isfinite,values)), "capture width or value")
                        vectors[view][name]=values
                    else:
                        check(row["features"]=="", "unexpected adapter feature")
        check(next(rows,None) is None, "extra capture")
    return banks,vectors


def calibration(seed,banks):
    src=read(ROWS/str(seed)/"plan.json")["previous"]["prior"]["prior"]["source"]
    def labels(rows):
        keys=[]
        for group,i,q,answer in rows:
            prompt,n=banks[group][i]
            check(q==prompt and answer==f" {n}\n","calibration binding")
            keys.append((group,i))
        return keys
    yes=labels(src["repairs"])
    no=labels(src["replay"])+[("negative",i) for i in range(8)]
    check(len(set(yes+no))==len(yes)+24 and all(k=="second" for k,i in yes)
          and all(k in ("second","replay","dev","negative") for k,i in no),"calibration split")
    return yes,no


def binding(seed,arm,view):
    p=paths(seed)
    raw=p[CANDIDATES.index(arm)].read_bytes()
    check(raw[88:120]==p[0].read_bytes()[-32:], "ancestry")
    return dict(model=raw[24:56].hex(),parent=raw[88:120].hex(),child=raw[-32:].hex(),
                view=view,scope="synthetic-local")


def routes(seed,arm,rule,banks,vectors):
    yes,no=calibration(seed,banks)
    if rule=="always":
        return set(vectors["prompt"])
    if rule=="exact":
        learned={banks[k][i][0] for k,i in yes}
        return {(k,i) for k,bank in banks.items() for i,(q,n) in enumerate(bank) if q in learned}
    view,size=rule.split("-")
    features=vectors[view]
    ids=binding(seed,arm,view)
    gate=context_gate.ContextGate.calibrate((features[x] for x in yes),(features[x] for x in no),
                                           **ids,fraction={"half":.5,"full":1.}[size])
    selected={x for x,values in features.items() if gate.accepts(values,**ids)}
    check(set(yes)<=selected and not selected.intersection(no),"misclassified calibration")
    return selected


def answers(seed,arm,banks):
    new=read(ANSWERS/f"{seed}-{arm}.json")
    check(set(new)==set(NEW),"wrong extra groups")
    merged=dict(source(seed,arm),**new)
    check(merged.keys()==banks.keys() and all(len(merged[k])==len(v) for k,v in banks.items()),"coverage")
    return merged


def evaluate(banks,rows):
    def score(k,v):
        if k=="controls":
            code,numbers=controls(v)
            return code+numbers
        if k=="prose":
            return scores(v,t.PAIRS[1])[0]
        return extra(banks[k],v)
    return {(k,i):ok for k,v in rows.items() for i,ok in enumerate(score(k,v))}


def run(out):
    banks,features=load()
    files=[__file__,context_gate.__file__,ROOT/"features.tsv",ANSWERS/"plan.json"]
    files += [ANSWERS/f"{s}-{a}.json" for s in SEEDS for a in CANDIDATES]
    out.mkdir(exist_ok=False,mode=0o700)
    (out/"plan.json").write_text(json.dumps(dict(rules=RULES,inputs={str(p):t.digest(p) for p in files})))
    for seed in SEEDS:
        parent=evaluate(banks,answers(seed,"parent",banks))
        for arm in CANDIDATES[1:]:
            child=evaluate(banks,answers(seed,arm,banks))
            check(parent.keys()==child.keys()==features["prompt"].keys(),"misaligned verdicts")
            for rule in RULES:
                selected=routes(seed,arm,rule,banks,features)
                groups={}
                for group,bank in banks.items():
                    ids=[(group,i) for i in range(len(bank))]
                    before=[parent[j] for j in ids]
                    after=[child[j] if j in selected else parent[j] for j in ids]
                    groups[group]=[sum(j in selected for j in ids),sum(before),sum(after),*compare(before,after)]
                result=dict(seed=seed,arm=arm,rule=rule,selected=sorted(selected),groups=groups)
                (out/f"{seed}-{arm}-{rule}.json").write_text(json.dumps(result))
        print(seed,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]))
