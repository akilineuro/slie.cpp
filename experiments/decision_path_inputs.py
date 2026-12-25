"""Fresh synthetic planning contrasts. No independent evaluation or training inputs."""
from pathlib import Path
import json
from experiments.ancestor_trial import HEADER, tokenize
from experiments.profile_trial import MODEL, BUILD
from scripts.check_backend import QWEN
from slie_cpp.evaluation.engine import sha
from slie_cpp.guard_audit import scores

ROOT = Path("runs/decision-path-04")


def freeze():
    if sha(MODEL)!=QWEN:
        raise ValueError("unexpected parent")
    pairs = []
    for split,template,keys,answers in (
        ("selection","Reference: {ref}\n{a} = {x}\n{b} = {y}\nKey: {code}\nColor:",("A","B"),("red","blue")),
        ("confirmation","Record {ref}\n{a} means {x}. {b} means {y}.\nSymbol: {code}\nAnimal:",("P","Q"),("cat","dog")),
    ):
        for header in ("", HEADER):
            for reverse in (False,True):
                x,y = answers[::-1] if reverse else answers
                a,b = keys
                prompts = [header+template.format(ref=ref,code=code,a=a,b=b,x=x,y=y)
                           for ref,code in ((a,a),(a,b),(b,a),(b,b))]
                tokens = tokenize(prompts)
                target = tokenize([" "+word for word in (x,y,a,b)])
                if any(len(t)!=1 for t in target) or len(set(map(len,tokens)))!=1:
                    raise ValueError("unaligned probes")
                positions = []
                for i in (1,2):
                    pos, = [j for j,(u,v) in enumerate(zip(tokens[0],tokens[i])) if u!=v]
                    positions.append(pos)
                if len(set(positions))!=2 or max(positions)>=len(tokens[0])-1:
                    raise ValueError("unaligned positions")
                pairs.append(dict(split=split,prefix=bool(header),reverse=reverse,
                                  tokens=tokens,positions=positions,answers=[t[0] for t in target[:2]],
                                  rows=[t[0] for t in target[2:]]))
    ROOT.mkdir()
    with (ROOT/"plan.json").open("x") as f:
        json.dump(dict(model=QWEN,pairs=pairs,code=sha(Path(__file__)),
            policy="Read-only. Compare requested token versus its alternative at fixed input. Swap the single code-position contribution in both directions and compare against irrelevant reference swaps. Select one eligible internal tensor maximizing worst signed margin movement less absolute control movement on selection in both orders and contexts. Require positive movement on every confirmation contrast, report flips separately. Never train or reselect."),f)
    results = [scores(MODEL,[(x,[p["answers"][i%2]]) for i,x in enumerate(p["tokens"])],
                      BUILD,serial=True) for p in pairs]
    with (ROOT/"native.json").open("x") as f:
        json.dump(results,f)
    for p,r in zip(pairs,results):
        print(p["split"],p["prefix"],p["reverse"],p["positions"],p["answers"],[x[0][1] for x in r])


if __name__=="__main__":
    freeze()
